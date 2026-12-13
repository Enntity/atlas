// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from ALDRISE Q4-DSpark-16 (Apache-2.0) and Flux Engine `dspark16.rs` (AGPL-3.0-only).

//! Runtime execution methods on [`BlockDiffusionDraftHead`] for ALDRISE `Q4-DSpark-16`:
//! - `dspark16_add_fc_hc4_rows` (`fc(tap5) + fc_hc4(hn)` additive pre-norm conditioning)
//! - `dspark16_upload_hist_c1` / `dspark16_upload_hist_batched` (zero-sync pinned H2D)
//! - `dspark16_run_head` (32K LM head + slot projs + WideEngram-56 + INT8 DP4A Markov walk)

use std::mem::size_of;
use std::sync::atomic::Ordering;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::{DSPARK16_HIST_LEN, DSPARK16_HIST_RING_SLOTS, Dspark16Head};
use crate::layers::dflash_head::BlockDiffusionDraftHead;
use crate::layers::ops;

impl BlockDiffusionDraftHead {
    /// True when this head is an ALDRISE `Q4-DSpark-16` drafter with active `fc_hc4`.
    #[inline]
    #[must_use]
    pub fn has_dspark16_fc_hc4(&self) -> bool {
        self.dspark16.as_ref().is_some_and(Dspark16Head::has_fc_hc4)
    }

    /// Project `num_rows` contiguous rows of post-`final_hc.hc_norm` 4-stream
    /// residual `hc4_src` (`[num_rows, 4*H]` BF16) through `fc_hc4` and add
    /// the result in-place onto `fc_dst` (`[num_rows, H]` BF16).
    pub(crate) fn dspark16_add_fc_hc4_rows(
        &self,
        gpu: &dyn GpuBackend,
        hc4_src: DevicePtr,
        fc_dst: DevicePtr,
        num_rows: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(ds) = self.dspark16.as_ref() else {
            return Ok(());
        };
        let Some(fc_bf16) = ds.fc_hc4_bf16.as_ref() else {
            return Ok(());
        };
        if num_rows == 0 || hc4_src.is_null() {
            return Ok(());
        }
        let h = self.hidden_size;
        let hc4_dim = 4 * h;
        let bf16 = 2usize;
        let mut done = 0usize;
        while done < num_rows {
            let chunk = (num_rows - done).min(ds.hc4_out_rows);
            let src = hc4_src.offset(done * hc4_dim * bf16);
            let dst = fc_dst.offset(done * h * bf16);
            if let Some(q4) = ds.fc_hc4_nvfp4.as_ref()
                && chunk <= ops::skinny_mma::MAX_ROWS as usize
                && ops::skinny_mma::launch_w4a16_direct(
                    gpu,
                    q4,
                    src,
                    ds.hc4_out,
                    chunk,
                    h as u32,
                    hc4_dim as u32,
                    stream,
                )?
            {
                // served by NVFP4 skinny_w4a16
            } else if let Some(fp8) = ds.fc_hc4_fp8.as_ref()
                && (chunk as u32) <= ops::BF16_GEMV_MAX_M
                && self.kernels.fp8_gemv_m32.0 != 0
            {
                ops::fp8_gemv_m32(
                    gpu,
                    self.kernels.fp8_gemv_m32,
                    src,
                    fp8,
                    ds.hc4_out,
                    [chunk as u32, h as u32, hc4_dim as u32],
                    stream,
                )?;
            } else if let Some(fp8) = ds.fc_hc4_fp8.as_ref()
                && chunk <= 16
                && self.kernels.fp8_gemm_n128_row_scaled_m16.0 != 0
            {
                ops::fp8_gemm_n128_row_scaled_m16(
                    gpu,
                    self.kernels.fp8_gemm_n128_row_scaled_m16,
                    src,
                    fp8,
                    ds.hc4_out,
                    chunk as u32,
                    h as u32,
                    hc4_dim as u32,
                    stream,
                )?;
            } else if let Some(fp8) = ds.fc_hc4_fp8.as_ref()
                && self.kernels.fp8_gemm_n128_row_scaled.0 != 0
            {
                ops::fp8_gemm_n128_row_scaled(
                    gpu,
                    self.kernels.fp8_gemm_n128_row_scaled,
                    src,
                    fp8,
                    ds.hc4_out,
                    chunk as u32,
                    h as u32,
                    hc4_dim as u32,
                    stream,
                )?;
            } else {
                self.drafter_dense_gemm(
                    gpu,
                    src,
                    fc_bf16,
                    ds.hc4_out,
                    chunk as u32,
                    h as u32,
                    hc4_dim as u32,
                    stream,
                )?;
            }
            ops::dspark16_add_bf16_inplace(
                gpu,
                ds.kernels.add_bf16_inplace,
                dst,
                ds.hc4_out,
                (chunk * h) as u64,
                stream,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Stage and async-H2D `[B, 5]` rolling token histories into `ds.d_hist_init`.
    pub(crate) fn dspark16_upload_hist_batched(
        &self,
        gpu: &dyn GpuBackend,
        hists: &[[i32; DSPARK16_HIST_LEN]],
        stream: u64,
    ) -> Result<()> {
        let Some(ds) = self.dspark16.as_ref() else {
            return Ok(());
        };
        let b = hists.len();
        ensure!(
            b > 0 && b <= ds.max_batch,
            "ALDRISE Q4-DSpark-16 upload_hist batch={b} exceeds max_batch={}",
            ds.max_batch
        );
        let bytes = b * DSPARK16_HIST_LEN * size_of::<i32>();
        let pinned_base = ds.hist_pinned.load(Ordering::Acquire);
        ensure!(!pinned_base.is_null(), "Q4-DSpark-16 hist_pinned is null");
        let slot = ds.hist_next_slot.fetch_add(1, Ordering::Relaxed) % DSPARK16_HIST_RING_SLOTS;
        // SAFETY: `hist_pinned` has `DSPARK16_HIST_RING_SLOTS * hist_slot_bytes` bytes;
        // `bytes <= hist_slot_bytes`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(pinned_base.add(slot * ds.hist_slot_bytes), bytes)
        };
        for (s, hist) in hists.iter().enumerate() {
            for (k, &tok) in hist.iter().enumerate() {
                let off = (s * DSPARK16_HIST_LEN + k) * size_of::<i32>();
                slice[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        gpu.copy_h2d_async_retained(slice, ds.d_hist_init, stream)
    }

    /// Execute the full `Q4-DSpark-16` output head on GPU:
    /// 1. 32K sub-vocabulary FP8/BF16 LM head (`norm_noise [B*K, H]` -> `base_logits_bf16`)
    /// 2. Fused slot projections `d_hp`, `d_q34`, `d_q56` (`dspark16_prep_slot_projs`)
    /// 3. Sequential `j = 0..gamma_eff` WideEngram-56 + INT8 DP4A Markov scoring +
    ///    global Top-16 reduction + `sub_ids` remap into `out_tokens_dev` (+ `out_probs_dev`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dspark16_run_head(
        &self,
        gpu: &dyn GpuBackend,
        norm_noise: DevicePtr,
        batch_size: usize,
        gamma_eff: usize,
        out_tokens_dev: DevicePtr,
        out_probs_dev: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let ds = self
            .dspark16
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("dspark16_run_head called without Dspark16Head"))?;
        let m = batch_size * gamma_eff;
        ensure!(
            batch_size > 0 && batch_size <= ds.max_batch && gamma_eff > 0 && m <= ds.max_out_rows,
            "ALDRISE Q4-DSpark-16 head row count M={m} (B={batch_size}, K={gamma_eff}) exceeds {}",
            ds.max_out_rows
        );
        let v_sub = ds.draft_vocab_size;
        let h = self.hidden_size;

        // 1. 32K sub-vocabulary LM head (NVFP4 skinny_w4a16 -> FP8 -> BF16).
        if let Some(q4) = ds.lm_head_nvfp4.as_ref()
            && m <= ops::skinny_mma::MAX_ROWS as usize
            && ops::skinny_mma::launch_w4a16_direct(
                gpu,
                q4,
                norm_noise,
                ds.base_logits_bf16,
                m,
                v_sub as u32,
                h as u32,
                stream,
            )?
        {
            // served by NVFP4 skinny_w4a16
        } else if let Some(fp8) = ds.lm_head_fp8.as_ref()
            && (m as u32) <= ops::BF16_GEMV_MAX_M
            && self.kernels.fp8_gemv_m32.0 != 0
        {
            ops::fp8_gemv_m32(
                gpu,
                self.kernels.fp8_gemv_m32,
                norm_noise,
                fp8,
                ds.base_logits_bf16,
                [m as u32, v_sub as u32, h as u32],
                stream,
            )?;
        } else if let Some(fp8) = ds.lm_head_fp8.as_ref()
            && m <= 16
            && self.kernels.fp8_gemm_n128_row_scaled_m16.0 != 0
        {
            ops::fp8_gemm_n128_row_scaled_m16(
                gpu,
                self.kernels.fp8_gemm_n128_row_scaled_m16,
                norm_noise,
                fp8,
                ds.base_logits_bf16,
                m as u32,
                v_sub as u32,
                h as u32,
                stream,
            )?;
        } else if let Some(fp8) = ds.lm_head_fp8.as_ref()
            && self.kernels.fp8_gemm_n128_row_scaled.0 != 0
        {
            ops::fp8_gemm_n128_row_scaled(
                gpu,
                self.kernels.fp8_gemm_n128_row_scaled,
                norm_noise,
                fp8,
                ds.base_logits_bf16,
                m as u32,
                v_sub as u32,
                h as u32,
                stream,
            )?;
        } else {
            self.drafter_dense_gemm(
                gpu,
                norm_noise,
                &ds.lm_head_bf16,
                ds.base_logits_bf16,
                m as u32,
                v_sub as u32,
                h as u32,
                stream,
            )?;
        }

        // 2. Slot projections (`d_hp`, `d_q34`, `d_q56`).
        let (eng_q_proj, eng_q_proj_56, d_q34, d_q56) = match ds.engram.as_ref() {
            Some(eng) => (eng.q_proj.weight, eng.q_proj_56.weight, ds.d_q34, ds.d_q56),
            None => (
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
            ),
        };
        ops::dspark16_prep_slot_projs(
            gpu,
            ds.kernels.prep_slot_projs,
            &ops::Dspark16PrepProjsArgs {
                pred_h: norm_noise,
                sel_hidden_proj: ds.sel_hidden_proj.weight,
                eng_q_proj,
                eng_q_proj_56,
                d_hp: ds.d_hp,
                d_q34,
                d_q56,
                num_rows: m,
                has_engram: ds.engram.is_some(),
            },
            stream,
        )?;

        let (
            eng_tables,
            eng_k_proj,
            eng_k_proj_56,
            gate_scale,
            gate_bias,
            gate_scale_56,
            gate_bias_56,
            slots_34,
            slots_56,
        ) = match ds.engram.as_ref() {
            Some(eng) => (
                [
                    eng.tables[0].weight,
                    eng.tables[1].weight,
                    eng.tables[2].weight,
                    eng.tables[3].weight,
                    eng.tables[4].weight,
                    eng.tables[5].weight,
                    eng.tables[6].weight,
                    eng.tables[7].weight,
                ],
                eng.k_proj.weight,
                eng.k_proj_56.weight,
                eng.gate_scale,
                eng.gate_bias,
                eng.gate_scale_56,
                eng.gate_bias_56,
                eng.slots_34,
                eng.slots_56,
            ),
            None => (
                [DevicePtr::NULL; 8],
                DevicePtr::NULL,
                DevicePtr::NULL,
                1.0,
                0.0,
                1.0,
                0.0,
                1,
                1,
            ),
        };

        // 3. Autoregressive left-to-right walk over slots `j = 0..gamma_eff`.
        for j in 0..gamma_eff {
            ops::dspark16_engram56_markov_vec_batched(
                gpu,
                ds.kernels.engram56_markov_vec_batched,
                &ops::Dspark16EngramMarkovArgs {
                    d_hp: ds.d_hp,
                    d_q34,
                    d_q56,
                    sel_pred_cb: ds.sel_pred_cb.weight,
                    eng_tables,
                    eng_k_proj,
                    eng_k_proj_56,
                    gate_scale,
                    gate_bias,
                    gate_scale_56,
                    gate_bias_56,
                    slots_34,
                    slots_56,
                    vocab_full: ds.full_vocab_size,
                    d_hist_init: ds.d_hist_init,
                    d_hist_cur: ds.d_hist_cur,
                    d_ei8: ds.d_ei8,
                    d_esc: ds.d_esc,
                    batch_size,
                    slot_j: j,
                    k_per_seq: gamma_eff,
                },
                stream,
            )?;

            let dp4a_args = ops::Dspark16Dp4aScoreArgs {
                base_bf16: ds.base_logits_bf16,
                sel_succ_i8: ds.sel_succ_i8,
                sel_succ_sc: ds.sel_succ_sc,
                d_ei8: ds.d_ei8,
                d_esc: ds.d_esc,
                d_temps: DevicePtr::NULL,
                d_blk_ids: ds.d_blk_ids,
                d_blk_vals: ds.d_blk_vals,
                d_blk_max: ds.d_blk_max,
                d_blk_sum: ds.d_blk_sum,
                batch_size,
                slot_j: j,
                k_per_seq: gamma_eff,
                vocab_sub: v_sub,
            };
            if (2..=8).contains(&batch_size) {
                ops::dspark16_dp4a_score_topk_multi_b(
                    gpu,
                    ds.kernels.dp4a_score_topk_multi_b,
                    &dp4a_args,
                    stream,
                )?;
            } else {
                ops::dspark16_dp4a_score_topk_batched(
                    gpu,
                    ds.kernels.dp4a_score_topk_batched,
                    &dp4a_args,
                    stream,
                )?;
            }

            ops::dspark16_topk_reduce_batched(
                gpu,
                ds.kernels.topk_reduce_batched,
                &ops::Dspark16TopkReduceArgs {
                    d_blk_ids: ds.d_blk_ids,
                    d_blk_vals: ds.d_blk_vals,
                    d_blk_max: ds.d_blk_max,
                    d_blk_sum: ds.d_blk_sum,
                    d_sub_ids: ds.sub_ids,
                    d_hist_cur: ds.d_hist_cur,
                    out_tokens: out_tokens_dev,
                    out_probs: out_probs_dev,
                    d_seeds: DevicePtr::NULL,
                    d_step0_pos: DevicePtr::NULL,
                    d_temps: DevicePtr::NULL,
                    d_top_ks: DevicePtr::NULL,
                    d_top_ps: DevicePtr::NULL,
                    d_min_ps: DevicePtr::NULL,
                    batch_size,
                    slot_j: j,
                    k_per_seq: gamma_eff,
                    n_blks: ds.n_blks,
                },
                stream,
            )?;
        }
        Ok(())
    }
}
