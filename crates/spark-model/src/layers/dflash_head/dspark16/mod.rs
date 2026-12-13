// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from ALDRISE Q4-DSpark-16 (Apache-2.0) and Flux Engine `dspark16.rs` (AGPL-3.0-only).

//! Native ALDRISE `Q4-DSpark-16` drafter head runtime:
//! - Optional `fc_hc4` (`[H, 4*H]`) additive residual conditioning from the target
//!   model's post-layer-39 `final_hc.hc_norm` 4-stream HC residual (`[M, 8192]`)
//! - Dedicated 32K sub-vocabulary FP8 E4M3 / BF16 LM-head
//! - Exact 62-bit Dual-Gated 8-Table `WideEngram-56` + Rank-256 INT8 DP4A Markov
//!   selector + `sub_ids` full-vocabulary remap (`dspark16_head.cu`)

use std::mem::size_of;
use std::sync::atomic::{AtomicPtr, AtomicUsize};

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use crate::layers::ops;
use crate::weight_loader::dflash_loader::{AldriseDSpark16Weights, WideEngram56Weights};
use crate::weight_map::{DenseWeight, Fp8DenseWeight, QuantizedWeight};

mod run;

/// Rank of the ALDRISE `Q4-DSpark-16` Markov selector & WideEngram-56 tables.
pub const DSPARK16_RANK: usize = 256;
/// Gate projection width for WideEngram-56 dual-gated cosine gates.
pub const DSPARK16_GATE_DIM: usize = 64;
/// Rolling 5-token history length `[t5, t4, t3, t2, t1]` for order-3..6 hashing.
pub const DSPARK16_HIST_LEN: usize = 5;
/// Rotating pinned host slots for zero-sync async H2D history uploads.
pub(super) const DSPARK16_HIST_RING_SLOTS: usize = 4;
/// CTA tile width used by `dspark16_dp4a_score_topk_batched`.
pub(super) const DSPARK16_DP4A_BLOCK: usize = 256;
/// Per-CTA top-K shortlist emitted by `dspark16_dp4a_score_topk_batched`.
pub(super) const DSPARK16_BLK_TOPK: usize = 8;

/// Build the 5-token rolling history `[t5, t4, t3, t2, last_token]` from the
/// sequence's authoritative token vector and current `position` (`seq.seq_len`).
#[must_use]
pub fn build_dspark16_hist5_from_tokens(
    seq_tokens: &[u32],
    position: usize,
    last_token: u32,
) -> [i32; DSPARK16_HIST_LEN] {
    let prefix_end = position.min(seq_tokens.len());
    let prefix = &seq_tokens[..prefix_end];
    let mut prev4 = [0u32; 4];
    let take = prefix.len().min(4);
    if take > 0 {
        prev4[4 - take..4].copy_from_slice(&prefix[prefix.len() - take..]);
    }
    [
        prev4[0] as i32,
        prev4[1] as i32,
        prev4[2] as i32,
        prev4[3] as i32,
        last_token as i32,
    ]
}

/// Dynamic per-step verify horizon (`Q4_CONF_M`, `ATLAS_DSPARK16_CONF_M`, default ON)
/// using `Q4-DSpark-16`'s calibrated `out_probs` to choose the throughput-optimal
/// verify width `M in {4, 5, 6, 8, 10, 12, 16}` with zero lag.
#[must_use]
pub(super) fn dspark16_conf_m_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("ATLAS_DSPARK16_CONF_M")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF")
        )
    })
}

/// Choose the optimal draft count `k = best_m - 1` (`best_m in {3, 4, 5, 6, 8, 10, 12, 16}`)
/// maximizing expected tokens per millisecond `E[tokens(m)] / step_cost_ms(m)` using
/// `Q4-DSpark-16`'s per-slot top-1 probabilities `probs[0..gamma_eff]`.
#[must_use]
pub(super) fn dspark16_select_conf_k(probs: &[f32], gamma_eff: usize) -> usize {
    if gamma_eff <= 2 || probs.len() < gamma_eff {
        return gamma_eff;
    }
    let is_qtip = crate::layers::moe::qtip_backend::qtip_moe_dir_from_env().is_some();
    // Measured GB10 post-Wave-4/5 step latencies (ms) for M = 0..=16 (propose + target verify + commit).
    // Optional env override `ATLAS_DSPARK16_CONF_BASE` / `ATLAS_DSPARK16_CONF_SLOPE` for live tuning.
    static ENV_COST: std::sync::OnceLock<Option<(f64, f64)>> = std::sync::OnceLock::new();
    let custom = *ENV_COST.get_or_init(|| {
        let base = std::env::var("ATLAS_DSPARK16_CONF_BASE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())?;
        let slope = std::env::var("ATLAS_DSPARK16_CONF_SLOPE")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())?;
        Some((base, slope))
    });
    const COST_QTIP: [f64; 17] = [
        15.0, 15.0, 16.0, 16.7, 17.4, 18.1, 18.8, 19.5, 20.2, 20.9, 21.6, 22.3, 23.0, 23.7, 24.4,
        25.1, 25.8,
    ];
    const COST_FP8: [f64; 17] = [
        23.0, 23.0, 25.0, 27.0, 29.0, 31.0, 32.8, 34.6, 36.4, 38.0, 39.6, 41.2, 42.8, 44.4, 46.0,
        47.6, 49.2,
    ];
    let costs = if is_qtip { &COST_QTIP } else { &COST_FP8 };
    let max_m = (gamma_eff + 1).min(16);
    let mut surv = 1.0f64;
    let mut exp_tok = 1.0f64;
    let mut best_rate = -1.0f64;
    let mut best_m = 3usize.min(max_m);
    for m in 2..=max_m {
        let p = f64::from(probs[m - 2].clamp(1e-4, 1.0));
        let q = (0.96 * p.powf(0.75)).min(1.0);
        surv *= q;
        exp_tok += surv;
        if !matches!(m, 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16) && m != max_m {
            continue;
        }
        let step_ms = match custom {
            Some((base, slope)) => base + slope * (m as f64),
            None => costs[m],
        };
        let rate = exp_tok / step_ms;
        if rate > best_rate {
            best_rate = rate;
            best_m = m;
        }
    }
    best_m.saturating_sub(1).clamp(2.min(gamma_eff), gamma_eff)
}

/// Kernel handles loaded from `dspark16_head`.
#[derive(Debug, Clone, Copy)]
pub struct Dspark16Kernels {
    pub add_bf16_inplace: KernelHandle,
    pub quantize_succ_cb_i8: KernelHandle,
    pub prep_slot_projs: KernelHandle,
    pub engram56_markov_vec_batched: KernelHandle,
    pub dp4a_score_topk_batched: KernelHandle,
    pub dp4a_score_topk_multi_b: KernelHandle,
    pub topk_reduce_batched: KernelHandle,
}

/// Runtime weights, pre-quantized tables, and device scratch for native
/// ALDRISE `Q4-DSpark-16`.
pub struct Dspark16Head {
    pub fc_hc4_bf16: Option<DenseWeight>,
    pub fc_hc4_fp8: Option<Fp8DenseWeight>,
    pub fc_hc4_nvfp4: Option<QuantizedWeight>,
    pub lm_head_bf16: DenseWeight,
    pub lm_head_fp8: Option<Fp8DenseWeight>,
    pub lm_head_nvfp4: Option<QuantizedWeight>,
    pub sub_ids: DevicePtr,
    pub sel_hidden_proj: DenseWeight,
    pub sel_pred_cb: DenseWeight,
    pub sel_succ_i8: DevicePtr,
    pub sel_succ_sc: DevicePtr,
    pub engram: Option<WideEngram56Weights>,
    pub draft_vocab_size: usize,
    pub full_vocab_size: usize,
    pub selector_rank: usize,
    pub max_batch: usize,
    pub max_out_rows: usize,
    pub n_blks: usize,
    pub hc4_out_rows: usize,
    pub kernels: Dspark16Kernels,

    // Device scratch (owned and released on drop/teardown).
    pub hc4_out: DevicePtr,
    pub base_logits_bf16: DevicePtr,
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub d_hist_init: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub d_out_probs: DevicePtr,

    pub(super) hist_pinned: AtomicPtr<u8>,
    pub(super) hist_slot_bytes: usize,
    pub(super) hist_next_slot: AtomicUsize,
    pub(super) probs_pinned: AtomicPtr<u8>,
    pub(super) probs_pinned_bytes: usize,
}

impl Dspark16Head {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_weights(
        weights: AldriseDSpark16Weights,
        hidden_size: usize,
        ctx_window: usize,
        max_batch: usize,
        gamma: usize,
        quantize_fp8_k: KernelHandle,
        has_fp8_gemm: bool,
        gpu: &dyn GpuBackend,
    ) -> Result<Self> {
        ensure!(
            hidden_size == 2048,
            "ALDRISE Q4-DSpark-16 kernels require hidden_size=2048; got {hidden_size}"
        );
        ensure!(
            weights.selector_rank == DSPARK16_RANK,
            "ALDRISE Q4-DSpark-16 kernels require selector_rank={DSPARK16_RANK}; got {}",
            weights.selector_rank
        );
        ensure!(
            weights.draft_vocab_size > 0 && weights.draft_vocab_size <= weights.full_vocab_size,
            "ALDRISE Q4-DSpark-16 invalid vocab geometry: draft={} full={}",
            weights.draft_vocab_size,
            weights.full_vocab_size
        );
        if let Some(eng) = &weights.engram {
            ensure!(
                eng.gate_dim == DSPARK16_GATE_DIM
                    && eng.slots_34.is_power_of_two()
                    && eng.slots_56.is_power_of_two(),
                "ALDRISE Q4-DSpark-16 invalid engram geometry"
            );
        }

        let kernels = Dspark16Kernels {
            add_bf16_inplace: gpu
                .kernel("dspark16_head", "dspark16_add_bf16_inplace")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_add_bf16_inplace")?,
            quantize_succ_cb_i8: gpu
                .kernel("dspark16_head", "dspark16_quantize_succ_cb_i8")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_quantize_succ_cb_i8")?,
            prep_slot_projs: gpu
                .kernel("dspark16_head", "dspark16_prep_slot_projs")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_prep_slot_projs")?,
            engram56_markov_vec_batched: gpu
                .kernel("dspark16_head", "dspark16_engram56_markov_vec_batched")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_engram56_markov_vec_batched")?,
            dp4a_score_topk_batched: gpu
                .kernel("dspark16_head", "dspark16_dp4a_score_topk_batched")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_dp4a_score_topk_batched")?,
            dp4a_score_topk_multi_b: gpu
                .kernel("dspark16_head", "dspark16_dp4a_score_topk_multi_b")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_dp4a_score_topk_multi_b")?,
            topk_reduce_batched: gpu
                .kernel("dspark16_head", "dspark16_topk_reduce_batched")
                .context("ALDRISE Q4-DSpark-16: missing dspark16_topk_reduce_batched")?,
        };

        let qstream = gpu.default_stream();
        let can_fp8 = has_fp8_gemm && quantize_fp8_k.0 != 0;
        let force_bf16_lm =
            std::env::var("ATLAS_DSPARK16_LM_HEAD_BF16").ok().as_deref() == Some("1");
        let want_nvfp4_head = !force_bf16_lm
            && std::env::var("ATLAS_DSPARK16_NVFP4_HEAD").ok().as_deref() != Some("0");
        let (fc_hc4_nvfp4, lm_head_nvfp4) = if want_nvfp4_head {
            let absmax_k = crate::layers::try_kernel(gpu, "quantize_nvfp4", "nvfp4_global_absmax");
            let quant_k = crate::weight_loader::glm5_mode::weight_quantizer()
                .ok()
                .map(|name| crate::layers::try_kernel(gpu, "quantize_nvfp4", name))
                .unwrap_or(KernelHandle(0));
            if absmax_k.0 != 0 && quant_k.0 != 0 {
                let fc_q4 = match weights.fc_hc4.as_ref() {
                    Some(w) => Some(crate::weight_map::quantize_to_nvfp4(
                        w,
                        hidden_size,
                        4 * hidden_size,
                        gpu,
                        absmax_k,
                        quant_k,
                        qstream,
                    )?),
                    None => None,
                };
                let lm_q4 = Some(crate::weight_map::quantize_to_nvfp4(
                    &weights.lm_head,
                    weights.draft_vocab_size,
                    hidden_size,
                    gpu,
                    absmax_k,
                    quant_k,
                    qstream,
                )?);
                (fc_q4, lm_q4)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let fc_hc4_fp8 = match weights.fc_hc4.as_ref() {
            Some(w) if can_fp8 => Some(w.quantize_to_fp8(
                gpu,
                quantize_fp8_k,
                hidden_size,
                4 * hidden_size,
                qstream,
            )?),
            _ => None,
        };
        let lm_head_fp8 = if !force_bf16_lm && can_fp8 {
            Some(weights.lm_head.quantize_to_fp8(
                gpu,
                quantize_fp8_k,
                weights.draft_vocab_size,
                hidden_size,
                qstream,
            )?)
        } else {
            None
        };

        let alloc = |bytes: usize| -> Result<DevicePtr> { gpu.alloc(bytes) };

        let v_sub = weights.draft_vocab_size;
        let sel_succ_i8 = alloc(v_sub * DSPARK16_RANK)?;
        let sel_succ_sc = alloc(v_sub * size_of::<f32>())?;
        ops::dspark16_quantize_succ_cb_i8(
            gpu,
            kernels.quantize_succ_cb_i8,
            weights.sel_succ_cb.weight,
            sel_succ_i8,
            sel_succ_sc,
            v_sub,
            qstream,
        )?;
        gpu.synchronize(qstream)?;

        let max_batch = max_batch.max(1);
        let max_out_rows = max_batch * gamma.max(16);
        let hc4_out_rows = ctx_window.max(64);
        let n_blks = v_sub.div_ceil(DSPARK16_DP4A_BLOCK);
        let hc4_out = if weights.fc_hc4.is_some() {
            alloc(hc4_out_rows * hidden_size * 2)?
        } else {
            DevicePtr::NULL
        };
        let base_logits_bf16 = alloc(max_out_rows * v_sub * 2)?;
        let d_hp = alloc(max_out_rows * DSPARK16_RANK * size_of::<f32>())?;
        let d_q34 = alloc(max_out_rows * DSPARK16_GATE_DIM * size_of::<f32>())?;
        let d_q56 = alloc(max_out_rows * DSPARK16_GATE_DIM * size_of::<f32>())?;
        let hist_bytes = max_batch * DSPARK16_HIST_LEN * size_of::<i32>();
        let d_hist_init = alloc(hist_bytes)?;
        let d_hist_cur = alloc(hist_bytes)?;
        let d_ei8 = alloc(max_batch * DSPARK16_RANK)?;
        let d_esc = alloc(max_batch * size_of::<f32>())?;
        let d_blk_ids = alloc(max_batch * n_blks * DSPARK16_BLK_TOPK * size_of::<i32>())?;
        let d_blk_vals = alloc(max_batch * n_blks * DSPARK16_BLK_TOPK * size_of::<f32>())?;
        let d_blk_max = alloc(max_batch * n_blks * size_of::<f32>())?;
        let d_blk_sum = alloc(max_batch * n_blks * size_of::<f32>())?;
        let d_out_probs = alloc(max_out_rows * size_of::<f32>())?;
        gpu.memset(d_hist_init, 0, hist_bytes)?;
        gpu.memset(d_hist_cur, 0, hist_bytes)?;

        let hist_pinned = gpu.alloc_host_pinned(hist_bytes * DSPARK16_HIST_RING_SLOTS)?;
        let probs_pinned_bytes = gamma.max(16) * size_of::<f32>();
        let probs_pinned = gpu.alloc_host_pinned(probs_pinned_bytes)?;

        tracing::info!(
            "ALDRISE Q4-DSpark-16 head ready: draft_vocab={}, full_vocab={}, fc_hc4={} (nvfp4={}, fp8={}), \
             lm_head (nvfp4={}, fp8={}), engram56={}, max_batch={}, max_out_rows={}, n_blks={}",
            v_sub,
            weights.full_vocab_size,
            weights.fc_hc4.is_some(),
            fc_hc4_nvfp4.is_some(),
            fc_hc4_fp8.is_some(),
            lm_head_nvfp4.is_some(),
            lm_head_fp8.is_some(),
            weights.engram.is_some(),
            max_batch,
            max_out_rows,
            n_blks,
        );

        Ok(Self {
            fc_hc4_bf16: weights.fc_hc4,
            fc_hc4_fp8,
            fc_hc4_nvfp4,
            lm_head_bf16: weights.lm_head,
            lm_head_fp8,
            lm_head_nvfp4,
            sub_ids: weights.sub_ids,
            sel_hidden_proj: weights.sel_hidden_proj,
            sel_pred_cb: weights.sel_pred_cb,
            sel_succ_i8,
            sel_succ_sc,
            engram: weights.engram,
            draft_vocab_size: v_sub,
            full_vocab_size: weights.full_vocab_size,
            selector_rank: weights.selector_rank,
            max_batch,
            max_out_rows,
            n_blks,
            hc4_out_rows,
            kernels,
            hc4_out,
            base_logits_bf16,
            d_hp,
            d_q34,
            d_q56,
            d_hist_init,
            d_hist_cur,
            d_ei8,
            d_esc,
            d_blk_ids,
            d_blk_vals,
            d_blk_max,
            d_blk_sum,
            d_out_probs,
            hist_pinned: AtomicPtr::new(hist_pinned),
            hist_slot_bytes: hist_bytes,
            hist_next_slot: AtomicUsize::new(0),
            probs_pinned: AtomicPtr::new(probs_pinned),
            probs_pinned_bytes,
        })
    }

    #[inline]
    #[must_use]
    pub const fn has_fc_hc4(&self) -> bool {
        self.fc_hc4_bf16.is_some()
    }
}
