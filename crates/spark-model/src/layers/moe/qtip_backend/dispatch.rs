// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qtip_backend.rs` (AGPL-3.0-only) and
// ALDRISE Engine `q4_qtip_kernels.cuh` (Apache-2.0).

//! Zero-sync, CUDA-graph-capturable decode/verify dispatch for 3.25-bpw
//! Hadamard-64 QTIP routed MoE experts (`M = 1..=256`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::runtime::{QtipRuntimeState, runtime_state_ready};
use super::{
    QTIP_PF64_M_TILE, QTIP_SMALL_M_MAX_ROWS, QtipQwen4RoutedExperts, bits_x2_table_index,
    lookup_qtip_layer, register_qtip_layer,
};
use crate::layer::ForwardContext;
use crate::layers::moe::MoeLayer;

static QTIP_DECODE_RECEIPT_LOGGED: AtomicBool = AtomicBool::new(false);

#[inline]
const fn small_m_tile_index(rows: usize) -> usize {
    if rows <= 8 {
        0
    } else {
        // M_TILE=16 across 9..=64 keeps 2x SM occupancy over M_TILE=32.
        1
    }
}

impl MoeLayer {
    #[inline]
    fn qtip_layer_key(&self) -> DevicePtr {
        self.weights.shared_expert_gate.weight
    }

    pub(crate) fn attach_qtip_routed(&self, experts: Arc<QtipQwen4RoutedExperts>) -> Result<()> {
        register_qtip_layer(self.qtip_layer_key(), experts)
    }

    #[inline]
    #[must_use]
    pub(crate) fn qtip_routed(&self) -> Option<Arc<QtipQwen4RoutedExperts>> {
        lookup_qtip_layer(self.qtip_layer_key())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qtip_gemms(
        qtip: &QtipQwen4RoutedExperts,
        rt: &QtipRuntimeState,
        inter_had_buf: DevicePtr,
        slot_out_bf16: DevicePtr,
        rows: usize,
        picks: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let w13_bi = bits_x2_table_index(qtip.w13_bits_x2)?;
        let w2_bi = bits_x2_table_index(qtip.w2_bits_x2)?;
        let inter_i32 = qtip.inter_size as i32;
        let n_blks_i32 = (qtip.inter_size / 16) as i32;

        if rows <= QTIP_SMALL_M_MAX_ROWS {
            ensure!(
                picks <= rt.layout.small_m_picks,
                "QTIP small-M picks={picks} exceeds {}",
                rt.layout.small_m_picks
            );
            let max_e = qtip.num_experts.min(picks) as u32;
            let mt_idx = small_m_tile_index(rows);

            KernelLaunch::new(gpu, rt.kernels.stage1_small[w13_bi][mt_idx])
                .grid([n_blks_i32 as u32, max_e, 1])
                .block([128, 1, 1])
                .arg_ptr(rt.x_had_h2())
                .arg_ptr(rt.x_had_sc())
                .arg_ptr(qtip.w13_q)
                .arg_ptr(qtip.w13_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.num_active())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(rt.exp_toks())
                .arg_ptr(rt.inter_f32())
                .arg_ptr(rt.inter_amax())
                .arg_i32(inter_i32)
                .arg_i32(n_blks_i32)
                .launch(stream)?;

            KernelLaunch::new(gpu, rt.kernels.stage2_small[w2_bi][mt_idx])
                .grid([(qtip.hidden_size / 128) as u32, max_e, 1])
                .block([128, 1, 1])
                .arg_ptr(rt.inter_f32())
                .arg_ptr(rt.inter_amax())
                .arg_ptr(qtip.w2_q)
                .arg_ptr(qtip.w2_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.num_active())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(rt.exp_toks())
                .arg_ptr(rt.exp_slots())
                .arg_ptr(rt.exp_wts())
                .arg_ptr(slot_out_bf16)
                .arg_i32(inter_i32)
                .launch(stream)
        } else {
            let n_pf64_slots = ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as u32;

            KernelLaunch::new(gpu, rt.kernels.stage1_pf64_8w[w13_bi])
                .grid([(n_blks_i32 as u32).div_ceil(8), n_pf64_slots, 1])
                .block([256, 1, 1])
                .arg_ptr(rt.x_had_h2())
                .arg_ptr(rt.x_had_sc())
                .arg_ptr(qtip.w13_q)
                .arg_ptr(qtip.w13_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.pf_tiles())
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(rt.exp_toks())
                .arg_ptr(inter_had_buf)
                .arg_i32(inter_i32)
                .arg_i32(n_blks_i32)
                .launch(stream)?;

            KernelLaunch::new(gpu, rt.kernels.stage2_pf64_8w[w2_bi])
                .grid([(qtip.hidden_size / 256) as u32, n_pf64_slots, 1])
                .block([256, 1, 1])
                .arg_ptr(inter_had_buf)
                .arg_ptr(qtip.w2_q)
                .arg_ptr(qtip.w2_rs)
                .arg_ptr(rt.d_lut256)
                .arg_ptr(rt.pf_tiles())
                .arg_ptr(rt.active_exps())
                .arg_ptr(rt.active_offsets())
                .arg_ptr(rt.exp_counts())
                .arg_ptr(rt.exp_toks())
                .arg_ptr(rt.exp_slots())
                .arg_ptr(rt.exp_wts())
                .arg_ptr(slot_out_bf16)
                .arg_i32(inter_i32)
                .launch(stream)
        }
    }

    /// Runs QTIP routed experts (`prerot_and_buckets` -> Stage 1 -> Stage 2)
    /// into pre-weighted `[rows, 8, 2048]` BF16 `slot_out_bf16`, followed by
    /// the layer's separate shared expert and fused 8-slot BF16 reduction+blend.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_qtip_decode_rows(
        &self,
        qtip: &QtipQwen4RoutedExperts,
        input: DevicePtr,
        indices_dev: DevicePtr,
        weights_dev: DevicePtr,
        shared_out: DevicePtr,
        output: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let rt = runtime_state_ready()?;
        let h = ctx.config.hidden_size;
        let inter = ctx.config.moe_intermediate_size;
        let top_k = ctx.config.num_experts_per_tok;
        let picks = rows.checked_mul(top_k).context("QTIP picks overflow")?;
        ensure!(
            rows > 0 && rows <= rt.layout.max_rows && picks <= rt.layout.max_picks,
            "QTIP rows={rows} (picks={picks}) exceeds scratch max_rows={}",
            rt.layout.max_rows
        );
        ensure!(
            h == qtip.hidden_size
                && inter == qtip.inter_size
                && ctx.config.num_experts == qtip.num_experts
                && top_k == rt.geom.top_k,
            "QTIP layer {} geometry mismatch",
            qtip.layer_idx
        );
        let b_sizes = ctx.buffers.sizes();
        let down_bytes = picks * h * 2;
        ensure!(
            down_bytes <= b_sizes.expert_down_out,
            "QTIP expert_down_out too small: need {down_bytes}, have {}",
            b_sizes.expert_down_out
        );
        let is_small_m = rows <= QTIP_SMALL_M_MAX_ROWS;
        if !is_small_m {
            let inter_bytes = picks * inter * 2;
            ensure!(
                inter_bytes <= b_sizes.expert_gate_out,
                "QTIP expert_gate_out too small: need {inter_bytes}, have {}",
                b_sizes.expert_gate_out
            );
        }

        let max_tiles = if is_small_m {
            0i32
        } else {
            ((picks / QTIP_PF64_M_TILE) + qtip.num_experts) as i32
        };
        let zero_amax_picks = if is_small_m { picks as i32 } else { 0i32 };

        // 1. Concurrent Had-64 input pre-rotation + 1-CTA expert bucketing.
        KernelLaunch::new(ctx.gpu, rt.kernels.prerot_and_buckets)
            .grid([(rows + 1) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(input)
            .arg_ptr(rt.x_had_h2())
            .arg_ptr(rt.x_had_sc())
            .arg_ptr(indices_dev)
            .arg_ptr(weights_dev)
            .arg_ptr(rt.active_exps())
            .arg_ptr(rt.active_offsets())
            .arg_ptr(rt.num_active())
            .arg_ptr(rt.exp_counts())
            .arg_ptr(rt.exp_toks())
            .arg_ptr(rt.exp_slots())
            .arg_ptr(rt.exp_wts())
            .arg_ptr(if is_small_m {
                DevicePtr::NULL
            } else {
                rt.pf_tiles()
            })
            .arg_ptr(if is_small_m {
                rt.inter_amax()
            } else {
                DevicePtr::NULL
            })
            .arg_i32(rows as i32)
            .arg_i32(max_tiles)
            .arg_i32(zero_amax_picks)
            .launch(stream)?;

        // 2. QTIP routed Stage 1 + Stage 2 into pre-weighted `[rows, 8, 2048]` BF16 slots.
        let slot_out_bf16 = ctx.buffers.expert_down_out();
        Self::launch_qtip_gemms(
            qtip,
            &rt,
            ctx.buffers.expert_gate_out(),
            slot_out_bf16,
            rows,
            picks,
            ctx.gpu,
            stream,
        )?;

        // 3. Separate shared expert (MXFP8/BF16) into `shared_out`, disjoint from `slot_out_bf16`.
        let has_shared =
            ctx.config.shared_expert_intermediate_size > 0 && !shared_out.is_null();
        if has_shared && self.has_separate_shared_expert() {
            self.run_separate_shared_expert(
                input,
                rows as u32,
                h as u32,
                ctx.config.shared_expert_intermediate_size as u32,
                ctx.buffers.logits(),
                ctx.buffers.ssm_qkvz(),
                shared_out,
                ctx,
                true,
                stream,
            )?;
        }

        // 4. Fused 8-slot BF16 reduction + sigmoid-gated shared-expert blend.
        if has_shared && self.has_separate_shared_expert() {
            KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_blend_bf16)
                .grid([rows as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(slot_out_bf16)
                .arg_ptr(shared_out)
                .arg_ptr(input)
                .arg_ptr(self.weights.shared_expert_gate.weight)
                .arg_ptr(output)
                .arg_i32(rows as i32)
                .launch(stream)?;
        } else {
            KernelLaunch::new(ctx.gpu, rt.kernels.reduce_slots8_bf16)
                .grid([rows as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(slot_out_bf16)
                .arg_ptr(output)
                .arg_i32(rows as i32)
                .launch(stream)?;
        }

        if !QTIP_DECODE_RECEIPT_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "QWEN4_QTIP_DECODE_ENGAGED layer={} rows={rows} mode={} w13_bx2={} w2_bx2={}",
                qtip.layer_idx,
                if is_small_m { "small_m" } else { "pf64_8w" },
                qtip.w13_bits_x2,
                qtip.w2_bits_x2,
            );
        }
        Ok(())
    }
}
