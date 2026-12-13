// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qwen4_lm_head_1bit.rs` (AGPL-3.0-only) and
// ALDRISE Engine `q4_core_kernels.cuh` / `q4_weight_loader.cpp` (Apache-2.0).

//! Native **Tiered 3-bit Hot + 1.008-bit Cold Hadamard-32 Pass-1 + Exact BF16
//! Top-128 Refinement** target LM-head accelerator for `Qwen4-35B-A3B`
//! (`H=2048, V=248077..248320`).
//!
//! - Activated by `ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1` (opt-in; off by default).
//! - Built once on GPU at model load from resident BF16 `lm_head.weight` (~82 MiB
//!   index + ~4.3 MiB scratch for `1 <= M <= 64`, zero per-step allocations,
//!   100% CUDA-graph-capturable).
//! - Pass-1 scans all `V` rows via 240-CTA Blackwell TC (`mma.m16n8k16`, ~0.38 ms),
//!   merges global Top-128 candidates, and Pass-2 computes exact BF16 dot products
//!   on all 128 candidates (~0.03 ms) followed by exact Argmax.
//! - Callers requiring full BF16 logits (prompt fidelity/echo, `M > 64`, sampled
//!   or grammar-constrained fallback via `copy_logits_to_host`) transparently
//!   materialize exact full-vocab BF16 logits from `norm_output`.

mod init;
#[cfg(test)]
mod tests;

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

pub(crate) use init::ensure_ready;

/// Environment flag activating the tiered 3-bit/1-bit Pass-1 + exact BF16 Top-128 refine LM-head.
pub(crate) const LMHEAD_1BIT_REFINE_ENV: &str = "ATLAS_QWEN4_LMHEAD_1BIT_REFINE";
/// Optional path to little-endian `i32` hot vocab token IDs (e.g. `vocab_q4_32768_hot.bin`).
pub(crate) const LMHEAD_HOT_VOCAB_FILE_ENV: &str = "ATLAS_QWEN4_LMHEAD_HOT_VOCAB_FILE";

pub(super) const CUDA_MODULE: &str = "qwen4_lm_head_1bit";
pub(super) const SUPPORTED_HIDDEN: &[usize] = &[2048];
pub(super) const CTA_GRID: u32 = 240;
pub(super) const TOP_R: usize = 128;
pub(crate) const MAX_ROWS: usize = 64;
pub(super) const ALIGN_BYTES: usize = 256;

#[inline]
pub(super) const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Returns `true` when `ATLAS_QWEN4_LMHEAD_1BIT_REFINE` is explicitly enabled.
#[must_use]
pub(crate) fn enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var(LMHEAD_1BIT_REFINE_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ScratchLayout {
    pub(super) x_had_h2_off: usize,
    pub(super) x_sc_off: usize,
    pub(super) cta_top32_off: usize,
    pub(super) cand_ids_off: usize,
    pub(super) cand_vals_off: usize,
    pub(super) total_bytes: usize,
}

impl ScratchLayout {
    pub(super) fn compute(max_rows: usize, hidden: usize) -> Self {
        let mut off = 0usize;
        let x_had_h2_off = off;
        off = align_up(off + max_rows * (hidden / 2) * 4, ALIGN_BYTES);
        let x_sc_off = off;
        off = align_up(off + max_rows * 4, ALIGN_BYTES);
        let cta_top32_off = off;
        off = align_up(off + max_rows * (CTA_GRID as usize) * 32 * 8, ALIGN_BYTES);
        let cand_ids_off = off;
        off = align_up(off + max_rows * TOP_R * 4, ALIGN_BYTES);
        let cand_vals_off = off;
        off = align_up(off + max_rows * TOP_R * 4, ALIGN_BYTES);
        Self {
            x_had_h2_off,
            x_sc_off,
            cta_top32_off,
            cand_ids_off,
            cand_vals_off,
            total_bytes: off,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LmHead1BitKernels {
    pub(super) had32_prerot: KernelHandle,
    pub(super) tc_top32_m8: KernelHandle,
    pub(super) tc_top32_m16: KernelHandle,
    pub(super) tc_top32_m24: KernelHandle,
    pub(super) tc_top32_m32: KernelHandle,
    pub(super) merge_top128: KernelHandle,
    pub(super) bf16_refine: KernelHandle,
    pub(super) argmax_top128: KernelHandle,
}

#[derive(Clone, Copy)]
pub(super) struct LmHead1BitState {
    pub(super) lm_bf16_key: u64,
    pub(super) hidden: usize,
    pub(super) vocab_size: usize,
    pub(super) padded_vocab_size: usize,
    pub(super) hot_total: usize,
    pub(super) ws2_3b: f32,
    pub(super) kernels: LmHead1BitKernels,
    pub(super) w_q3_hot: DevicePtr,
    pub(super) w_s3_hot: DevicePtr,
    pub(super) w_hot_ids: DevicePtr,
    pub(super) w_q1: DevicePtr,
    pub(super) w_rs1: DevicePtr,
    pub(super) w_cold_ids: DevicePtr,
    pub(super) scratch_base: DevicePtr,
    pub(super) scratch: ScratchLayout,
}

pub(super) static STATE: OnceLock<LmHead1BitState> = OnceLock::new();

/// Returns `true` when the tiered 1-bit + exact BF16 Top-128 LM-head is built
/// and eligible for `(lm_bf16, rows, vocab_size, softcap)`.
#[inline]
#[must_use]
pub(crate) fn is_ready_for(
    lm_bf16: DevicePtr,
    rows: usize,
    vocab_size: usize,
    final_logit_softcapping: f32,
) -> bool {
    if !enabled() || rows == 0 || rows > MAX_ROWS || final_logit_softcapping != 0.0 {
        return false;
    }
    STATE
        .get()
        .is_some_and(|s| s.lm_bf16_key == lm_bf16.0 && s.vocab_size == vocab_size)
}

fn launch_pass1_and_refine(
    gpu: &dyn GpuBackend,
    st: &LmHead1BitState,
    normed_bf16: DevicePtr,
    lm_bf16: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<(DevicePtr, DevicePtr)> {
    let x_had_h2 = st.scratch_base.offset(st.scratch.x_had_h2_off);
    let x_sc = st.scratch_base.offset(st.scratch.x_sc_off);
    let cta_top32 = st.scratch_base.offset(st.scratch.cta_top32_off);
    let cand_ids = st.scratch_base.offset(st.scratch.cand_ids_off);
    let cand_vals = st.scratch_base.offset(st.scratch.cand_vals_off);

    // 1. Had-32 pre-rotation + per-token overflow-safe scale (~2 us).
    KernelLaunch::new(gpu, st.kernels.had32_prerot)
        .grid([rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(normed_bf16)
        .arg_ptr(x_had_h2)
        .arg_ptr(x_sc)
        .arg_i32(rows as i32)
        .launch(stream)?;

    // 2. Persistent 240-CTA Blackwell TC Pass-1 (tiered 3-bit hot + 1.008-bit cold).
    let launch_strip = |m0: usize, mc: usize| -> Result<()> {
        let kernel = if mc <= 8 {
            st.kernels.tc_top32_m8
        } else if mc <= 16 {
            st.kernels.tc_top32_m16
        } else if mc <= 24 {
            st.kernels.tc_top32_m24
        } else {
            st.kernels.tc_top32_m32
        };
        let xh_ptr = x_had_h2.offset(m0 * (st.hidden / 2) * 4);
        let xs_ptr = x_sc.offset(m0 * 4);
        let cta_ptr = cta_top32.offset(m0 * (CTA_GRID as usize) * 32 * 8);
        KernelLaunch::new(gpu, kernel)
            .grid([CTA_GRID, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(xh_ptr)
            .arg_ptr(xs_ptr)
            .arg_ptr(st.w_q3_hot)
            .arg_ptr(st.w_s3_hot)
            .arg_ptr(st.w_hot_ids)
            .arg_i32(st.hot_total as i32)
            .arg_f32(st.ws2_3b)
            .arg_ptr(st.w_q1)
            .arg_ptr(st.w_rs1)
            .arg_ptr(st.w_cold_ids)
            .arg_ptr(cta_ptr)
            .arg_i32(mc as i32)
            .arg_i32(st.padded_vocab_size as i32)
            .launch(stream)
    };

    if rows <= 32 {
        launch_strip(0, rows)?;
    } else {
        let mut m0 = 0usize;
        while m0 < rows {
            let mc = (rows - m0).min(32);
            launch_strip(m0, mc)?;
            m0 += mc;
        }
    }

    // 3. Global 240x32 -> Top-128 candidate merge (~12 us).
    KernelLaunch::new(gpu, st.kernels.merge_top128)
        .grid([rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(cta_top32)
        .arg_ptr(cand_ids)
        .arg_i32(rows as i32)
        .launch(stream)?;

    // 4. Exact BF16 Pass-2 dot product over all 128 candidates (~25 us).
    KernelLaunch::new(gpu, st.kernels.bf16_refine)
        .grid([TOP_R as u32, rows as u32, 1])
        .block([32, 1, 1])
        .arg_ptr(normed_bf16)
        .arg_ptr(lm_bf16)
        .arg_ptr(cand_ids)
        .arg_ptr(cand_vals)
        .arg_i32(st.vocab_size as i32)
        .arg_i32(TOP_R as i32)
        .launch(stream)?;

    Ok((cand_ids, cand_vals))
}

/// Runs Pass-1 + Exact BF16 Top-128 Refine + Exact Argmax into `out_tokens` (`[rows] u32`).
pub(crate) fn run_argmax(
    gpu: &dyn GpuBackend,
    normed_bf16: DevicePtr,
    lm_bf16: DevicePtr,
    out_tokens: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<()> {
    let st = STATE
        .get()
        .context("qwen4_lm_head_1bit state not initialized")?;
    ensure!(
        rows > 0 && rows <= MAX_ROWS && st.lm_bf16_key == lm_bf16.0,
        "qwen4_lm_head_1bit::run_argmax precondition violated (rows={rows})"
    );
    let (cand_ids, cand_vals) =
        launch_pass1_and_refine(gpu, st, normed_bf16, lm_bf16, rows, stream)?;

    KernelLaunch::new(gpu, st.kernels.argmax_top128)
        .grid([rows as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(cand_vals)
        .arg_ptr(cand_ids)
        .arg_ptr(out_tokens)
        .arg_i32(TOP_R as i32)
        .launch(stream)
}
