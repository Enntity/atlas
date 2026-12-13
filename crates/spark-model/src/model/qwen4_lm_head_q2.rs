// SPDX-License-Identifier: AGPL-3.0-only

//! Single-rank (TP=1) exact top-K LM head (`ATLAS_QWEN4EXP_LMHEAD_Q2_EXACT=1`)
//! over unmodified resident BF16 `lm_head.weight` (`H % 512 == 0`, `H <= 2560`,
//! e.g. Qwen4-35B-A3B `H=2048, V=248320`):
//! - Load time (~3 ms): builds a per-32 affine 2-bit screening sidecar index
//!   (~182 MiB for V=248320, H=2048) without modifying `lm_head.weight`.
//! - Decode/verify (`1 <= rows <= 64`, 100% CUDA-graph capturable):
//!   1. Pass 1 (`~0.80 ms` for 1..32 rows): FP16 TC Q2 screen over full vocab.
//!   2. Pass 2 (`~5 us`): collect every vocab ID within `max - 7.5` (up to 2,048/row).
//!   3. Pass 3 (`~20 us`): overwrite every candidate logit with its exact
//!      FP32->BF16 dot product against unmodified BF16 `lm_head.weight`.
//! - Prompt logprobs / fidelity continue to use unmodified BF16 `lm_head.weight`
//!   directly via `lm_head_rows` (0.000000 ΔNLL).

use std::sync::OnceLock;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

const MODULE: &str = "lm_head_q2_exact";
const MAX_CHUNK_ROWS: usize = 32;
pub(crate) const MAX_ROWS: usize = 64;

#[derive(Clone, Copy)]
struct SingleQ2Head {
    lm_bf16_key: u64,
    vocab: usize,
    hidden: usize,
    codes: DevicePtr,
    scales: DevicePtr,
    row_max: DevicePtr,
    cand_count: DevicePtr,
    cand_ids: DevicePtr,
    k_init: KernelHandle,
    k_screen: KernelHandle,
    k_screen_m32: KernelHandle,
    k_filter: KernelHandle,
    k_refine: KernelHandle,
}

static STATE: OnceLock<SingleQ2Head> = OnceLock::new();

#[inline]
#[must_use]
pub(crate) fn enabled() -> bool {
    super::qwen4exp_lmhead_split::q2_exact_enabled()
        && !super::qwen4exp_lmhead_split::enabled()
        && !super::qwen4_lm_head_1bit::enabled()
}

/// Eagerly build the TP=1 Q2 screening sidecar index from resident BF16 `lm_head`.
pub(crate) fn ensure_ready(
    gpu: &dyn GpuBackend,
    lm_bf16: DevicePtr,
    vocab: usize,
    hidden: usize,
    stream: u64,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    if let Some(existing) = STATE.get() {
        ensure!(
            existing.lm_bf16_key == lm_bf16.0 && existing.vocab == vocab,
            "qwen4_lm_head_q2 already initialized for a different lm_head weight"
        );
        return Ok(());
    }
    if lm_bf16.is_null() || vocab < 256 || hidden == 0 || hidden > 2560 || !hidden.is_multiple_of(512)
    {
        tracing::warn!(
            hidden,
            vocab,
            "ATLAS_QWEN4EXP_LMHEAD_Q2_EXACT=1 (TP=1) ignored: unsupported shape"
        );
        return Ok(());
    }
    let k_quant = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_quantize");
    let k_init = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_init");
    let k_screen = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_screen");
    let k_screen_m32 = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_screen_m32");
    let k_filter = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_filter");
    let k_refine = crate::layers::try_kernel(gpu, MODULE, "lm_head_q2_refine_bf16");
    if [k_quant, k_init, k_screen, k_filter, k_refine]
        .iter()
        .any(|k| k.0 == 0)
    {
        tracing::warn!(
            "ATLAS_QWEN4EXP_LMHEAD_Q2_EXACT=1 (TP=1) ignored: lm_head_q2_exact kernels missing"
        );
        return Ok(());
    }

    let ntiles = vocab.div_ceil(16);
    let groups = hidden / 32;
    let codes_bytes = ntiles * groups * 32 * 4;
    let scales_bytes = ntiles * groups * 16 * 4;
    let codes = gpu.alloc(codes_bytes)?;
    let scales = gpu.alloc(scales_bytes)?;
    let row_max = gpu.alloc(MAX_CHUNK_ROWS * 4)?;
    let cand_count = gpu.alloc(MAX_CHUNK_ROWS * 2 * 4)?;
    let cand_ids = gpu.alloc(MAX_CHUNK_ROWS * 2048 * 4)?;

    KernelLaunch::new(gpu, k_quant)
        .grid([ntiles as u32, groups as u32, 1])
        .block([32, 1, 1])
        .arg_ptr(lm_bf16)
        .arg_ptr(codes)
        .arg_ptr(scales)
        .arg_u32(vocab as u32)
        .arg_u32(hidden as u32)
        .launch(stream)?;
    gpu.synchronize(stream)?;

    tracing::info!(
        vocab,
        hidden,
        mib = (codes_bytes + scales_bytes) >> 20,
        m32 = k_screen_m32.0 != 0,
        "TP=1 Q2 exact LM-head screen + BF16 refinement ready (ATLAS_QWEN4EXP_LMHEAD_Q2_EXACT=1)"
    );
    let _ = STATE.set(SingleQ2Head {
        lm_bf16_key: lm_bf16.0,
        vocab,
        hidden,
        codes,
        scales,
        row_max,
        cand_count,
        cand_ids,
        k_init,
        k_screen,
        k_screen_m32,
        k_filter,
        k_refine,
    });
    Ok(())
}

/// Project `rows` (`1 <= rows <= 64`) of `input[rows, hidden]` into `out[rows, vocab]`
/// via Q2 screen + exact BF16 top-K refinement over unmodified `lm_bf16`.
/// Returns `Ok(true)` if executed, `Ok(false)` to fall back to full BF16 GEMV/GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_project(
    gpu: &dyn GpuBackend,
    input: DevicePtr,
    lm_bf16: DevicePtr,
    out: DevicePtr,
    rows: usize,
    vocab: usize,
    hidden: usize,
    stream: u64,
) -> Result<bool> {
    if rows == 0 || rows > MAX_ROWS {
        return Ok(false);
    }
    let Some(s) = STATE.get() else {
        return Ok(false);
    };
    if s.lm_bf16_key != lm_bf16.0 || s.vocab != vocab || s.hidden != hidden {
        return Ok(false);
    }

    let ntiles = vocab.div_ceil(16);
    let step_max = if s.k_screen_m32.0 != 0 {
        MAX_CHUNK_ROWS
    } else {
        16
    };
    let mut r0 = 0usize;
    while r0 < rows {
        let cr = (rows - r0).min(step_max);
        let x_ptr = input.offset(r0 * hidden * 2);
        let o_ptr = out.offset(r0 * vocab * 2);

        KernelLaunch::new(gpu, s.k_init)
            .grid([1, 1, 1])
            .block([64, 1, 1])
            .arg_ptr(s.row_max)
            .arg_ptr(s.cand_count)
            .arg_u32(cr as u32)
            .launch(stream)?;

        let screen_k = if cr > 16 { s.k_screen_m32 } else { s.k_screen };
        KernelLaunch::new(gpu, screen_k)
            .grid([ntiles.div_ceil(8) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x_ptr)
            .arg_ptr(s.codes)
            .arg_ptr(s.scales)
            .arg_ptr(o_ptr)
            .arg_ptr(s.row_max)
            .arg_u32(cr as u32)
            .arg_u32(vocab as u32)
            .arg_u32(hidden as u32)
            .arg_u32(vocab as u32)
            .launch(stream)?;

        KernelLaunch::new(gpu, s.k_filter)
            .grid([vocab.div_ceil(2048) as u32, cr as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(o_ptr)
            .arg_ptr(s.row_max)
            .arg_ptr(s.cand_count)
            .arg_ptr(s.cand_ids)
            .arg_u32(vocab as u32)
            .arg_u32(vocab as u32)
            .launch(stream)?;

        KernelLaunch::new(gpu, s.k_refine)
            .grid([64, cr as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(x_ptr)
            .arg_ptr(lm_bf16)
            .arg_ptr(s.cand_count)
            .arg_ptr(s.cand_ids)
            .arg_ptr(o_ptr)
            .arg_u32(hidden as u32)
            .arg_u32(vocab as u32)
            .launch(stream)?;

        r0 += cr;
    }
    Ok(true)
}
