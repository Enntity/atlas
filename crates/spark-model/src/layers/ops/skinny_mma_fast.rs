// SPDX-License-Identifier: AGPL-3.0-only

//! High-occupancy direct NVFP4 skinny-MMA kernels (`skinny_w4a16_fast_*` and
//! `skinny_w4a16_swiglu_fast_*`), used for direct NVFP4 decode twins (`qwen4_exp`
//! dense projections, shared expert, and `Q4-DSpark-16` head).

use std::sync::OnceLock;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{CTA_OUTPUTS, Family, MODULE, k_chunk};
use crate::layers::try_kernel;
use crate::weight_map::QuantizedWeight;

const FAST_CHUNK_ROWS: usize = 64;
const SWIGLU_CTA_OUTPUTS: u32 = 8;

#[derive(Clone, Copy, Debug)]
struct FastTier {
    t1: KernelHandle,
    t2: KernelHandle,
    t3: KernelHandle,
    w4: KernelHandle,
    w8: KernelHandle,
    block: u32,
}

impl FastTier {
    fn resolve(gpu: &dyn GpuBackend, prefix: &str, block: u32) -> Self {
        let k = |s: &str| try_kernel(gpu, MODULE, &format!("{prefix}_{s}"));
        Self {
            t1: k("t1"),
            t2: k("t2"),
            t3: k("t3"),
            w4: k("w4"),
            w8: k("w8"),
            block,
        }
    }

    fn complete(&self) -> bool {
        self.t1.0 != 0 && self.t2.0 != 0 && self.w4.0 != 0 && self.w8.0 != 0
    }

    fn pick(&self, rows: u32) -> KernelHandle {
        if rows <= 8 {
            self.t1
        } else if rows <= 16 {
            self.t2
        } else if rows <= 24 && self.t3.0 != 0 {
            self.t3
        } else if rows <= 32 {
            self.w4
        } else {
            self.w8
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FastKernels {
    w4: FastTier,
    k1: FastTier,
    swiglu: FastTier,
}

impl FastKernels {
    fn resolve(gpu: &dyn GpuBackend) -> Self {
        Self {
            w4: FastTier::resolve(gpu, "skinny_w4a16_fast", 128),
            k1: FastTier::resolve(gpu, "skinny_w4a16_fast_k1", 32),
            swiglu: FastTier::resolve(gpu, "skinny_w4a16_swiglu_fast", 128),
        }
    }
}

static FAST: OnceLock<FastKernels> = OnceLock::new();

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_SKINNY_FAST").as_deref(),
            Ok("1") | Ok("all")
        )
    })
}

fn wide_k_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_SKINNY_FAST").as_deref() == Ok("all"))
}

fn kernels(gpu: &dyn GpuBackend) -> Option<&'static FastKernels> {
    if !enabled() {
        return None;
    }
    Some(FAST.get_or_init(|| FastKernels::resolve(gpu)))
}

#[allow(clippy::too_many_arguments)]
fn launch_parts(
    gpu: &dyn GpuBackend,
    tier: &FastTier,
    ctas: u32,
    input: DevicePtr,
    rows: u32,
    k: u32,
    c_stride: u32,
    p0: (&QuantizedWeight, DevicePtr, u32),
    p1: Option<(&QuantizedWeight, DevicePtr, u32)>,
    stream: u64,
) -> Result<()> {
    let (w1, s1, s2_1, c1, n1) = p1.map_or(
        (DevicePtr(0), DevicePtr(0), 0.0f32, DevicePtr(0), 0u32),
        |(w, c, n)| (w.weight, w.weight_scale, w.weight_scale_2, c, n),
    );
    KernelLaunch::new(gpu, tier.pick(rows))
        .grid([ctas.max(1), 1, 1])
        .block([tier.block, 1, 1])
        .arg_ptr(input)
        .arg_u32(rows)
        .arg_u32(k)
        .arg_u32(c_stride)
        .arg_ptr(p0.0.weight)
        .arg_ptr(p0.0.weight_scale)
        .arg_f32(p0.0.weight_scale_2)
        .arg_ptr(p0.1)
        .arg_u32(p0.2)
        .arg_ptr(w1)
        .arg_ptr(s1)
        .arg_f32(s2_1)
        .arg_ptr(c1)
        .arg_u32(n1)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_launch_direct(
    gpu: &dyn GpuBackend,
    w: &QuantizedWeight,
    input: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<bool> {
    if m == 0 || m > 32 || !k.is_multiple_of(k_chunk(Family::W4a16)) {
        return Ok(false);
    }
    if k >= 1024 && m <= 16 && !wide_k_enabled() {
        return Ok(false);
    }
    let Some(ks) = kernels(gpu) else {
        return Ok(false);
    };
    let tier = if k < 1024 { &ks.k1 } else { &ks.w4 };
    if !tier.complete() {
        return Ok(false);
    }
    let ctas = div_ceil(n, CTA_OUTPUTS);
    launch_parts(
        gpu,
        tier,
        ctas,
        input,
        m as u32,
        k,
        n,
        (w, out, n),
        None,
        stream,
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_launch_dual_direct(
    gpu: &dyn GpuBackend,
    w0: &QuantizedWeight,
    w1: &QuantizedWeight,
    input: DevicePtr,
    out0: DevicePtr,
    out1: DevicePtr,
    m: usize,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<bool> {
    if m == 0 || m > 32 || !k.is_multiple_of(k_chunk(Family::W4a16)) {
        return Ok(false);
    }
    if k >= 1024 && m <= 16 && !wide_k_enabled() {
        return Ok(false);
    }
    let Some(ks) = kernels(gpu) else {
        return Ok(false);
    };
    let tier = if k < 1024 { &ks.k1 } else { &ks.w4 };
    if !tier.complete() {
        return Ok(false);
    }
    let ctas = div_ceil(n, CTA_OUTPUTS) * 2;
    launch_parts(
        gpu,
        tier,
        ctas,
        input,
        m as u32,
        k,
        n,
        (w0, out0, n),
        Some((w1, out1, n)),
        stream,
    )?;
    Ok(true)
}

/// Fused NVFP4 `out[m, n] = SiLU(input @ gate^T) * (input @ up^T)` in one launch.
#[allow(clippy::too_many_arguments)]
pub fn launch_w4a16_swiglu_direct(
    gpu: &dyn GpuBackend,
    gate: &QuantizedWeight,
    up: &QuantizedWeight,
    input: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<bool> {
    if m == 0 || k < 1024 || !k.is_multiple_of(k_chunk(Family::W4a16)) {
        return Ok(false);
    }
    let Some(ks) = kernels(gpu) else {
        return Ok(false);
    };
    if !ks.swiglu.complete() {
        return Ok(false);
    }
    let ctas = div_ceil(n, SWIGLU_CTA_OUTPUTS);
    for first in (0..m).step_by(FAST_CHUNK_ROWS) {
        let rows = (m - first).min(FAST_CHUNK_ROWS) as u32;
        let off = first * n as usize * 2;
        launch_parts(
            gpu,
            &ks.swiglu,
            ctas,
            input.offset(first * k as usize * 2),
            rows,
            k,
            n,
            (gate, out.offset(off), n),
            Some((up, DevicePtr(0), n)),
            stream,
        )?;
    }
    Ok(true)
}
