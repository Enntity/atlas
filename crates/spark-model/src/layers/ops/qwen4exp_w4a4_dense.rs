// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_QWEN4EXP_PREFILL_W4A4_DENSE=1` (opt-in, default off): serves
//! `qwen4_exp` dense prefill projections (`GDN qkvz/out`, `QSA q/k/v/o`, and
//! `shared expert gate/up/down`) on SM120 CUTLASS NVFP4 W4A4 Tensor Cores
//! (`spark_runtime::cutlass::nvfp4_gemm_prequant`), reusing the load-time
//! NVFP4 decode twins (`ATLAS_QWEN4EXP_DENSE_DECODE_NVFP4`) with lazily
//! packed SFB scale atoms.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use spark_runtime::cutlass::{
    Nvfp4Act, Nvfp4WeightSfb, nvfp4_gemm_prequant, nvfp4_quant_act_scaled,
    nvfp4_quant_swiglu_clamp, nvfp4_sf_bytes, pack_weight_sfb,
};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use crate::weight_map::QuantizedWeight;

const MIN_PREFILL_ROWS: usize = 256;

/// `ATLAS_QWEN4EXP_PREFILL_W4A4_DENSE=1`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_W4A4_DENSE").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

fn global_scale() -> f32 {
    static G: OnceLock<f32> = OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("ATLAS_QWEN4EXP_PREFILL_W4A4_DENSE_G")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v.is_finite())
            .unwrap_or(0.125)
    })
}

fn sfb_cache() -> &'static Mutex<HashMap<u64, Option<Nvfp4WeightSfb>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<Nvfp4WeightSfb>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_pack_sfb(
    gpu: &dyn GpuBackend,
    w: &QuantizedWeight,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<Option<Nvfp4WeightSfb>> {
    let key = w.weight.0;
    {
        let guard = sfb_cache()
            .lock()
            .map_err(|_| anyhow::anyhow!("w4a4 dense sfb cache lock"))?;
        if let Some(&entry) = guard.get(&key) {
            return Ok(entry);
        }
    }
    let sfb = gpu.alloc(nvfp4_sf_bytes(n as usize, k as usize))?;
    let entry = match pack_weight_sfb(w.weight_scale.0, sfb.0, n, k, true, stream) {
        Ok(()) => Some(Nvfp4WeightSfb {
            packed: w.weight.0,
            sfb: sfb.0,
        }),
        Err(e) => {
            let _ = gpu.free(sfb);
            if gpu.op_cache().once("log:qwen4_w4a4_dense_no_cutlass") {
                tracing::warn!("ATLAS_QWEN4EXP_PREFILL_W4A4_DENSE unavailable: {e:#}");
            }
            None
        }
    };
    let mut guard = sfb_cache()
        .lock()
        .map_err(|_| anyhow::anyhow!("w4a4 dense sfb cache lock"))?;
    let val = *guard.entry(key).or_insert(entry);
    Ok(val)
}

fn alloc_act_scratch(gpu: &dyn GpuBackend, m: usize, k: usize) -> Result<Nvfp4Act> {
    let packed_bytes = (m * (k / 2)).next_multiple_of(256);
    let sf_bytes = nvfp4_sf_bytes(m, k).next_multiple_of(256);
    let base = gpu
        .op_cache()
        .scratch(gpu, "qwen4_w4a4_dense_act", packed_bytes + sf_bytes)?;
    Ok(Nvfp4Act {
        packed: base.0,
        sf: base.offset(packed_bytes).0,
    })
}

/// Execute `out[m, n] = input[m, k] @ w^T` on SM120 CUTLASS NVFP4 W4A4 TCs.
/// Returns `Ok(false)` when disabled, `m < 256`, or CUTLASS is unavailable.
#[allow(clippy::too_many_arguments)]
pub fn try_project(
    gpu: &dyn GpuBackend,
    w: &QuantizedWeight,
    input: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<bool> {
    if !enabled()
        || m < MIN_PREFILL_ROWS
        || !n.is_multiple_of(128)
        || !k.is_multiple_of(128)
    {
        return Ok(false);
    }
    let Some(sfb) = get_or_pack_sfb(gpu, w, n, k, stream)? else {
        return Ok(false);
    };
    let g = global_scale();
    let act = alloc_act_scratch(gpu, m, k as usize)?;
    nvfp4_quant_act_scaled(input.0, act, m as u32, k, g, stream)?;
    nvfp4_gemm_prequant(act, sfb, g * w.weight_scale_2, out.0, m as u32, n, k, stream)?;
    Ok(true)
}

/// Execute full shared-expert MLP (`gate`, `up`, `SwiGLU`, `down`) on SM120
/// CUTLASS NVFP4 W4A4 TCs. Returns `Ok(false)` if disabled or unavailable.
#[allow(clippy::too_many_arguments)]
pub fn try_shared_mlp(
    gpu: &dyn GpuBackend,
    gate_w: &QuantizedWeight,
    up_w: &QuantizedWeight,
    down_w: &QuantizedWeight,
    input: DevicePtr,
    gu_scratch: DevicePtr,
    out: DevicePtr,
    m: usize,
    hidden: u32,
    inter: u32,
    stream: u64,
) -> Result<bool> {
    if !enabled()
        || m < MIN_PREFILL_ROWS
        || !hidden.is_multiple_of(128)
        || !inter.is_multiple_of(128)
    {
        return Ok(false);
    }
    let (Some(g_sfb), Some(u_sfb), Some(d_sfb)) = (
        get_or_pack_sfb(gpu, gate_w, inter, hidden, stream)?,
        get_or_pack_sfb(gpu, up_w, inter, hidden, stream)?,
        get_or_pack_sfb(gpu, down_w, hidden, inter, stream)?,
    ) else {
        return Ok(false);
    };
    let g = global_scale();
    let act_in = alloc_act_scratch(gpu, m, hidden as usize)?;
    nvfp4_quant_act_scaled(input.0, act_in, m as u32, hidden, g, stream)?;
    let gate_out = gu_scratch;
    let up_out = gu_scratch.offset(m * inter as usize * 2);
    nvfp4_gemm_prequant(
        act_in,
        g_sfb,
        g * gate_w.weight_scale_2,
        gate_out.0,
        m as u32,
        inter,
        hidden,
        stream,
    )?;
    nvfp4_gemm_prequant(
        act_in,
        u_sfb,
        g * up_w.weight_scale_2,
        up_out.0,
        m as u32,
        inter,
        hidden,
        stream,
    )?;
    let act_mid = alloc_act_scratch(gpu, m, inter as usize)?;
    nvfp4_quant_swiglu_clamp(
        gate_out.0,
        up_out.0,
        act_mid,
        m as u32,
        inter,
        g,
        f32::INFINITY,
        stream,
    )?;
    nvfp4_gemm_prequant(
        act_mid,
        d_sfb,
        g * down_w.weight_scale_2,
        out.0,
        m as u32,
        hidden,
        inter,
        stream,
    )?;
    Ok(true)
}
