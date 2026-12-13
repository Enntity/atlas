// SPDX-License-Identifier: AGPL-3.0-only

//! Single-launch 4-CTA cluster-fused MXFP8 mHC prefill dispatch for Qwen4-35B-A3B
//! (`ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER=1`, H=2048, hc=4, rank=256).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::qwen4exp_decode_fuse::HcPostFold;
use super::qwen4exp_prefill_hc::bf16_hw_active;
use crate::layers::qwen3_attention::HcLowRank;

const MODULE: &str = "hc_prefill_cluster_mx";
const CLUSTER_SMEM_BYTES: u32 = 75_776;
const CLUSTER_BM: u32 = 64;

pub(crate) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Launch the 4-CTA cluster-fused MXFP8 mHC prefill kernel over the full chunk
/// when eligible (`H=2048, hc=4, rank=256`, BF16 highway active, prepared weights).
/// Returns `Ok(true)` if launched, `Ok(false)` to fall through to the slab path.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_launch(
    gpu: &dyn GpuBackend,
    streams: DevicePtr,
    w: &HcLowRank,
    y_out: DevicePtr,
    inj_out: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_mult: u32,
    norm_eps: f32,
    inject: bool,
    fold: Option<HcPostFold>,
    mx: Option<(super::MxAct, u32)>,
    stream: u64,
) -> Result<bool> {
    if !requested()
        || !bf16_hw_active()
        || num_tokens < 64
        || hidden_size != 2048
        || hc_mult != 4
        || w.rank != 256
    {
        return Ok(false);
    }
    let Some(pmx) = w.prefill_mx else {
        return Ok(false);
    };
    if pmx.cluster_folded.is_null() || pmx.cluster_up.is_null() {
        return Ok(false);
    }
    let k_name = match (fold.is_some(), mx.is_some()) {
        (true, true) => "hc_cluster_bm64_mxfp8_mx",
        (true, false) => "hc_cluster_bm64_mxfp8",
        (false, true) => "hc_cluster_bm64_mxfp8_nocore_mx",
        (false, false) => "hc_cluster_bm64_mxfp8_nocore",
    };
    let kernel = crate::layers::try_shipped_kernel(gpu, MODULE, k_name);
    if kernel.0 == 0 {
        return Ok(false);
    }
    let inj_dst = if inject && !w.inject_w.is_null() {
        inj_out
    } else {
        DevicePtr::NULL
    };
    let mut launch = KernelLaunch::new(gpu, kernel)
        .grid([4, num_tokens.div_ceil(CLUSTER_BM), 1])
        .block([512, 1, 1])
        .shared_mem(CLUSTER_SMEM_BYTES)
        .arg_ptr(streams);
    if let Some(f) = fold {
        launch = launch.arg_ptr(f.block_out).arg_ptr(f.inj);
    }
    launch = launch
        .arg_ptr(inj_dst)
        .arg_ptr(pmx.cluster_folded)
        .arg_ptr(pmx.cluster_up)
        .arg_ptr(w.norm_w)
        .arg_ptr(y_out);
    if let Some((act, inner_pad)) = mx {
        launch
            .arg_ptr(act.q)
            .arg_ptr(act.sf)
            .arg_u32(num_tokens)
            .arg_f32(norm_eps)
            .arg_u32(inner_pad)
            .launch(stream)?;
    } else {
        launch.arg_u32(num_tokens).arg_f32(norm_eps).launch(stream)?;
    }
    Ok(true)
}
