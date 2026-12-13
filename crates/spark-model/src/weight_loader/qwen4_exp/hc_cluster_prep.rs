// SPDX-License-Identifier: AGPL-3.0-only

//! Load-time weight preparation for 4-CTA cluster-fused MXFP8 mHC prefill
//! (`ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER=1`, H=2048, hc=4, rank=256).

use std::collections::HashMap;

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

const MODULE: &str = "hc_prefill_cluster_mx";
/// `[4][260][2048]` E4M3 + `[4][64][288]` UE8M0.
const FOLDED_BYTES: usize = 4 * 260 * 2048 + 4 * 64 * 288;
/// `[64][2][128][128]` E4M3 + `[64][2][128][8]` UE8M0.
const UP_BYTES: usize = 64 * 2 * 128 * 128 + 64 * 2 * 128 * 8;
const FOLDED_THREADS: u32 = 4 * 260 * 64 + 4 * 64 * 28;

pub(super) struct HcClusterPrep {
    k_fold: KernelHandle,
    k_up: KernelHandle,
    folded_cache: HashMap<(u64, u64, u64), DevicePtr>,
    up_cache: HashMap<u64, DevicePtr>,
}

impl HcClusterPrep {
    pub(super) fn new(gpu: &dyn GpuBackend, hc_mult: usize, hidden: u32, rank: u32) -> Self {
        let on = matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER").as_deref(),
            Ok("1") | Ok("true")
        );
        let (k_fold, k_up) = if on && hc_mult == 4 && hidden == 2048 && rank == 256 {
            let kf = crate::layers::try_shipped_kernel(gpu, MODULE, "hc_prep_folded_mxfp8_bf16");
            let ku = crate::layers::try_shipped_kernel(gpu, MODULE, "hc_prep_up_mxfp8_bf16");
            if kf.0 != 0 && ku.0 != 0 {
                tracing::info!(
                    "qwen4_exp mHC: ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER=1 active (4-CTA cluster MXFP8 prefill)"
                );
                (kf, ku)
            } else {
                tracing::warn!(
                    "qwen4_exp mHC: ATLAS_QWEN4EXP_PREFILL_HC_CLUSTER=1 requested but kernels absent"
                );
                (KernelHandle(0), KernelHandle(0))
            }
        } else {
            (KernelHandle(0), KernelHandle(0))
        };
        Self {
            k_fold,
            k_up,
            folded_cache: HashMap::new(),
            up_cache: HashMap::new(),
        }
    }

    pub(super) fn prep_up(
        &mut self,
        gpu: &dyn GpuBackend,
        up_w_orig: DevicePtr,
    ) -> Result<DevicePtr> {
        if self.k_up.0 == 0 || up_w_orig.is_null() {
            return Ok(DevicePtr::NULL);
        }
        if let Some(&ptr) = self.up_cache.get(&up_w_orig.0) {
            return Ok(ptr);
        }
        let dst = gpu
            .alloc(UP_BYTES)
            .context("qwen4_exp mHC cluster prefill MXFP8 up alloc")?;
        let stream = gpu.default_stream();
        KernelLaunch::new(gpu, self.k_up)
            .grid([64, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(up_w_orig)
            .arg_ptr(dst)
            .launch(stream)?;
        gpu.synchronize(stream)?;
        self.up_cache.insert(up_w_orig.0, dst);
        Ok(dst)
    }

    pub(super) fn prep_folded(
        &mut self,
        gpu: &dyn GpuBackend,
        down_w: DevicePtr,
        inject_w: DevicePtr,
        norm_w: DevicePtr,
    ) -> Result<DevicePtr> {
        if self.k_fold.0 == 0 || down_w.is_null() || norm_w.is_null() {
            return Ok(DevicePtr::NULL);
        }
        let key = (down_w.0, inject_w.0, norm_w.0);
        if let Some(&ptr) = self.folded_cache.get(&key) {
            return Ok(ptr);
        }
        let dst = gpu
            .alloc(FOLDED_BYTES)
            .context("qwen4_exp mHC cluster prefill MXFP8 folded alloc")?;
        let stream = gpu.default_stream();
        KernelLaunch::new(gpu, self.k_fold)
            .grid([FOLDED_THREADS.div_ceil(256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(down_w)
            .arg_ptr(inject_w)
            .arg_ptr(norm_w)
            .arg_ptr(dst)
            .launch(stream)?;
        gpu.synchronize(stream)?;
        self.folded_cache.insert(key, dst);
        Ok(dst)
    }
}
