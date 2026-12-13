// SPDX-License-Identifier: AGPL-3.0-only

//! The fast, bit-identical arm of the qwen4_exp mHC PREFILL collapse
//! (`ATLAS_QWEN4EXP_PREFILL_HC=1`, default off).
//!
//! Per 2048-token slab the default runs seven launches over a 40 KB/token
//! FP32 highway and two 20 KB/token BF16 intermediates (`hc_post`, stage,
//! down GEMM, silu, up GEMM, injection GEMM, mix). This arm changes two of
//! them, every output byte unchanged:
//!
//! 1. **Seam** (`hc_post_stage_bf16`): a sublayer's `hc_post` and the next
//!    site's stage in one pass, the post values kept in registers -- one
//!    highway read fewer (657 MB per seam at 16K tokens). Taken where a
//!    post is followed at once by a pre (inside every layer).
//! 2. **Up GEMM + mix** (`hc_up_mix_bf16_nt`): the up projection's tiles stay
//!    in registers and fold into `y` in the epilogue -- the 42 MB `up_pre`
//!    write and read and one launch fewer (0.77 -> 0.45 ms per slab).
//!
//! The down and injection GEMMs are the default's own calls.
//!
//! Why 2 is exact, and only on the cuBLASLt versions in
//! `UP_MIX_VERIFIED_LT`: the default's up GEMM is cuBLASLt, and
//! `hc_up_mix_bf16_nt` computes the plain in-order `mma.sync.m16n8k16`
//! k-chain. They agree byte for byte exactly when the library's heuristic
//! picks a non-split kernel that runs that chain -- a property of the library
//! version, not of the math. It held at every slab height 1..2048 on 13.0.0
//! (the runtime image) and 13.1.1 (run against each library:
//! `scripts/dev/qwen4exp_hc_prefill_bench.cu <dir> 2048 32 all`). Elsewhere
//! the seam still serves and the up GEMM + mix stay the default's.
//!
//! The first version of this arm also moved full slabs' down GEMM to
//! cuBLASLt on the same argument. That held on 13.1.1 (non-split) but not on
//! 13.0.0, whose heuristic picks split-K 3 for 2048x320x10240: on the pair,
//! `_HC_CHECK` failed the first slab (677002 of 10485760 `y` bytes). The down
//! GEMM is the default's again; on 13.0.0 that cuBLASLt kernel was only
//! 0.32 vs 0.41 ms anyway.
//!
//! `ATLAS_QWEN4EXP_PREFILL_HC_CHECK=<n>` re-runs the first `n` slabs (default
//! 16) through the default path in serving and fails on any differing byte.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::hyper_connection_dispatch::HcVariant;
use super::hyper_connection_lowrank::{HC_DECODE_MAX_T, hc_gemm_disabled, hc_post_lowrank};
use super::hyper_connection_lowrank_prefill::{
    HC_PREFILL_SLAB, HcPrefillCall, HcSlabIo, hc_inject, hc_low, hc_pre_gemm, hc_slab_default,
    hc_slab_tail, hc_stage,
};
use super::qwen4exp_decode_fuse::HcPostFold;
use crate::layers::qwen3_attention::{HcLowRank, HcSiteWeights, HcWeights};

/// `ATLAS_QWEN4EXP_PREFILL_HC=1`.
pub fn hc_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_HC").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// `ATLAS_QWEN4EXP_PREFILL_HC_BF16=1`: keep the SP-split prefill mHC highway
/// (layers 2..47) in BF16 (20 KB/tok instead of 40 KB/tok), converting at SP
/// entry and exit. Decode and PLE stay FP32.
pub fn bf16_hw_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        hc_requested()
            && !hc_gemm_disabled()
            && matches!(
                std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_BF16").as_deref(),
                Ok("1") | Ok("true")
            )
    })
}

thread_local! {
    static BF16_HW_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct Bf16HwGuard(bool);

impl Drop for Bf16HwGuard {
    fn drop(&mut self) {
        BF16_HW_ACTIVE.with(|c| c.set(self.0));
    }
}

pub fn enter_bf16_hw() -> Bf16HwGuard {
    let prev = BF16_HW_ACTIVE.with(|c| c.replace(true));
    Bf16HwGuard(prev)
}

pub fn bf16_hw_active() -> bool {
    BF16_HW_ACTIVE.with(std::cell::Cell::get)
}

/// `ATLAS_QWEN4EXP_PREFILL_HC_MX8=1`: inside the BF16 highway scope, emit MXFP8
/// `normed`, run `hc_low` on SM120 MXFP8 tensor cores, and run `hc_up_mix` on
/// FP8 E4M3 `m16n8k32` tensor cores (eliminating `hc_transpose_bf16`).
pub fn prefill_mx_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_MX8").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

pub(super) fn uses_prefill_mx(w: &HcLowRank, hidden: u32, hc_mult: u32) -> bool {
    let hw_ok = match hidden {
        2560 => bf16_hw_active() && bf16_hw_requested(),
        2048 => true,
        _ => false,
    };
    hw_ok && prefill_mx_requested() && hc_mult == 4 && w.rank.is_multiple_of(64) && w.prefill_mx.is_some()
}

/// `ATLAS_QWEN4EXP_PREFILL_HC_CHECK=<n>`: slabs left to cross-check (`1` or
/// `true` means 16). Synchronizing and allocating; diagnostic only.
fn check_left() -> &'static std::sync::atomic::AtomicI64 {
    static LEFT: std::sync::OnceLock<std::sync::atomic::AtomicI64> = std::sync::OnceLock::new();
    LEFT.get_or_init(|| {
        let n = match std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_CHECK").as_deref() {
            Ok("1") | Ok("true") => 16,
            Ok(v) => v.parse().unwrap_or(0),
            Err(_) => 0,
        };
        std::sync::atomic::AtomicI64::new(n)
    })
}

/// cuBLASLt versions ([`spark_runtime::cublaslt::version`]) whose BF16 up GEMM
/// of the collapse (`[ts, rank] x [rank, hc*H]`, opN) was compared byte for
/// byte against `hc_up_mix_bf16_nt` at every slab height 1..2048 on GB10:
/// 13.0.0 (CUDA 13.0, the runtime image) and 13.1.1.
const UP_MIX_VERIFIED_LT: [usize; 2] = [130000, 130101];

/// The fused up GEMM + mix equals the default's up GEMM + mix: the default
/// runs the tile kernel (no cuBLASLt), or a verified cuBLASLt.
fn up_mix_exact() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if !spark_runtime::cublaslt::available() {
            return true;
        }
        let v = spark_runtime::cublaslt::version();
        let ok = UP_MIX_VERIFIED_LT.contains(&v);
        if !ok {
            tracing::warn!(
                "ATLAS_QWEN4EXP_PREFILL_HC: cuBLASLt {v} is not one the fused mHC up+mix was \
                 verified against ({UP_MIX_VERIFIED_LT:?}); the seam serves, the up GEMM and \
                 mix stay the default's"
            );
        }
        ok
    })
}

/// The fast arm's kernels, resolved per call. `up_mix` is `None` where the
/// fused up+mix would not be exact ([`up_mix_exact`]); `up_mix_mx` (its twin
/// that also writes `y` as MXFP8, `ATLAS_QWEN4EXP_PREFILL_W8A8`) is `None`
/// with it, or when the build lacks it.
pub(super) struct HcFastKernels {
    post_stage: KernelHandle,
    post_stage_inject: KernelHandle,
    up_mix: Option<KernelHandle>,
    up_mix_mx: Option<KernelHandle>,
}

impl HcFastKernels {
    /// Whether the slabs read `up_wt`, the `[hc*H, rank]` copy of `up_w`.
    pub(super) fn reads_up_wt(&self) -> bool {
        self.up_mix.is_some()
    }

    /// Whether every slab can write `y`'s MXFP8 image too.
    pub(super) fn emits_mx(&self) -> bool {
        self.up_mix_mx.is_some()
    }
}

/// Rows per `hc_up_mix_bf16_nt` CTA and hidden columns per CTA (`HUM_BM`,
/// `HUM_BD`); the rank tile (`HUM_BK`) is 32.
const HUM_BM: u32 = 128;
const HUM_BD: u32 = 32;
const HUM_BK: usize = 32;

/// Shortest prefill the fast arm takes. Below it the per-call `up_w`
/// transpose (0.04 ms a collapse) outweighs the savings: measured per
/// layer-shaped round (2 posts, 3 collapses) on GB10, default vs fast,
/// 0.44 / 0.62 ms at 100 tokens, 1.53 / 1.61 at 512 (`examples/
/// qwen4exp_hc_prefill_check.rs`, the first version of this arm). With the
/// default's down GEMM, against the runtime image's cuBLASLt 13.0: 3.65 /
/// 2.89 at 1024, 7.55 / 5.93 at 2048, 59.3 / 44.0 at 16046.
const HC_FAST_MIN_T: u32 = 1024;

/// The fast arm for this call, when requested and the shape fits the
/// kernels: at least [`HC_FAST_MIN_T`] tokens, four streams, `hidden` a
/// multiple of 32 and at most 4096 (the seam keeps four columns per thread of
/// a 1024-thread block), `rank` a multiple of 32.
pub(super) fn prefill_arm(
    gpu: &dyn GpuBackend,
    w: &HcLowRank,
    num_tokens: u32,
    hidden: u32,
    hc_mult: u32,
) -> Option<HcFastKernels> {
    // ATLAS_QWEN4EXP_PREFILL_BF16_PROJ: no seam; the collapse is decode's
    // own (`qwen4exp_rowinv::hc_collapse`).
    if !hc_requested()
        || super::qwen4exp_rowinv::decode_active()
        || num_tokens < HC_FAST_MIN_T
        || hc_mult != 4
        || !hidden.is_multiple_of(HUM_BD)
        || hidden > 4096
        || w.rank == 0
        || !w.rank.is_multiple_of(HUM_BK)
    {
        return None;
    }
    let up_mix = crate::layers::try_kernel(gpu, "hyper_connection", "hc_up_mix_bf16_nt");
    let up_mix_mx = crate::layers::try_kernel(gpu, "hyper_connection", "hc_up_mix_bf16_nt_mx");
    let post_stage_inject = if std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_FUSE_INJ").as_deref()
        == Ok("0")
    {
        KernelHandle(0)
    } else {
        let fname = match hidden {
            2048 => Some("hc_post_stage_inject_bf16"),
            2560 => Some("hc_post_stage_inject_bf16_h2560"),
            _ => None,
        };
        fname
            .map(|f| crate::layers::try_shipped_kernel(gpu, "hc_post_stage_inject", f))
            .unwrap_or(KernelHandle(0))
    };
    let exact = up_mix_exact();
    let k = HcFastKernels {
        post_stage: crate::layers::try_kernel(gpu, "hyper_connection", "hc_post_stage_bf16"),
        post_stage_inject,
        up_mix: exact.then_some(up_mix),
        up_mix_mx: (exact && up_mix_mx.0 != 0).then_some(up_mix_mx),
    };
    if k.post_stage.0 == 0 || up_mix.0 == 0 {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "ATLAS_QWEN4EXP_PREFILL_HC: this build's hyper_connection module has no \
                 hc_post_stage_bf16 / hc_up_mix_bf16_nt; the default collapse serves"
            )
        });
        return None;
    }
    Some(k)
}

/// A sublayer's `hc_post` fused with the next site's `hc_pre` at prefill
/// width (`block_out` into the highway, then the collapse of `site` into
/// `y_out` and `post`). `Ok(false)` launched nothing: the caller runs its
/// post and pre as before.
#[allow(clippy::too_many_arguments)]
pub fn hc_post_pre_seam(
    gpu: &dyn GpuBackend,
    hc: &HcWeights,
    site: &HcSiteWeights,
    block_out: DevicePtr,
    streams: DevicePtr,
    y_out: DevicePtr,
    post: DevicePtr,
    scratch: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    norm_eps: f32,
    stream: u64,
) -> Result<bool> {
    let Some(w) = &site.lowrank else {
        return Ok(false);
    };
    let hc_mult = hc.hc_mult as u32;
    if HcVariant::of(hc) != HcVariant::LowRank
        || num_tokens <= HC_DECODE_MAX_T
        || scratch.is_null()
        || hc_gemm_disabled()
        || w.inject_w.is_null()
        || prefill_arm(gpu, w, num_tokens, hidden_size, hc_mult).is_none()
    {
        return Ok(false);
    }
    hc_pre_gemm(
        gpu,
        streams,
        w,
        y_out,
        post,
        scratch,
        num_tokens,
        hidden_size,
        hc_mult,
        norm_eps,
        /* inject */ true,
        Some(HcPostFold {
            block_out,
            inj: post,
        }),
        stream,
    )?;
    Ok(true)
}

/// One slab on the fast arm (or, under `_HC_CHECK`, on both arms with a
/// byte comparison).
pub(super) fn hc_slab_fast(
    c: &HcPrefillCall,
    k: &HcFastKernels,
    io: &HcSlabIo,
    stream: u64,
) -> Result<()> {
    if check_left().fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0 {
        return hc_slab_checked(c, k, io, stream);
    }
    slab_fast(c, k, io, stream)
}

fn slab_fast(c: &HcPrefillCall, k: &HcFastKernels, io: &HcSlabIo, stream: u64) -> Result<()> {
    if uses_prefill_mx(c.w, c.hidden, c.hc_mult) {
        return slab_fast_mx(c, io, stream);
    }
    let gpu = c.gpu;
    let ts = io.ts;
    let fused_inject = io.fold.is_some()
        && c.inject
        && k.up_mix.is_some()
        && k.post_stage_inject.0 != 0
        && (c.hidden == 2048 || c.hidden == 2560)
        && c.hc_mult == 4
        && !c.w.inject_w.is_null();
    // 1. normed (and, folded, the previous sublayer's post into the highway,
    //    plus fused inject_w dot product into io.inj when available).
    let bf16_hw = bf16_hw_active() && (c.hidden == 2048 || c.hidden == 2560) && c.hc_mult == 4;
    let fused_inject = if bf16_hw {
        io.fold.is_some() && c.inject && k.up_mix.is_some() && !c.w.inject_w.is_null()
    } else {
        fused_inject
    };
    match io.fold {
        Some(f) if bf16_hw => {
            let (k_name, block_threads) = if c.hidden == 2048 {
                ("hc_post_stage_inject_bf16_hw_h2048", 256u32)
            } else {
                ("hc_post_stage_inject_bf16_hw_h2560", 320u32)
            };
            let k_hw = crate::layers::try_shipped_kernel(gpu, "hc_post_stage_inject", k_name);
            anyhow::ensure!(
                k_hw.0 != 0,
                "ATLAS_QWEN4EXP_PREFILL_HC_BF16: {k_name} missing"
            );
            KernelLaunch::new(gpu, k_hw)
                .grid([ts, 1, 1])
                .block([block_threads, 1, 1])
                .arg_ptr(f.block_out)
                .arg_ptr(io.streams)
                .arg_ptr(f.inj)
                .arg_ptr(c.w.norm_w)
                .arg_ptr(if fused_inject {
                    c.w.inject_w
                } else {
                    DevicePtr::NULL
                })
                .arg_ptr(c.normed)
                .arg_ptr(io.inj)
                .arg_u32(c.hidden)
                .arg_u32(c.hc_mult)
                .arg_f32(c.eps)
                .launch(stream)?;
        }
        Some(f) if fused_inject => KernelLaunch::new(gpu, k.post_stage_inject)
            .grid([ts, 1, 1])
            .block([c.hidden / 8, 1, 1])
            .arg_ptr(f.block_out)
            .arg_ptr(io.streams)
            .arg_ptr(f.inj)
            .arg_ptr(c.w.norm_w)
            .arg_ptr(c.w.inject_w)
            .arg_ptr(c.normed)
            .arg_ptr(io.inj)
            .arg_u32(c.hidden)
            .arg_u32(c.hc_mult)
            .arg_f32(c.eps)
            .launch(stream)?,
        Some(f) => KernelLaunch::new(gpu, k.post_stage)
            .grid([ts, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(f.block_out)
            .arg_ptr(io.streams)
            .arg_ptr(f.inj)
            .arg_ptr(c.w.norm_w)
            .arg_ptr(c.normed)
            .arg_u32(c.hidden)
            .arg_u32(c.hc_mult)
            .arg_f32(c.eps)
            .launch(stream)?,
        None => hc_stage(c, io, stream)?,
    }
    // 2. low = silu(normed x down_w^T / hc): the default's calls.
    hc_low(c, ts, stream)?;
    let Some(up_mix) = k.up_mix else {
        return hc_slab_tail(c, io, stream);
    };
    if !fused_inject {
        hc_inject(
            c,
            gpu.kernel("gemm", "dense_gemm_bf16_pipelined")?,
            ts,
            stream,
        )?;
    }
    // 3. y = mean_s sigmoid(low x up_w) * normed, inj, in one kernel; under
    // ATLAS_QWEN4EXP_PREFILL_W8A8 also y's MXFP8 image (`hc_up_mix_bf16_nt_mx`,
    // the same launch with three more arguments).
    let mx = io.mx.zip(k.up_mix_mx);
    let launch = KernelLaunch::new(gpu, mx.map_or(up_mix, |(_, mx_k)| mx_k))
        .grid([c.hidden / HUM_BD, ts.div_ceil(HUM_BM), 1])
        .block([256, 1, 1])
        .arg_ptr(c.low)
        .arg_ptr(c.up_wt)
        .arg_ptr(c.normed)
        .arg_ptr(if c.inject && !fused_inject {
            c.inj_pre
        } else {
            DevicePtr::NULL
        })
        .arg_ptr(io.y)
        .arg_ptr(io.inj);
    let launch = match mx {
        Some(((act, _), _)) => launch.arg_ptr(act.q).arg_ptr(act.sf),
        None => launch,
    }
    .arg_u32(ts)
    .arg_u32(c.hidden)
    .arg_u32(c.rank())
    .arg_f32(1.0f32 / c.hc_mult as f32);
    match mx {
        Some(((_, pad), _)) => launch.arg_u32(pad).launch(stream),
        None => launch.launch(stream),
    }
}

/// Wave 2E MXFP8/FP8 prefill slab (inside the SP BF16 highway scope):
///   1. BF16 highway post/stage + exact BF16 inject -> MXFP8 `normed_q`/`normed_sf`
///      (10.3 KB/tok instead of 20 KB/tok, fits inside `c.normed` scratch);
///   2. SM120 MXFP8 `down_mx8.gemm` -> `c.low` (`[ts, rank]` BF16);
///   3. Fused `hc_silu_scale_fp8` -> `low_fp8`/`low_scale` inside `c.up_pre`;
///   4. `hc_up_mix_fp8_nt[_mx]` (`m16n8k32.e4m3.e4m3`) reading `up_t_fp8` and
///      `normed_q`/`normed_sf` -> `io.y` (+ optional MXFP8 `y_q`/`y_sf`).
fn slab_fast_mx(c: &HcPrefillCall, io: &HcSlabIo, stream: u64) -> Result<()> {
    let gpu = c.gpu;
    let ts = io.ts;
    let pmx = c
        .w
        .prefill_mx
        .expect("uses_prefill_mx checked prefill_mx.is_some()");
    let hc_dim = c.hc_dim() as usize;
    let normed_q = c.normed;
    let normed_sf = c.normed.offset((ts as usize * hc_dim).next_multiple_of(256));
    let inject_w = if c.inject && !c.w.inject_w.is_null() {
        c.w.inject_w
    } else {
        DevicePtr::NULL
    };
    let (post_name, pre_name, block_threads) = if c.hidden == 2048 {
        if bf16_hw_active() {
            (
                "hc_post_stage_inject_bf16_hw_h2048_mx",
                "hc_pre_stage_bf16_hw_h2048_mx",
                256u32,
            )
        } else {
            (
                "hc_post_stage_inject_f32_h2048_mx",
                "hc_pre_stage_f32_h2048_mx",
                256u32,
            )
        }
    } else {
        (
            "hc_post_stage_inject_bf16_hw_h2560_mx",
            "hc_pre_stage_bf16_hw_h2560_mx",
            320u32,
        )
    };
    match io.fold {
        Some(f) => {
            let k_hw = crate::layers::try_shipped_kernel(
                gpu,
                "hc_post_stage_inject",
                post_name,
            );
            anyhow::ensure!(
                k_hw.0 != 0,
                "ATLAS_QWEN4EXP_PREFILL_HC_MX8: {post_name} missing"
            );
            KernelLaunch::new(gpu, k_hw)
                .grid([ts, 1, 1])
                .block([block_threads, 1, 1])
                .arg_ptr(f.block_out)
                .arg_ptr(io.streams)
                .arg_ptr(f.inj)
                .arg_ptr(c.w.norm_w)
                .arg_ptr(inject_w)
                .arg_ptr(normed_q)
                .arg_ptr(normed_sf)
                .arg_ptr(io.inj)
                .arg_u32(c.hidden)
                .arg_u32(c.hc_mult)
                .arg_f32(c.eps)
                .launch(stream)?;
        }
        None => {
            let k_hw = crate::layers::try_shipped_kernel(
                gpu,
                "hc_post_stage_inject",
                pre_name,
            );
            anyhow::ensure!(
                k_hw.0 != 0,
                "ATLAS_QWEN4EXP_PREFILL_HC_MX8: {pre_name} missing"
            );
            KernelLaunch::new(gpu, k_hw)
                .grid([ts, 1, 1])
                .block([block_threads, 1, 1])
                .arg_ptr(io.streams)
                .arg_ptr(c.w.norm_w)
                .arg_ptr(inject_w)
                .arg_ptr(normed_q)
                .arg_ptr(normed_sf)
                .arg_ptr(io.inj)
                .arg_u32(c.hidden)
                .arg_u32(c.hc_mult)
                .arg_f32(c.eps)
                .launch(stream)?;
        }
    }

    // 2. low_pre = normed_mx x down_mx8^T  [ts, rank] BF16 on SM120 MXFP8 TCs.
    pmx.down.gemm(
        super::MxAct {
            q: normed_q,
            sf: normed_sf,
        },
        c.low,
        ts as usize,
        stream,
    )?;

    // 3. low_fp8, low_scale = quant_row_fp8(silu(low_pre / hc)).
    let low_fp8 = c.up_pre;
    let low_scale = c
        .up_pre
        .offset((ts as usize * c.rank() as usize).next_multiple_of(256));
    let k_silu = crate::layers::try_shipped_kernel(gpu, "hc_post_stage_inject", "hc_silu_scale_fp8");
    anyhow::ensure!(
        k_silu.0 != 0,
        "ATLAS_QWEN4EXP_PREFILL_HC_MX8: hc_silu_scale_fp8 missing"
    );
    KernelLaunch::new(gpu, k_silu)
        .grid([ts, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(c.low)
        .arg_ptr(low_fp8)
        .arg_ptr(low_scale)
        .arg_u32(ts)
        .arg_u32(c.rank())
        .arg_f32(1.0f32 / c.hc_mult as f32)
        .launch(stream)?;

    // 4. y (+ optional MXFP8 y_q/y_sf) = mean_s sigmoid(low_fp8 x up_t_fp8^T) * normed_mx.
    let k_name = if io.mx.is_some() {
        "hc_up_mix_fp8_nt_mx"
    } else {
        "hc_up_mix_fp8_nt"
    };
    let k_up = gpu.kernel("hyper_connection", k_name)?;
    let launch = KernelLaunch::new(gpu, k_up)
        .grid([c.hidden / HUM_BD, ts.div_ceil(HUM_BM), 1])
        .block([256, 1, 1])
        .arg_ptr(low_fp8)
        .arg_ptr(low_scale)
        .arg_ptr(pmx.up_t_fp8)
        .arg_ptr(pmx.up_t_scale)
        .arg_ptr(normed_q)
        .arg_ptr(normed_sf)
        .arg_ptr(io.y);
    let launch = match io.mx {
        Some((act, _)) => launch.arg_ptr(act.q).arg_ptr(act.sf),
        None => launch,
    }
    .arg_u32(ts)
    .arg_u32(c.hidden)
    .arg_u32(c.rank())
    .arg_f32(1.0f32 / c.hc_mult as f32);
    match io.mx {
        Some((_, pad)) => launch.arg_u32(pad).launch(stream),
        None => launch.launch(stream),
    }
}

/// Device scratch for the check: the slab's highway and `inj` before the
/// fast arm ran, and the fast arm's highway / `y` / `inj`. Allocated once.
fn check_arena(gpu: &dyn GpuBackend, bytes: usize) -> Result<DevicePtr> {
    static ARENA: std::sync::OnceLock<(u64, usize)> = std::sync::OnceLock::new();
    let &(ptr, size) = ARENA.get_or_init(|| match gpu.alloc(bytes) {
        Ok(p) => (p.0, bytes),
        Err(_) => (0, 0),
    });
    anyhow::ensure!(
        ptr != 0 && size >= bytes,
        "ATLAS_QWEN4EXP_PREFILL_HC_CHECK: could not allocate {bytes} B of check scratch"
    );
    Ok(DevicePtr(ptr))
}

/// Run the slab on the fast arm, keep its outputs, restore the inputs, run
/// the default arm, and require every byte to match. Leaves the default's
/// (identical) outputs in place.
fn hc_slab_checked(c: &HcPrefillCall, k: &HcFastKernels, io: &HcSlabIo, stream: u64) -> Result<()> {
    let gpu = c.gpu;
    let ts = io.ts as usize;
    let max = HC_PREFILL_SLAB as usize;
    let (hd, h, hc) = (c.hc_dim() as usize, c.hidden as usize, c.hc_mult as usize);
    // [streams before | inj before | streams fast | y fast | inj fast]
    let arena = check_arena(gpu, 2 * max * hd * 4 + 2 * max * hc * 4 + max * h * 2)?;
    let (s_in, i_in) = (arena, arena.offset(max * hd * 4));
    let s_fast = i_in.offset(max * hc * 4);
    let y_fast = s_fast.offset(max * hd * 4);
    let i_fast = y_fast.offset(max * h * 2);
    let (sb, yb, ib) = (ts * hd * 4, ts * h * 2, ts * hc * 4);
    let inj_src = io.fold.map(|f| f.inj);

    gpu.copy_d2d_async(io.streams, s_in, sb, stream)?;
    if let Some(src) = inj_src {
        gpu.copy_d2d_async(src, i_in, ib, stream)?;
    }
    slab_fast(c, k, io, stream)?;
    gpu.copy_d2d_async(io.streams, s_fast, sb, stream)?;
    gpu.copy_d2d_async(io.y, y_fast, yb, stream)?;
    if c.inject {
        gpu.copy_d2d_async(io.inj, i_fast, ib, stream)?;
    }
    gpu.copy_d2d_async(s_in, io.streams, sb, stream)?;
    if let Some(src) = inj_src {
        gpu.copy_d2d_async(i_in, src, ib, stream)?;
    }
    if let Some(f) = io.fold {
        let k_post = gpu.kernel("hyper_connection", "hc_post")?;
        hc_post_lowrank(
            gpu,
            k_post,
            f.block_out,
            io.streams,
            f.inj,
            io.streams,
            io.ts,
            c.hidden,
            c.hc_mult,
            stream,
        )?;
    }
    let plain = HcSlabIo { fold: None, ..*io };
    hc_slab_default(c, &plain, stream)?;
    gpu.synchronize(stream)?;

    let mut spans = vec![("y", io.y, y_fast, yb), ("highway", io.streams, s_fast, sb)];
    if c.inject {
        spans.push(("inj", io.inj, i_fast, ib));
    }
    for (name, reference, fast, bytes) in spans {
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        gpu.copy_d2h(reference, &mut a)?;
        gpu.copy_d2h(fast, &mut b)?;
        let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        anyhow::ensure!(
            diff == 0,
            "ATLAS_QWEN4EXP_PREFILL_HC_CHECK: the fast mHC prefill arm differs from the \
             default in {diff}/{bytes} {name} bytes (slab of {ts} rows, fold={})",
            io.fold.is_some()
        );
    }
    tracing::info!(
        "ATLAS_QWEN4EXP_PREFILL_HC_CHECK: slab of {ts} rows byte-identical (fold={})",
        io.fold.is_some()
    );
    Ok(())
}
