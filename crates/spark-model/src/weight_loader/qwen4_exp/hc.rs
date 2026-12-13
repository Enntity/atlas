// SPDX-License-Identifier: AGPL-3.0-only

//! The multi-hyperconnection weights: two sites per layer plus the
//! model-level mixer.
//!
//! Shapes, from the checkpoint (`hc_count = 4`, `hidden = 2560`, so
//! `hc_hidden = 10240`; `hc_lowrank = 320`):
//!
//! ```text
//! {lp}.attn_hyper_connection.hc_norm.weight                [10240]
//! {lp}.attn_hyper_connection.input_mix_weight_down.weight  [320, 10240]
//! {lp}.attn_hyper_connection.input_mix_weight_up.weight    [10240, 320]
//! {lp}.attn_hyper_connection.block_inject_weight.weight    [4, 10240]
//! {lp}.mlp_hyper_connection.*                              …same four
//! model.language_model.hyper_connection_mixer.*            …first THREE only
//! ```
//!
//! The model-level mixer has **no `block_inject_weight`** — it is built
//! `use_combine=False` in the reference and only collapses. It is also the
//! model's FINAL NORMALIZATION, which is why this checkpoint ships no
//! `model.norm.weight`.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::WeightStore;

use crate::layers::ops::{self, MxW8a8};
use crate::layers::qwen3_attention::{
    HcFp8Pair, HcHeadWeights, HcLowRank, HcPrefillMx, HcSiteWeights,
};
use crate::weight_map::{dense, dense_keep_f32};

#[path = "hc_cluster_prep.rs"]
mod cluster_prep;

/// Flips every `input_mix_weight_up` from the checkpoint's `[hc*H, rank]` to
/// the `[rank, hc*H]` the collapse kernels read.
///
/// WHY, in one line: the decode collapse gives one output dim to one thread
/// and contracts over `rank` sequentially, so in the checkpoint layout
/// adjacent threads walk rows 640 B apart — the kernel measured a flat
/// ~173 us regardless of T, ~38 GB/s of the part's ~273, and 23% of all decode
/// GPU time. Transposed, adjacent threads read adjacent bf16 and the
/// accumulation order is untouched, so it is coalesced AND bitwise identical.
/// The long form is in `hyper_connection.cu` under "WHY `up_w` IS STORED
/// TRANSPOSED", including the two kernel-side fixes that each got only one of
/// those two properties.
///
/// IN PLACE, through one shared staging buffer, because a second resident copy
/// is 6.55 MB x 97 sites = 635 MB on a box that loads at 113 of 119.6 GB.
///
/// IDEMPOTENT by device address. `load_head` is called once and its
/// `HcHeadWeights` cloned onto all 48 layers today, but a second transpose of
/// the same tensor would silently produce garbage rather than fail, so the
/// invariant is enforced here rather than assumed of every caller.
pub(super) struct UpTranspose<'a> {
    gpu: &'a dyn GpuBackend,
    kernel: KernelHandle,
    staging: DevicePtr,
    /// Rows of the CHECKPOINT layout, `hc_mult * hidden`.
    rows: u32,
    /// Columns of the checkpoint layout, `rank`.
    cols: u32,
    seen: HashSet<u64>,
    /// Optional block-scaled FP8/FP4 quantizers (`ATLAS_QWEN4EXP_HC_FP8=1|4`).
    fp8_quant_down: KernelHandle,
    fp8_quant_up: KernelHandle,
    fp4_mode: bool,
    hidden: u32,
    fp8_cache: HashMap<u64, (DevicePtr, DevicePtr)>,
    /// Optional MXFP8/FP8 prefill quantizers (`ATLAS_QWEN4EXP_PREFILL_HC_MX8=1`).
    mx_quant_act: KernelHandle,
    mx_quant_up_row: KernelHandle,
    mx_down_cache: HashMap<u64, MxW8a8>,
    mx_up_cache: HashMap<u64, (DevicePtr, DevicePtr)>,
    mx_down_pinned: bool,
    cluster_prep: cluster_prep::HcClusterPrep,
}

impl<'a> UpTranspose<'a> {
    pub(super) fn new(gpu: &'a dyn GpuBackend, config: &ModelConfig) -> Result<Self> {
        let hidden = config.hidden_size as u32;
        let rows = (config.hc_mult * config.hidden_size) as u32;
        let cols = config.hc_lowrank as u32;
        let staging = gpu
            .alloc(rows as usize * cols as usize * 2)
            .context("qwen4_exp mHC: up_w transpose staging buffer")?;
        let hc_mode = std::env::var("ATLAS_QWEN4EXP_HC_FP8").ok();
        let fp4_mode = hc_mode.as_deref() == Some("4");
        let fp8_on = hc_mode.as_deref() == Some("1") || fp4_mode;
        let (fp8_quant_down, fp8_quant_up) = if fp8_on && config.hc_mult == 4 {
            let (kd_name, ku_name, label) = if fp4_mode {
                (
                    "hc_quant_down_blk16_fp4",
                    "hc_quant_up_blk32x1_fp4",
                    "block-16/32x1 NVFP4 E2M1 FP16-MMA down_w + up_w",
                )
            } else {
                (
                    "hc_quant_down_blk32_fp8",
                    "hc_quant_up_blk32x4_fp8",
                    "block-32/128 E4M3 FP16-MMA down_w + up_w",
                )
            };
            let kd = crate::layers::try_kernel(gpu, "qwen4exp_hc_fp8_mma", kd_name);
            let ku = crate::layers::try_kernel(gpu, "qwen4exp_hc_fp8_mma", ku_name);
            if kd.0 != 0 && ku.0 != 0 {
                tracing::info!("qwen4_exp mHC: ATLAS_QWEN4EXP_HC_FP8 active ({label})");
                (kd, ku)
            } else {
                tracing::warn!(
                    "qwen4_exp mHC: ATLAS_QWEN4EXP_HC_FP8 requested but quantizer kernels absent"
                );
                (KernelHandle(0), KernelHandle(0))
            }
        } else {
            (KernelHandle(0), KernelHandle(0))
        };
        let mx_on = matches!(
            std::env::var("ATLAS_QWEN4EXP_PREFILL_HC_MX8").as_deref(),
            Ok("1") | Ok("true")
        );
        let (mx_quant_act, mx_quant_up_row) =
            if mx_on && config.hc_mult == 4 && (hidden == 2048 || hidden == 2560) && cols.is_multiple_of(64) {
                let ka = crate::layers::try_kernel(gpu, ops::MXFP8_ACT_MODULE, ops::MX_QUANT_KERNEL);
                let ku = crate::layers::try_shipped_kernel(
                    gpu,
                    "hc_post_stage_inject",
                    "hc_quant_up_row_fp8",
                );
                if ka.0 != 0 && ku.0 != 0 {
                    tracing::info!(
                        "qwen4_exp mHC: ATLAS_QWEN4EXP_PREFILL_HC_MX8=1 active (MXFP8 down_w + row-FP8 up_t)"
                    );
                    (ka, ku)
                } else {
                    tracing::warn!(
                        "qwen4_exp mHC: ATLAS_QWEN4EXP_PREFILL_HC_MX8=1 requested but quantizer kernels absent"
                    );
                    (KernelHandle(0), KernelHandle(0))
                }
            } else {
                (KernelHandle(0), KernelHandle(0))
            };
        Ok(Self {
            gpu,
            kernel: gpu.kernel("hyper_connection", "hc_transpose_bf16")?,
            staging,
            rows,
            cols,
            seen: HashSet::new(),
            fp8_quant_down,
            fp8_quant_up,
            fp4_mode,
            hidden,
            fp8_cache: HashMap::new(),
            mx_quant_act,
            mx_quant_up_row,
            mx_down_cache: HashMap::new(),
            mx_up_cache: HashMap::new(),
            mx_down_pinned: false,
            cluster_prep: cluster_prep::HcClusterPrep::new(gpu, config.hc_mult, hidden, cols),
        })
    }

    fn quantize_fp8_down(&mut self, src: DevicePtr) -> Result<(DevicePtr, DevicePtr)> {
        if let Some(&pair) = self.fp8_cache.get(&src.0) {
            return Ok(pair);
        }
        let n_rows = self.cols; // rank
        let n_cols = self.rows; // hc_mult * hidden
        let n_blks = n_cols / 32;
        let dst_bytes = if self.fp4_mode {
            n_rows as usize * (n_cols as usize / 2)
        } else {
            n_rows as usize * n_cols as usize
        };
        let scale_bytes = if self.fp4_mode {
            n_rows as usize * (n_blks as usize * 2) * 2
        } else {
            n_rows as usize * n_blks as usize * 2
        };
        let dst = self
            .gpu
            .alloc(dst_bytes)
            .context("qwen4_exp mHC FP8/FP4 down weight alloc")?;
        let scale = self
            .gpu
            .alloc(scale_bytes)
            .context("qwen4_exp mHC FP8/FP4 down scale alloc")?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.fp8_quant_down)
            .grid([n_rows, n_blks, 1])
            .block([32, 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_ptr(scale)
            .arg_u32(n_rows)
            .arg_u32(n_cols)
            .launch(stream)?;
        self.gpu.synchronize(stream)?;
        self.fp8_cache.insert(src.0, (dst, scale));
        Ok((dst, scale))
    }

    fn quantize_fp8_up(&mut self, src: DevicePtr) -> Result<(DevicePtr, DevicePtr)> {
        if let Some(&pair) = self.fp8_cache.get(&src.0) {
            return Ok(pair);
        }
        let n_rows = self.cols; // rank
        let n_cols = self.rows; // 4 * hidden
        let h_blks = self.hidden / 32;
        let dst_bytes = if self.fp4_mode {
            n_rows as usize * (n_cols as usize / 2)
        } else {
            n_rows as usize * n_cols as usize
        };
        let scale_bytes = if self.fp4_mode {
            h_blks as usize * 4 * n_rows as usize * 4
        } else {
            h_blks as usize * n_rows as usize * 4
        };
        let dst = self
            .gpu
            .alloc(dst_bytes)
            .context("qwen4_exp mHC FP8/FP4 up weight alloc")?;
        let scale = self
            .gpu
            .alloc(scale_bytes)
            .context("qwen4_exp mHC FP8/FP4 up scale alloc")?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.fp8_quant_up)
            .grid([n_rows, h_blks, 1])
            .block([128, 1, 1])
            .arg_ptr(src)
            .arg_ptr(dst)
            .arg_ptr(scale)
            .arg_u32(n_rows)
            .arg_u32(self.hidden)
            .launch(stream)?;
        self.gpu.synchronize(stream)?;
        self.fp8_cache.insert(src.0, (dst, scale));
        Ok((dst, scale))
    }

    fn quantize_site_fp8(&mut self, down_w: DevicePtr, up_w: DevicePtr) -> Result<Option<HcFp8Pair>> {
        if self.fp8_quant_down.0 == 0
            || self.fp8_quant_up.0 == 0
            || !self.hidden.is_multiple_of(32)
            || !self.rows.is_multiple_of(32)
        {
            return Ok(None);
        }
        let (dw, ds) = self.quantize_fp8_down(down_w)?;
        let (uw, us) = self.quantize_fp8_up(up_w)?;
        Ok(Some(HcFp8Pair {
            down_w: dw,
            down_scale: ds,
            up_w: uw,
            up_scale: us,
        }))
    }

    /// Quantize `up_w` BEFORE `apply()` transposes it, while it is still in its
    /// checkpoint `[hc*H, rank]` row-major layout (`ATLAS_QWEN4EXP_PREFILL_HC_MX8=1`).
    fn quantize_prefill_up_t(&mut self, up_w_orig: DevicePtr) -> Result<Option<(DevicePtr, DevicePtr)>> {
        if self.mx_quant_up_row.0 == 0 || self.mx_quant_act.0 == 0 {
            return Ok(None);
        }
        if let Some(&pair) = self.mx_up_cache.get(&up_w_orig.0) {
            return Ok(Some(pair));
        }
        let n_rows = self.rows; // hc*H = 10240
        let rank = self.cols; // 320
        let dst = self
            .gpu
            .alloc(n_rows as usize * rank as usize)
            .context("qwen4_exp mHC prefill FP8 up_t alloc")?;
        let scale = self
            .gpu
            .alloc(n_rows as usize * 4)
            .context("qwen4_exp mHC prefill FP8 up_t_scale alloc")?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.mx_quant_up_row)
            .grid([n_rows, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(up_w_orig)
            .arg_ptr(dst)
            .arg_ptr(scale)
            .arg_u32(n_rows)
            .arg_u32(rank)
            .launch(stream)?;
        self.gpu.synchronize(stream)?;
        self.mx_up_cache.insert(up_w_orig.0, (dst, scale));
        Ok(Some((dst, scale)))
    }

    fn quantize_prefill_down_mx(&mut self, down_w: DevicePtr) -> Result<Option<MxW8a8>> {
        if self.mx_quant_act.0 == 0 || self.mx_quant_up_row.0 == 0 {
            return Ok(None);
        }
        if let Some(&mx) = self.mx_down_cache.get(&down_w.0) {
            return Ok(Some(mx));
        }
        let n = self.cols as usize; // rank = 320
        let k = self.rows as usize; // hc*H = 10240
        let q = self
            .gpu
            .alloc(n * k)
            .context("qwen4_exp mHC prefill MXFP8 down_q alloc")?;
        let sf_bytes = ops::mx_lt_scale_bytes(n, k);
        let sf = self
            .gpu
            .alloc(sf_bytes)
            .context("qwen4_exp mHC prefill MXFP8 down_sf alloc")?;
        let stream = self.gpu.default_stream();
        self.gpu.memset_async(sf, 0, sf_bytes, stream)?;
        ops::mxfp8_quant_act(
            self.gpu,
            self.mx_quant_act,
            down_w,
            k as u32,
            q,
            sf,
            n as u32,
            k as u32,
            stream,
        )?;
        self.gpu.synchronize(stream)?;
        let mut mx = MxW8a8 {
            data: q,
            sf,
            n,
            k,
            pinned: true,
        };
        if !self.mx_down_pinned {
            mx = mx.pinned_timed(2048, stream);
            self.mx_down_pinned = true;
        }
        self.mx_down_cache.insert(down_w.0, mx);
        Ok(Some(mx))
    }

    /// Transpose `up_w` in place. Copy out to staging, transpose back over the
    /// original — the two layouts are the same byte count, so the weight keeps
    /// its address and nothing downstream has to be re-pointed.
    fn apply(&mut self, up_w: DevicePtr) -> Result<()> {
        if up_w.is_null() || !self.seen.insert(up_w.0) {
            return Ok(());
        }
        let bytes = self.rows as usize * self.cols as usize * 2;
        self.gpu.copy_d2d(up_w, self.staging, bytes)?;
        let stream = self.gpu.default_stream();
        KernelLaunch::new(self.gpu, self.kernel)
            .grid([self.cols.div_ceil(32), self.rows.div_ceil(32), 1])
            .block([32, 32, 1])
            .arg_ptr(self.staging)
            .arg_ptr(up_w)
            .arg_u32(self.rows)
            .arg_u32(self.cols)
            .launch(stream)?;
        // Synchronous: the staging buffer is reused by the next site, so the
        // transpose has to have read it before that site's copy overwrites it.
        self.gpu.synchronize(stream)
    }

    /// Release the staging buffer. Not a `Drop` impl: freeing a device
    /// allocation can fail, and a loader that silently leaked 6.55 MB per
    /// model reload would be invisible until the box OOMed.
    pub(super) fn finish(self) -> Result<()> {
        self.gpu.free(self.staging)
    }
}

/// One hyper-connection site. `with_inject` is false only for the
/// model-level mixer.
fn load_site(
    store: &WeightStore,
    prefix: &str,
    rank: usize,
    with_inject: bool,
    tr: &mut UpTranspose<'_>,
) -> Result<HcLowRank> {
    let g = |name: &str| -> Result<DevicePtr> {
        dense(store, &format!("{prefix}.{name}.weight"))
            .map(|d| d.weight)
            .with_context(|| format!("qwen4_exp mHC: {prefix}.{name}.weight"))
    };
    let up_w = g("input_mix_weight_up")?;
    let prefill_up_t = tr.quantize_prefill_up_t(up_w)?;
    let cluster_up = tr.cluster_prep.prep_up(tr.gpu, up_w)?;
    tr.apply(up_w)
        .with_context(|| format!("qwen4_exp mHC: transposing {prefix}.input_mix_weight_up"))?;
    // `hc_norm` feeds kernels declared `const float*`: keep an F32 checkpoint
    // native (FP4-Local ships it F32) and widen a BF16 one (NVFP4) by zero
    // extension — exact in both directions.
    let norm_w = dense_keep_f32(store, &format!("{prefix}.hc_norm.weight"), tr.gpu)
        .map(|d| d.weight)
        .with_context(|| format!("qwen4_exp mHC: {prefix}.hc_norm.weight"))?;
    let down_w = g("input_mix_weight_down")?;
    let inject_w = if with_inject {
        g("block_inject_weight")?
    } else {
        DevicePtr::NULL
    };
    let fp8 = tr.quantize_site_fp8(down_w, up_w)?;
    let cluster_folded = tr.cluster_prep.prep_folded(tr.gpu, down_w, inject_w, norm_w)?;
    let prefill_mx = match (prefill_up_t, tr.quantize_prefill_down_mx(down_w)?) {
        (Some((up_t_fp8, up_t_scale)), Some(down)) => Some(HcPrefillMx {
            down,
            up_t_fp8,
            up_t_scale,
            cluster_folded,
            cluster_up,
        }),
        _ => None,
    };
    Ok(HcLowRank {
        norm_w,
        down_w,
        up_w,
        inject_w,
        rank,
        fp8,
        prefill_mx,
    })
}

/// The Sinkhorn fields are NULL on this path: `lowrank.is_some()` is what
/// selects the kernel, and leaving these dangling would be a live footgun if
/// a future dispatch site forgot to branch.
fn site(lowrank: HcLowRank) -> HcSiteWeights {
    HcSiteWeights {
        hc_fn: DevicePtr::NULL,
        hc_fn_bf16: DevicePtr::NULL,
        hc_base: DevicePtr::NULL,
        hc_scale: DevicePtr::NULL,
        lowrank: Some(lowrank),
    }
}

/// Both per-layer sites for one decoder layer.
pub(super) fn load_layer_sites(
    store: &WeightStore,
    lp: &str,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<(HcSiteWeights, HcSiteWeights)> {
    let rank = config.hc_lowrank;
    let attn = load_site(
        store,
        &format!("{lp}.attn_hyper_connection"),
        rank,
        true,
        tr,
    )?;
    let ffn = load_site(store, &format!("{lp}.mlp_hyper_connection"), rank, true, tr)?;
    Ok((site(attn), site(ffn)))
}

/// The model-level mixer, replicated onto every layer but consumed only by
/// the last one.
pub(super) fn load_head(
    store: &WeightStore,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<HcHeadWeights> {
    let prefix = format!("{}.hyper_connection_mixer", super::embed_prefix(config));
    load_head_at(store, &prefix, config, tr)
}

/// The same mixer, read from an explicit prefix. The MTP block carries its own
/// (`mtp.hyper_connection_mixer`) which is structurally identical to the
/// model-level one — same three tensors, same `use_combine=false` collapse —
/// but sits outside `embed_prefix`, so it cannot go through [`load_head`].
pub(super) fn load_head_at(
    store: &WeightStore,
    prefix: &str,
    config: &ModelConfig,
    tr: &mut UpTranspose<'_>,
) -> Result<HcHeadWeights> {
    let lowrank = load_site(store, prefix, config.hc_lowrank, false, tr)?;
    Ok(HcHeadWeights {
        hc_fn: DevicePtr::NULL,
        hc_base: DevicePtr::NULL,
        hc_scale: DevicePtr::NULL,
        lowrank: Some(lowrank),
    })
}
