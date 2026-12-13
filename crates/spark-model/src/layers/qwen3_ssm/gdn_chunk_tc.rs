// SPDX-License-Identifier: AGPL-3.0-only

//! Fused chunked GDN prefill on BF16 tensor cores (`gdn_chunk_tc.cu`,
//! lever `ATLAS_GDN_CHUNK_TC=1`): one launch per GDN scan in place of the
//! FLA path's three, for the single-stream, uniform-batch and varlen scans.
//! The handle is looked up only with the lever set (and only the 27B dense
//! targets ship the module), so other boot audits are unchanged.

use spark_runtime::kernel_args::KernelLaunch;

use super::*;

/// Kernel module and entry points: the scan, the multi-stream conv1d a
/// score pass runs ahead of it, and the scan's checkpoint-capture twin.
const MODULE: &str = "gdn_chunk_tc";
const FUNC: &str = "gdn_chunk_tc_prefill";
const FUNC_CONV: &str = "gdn_chunk_tc_conv1d_varlen";
const FUNC_CAPN: &str = "gdn_chunk_tc_prefill_capn";
const FAST_MODULE: &str = "gdn_chunk_tc_fast";
const FAST_FUNCS: [&str; 7] = [
    "gdn_chunk_tc_f16_prefill",
    "gdn_chunk_tc_f16_prefill_capn",
    "gdn_chunk_tc_f16_conv_prefill",
    "gdn_chunk_tc_f16_conv_prefill_capn",
    "gdn_conv_state_snap4",
    "gdn_chunk_tc_f16_conv_mx",
    "gdn_chunk_tc_f16_conv_mx_capn",
];
/// `gdn_chunk_tc::SMEM` in the kernel.
const SMEM: u32 = 99_328;
/// `gdn_tc_fast::SMEM_BYTES` in `gdn_chunk_tc_fast.cu`.
const FAST_SMEM: u32 = 95_488;
/// Value columns per CTA (`gdn_chunk_tc::DV`).
const DV: u32 = 64;

/// `[scan, conv1d, scan_capn]` when the lever is set and the target ships
/// them.
pub(super) fn load(gpu: &dyn GpuBackend) -> [KernelHandle; 3] {
    let on = std::env::var("ATLAS_GDN_CHUNK_TC").as_deref() == Ok("1");
    [FUNC, FUNC_CONV, FUNC_CAPN].map(|f| super::super::try_kernel_gated(on, gpu, MODULE, f))
}

/// `[f16, f16_capn, f16_conv, f16_conv_capn, snap4, conv_mx, conv_mx_capn]` when
/// `ATLAS_GDN_CHUNK_TC_FAST=1` (Spark mode; never enabled in Strict).
pub(super) fn load_fast(gpu: &dyn GpuBackend) -> [KernelHandle; 7] {
    let on = std::env::var("ATLAS_GDN_CHUNK_TC_FAST").as_deref() == Ok("1");
    FAST_FUNCS.map(|f| super::super::try_kernel_gated(on, gpu, FAST_MODULE, f))
}

/// One GDN scan's operands: the packed buffers, `batch` streams of
/// `seq_len` rows each (or `cu_seqlens` when varlen), and the state (a
/// contiguous base or a device table of per-stream bases).
pub(super) struct ChunkTcScan {
    pub h_state: DevicePtr,
    pub h_state_is_table: bool,
    pub batch: u32,
    pub seq_len: u32,
    pub cu_seqlens: Option<DevicePtr>,
    /// Device table of per-stream entry states read in place of `h_state`
    /// (`NULL`: start from `h_state`).
    pub h_init: DevicePtr,
}

impl Qwen3SsmLayer {
    /// Whether every GDN scan under `ctx` runs on the fused kernel: the lever
    /// and kernel are present, not an exact replay, 128-dim heads. The kernel
    /// L2-normalizes Q and K itself, so the separate pass is skipped exactly
    /// when this holds (`prefill_phase1_l2_batched`).
    pub(super) fn gdn_chunk_tc_serves(&self, ctx: &ForwardContext) -> bool {
        let c = ctx.config;
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        self.gdn_chunk_tc_k[0].0 != 0
            && !ctx.gdn_exact_replay
            && c.linear_key_head_dim == 128
            && c.linear_value_head_dim == 128
            && nk != 0
            && nv.is_multiple_of(nk)
    }

    /// Run `scan` on the fused kernel. `Ok(false)`: not eligible (lever off,
    /// kernel absent, exact replay, or not 128-dim heads); the caller keeps
    /// its own ladder.
    pub(super) fn try_gdn_chunk_tc(
        &self,
        gdn_bufs: &GdnPrefillBuffers,
        scan: ChunkTcScan,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        self.try_gdn_chunk_tc_caps(gdn_bufs, scan, &[], ctx, stream)
    }

    /// [`Self::try_gdn_chunk_tc`] that also stores each `(chunk, dst)` of
    /// `caps` -- chunk `chunk`'s FP32 entry state, laid out as the state --
    /// through the `_capn` twin (one stream, contiguous state, from
    /// [`Self::chunk_tc_caps`]). Empty `caps`: the plain kernel.
    pub(super) fn try_gdn_chunk_tc_caps(
        &self,
        gdn_bufs: &GdnPrefillBuffers,
        scan: ChunkTcScan,
        caps: &[(u32, DevicePtr)],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if !self.gdn_chunk_tc_serves(ctx) {
            return Ok(false);
        }
        let words = if caps.is_empty() {
            None
        } else {
            anyhow::ensure!(
                self.gdn_chunk_tc_k[2].0 != 0
                    && scan.batch == 1
                    && !scan.h_state_is_table
                    && scan.cu_seqlens.is_none(),
                "gdn_chunk_tc capture needs the _capn twin and one contiguous stream"
            );
            Some(
                crate::layers::qwen4exp_ckpt::capn_words(caps).ok_or_else(|| {
                    anyhow::anyhow!("gdn_chunk_tc capture: {} points", caps.len())
                })?,
            )
        };
        let c = ctx.config;
        let (nk, kd) = (c.linear_num_key_heads, c.linear_key_head_dim);
        let (nv, vd) = (c.linear_num_value_heads, c.linear_value_head_dim);
        let use_fast = if words.is_some() {
            self.gdn_chunk_tc_fast_k[1].0 != 0
        } else {
            self.gdn_chunk_tc_fast_k[0].0 != 0
        };
        let (kernel, grid, block, smem) = if use_fast {
            (
                self.gdn_chunk_tc_fast_k[if words.is_some() { 1 } else { 0 }],
                [nv as u32, scan.batch, 1],
                [512, 1, 1],
                FAST_SMEM,
            )
        } else {
            (
                self.gdn_chunk_tc_k[if words.is_some() { 2 } else { 0 }],
                [vd as u32 / DV, nv as u32, scan.batch],
                [256, 1, 1],
                SMEM,
            )
        };
        if ctx.stats.once("log:gdn_chunk_tc") {
            let label = if use_fast {
                "gdn_chunk_tc_fast::f16"
            } else {
                "gdn_chunk_tc::gdn_chunk_tc_prefill"
            };
            tracing::info!("GDN prefill: fused chunked tensor-core scan ACTIVE ({label})");
        }
        let key_dim = nk * kd;
        let conv_dim = (key_dim * 2 + nv * vd) as u32;
        let (bf16, fp32) = (2usize, 4usize);
        let launch = KernelLaunch::new(ctx.gpu, kernel)
            .grid(grid)
            .block(block)
            .shared_mem(smem)
            .arg_ptr(scan.h_state)
            .arg_ptr(gdn_bufs.qkv)
            .arg_ptr(gdn_bufs.qkv.offset(key_dim * bf16))
            .arg_ptr(gdn_bufs.qkv.offset(key_dim * 2 * bf16))
            .arg_ptr(gdn_bufs.gate_beta)
            .arg_ptr(gdn_bufs.gate_beta.offset(nv * fp32))
            .arg_ptr(gdn_bufs.output)
            .arg_u32(scan.batch)
            .arg_u32(scan.seq_len)
            .arg_u32(nk as u32)
            .arg_u32(nv as u32)
            .arg_u32(conv_dim)
            .arg_u32(conv_dim)
            .arg_u32((nv * 2) as u32)
            .arg_u32(scan.h_state_is_table as u32)
            .arg_ptr(scan.cu_seqlens.unwrap_or(DevicePtr::NULL))
            .arg_u32(scan.cu_seqlens.is_some() as u32)
            .arg_ptr(scan.h_init);
        match words {
            Some(w) => {
                launch.arg_words(&w).launch(stream)?;
                crate::layers::qwen4exp_ckpt::h_captured();
            }
            None => launch.launch(stream)?,
        }
        Ok(true)
    }

    /// Whether the single-stream fused conv1d + FP16 TC GDN prefill kernel can
    /// replace `causal_conv1d_update_prefill_tp` + `gdn_chunk_tc_prefill`.
    pub(super) fn gdn_chunk_tc_fast_conv_serves(
        &self,
        ctx: &ForwardContext,
        d_conv: usize,
        midcap_idx: Option<usize>,
        num_tokens: usize,
    ) -> bool {
        self.gdn_chunk_tc_fast_k[2].0 != 0
            && self.gdn_chunk_tc_fast_k[3].0 != 0
            && self.gdn_chunk_tc_fast_k[4].0 != 0
            && d_conv == 4
            && self.gdn_chunk_tc_serves(ctx)
            && self.chunk_tc_caps(ctx, midcap_idx, num_tokens).is_some()
    }

    /// Single-stream fused conv1d + SiLU + L2-norm + FP16 TC GDN prefill plus
    /// 1-us trailing and midchunk `conv_state` snapshots (`d_conv == 4`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdn_chunk_tc_fast_conv_single(
        &self,
        h_state: DevicePtr,
        conv_state: DevicePtr,
        raw_qkvz: DevicePtr,
        qkvz_stride: usize,
        gate_beta: DevicePtr,
        output: DevicePtr,
        num_tokens: usize,
        midcap_idx: Option<usize>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let caps = self
            .chunk_tc_caps(ctx, midcap_idx, num_tokens)
            .ok_or_else(|| anyhow::anyhow!("gdn_chunk_tc_fast: checkpoint not capturable"))?;
        let words = if caps.is_empty() {
            None
        } else {
            Some(
                crate::layers::qwen4exp_ckpt::capn_words(&caps).ok_or_else(|| {
                    anyhow::anyhow!("gdn_chunk_tc_fast capture: {} points", caps.len())
                })?,
            )
        };
        let c = ctx.config;
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let conv_dim = (nk * c.linear_key_head_dim * 2 + nv * c.linear_value_head_dim) as u32;
        if ctx.stats.once("log:gdn_chunk_tc_fast_conv") {
            tracing::info!(
                "GDN prefill: fused conv1d + single-pass FP16 TC scan ACTIVE ({FAST_MODULE})"
            );
        }
        let kernel = self.gdn_chunk_tc_fast_k[if words.is_some() { 3 } else { 2 }];
        let launch = KernelLaunch::new(ctx.gpu, kernel)
            .grid([nv as u32, 1, 1])
            .block([512, 1, 1])
            .shared_mem(FAST_SMEM)
            .arg_ptr(h_state)
            .arg_ptr(raw_qkvz)
            .arg_ptr(conv_state)
            .arg_ptr(self.ssm.conv1d.weight)
            .arg_ptr(gate_beta)
            .arg_ptr(gate_beta.offset(nv * 4))
            .arg_ptr(output)
            .arg_u32(num_tokens as u32)
            .arg_u32(nk as u32)
            .arg_u32(nv as u32)
            .arg_u32(qkvz_stride as u32)
            .arg_u32((nv * 2) as u32);
        match words {
            Some(w) => {
                launch.arg_words(&w).launch(stream)?;
                crate::layers::qwen4exp_ckpt::h_captured();
            }
            None => launch.launch(stream)?,
        }
        let snap_k = self.gdn_chunk_tc_fast_k[4];
        let snap = |dst: DevicePtr, target_len: usize| -> Result<()> {
            KernelLaunch::new(ctx.gpu, snap_k)
                .grid([conv_dim.div_ceil(256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(dst)
                .arg_ptr(conv_state)
                .arg_ptr(raw_qkvz)
                .arg_u32(conv_dim)
                .arg_u32(target_len as u32)
                .arg_u32(qkvz_stride as u32)
                .launch(stream)
        };
        if let (Some(cap), Some(idx)) = (ctx.midchunk_capture.as_ref(), midcap_idx) {
            for (cl, (_, conv_dst)) in cap.points(idx, num_tokens) {
                snap(conv_dst, cl)?;
            }
        }
        snap(conv_state, num_tokens)
    }

    /// Fused conv1d + BF16 TC GDN scan + sigmoid gated-RMSNorm -> MXFP8 + W8A8
    /// `out_proj` GEMM (`gdn_chunk_tc_f16_conv_mx[_capn]`), eliminating the
    /// `[T, value_dim]` BF16 `gdn_out` roundtrip and `gated_rms_norm_prefill_warp_sigmoid_mx`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_gdn_chunk_tc_fast_conv_mx_out_proj(
        &self,
        h_state: DevicePtr,
        conv_state: DevicePtr,
        raw_qkvz: DevicePtr,
        qkvz_stride: usize,
        gate_beta: DevicePtr,
        out_proj_buf: DevicePtr,
        num_tokens: usize,
        eps: f32,
        midcap_idx: Option<usize>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let c = ctx.config;
        let (nk, nv, vd) = (
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_value_head_dim,
        );
        let value_dim = nv * vd;
        if self.gdn_chunk_tc_fast_k[5].0 == 0
            || self.gdn_chunk_tc_fast_k[6].0 == 0
            || c.output_gate_type != "sigmoid"
            || vd != 128
            || num_tokens == 0
            || !value_dim.is_multiple_of(32)
            || crate::layers::glm_sp::current().is_some()
            || crate::layers::ple::dump::tapping()
            || std::env::var_os("ATLAS_GDN_DUMP").is_some()
            || crate::det_trace::on()
        {
            return Ok(false);
        }
        let Some(mx8) = self.mx8.as_ref() else {
            return Ok(false);
        };
        let Some(out_op) = mx8.w8a8.as_ref().and_then(|w| w.find(&mx8.out)) else {
            return Ok(false);
        };
        let Ok(act) = ops::mx_act_scratch(ctx.buffers, num_tokens, value_dim) else {
            return Ok(false);
        };
        let caps = self
            .chunk_tc_caps(ctx, midcap_idx, num_tokens)
            .ok_or_else(|| anyhow::anyhow!("gdn_chunk_tc_fast_mx: checkpoint not capturable"))?;
        let words = if caps.is_empty() {
            None
        } else {
            Some(
                crate::layers::qwen4exp_ckpt::capn_words(&caps).ok_or_else(|| {
                    anyhow::anyhow!("gdn_chunk_tc_fast_mx capture: {} points", caps.len())
                })?,
            )
        };
        let conv_dim = (nk * c.linear_key_head_dim * 2 + value_dim) as u32;
        let inner_pad = ops::mx_lt_inner_pad(value_dim) as u32;
        if ctx.stats.once("log:gdn_chunk_tc_fast_conv_mx") {
            tracing::info!(
                "GDN prefill: fused conv1d + BF16 TC scan + gated-RMSNorm->MXFP8 ACTIVE ({FAST_MODULE})"
            );
        }
        let kernel = self.gdn_chunk_tc_fast_k[if words.is_some() { 6 } else { 5 }];
        let launch = KernelLaunch::new(ctx.gpu, kernel)
            .grid([nv as u32, 1, 1])
            .block([512, 1, 1])
            .shared_mem(FAST_SMEM)
            .arg_ptr(h_state)
            .arg_ptr(raw_qkvz)
            .arg_ptr(conv_state)
            .arg_ptr(self.ssm.conv1d.weight)
            .arg_ptr(gate_beta)
            .arg_ptr(gate_beta.offset(nv * 4))
            .arg_ptr(self.ssm.norm.weight)
            .arg_ptr(act.q)
            .arg_ptr(act.sf)
            .arg_u32(num_tokens as u32)
            .arg_u32(nk as u32)
            .arg_u32(nv as u32)
            .arg_u32(qkvz_stride as u32)
            .arg_u32((nv * 2) as u32)
            .arg_f32(eps)
            .arg_u32(inner_pad);
        match words {
            Some(w) => {
                launch.arg_words(&w).launch(stream)?;
                crate::layers::qwen4exp_ckpt::h_captured();
            }
            None => launch.launch(stream)?,
        }
        let snap_k = self.gdn_chunk_tc_fast_k[4];
        let snap = |dst: DevicePtr, target_len: usize| -> Result<()> {
            KernelLaunch::new(ctx.gpu, snap_k)
                .grid([conv_dim.div_ceil(256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(dst)
                .arg_ptr(conv_state)
                .arg_ptr(raw_qkvz)
                .arg_u32(conv_dim)
                .arg_u32(target_len as u32)
                .arg_u32(qkvz_stride as u32)
                .launch(stream)
        };
        if let (Some(cap), Some(idx)) = (ctx.midchunk_capture.as_ref(), midcap_idx) {
            for (cl, (_, conv_dst)) in cap.points(idx, num_tokens) {
                snap(conv_dst, cl)?;
            }
        }
        snap(conv_state, num_tokens)?;
        out_op.gemm(act, out_proj_buf, num_tokens, stream)?;
        self.ssm_tp_all_reduce(out_proj_buf, num_tokens, ctx, stream)?;
        Ok(true)
    }

    /// Single-stream `gdn_chunk_tc` entry for `trait_prefill_block.rs`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdn_chunk_tc_single(
        &self,
        h_state: DevicePtr,
        qkv: DevicePtr,
        gate_beta: DevicePtr,
        output: DevicePtr,
        num_tokens: usize,
        midcap_idx: Option<usize>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let caps = self
            .chunk_tc_caps(ctx, midcap_idx, num_tokens)
            .ok_or_else(|| anyhow::anyhow!("gdn_chunk_tc: checkpoint not capturable"))?;
        let gdn_bufs = crate::layer::GdnPrefillBuffers {
            qkv,
            gate_beta,
            output,
            z: DevicePtr::NULL,
            z_stride: 0,
            total_len: num_tokens,
        };
        let scan = ChunkTcScan {
            h_state,
            h_state_is_table: false,
            batch: 1,
            seq_len: num_tokens as u32,
            cu_seqlens: None,
            h_init: DevicePtr::NULL,
        };
        self.try_gdn_chunk_tc_caps(&gdn_bufs, scan, &caps, ctx, stream)?;
        Ok(())
    }

    /// conv1d + SiLU for `batch` streams in one launch (score pass): stream b
    /// over rows `[cu[b], cu[b + 1])` of the projection rows from pass row
    /// `row0` into `gdn_bufs.qkv`, its window read from the conv state in the
    /// device table `inits` and written to the one in `states` (a branch reads
    /// its head's, no copy). `Ok(false)`: the kernel is not loaded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_conv1d_varlen(
        &self,
        [states, inits]: [DevicePtr; 2],
        row0: usize,
        gdn_bufs: &GdnPrefillBuffers,
        batch: u32,
        cu_seqlens: DevicePtr,
        max_len: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if self.gdn_chunk_tc_k[1].0 == 0 || !self.gdn_chunk_tc_serves(ctx) {
            return Ok(false);
        }
        let c = ctx.config;
        let conv_dim = c.linear_num_key_heads * c.linear_key_head_dim * 2
            + c.linear_num_value_heads * c.linear_value_head_dim;
        let qkvz = c.ssm_qkvz_size();
        KernelLaunch::new(ctx.gpu, self.gdn_chunk_tc_k[1])
            .grid([(conv_dim as u32).div_ceil(32), max_len.div_ceil(64), batch])
            .block([32, 8, 1])
            .arg_ptr(states)
            .arg_ptr(inits)
            .arg_ptr(ctx.buffers.ssm_deinterleaved().offset(row0 * qkvz * 2))
            .arg_ptr(self.ssm.conv1d.weight)
            .arg_ptr(DevicePtr::NULL) // no bias, as conv1d_update_prefill
            .arg_ptr(gdn_bufs.qkv)
            .arg_ptr(cu_seqlens)
            .arg_u32(conv_dim as u32)
            .arg_u32(c.linear_conv_kernel_dim as u32)
            .arg_u32(qkvz as u32)
            .arg_u32(conv_dim as u32)
            .arg_u32(batch)
            .launch(stream)?;
        Ok(true)
    }
}
