// SPDX-License-Identifier: AGPL-3.0-only

//! Launchers for the Inkling 2 kernels in `kernels/gb10/inkling-2-mini/nvfp4/`.
//! Each takes a plain argument struct (device pointers, dimensions) so call
//! sites read as data, and checks the limits the kernels compile in.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

pub(crate) use super::attn_ops::*;
pub(crate) use super::cascade_ops::*;
pub(crate) use super::conv_ops::*;
pub(crate) use super::gate_ops::*;
pub(crate) use super::moe_ops::*;

/// Compile-time limits of the kernels (keep in step with the `.cu` files).
pub(crate) const MAX_REL_EXTENT: usize = 1024;
pub(crate) const MAX_D_REL: usize = 32;
pub(crate) const MAX_CONV_K: usize = 4;
pub(crate) const MAX_BLOCK_STATES: usize = 9;
pub(crate) const MAX_RES_QUERIES: usize = 4;
pub(crate) const MAX_HEAD_DIM: usize = 128;
pub(crate) const MAX_GATE_RANK: usize = 64;

/// Every Inkling kernel handle, resolved once at load.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Inkling2Kernels {
    pub decode_attn: KernelHandle,
    pub decode_attn_mr: [KernelHandle; 7],
    pub decode_attn_combine: KernelHandle,
    pub prefill_attn: KernelHandle,
    pub rel_bias_table: KernelHandle,
    pub flash_prefill: KernelHandle,
    pub flash_prefix: KernelHandle,
    pub flash_decode: KernelHandle,
    pub flash_decode_m32: KernelHandle,
    pub sconv: KernelHandle,
    pub sconv_state: KernelHandle,
    pub sconv_rewind: KernelHandle,
    pub kv_conv_norm_cache: KernelHandle,
    pub sconv_strip: KernelHandle,
    pub moe_reduce_sconv: KernelHandle,
    pub journal_save_batch: KernelHandle,
    pub journal_inputs_batch: KernelHandle,
    pub rollback_batch: KernelHandle,
    pub block_res_sums: KernelHandle,
    pub block_res_out: KernelHandle,
    pub block_res_row: KernelHandle,
    pub block_res_row_q1: KernelHandle,
    pub head_norm: KernelHandle,
    pub msg_gate_z: KernelHandle,
    pub msg_gate_out: KernelHandle,
    pub msg_gate_fused: KernelHandle,
    pub msg_gate_norm_r16: KernelHandle,
    pub msg_gate_norm_r32: KernelHandle,
    pub msg_gate_norm_r16_smem: KernelHandle,
    pub moe_gate_up_nvfp4: KernelHandle,
    pub moe_gate_up_mxfp8: KernelHandle,
    pub moe_down_nvfp4: KernelHandle,
    pub moe_down_mxfp8: KernelHandle,
    /// decode batches: per-expert GEMVs over the rows' sorted expert slots
    pub moe_grouped_gate_up_nvfp4: KernelHandle,
    pub moe_grouped_gate_up_mxfp8: KernelHandle,
    pub moe_grouped_down_nvfp4: KernelHandle,
    pub moe_grouped_down_mxfp8: KernelHandle,
    pub moe_combine: KernelHandle,
    /// prefill: Atlas's sort, grouped GEMMs (NVFP4 pointer table, BF16) and
    /// weighted unpermute, around this target's softcapped SwiGLU
    pub moe_sort: KernelHandle,
    pub moe_unpermute: KernelHandle,
    pub moe_gemm_w4a4: KernelHandle,
    pub moe_gemm_w8a8: KernelHandle,
    pub moe_tiles: KernelHandle,
    pub moe_fused_gate_up_fp4_bm256: KernelHandle,
    pub moe_gemm_w4a4_bm256: KernelHandle,
    pub quant_fp4_swizzled: KernelHandle,
    pub dense_gemm_w4a16: KernelHandle,
    pub dense_gemm_w4a4: KernelHandle,
    pub small_bf16_gemm_f32: KernelHandle,
    pub small_bf16_gemm_3: KernelHandle,
    pub quant_fp4: KernelHandle,
    pub quant_fp4_fast: KernelHandle,
    /// the experts' gate_up GEMMs with the SwiGLU quantized in their epilogues
    pub moe_fused_gate_up_fp4: KernelHandle,
    pub quant_mxfp8: KernelHandle,
    pub moe_fused_gate_up_mx8: KernelHandle,
    /// AMD (strix-hip) only, from kernels/strix-hip/inkling-2-mini/nvfp4/inkling2_moe_gemm.cu:
    /// the BF16-row grouped expert GEMMs and the softcapped SwiGLU between them, which prefill
    /// takes there instead of the gb10 block-scaled W4A4 / W8A8 path (NULL elsewhere)
    pub moe_gemm_nvfp4: KernelHandle,
    pub moe_gemm_mxfp8: KernelHandle,
    pub softcap_swiglu: KernelHandle,
}

/// A strix-hip-only kernel of this target's `inkling2_moe_gemm` module; NULL on other targets.
fn amd_kernel(gpu: &dyn GpuBackend, name: &str) -> Result<KernelHandle> {
    if cfg!(atlas_scale) {
        gpu.kernel("inkling2_moe_gemm", name)
    } else {
        Ok(KernelHandle(0))
    }
}

impl Inkling2Kernels {
    pub(crate) fn resolve(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            decode_attn: gpu.kernel("inkling2_decode_attn", "inkling2_decode_attn")?,
            decode_attn_mr: [
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr2"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr3"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr4"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr5"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr6"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr7"),
                crate::layers::try_kernel(gpu, "inkling2_decode_attn", "inkling2_decode_attn_mr8"),
            ],
            decode_attn_combine: gpu
                .kernel("inkling2_decode_attn", "inkling2_decode_attn_combine")?,
            prefill_attn: gpu.kernel("inkling2_prefill_attn", "inkling2_prefill_attn")?,
            rel_bias_table: gpu.kernel("inkling2_prefill_attn", "inkling2_rel_bias_table")?,
            flash_prefill: gpu.kernel("inkling2_flash_prefill", "inkling2_flash_prefill")?,
            flash_prefix: crate::layers::try_kernel(
                gpu,
                "inkling2_flash_prefill",
                "inkling2_flash_prefix",
            ),
            flash_decode: crate::layers::try_kernel(
                gpu,
                "inkling2_flash_prefill",
                "inkling2_flash_decode",
            ),
            flash_decode_m32: crate::layers::try_kernel(
                gpu,
                "inkling2_flash_prefill",
                "inkling2_flash_decode_m32",
            ),
            sconv: gpu.kernel("inkling2_sconv", "inkling2_sconv")?,
            sconv_state: gpu.kernel("inkling2_sconv", "inkling2_sconv_state")?,
            sconv_rewind: gpu.kernel("inkling2_sconv", "inkling2_sconv_rewind")?,
            kv_conv_norm_cache: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_kv_conv_norm_cache",
            ),
            sconv_strip: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_sconv_strip",
            ),
            moe_reduce_sconv: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_moe_reduce_sconv",
            ),
            journal_save_batch: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_journal_save_batch",
            ),
            journal_inputs_batch: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_journal_inputs_batch",
            ),
            rollback_batch: crate::layers::try_kernel(
                gpu,
                "inkling2_sconv",
                "inkling2_rollback_batch",
            ),
            block_res_sums: gpu.kernel("inkling2_block_res", "inkling2_block_res_sums")?,
            block_res_out: gpu.kernel("inkling2_block_res", "inkling2_block_res_out")?,
            block_res_row: gpu.kernel("inkling2_block_res", "inkling2_block_res_row")?,
            block_res_row_q1: crate::layers::try_kernel(
                gpu,
                "inkling2_block_res",
                "inkling2_block_res_row_q1",
            ),
            head_norm: gpu.kernel("inkling2_head_ops", "inkling2_head_norm")?,
            msg_gate_z: gpu.kernel("inkling2_head_ops", "inkling2_msg_gate_z")?,
            msg_gate_out: gpu.kernel("inkling2_head_ops", "inkling2_msg_gate_out")?,
            msg_gate_fused: gpu.kernel("inkling2_head_ops", "inkling2_msg_gate_fused")?,
            msg_gate_norm_r16: crate::layers::try_kernel(
                gpu,
                "inkling2_head_ops",
                "inkling2_msg_gate_norm_r16",
            ),
            msg_gate_norm_r32: crate::layers::try_kernel(
                gpu,
                "inkling2_head_ops",
                "inkling2_msg_gate_norm_r32",
            ),
            msg_gate_norm_r16_smem: crate::layers::try_kernel(
                gpu,
                "inkling2_head_ops",
                "inkling2_msg_gate_norm_r16_smem",
            ),
            moe_gate_up_nvfp4: gpu.kernel("inkling2_moe_decode", "inkling2_moe_gate_up_nvfp4")?,
            moe_gate_up_mxfp8: gpu.kernel("inkling2_moe_decode", "inkling2_moe_gate_up_mxfp8")?,
            moe_down_nvfp4: gpu.kernel("inkling2_moe_decode", "inkling2_moe_down_nvfp4")?,
            moe_down_mxfp8: gpu.kernel("inkling2_moe_decode", "inkling2_moe_down_mxfp8")?,
            moe_grouped_gate_up_nvfp4: gpu
                .kernel("inkling2_moe_decode", "inkling2_moe_grouped_gate_up_nvfp4")?,
            moe_grouped_gate_up_mxfp8: gpu
                .kernel("inkling2_moe_decode", "inkling2_moe_grouped_gate_up_mxfp8")?,
            moe_grouped_down_nvfp4: gpu
                .kernel("inkling2_moe_decode", "inkling2_moe_grouped_down_nvfp4")?,
            moe_grouped_down_mxfp8: gpu
                .kernel("inkling2_moe_decode", "inkling2_moe_grouped_down_mxfp8")?,
            moe_combine: gpu.kernel("inkling2_moe_decode", "inkling2_moe_combine")?,
            moe_sort: gpu.kernel("moe", "moe_sort_by_expert")?,
            moe_unpermute: gpu.kernel("moe", "moe_unpermute_reduce_indexed")?,
            moe_gemm_w4a4: gpu.kernel("inkling2_moe_gemm", "inkling2_moe_gemm_w4a4")?,
            moe_gemm_w8a8: gpu.kernel("inkling2_moe_gemm", "inkling2_moe_gemm_w8a8")?,
            moe_tiles: gpu.kernel("inkling2_moe_gemm", "inkling2_moe_tiles")?,
            moe_fused_gate_up_fp4_bm256: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_bm256",
                "inkling2_moe_fused_gate_up_fp4_bm256",
            ),
            moe_gemm_w4a4_bm256: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_bm256",
                "inkling2_moe_gemm_w4a4_bm256",
            ),
            quant_fp4_swizzled: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_bm256",
                "inkling2_quant_fp4_swizzled",
            ),
            dense_gemm_w4a16: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_gemm",
                "inkling2_dense_gemm_w4a16",
            ),
            dense_gemm_w4a4: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_gemm",
                "inkling2_dense_gemm_w4a4",
            ),
            small_bf16_gemm_f32: crate::layers::try_kernel(
                gpu,
                "inkling2_proj_gemv",
                "inkling2_small_bf16_gemm_f32",
            ),
            small_bf16_gemm_3: crate::layers::try_kernel(
                gpu,
                "inkling2_proj_gemv",
                "inkling2_small_bf16_gemm_3",
            ),
            quant_fp4: gpu.kernel("inkling2_moe_prefill", "inkling2_quant_fp4")?,
            quant_fp4_fast: crate::layers::try_kernel(
                gpu,
                "inkling2_moe_prefill",
                "inkling2_quant_fp4_fast",
            ),
            moe_fused_gate_up_fp4: gpu.kernel("inkling2_moe_prefill", "inkling2_moe_fused_gate_up_fp4")?,
            quant_mxfp8: gpu.kernel("inkling2_moe_prefill", "inkling2_quant_mxfp8")?,
            moe_fused_gate_up_mx8: gpu.kernel("inkling2_moe_prefill", "inkling2_moe_fused_gate_up_mx8")?,
            moe_gemm_nvfp4: amd_kernel(gpu, "inkling2_moe_gemm_nvfp4")?,
            moe_gemm_mxfp8: amd_kernel(gpu, "inkling2_moe_gemm_mxfp8")?,
            softcap_swiglu: amd_kernel(gpu, "inkling2_softcap_swiglu")?,
        })
    }
}

pub(super) fn u32_of(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| anyhow::anyhow!("inkling2 {what} {v} does not fit u32"))
}

/// Verify rollback of one sequence's conv state (already restored to its
/// pre-verify value): roll it forward over the first `rows` journaled inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sconv_rewind(
    gpu: &dyn GpuBackend,
    kernels: &Inkling2Kernels,
    inputs: DevicePtr,
    state: DevicePtr,
    channels: usize,
    k: usize,
    rows: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.sconv_rewind)
        .grid([u32_of(channels.div_ceil(256), "channels")?, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(inputs)
        .arg_ptr(state)
        .arg_u32(u32_of(channels, "channels")?)
        .arg_u32(u32_of(k, "k")?)
        .arg_u32(u32_of(rows, "rows")?)
        .launch(stream)
}

/// Block attention residual: `nq` fp32 outputs `[nq, rows, hidden]`.
pub(crate) struct BlockRes {
    pub blocks: DevicePtr,
    /// exactly one of the two partial pointers is non-NULL
    pub partial_f32: DevicePtr,
    pub partial_bf16: DevicePtr,
    pub queries: DevicePtr,
    pub out: DevicePtr,
    pub rows: usize,
    pub hidden: usize,
    pub num_blocks: usize,
    /// elements between rows of one block
    pub row_stride: usize,
    /// elements between blocks
    pub block_stride: usize,
    pub num_queries: usize,
    /// per-row chunk sums scratch, [`block_res_sums_per_row`] fp32 each
    pub sums: DevicePtr,
    /// `[queries, rows]` fp32 for each output's sum of squares (a message
    /// gate's rms), or NULL
    pub sq: DevicePtr,
    /// Each output RMS-normed into BF16 as well (`out` may then be NULL)
    pub norm: Option<ResNorm>,
    /// `[rows, 4, 9]` fp32 for the row's mix weights (a fused message gate
    /// rebuilds the outputs from them; `out` may then be NULL), or NULL
    pub p_out: DevicePtr,
    /// `[nq, rows, hidden]` BF16 outputs for `inkling2_msg_gate_norm_*`, or NULL
    pub out_bf16: DevicePtr,
    pub eps: f32,
}

/// The RMSNorm a block residual's outputs feed (`inkling2_rmsnorm`'s
/// formula): output `q` normed by `w[q]` into `y + q * rows * hidden`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResNorm {
    pub w: [DevicePtr; 3],
    pub y: DevicePtr,
    pub eps: f32,
}

pub(crate) fn block_res(
    gpu: &dyn GpuBackend,
    kernels: &Inkling2Kernels,
    a: &BlockRes,
    stream: u64,
) -> Result<()> {
    ensure!(
        a.num_blocks < MAX_BLOCK_STATES && (1..=MAX_RES_QUERIES).contains(&a.num_queries),
        "inkling2 block residual: {} blocks / {} queries over the kernel limits",
        a.num_blocks,
        a.num_queries
    );
    ensure!(
        a.partial_f32.is_null() != a.partial_bf16.is_null(),
        "inkling2 block residual needs exactly one partial"
    );
    if a.rows > RES_ROW_CTA_MIN_ROWS
        || !a.sq.is_null()
        || a.norm.is_some()
        || !a.p_out.is_null()
        || !a.out_bf16.is_null()
    {
        // prefill rows (and any whose sums of squares a gate or a norm reads: they
        // need a row in one CTA): both passes in one CTA a row, 8 channels a thread
        ensure!(
            a.hidden.is_multiple_of(256) && a.hidden / 8 <= 512,
            "inkling2 block residual rows: hidden {} not 256-aligned",
            a.hidden
        );
        ensure!(
            a.norm.is_none() || a.num_queries <= 3,
            "inkling2 block residual: a norm for each of {} outputs",
            a.num_queries
        );
        let n = a.norm.unwrap_or(ResNorm {
            w: [DevicePtr::NULL; 3],
            y: DevicePtr::NULL,
            eps: 0.0,
        });
        let br_kernel = if a.num_queries == 1 && kernels.block_res_row_q1.0 != 0 {
            kernels.block_res_row_q1
        } else {
            kernels.block_res_row
        };
        return KernelLaunch::new(gpu, br_kernel)
            .grid([u32_of(a.rows, "rows")?, 1, 1])
            .block([u32_of(a.hidden / 8, "hidden")?, 1, 1])
            .arg_ptr(a.blocks)
            .arg_ptr(a.partial_f32)
            .arg_ptr(a.partial_bf16)
            .arg_ptr(a.queries)
            .arg_ptr(a.out)
            .arg_u32(u32_of(a.rows, "rows")?)
            .arg_u32(u32_of(a.hidden, "hidden")?)
            .arg_u32(u32_of(a.num_blocks, "blocks")?)
            .arg_u32(u32_of(a.row_stride, "row stride")?)
            .arg_u64(a.block_stride as u64)
            .arg_u32(u32_of(a.num_queries, "queries")?)
            .arg_f32(a.eps)
            .arg_ptr(a.sq)
            .arg_ptr(n.w[0])
            .arg_ptr(n.w[1])
            .arg_ptr(n.w[2])
            .arg_ptr(n.y)
            .arg_f32(n.eps)
            .arg_ptr(a.p_out)
            .arg_ptr(a.out_bf16)
            .launch(stream);
    }
    ensure!(!a.out.is_null(), "inkling2 block residual: decode rows need the fp32 output");
    // decode rows spread their channels over the GPU
    let chunks = a.hidden.div_ceil(RES_CHUNK);
    let grid = [u32_of(chunks, "chunks")?, u32_of(a.rows, "rows")?, 1];
    KernelLaunch::new(gpu, kernels.block_res_sums)
        .grid(grid)
        .block([RES_CHUNK as u32, 1, 1])
        .arg_ptr(a.blocks)
        .arg_ptr(a.partial_f32)
        .arg_ptr(a.partial_bf16)
        .arg_ptr(a.queries)
        .arg_ptr(a.sums)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(u32_of(a.num_blocks, "blocks")?)
        .arg_u32(u32_of(a.row_stride, "row stride")?)
        .arg_u64(a.block_stride as u64)
        .arg_u32(u32_of(a.num_queries, "queries")?)
        .launch(stream)?;
    KernelLaunch::new(gpu, kernels.block_res_out)
        .grid(grid)
        .block([RES_CHUNK as u32, 1, 1])
        .arg_ptr(a.blocks)
        .arg_ptr(a.partial_f32)
        .arg_ptr(a.partial_bf16)
        .arg_ptr(a.sums)
        .arg_ptr(a.out)
        .arg_u32(u32_of(a.rows, "rows")?)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(u32_of(a.num_blocks, "blocks")?)
        .arg_u32(u32_of(a.row_stride, "row stride")?)
        .arg_u64(a.block_stride as u64)
        .arg_u32(u32_of(a.num_queries, "queries")?)
        .arg_f32(a.eps)
        .launch(stream)
}

/// Channels per block-residual CTA (the kernels' INK_THREADS).
const RES_CHUNK: usize = 256;
/// Rows above which each row takes one block-residual CTA.
const RES_ROW_CTA_MIN_ROWS: usize = 64;

/// fp32 elements of `inkling2_block_res_sums` output per row: per hidden chunk,
/// per state (blocks + partial), the sum of squares and each query's dot.
pub(crate) fn block_res_sums_per_row(hidden: usize) -> usize {
    hidden.div_ceil(RES_CHUNK) * MAX_BLOCK_STATES * (1 + MAX_RES_QUERIES)
}
