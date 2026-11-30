// SPDX-License-Identifier: AGPL-3.0-only

//! Inkling 2 short-convolution and fused prefill launchers (`inkling2_sconv.cu`),
//! split out of `ops.rs`.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::ops::{Inkling2Kernels, MAX_CONV_K, u32_of};

const STRIP_ROWS: usize = 32;

/// Short convolution over flat rows, then the state roll.
pub(crate) struct ShortConv {
    pub x: DevicePtr,
    pub out: ConvOut,
    /// `[num_seqs]` device pointers, one state base per sequence
    pub states: DevicePtr,
    /// fp32 elements from a base to this conv's `[channels, k - 1]` state
    pub state_offset: usize,
    /// sequence `s` owns rows `s * rows_per_seq ..`
    pub rows_per_seq: usize,
    /// static `[C, k]`, or dynamic static taps `[k, C]`
    pub weight: DevicePtr,
    /// dynamic per-token taps `[rows, dyn_stride]`; NULL for a static conv
    pub dyn_taps: DevicePtr,
    pub rows: usize,
    pub num_seqs: usize,
    pub channels: usize,
    pub k: usize,
    pub x_stride: usize,
    pub out_stride: usize,
    pub dyn_stride: usize,
    pub head_dim: usize,
}

/// Where a short conv's BF16 output `y` goes: as is, or straight into the
/// residual add that reads it (the post-attention and post-MLP convs, which
/// had their own elementwise kernels: same roundings and adds).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ConvOut {
    Plain(DevicePtr),
    /// `r = (restart ? 0 : x) + y`, fp32
    AddTo {
        x: DevicePtr,
        restart: bool,
        r: DevicePtr,
    },
    /// `out = BF16(r + y)`
    Finish { r: DevicePtr, out: DevicePtr },
}

pub(crate) fn short_conv(
    gpu: &dyn GpuBackend,
    kernels: &Inkling2Kernels,
    a: &ShortConv,
    stream: u64,
) -> Result<()> {
    ensure!(
        (2..=MAX_CONV_K).contains(&a.k),
        "inkling2 conv kernel size {}",
        a.k
    );
    ensure!(a.head_dim > 0, "inkling2 conv head_dim");
    let cblocks = u32_of(a.channels.div_ceil(256), "channels")?;
    let n = DevicePtr::NULL;
    let (out, res_x, res_r, res_f32, res_bf16, restart) = match a.out {
        ConvOut::Plain(y) => (y, n, n, n, n, false),
        ConvOut::AddTo { x, restart, r } => (n, x, n, r, n, restart),
        ConvOut::Finish { r, out } => (n, n, r, n, out, false),
    };
    // Vectorized 8-channel/thread 32-row strip kernel for prefill static k=4 convs.
    // Small verify/decode runs (< 32 rows/seq) stay on `inkling2_sconv` (72+ CTAs vs 1-4 CTAs!).
    if a.dyn_taps.is_null()
        && a.k == 4
        && a.rows_per_seq >= STRIP_ROWS
        && a.channels.is_multiple_of(8)
        && a.channels / 8 <= 512
        && a.x_stride == a.channels
        && a.out_stride == a.channels
        && kernels.sconv_strip.0 != 0
    {
        let roll = a.rows_per_seq <= STRIP_ROWS;
        KernelLaunch::new(gpu, kernels.sconv_strip)
            .grid([
                u32_of(a.rows_per_seq.div_ceil(STRIP_ROWS), "strip rows")?,
                u32_of(a.num_seqs, "seqs")?,
                1,
            ])
            .block([u32_of(a.channels / 8, "strip threads")?, 1, 1])
            .arg_ptr(a.x)
            .arg_ptr(out)
            .arg_ptr(a.states)
            .arg_u32(u32_of(a.state_offset, "state offset")?)
            .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
            .arg_ptr(a.weight)
            .arg_u32(u32_of(a.num_seqs, "seqs")?)
            .arg_u32(u32_of(a.channels, "channels")?)
            .arg_u32(u32::from(roll))
            .arg_ptr(res_x)
            .arg_ptr(res_r)
            .arg_ptr(res_f32)
            .arg_ptr(res_bf16)
            .arg_u32(u32::from(restart))
            .launch(stream)?;
        if roll {
            return Ok(());
        }
        return sconv_state(gpu, kernels, a, cblocks, stream);
    }
    // decode rows: the conv kernel rolls its own state (one row a sequence)
    let roll = a.rows_per_seq == 1;
    KernelLaunch::new(gpu, kernels.sconv)
        .grid([cblocks, u32_of(a.rows, "rows")?, 1])
        .block([256, 1, 1])
        .arg_ptr(a.x)
        .arg_ptr(out)
        .arg_ptr(a.states)
        .arg_u32(u32_of(a.state_offset, "state offset")?)
        .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
        .arg_ptr(a.weight)
        .arg_ptr(a.dyn_taps)
        .arg_u32(u32_of(a.rows, "rows")?)
        .arg_u32(u32_of(a.channels, "channels")?)
        .arg_u32(u32_of(a.k, "k")?)
        .arg_u32(u32_of(a.x_stride, "x stride")?)
        .arg_u32(u32_of(a.out_stride, "out stride")?)
        .arg_u32(u32_of(a.dyn_stride, "dyn stride")?)
        .arg_u32(u32_of(a.head_dim, "head dim")?)
        .arg_u32(u32::from(roll))
        .arg_ptr(res_x)
        .arg_ptr(res_r)
        .arg_ptr(res_f32)
        .arg_ptr(res_bf16)
        .arg_u32(u32::from(restart))
        .launch(stream)?;
    if roll {
        return Ok(());
    }
    sconv_state(gpu, kernels, a, cblocks, stream)
}

fn sconv_state(
    gpu: &dyn GpuBackend,
    kernels: &Inkling2Kernels,
    a: &ShortConv,
    cblocks: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.sconv_state)
        .grid([cblocks, u32_of(a.num_seqs, "seqs")?, 1])
        .block([256, 1, 1])
        .arg_ptr(a.x)
        .arg_ptr(a.states)
        .arg_u32(u32_of(a.state_offset, "state offset")?)
        .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
        .arg_u32(u32_of(a.num_seqs, "seqs")?)
        .arg_u32(u32_of(a.channels, "channels")?)
        .arg_u32(u32_of(a.k, "k")?)
        .arg_u32(u32_of(a.x_stride, "x stride")?)
        .launch(stream)
}

/// Fused K+V conv (k=4, static/dynamic) + K L2-clip + V RMSNorm + paged BF16 KV cache write.
pub(crate) struct KvConvNormCache {
    pub k_lin: DevicePtr,
    pub v_lin: DevicePtr,
    pub states: DevicePtr,
    pub k_state_off: usize,
    pub v_state_off: usize,
    pub kw: DevicePtr,
    pub vw: DevicePtr,
    pub dyn_k: DevicePtr,
    pub dyn_v: DevicePtr,
    pub k_pool: DevicePtr,
    pub v_pool: DevicePtr,
    pub slots: DevicePtr,
    pub rows_per_seq: usize,
    pub num_seqs: usize,
    pub dyn_stride: usize,
    pub block_size: usize,
    pub kv_write_start: usize,
    pub qk_clip: f32,
    pub eps: f32,
}

pub(crate) fn kv_conv_norm_cache(
    gpu: &dyn GpuBackend,
    k: &Inkling2Kernels,
    a: &KvConvNormCache,
    stream: u64,
) -> Result<()> {
    let roll = a.rows_per_seq <= STRIP_ROWS;
    KernelLaunch::new(gpu, k.kv_conv_norm_cache)
        .grid([
            u32_of(a.rows_per_seq.div_ceil(STRIP_ROWS), "kv strip rows")?,
            u32_of(a.num_seqs, "seqs")?,
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(a.k_lin)
        .arg_ptr(a.v_lin)
        .arg_ptr(a.states)
        .arg_u32(u32_of(a.k_state_off, "k state off")?)
        .arg_u32(u32_of(a.v_state_off, "v state off")?)
        .arg_ptr(a.kw)
        .arg_ptr(a.vw)
        .arg_ptr(a.dyn_k)
        .arg_ptr(a.dyn_v)
        .arg_ptr(a.k_pool)
        .arg_ptr(a.v_pool)
        .arg_ptr(a.slots)
        .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
        .arg_u32(u32_of(a.num_seqs, "seqs")?)
        .arg_u32(u32_of(a.dyn_stride, "dyn stride")?)
        .arg_u32(u32_of(a.block_size, "block size")?)
        .arg_u32(u32_of(a.kv_write_start, "kv write start")?)
        .arg_u32(u32::from(roll))
        .arg_f32(a.qk_clip)
        .arg_f32(a.eps)
        .launch(stream)?;
    if roll {
        return Ok(());
    }
    let kv_dim = 1024usize;
    let cblocks = (kv_dim as u32).div_ceil(256);
    for (x, off) in [(a.k_lin, a.k_state_off), (a.v_lin, a.v_state_off)] {
        KernelLaunch::new(gpu, k.sconv_state)
            .grid([cblocks, u32_of(a.num_seqs, "seqs")?, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(a.states)
            .arg_u32(u32_of(off, "state offset")?)
            .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
            .arg_u32(u32_of(a.num_seqs, "seqs")?)
            .arg_u32(kv_dim as u32)
            .arg_u32(4)
            .arg_u32(kv_dim as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// Fused MoE weighted unpermute-reduce + post-MLP static short conv (k=4) + Finish residual add.
pub(crate) struct MoeReduceSconv {
    pub expert_out: DevicePtr,
    pub to_perm: DevicePtr,
    pub topk_weights: DevicePtr,
    pub states: DevicePtr,
    pub state_off: usize,
    pub weight: DevicePtr,
    pub res_r: DevicePtr,
    pub out_bf16: DevicePtr,
    pub moe_out_tail: DevicePtr,
    pub rows_per_seq: usize,
    pub num_seqs: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub cap_local: usize,
}

/// Capture one short conv's state at local row `cap_local` (`>= 3`) into a
/// single-sequence staging state table (`inkling2_sconv_state`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_sconv_state(
    gpu: &dyn GpuBackend,
    k: &Inkling2Kernels,
    x: DevicePtr,
    cap_states: DevicePtr,
    state_off: usize,
    cap_local: usize,
    channels: usize,
    conv_k: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, k.sconv_state)
        .grid([u32_of(channels.div_ceil(256), "cap channels")?, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(cap_states)
        .arg_u32(u32_of(state_off, "cap state off")?)
        .arg_u32(u32_of(cap_local, "cap local")?)
        .arg_u32(1)
        .arg_u32(u32_of(channels, "cap channels")?)
        .arg_u32(u32_of(conv_k, "cap conv_k")?)
        .arg_u32(u32_of(channels, "cap stride")?)
        .launch(stream)
}

pub(crate) fn moe_reduce_sconv(
    gpu: &dyn GpuBackend,
    k: &Inkling2Kernels,
    a: &MoeReduceSconv,
    stream: u64,
) -> Result<()> {
    const MOE_STRIP: usize = 128;
    ensure!(
        a.hidden.is_multiple_of(8) && a.hidden / 8 <= 512 && a.top_k <= 16,
        "inkling2 moe_reduce_sconv limits"
    );
    let roll = a.rows_per_seq <= MOE_STRIP;
    KernelLaunch::new(gpu, k.moe_reduce_sconv)
        .grid([
            u32_of(a.rows_per_seq.div_ceil(MOE_STRIP), "moe strip rows")?,
            u32_of(a.num_seqs, "seqs")?,
            1,
        ])
        .block([u32_of(a.hidden / 8, "moe strip threads")?, 1, 1])
        .arg_ptr(a.expert_out)
        .arg_ptr(a.to_perm)
        .arg_ptr(a.topk_weights)
        .arg_ptr(a.states)
        .arg_u32(u32_of(a.state_off, "state off")?)
        .arg_ptr(a.weight)
        .arg_ptr(a.res_r)
        .arg_ptr(a.out_bf16)
        .arg_ptr(a.moe_out_tail)
        .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
        .arg_u32(u32_of(a.num_seqs, "seqs")?)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(u32_of(a.top_k, "top_k")?)
        .arg_u32(u32::from(roll))
        .arg_u32(u32_of(a.cap_local, "cap_local")?)
        .launch(stream)?;
    if roll {
        return Ok(());
    }
    KernelLaunch::new(gpu, k.sconv_state)
        .grid([
            u32_of(a.hidden.div_ceil(256), "hidden")?,
            u32_of(a.num_seqs, "seqs")?,
            1,
        ])
        .block([256, 1, 1])
        .arg_ptr(a.moe_out_tail)
        .arg_ptr(a.states)
        .arg_u32(u32_of(a.state_off, "state offset")?)
        .arg_u32(u32_of(a.rows_per_seq, "rows per seq")?)
        .arg_u32(u32_of(a.num_seqs, "seqs")?)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(4)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .launch(stream)
}
