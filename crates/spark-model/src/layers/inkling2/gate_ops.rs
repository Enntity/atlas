// SPDX-License-Identifier: AGPL-3.0-only

//! The visit's loop message gates, split out of `ops.rs`.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::ops::{Inkling2Kernels, MAX_GATE_RANK, MAX_HEAD_DIM, u32_of};
use super::weights::MessageGate;

/// Up to three of a visit's loop message gates over fp32 rows: gate `i` reads
/// `h + i * h_stride`, `m + i * m_stride` (elements) and writes
/// `out + i * out_stride`, which may alias `h`.
pub(crate) struct MsgGate<'a> {
    pub gates: &'a [MessageGate],
    pub h: DevicePtr,
    pub h_stride: usize,
    pub m: DevicePtr,
    pub m_stride: usize,
    pub out: DevicePtr,
    pub out_stride: usize,
    /// The `h` and `m` rows' sums of squares, `[plane, rows]` fp32 with a plane
    /// a `stride / hidden` rows on: their `block_res` wrote them when
    /// [`fused_takes`] the rows (NULL otherwise)
    pub sq_h: DevicePtr,
    pub sq_m: DevicePtr,
    /// gb10's fused gate rebuilds the messages from these instead of reading
    /// `m` (which may then be unwritten)
    pub msg: Option<MsgSources>,
    /// gb10's fused BF16-message gate + in-CTA L2-hot RMSNorm epilogue
    pub norm: Option<MsgNorm>,
    /// `[gates, rows, rank]` fp32 scratch
    pub z: DevicePtr,
    pub rows: usize,
    /// Decode or verify rows: the two decode kernels at any row count, so each
    /// row is the one serial decode computes.
    pub decode_rows: bool,
    pub hidden: usize,
    pub rank: usize,
    pub eps: f32,
}

/// Fused in-CTA RMSNorm for `inkling2_msg_gate_norm_r16` / `_r64` (reads BF16 `m`
/// from `MsgGate::m`, stages BF16 intermediate in `tmp_bf16`, writes `normed`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MsgNorm {
    pub w: [DevicePtr; 3],
    pub tmp_bf16: DevicePtr,
    pub normed: DevicePtr,
    pub eps: f32,
}

const MAX_GATES: usize = 3;
const Z_WARPS: usize = 2;
/// `inkling2_head_ops.cu` INK_Z_ROWS / INK_OUT_ROWS: rows a gate block covers.
const Z_ROWS: u32 = 8;
const OUT_ROWS: u32 = 16;
/// `inkling2_msg_gate_fused`: rows a CTA takes, and the rows from which a
/// launch takes it (its 16-row MMA tiles; decode rows keep the two kernels).
const FUSED_ROWS: usize = 16;

/// A loop message stack and its rows' mix weights: message `q` of a row is
/// `sum_j p[row][q][j] state_j` over the stack's blocks, then the partial
/// (`inkling2_block_res_row`'s own operation order).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MsgSources {
    pub blocks: DevicePtr,
    /// elements between blocks
    pub block_stride: usize,
    pub num_blocks: usize,
    /// BF16 `[rows, hidden]`
    pub partial: DevicePtr,
    /// `[rows, 4, 9]` fp32 (`BlockRes::p_out`)
    pub p: DevicePtr,
    /// the launch's first gate's message
    pub first: usize,
}

/// `inkling2_msg_gate_fused`'s dynamic shared memory on gb10 (INK_FG_SMEM):
/// one gate per CTA — two stages of inputs, four 64x72 weight tiles (D / F+G),
/// z, one gate's mix weights and rms.
const FUSED_SMEM: u32 = (2 * 16 * 72 * 2 + 4 * 64 * 72 * 2 + 16 * 72 * 2 + 16 * 9 * 4 + 16 * 2 * 4) as u32;

/// Whether `rows` take `inkling2_msg_gate_fused`, which reads the rows' sums
/// of squares from their producer (prefill rows: decode and verify rows keep
/// the two decode kernels).
pub(crate) fn fused_takes(rows: usize, decode_rows: bool, rank: usize, hidden: usize) -> bool {
    !decode_rows && rows >= FUSED_ROWS && rank == MAX_GATE_RANK && hidden.is_multiple_of(64)
}

pub(crate) fn msg_gate(
    gpu: &dyn GpuBackend,
    kernels: &Inkling2Kernels,
    a: &MsgGate<'_>,
    stream: u64,
) -> Result<()> {
    let n = a.gates.len();
    ensure!(
        (1..=MAX_GATES).contains(&n),
        "inkling2: {n} message gates in one launch"
    );
    ensure!(
        a.rank <= MAX_GATE_RANK && a.rank.is_multiple_of(8) && a.hidden.is_multiple_of(8),
        "inkling2 loop gate rank {} / hidden {}",
        a.rank,
        a.hidden
    );
    // both kernels read the weights 16 bytes at a time
    ensure!(
        a.gates.iter().all(|g| [g.down, g.forget, g.gain]
            .iter()
            .all(|p| p.0.is_multiple_of(16))),
        "inkling2: message gate weights not 16-byte aligned"
    );
    let pick = |f: fn(&MessageGate) -> DevicePtr, i: usize| f(&a.gates[i.min(n - 1)]);
    let rows = u32_of(a.rows, "rows")?;
    // (on AMD the fused gate is the WMMA port in inkling2_head_ops.cu's AMD branch)
    if fused_takes(a.rows, a.decode_rows, a.rank, a.hidden) {
        ensure!(
            !a.sq_h.is_null() && !a.sq_m.is_null(),
            "inkling2: fused message gate without its rows' sums of squares"
        );
        if !cfg!(atlas_scale)
            && let Some(mn) = a.norm
            && kernels.msg_gate_norm_r16.0 != 0
        {
            static MGN_SMEM_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let mgn_smem_on = *MGN_SMEM_ON
                .get_or_init(|| std::env::var("ATLAS_NO_INKLING2_MGN_SMEM").ok().as_deref() != Some("1"));
            let use_smem = a.rows >= 256
                && a.hidden == 2304
                && kernels.msg_gate_norm_r16_smem.0 != 0
                && mgn_smem_on;
            let r32 = !use_smem && a.rows >= 64 && kernels.msg_gate_norm_r32.0 != 0;
            let fg_rows: usize = if r32 { 32 } else { 16 };
            let smem = if use_smem {
                (16 * a.hidden * 2 + 18_432 + 2_304) as u32
            } else {
                (fg_rows * 144 + 36_864) as u32
            };
            let k = if use_smem {
                kernels.msg_gate_norm_r16_smem
            } else if r32 {
                kernels.msg_gate_norm_r32
            } else {
                kernels.msg_gate_norm_r16
            };
            let m_tiles = rows.div_ceil(fg_rows as u32);
            let grid = if use_smem && a.h_stride != 0 {
                [m_tiles, n as u32, 1]
            } else {
                [n as u32, m_tiles, 1]
            };
            let mut f = KernelLaunch::new(gpu, k)
                .grid(grid)
                .block([256, 1, 1])
                .shared_mem(smem)
                .arg_ptr(a.h)
                .arg_ptr(a.m)
                .arg_ptr(a.sq_h)
                .arg_ptr(a.sq_m);
            for w in [
                |g: &MessageGate| g.down,
                |g: &MessageGate| g.forget,
                |g: &MessageGate| g.gain,
            ] {
                for i in 0..MAX_GATES {
                    f = f.arg_ptr(pick(w, i));
                }
            }
            return f
                .arg_ptr(mn.w[0])
                .arg_ptr(mn.w[1])
                .arg_ptr(mn.w[2])
                .arg_ptr(mn.tmp_bf16)
                .arg_ptr(mn.normed)
                .arg_ptr(a.out)
                .arg_u32(rows)
                .arg_u32(u32_of(a.hidden, "hidden")?)
                .arg_u32(n as u32)
                .arg_u64(a.h_stride as u64)
                .arg_u64(a.m_stride as u64)
                .arg_u64(a.out_stride as u64)
                .arg_f32(a.eps)
                .arg_f32(mn.eps)
                .launch(stream);
        }
        // gb10 rebuilds the messages (`msg`); the AMD WMMA port reads `m`
        let ms = if cfg!(atlas_scale) {
            None
        } else {
            Some(a.msg.context("inkling2: fused message gate without its messages' sources")?)
        };
        let grid_y = if cfg!(atlas_scale) { 1 } else { n as u32 };
        let mut f = KernelLaunch::new(gpu, kernels.msg_gate_fused)
            .grid([rows.div_ceil(FUSED_ROWS as u32), grid_y, 1])
            .block([256, 1, 1])
            .shared_mem(if cfg!(atlas_scale) { 0 } else { FUSED_SMEM })
            .arg_ptr(a.h)
            .arg_ptr(a.m)
            .arg_ptr(a.sq_h)
            .arg_ptr(a.sq_m)
            .arg_ptr(ms.map_or(DevicePtr::NULL, |m| m.blocks))
            .arg_ptr(ms.map_or(DevicePtr::NULL, |m| m.partial))
            .arg_ptr(ms.map_or(DevicePtr::NULL, |m| m.p))
            .arg_u64(ms.map_or(0, |m| m.block_stride as u64))
            .arg_u32(u32_of(ms.map_or(0, |m| m.num_blocks), "message blocks")?)
            .arg_u32(u32_of(ms.map_or(0, |m| m.first), "first message")?);
        for w in [
            |g: &MessageGate| g.down,
            |g: &MessageGate| g.forget,
            |g: &MessageGate| g.gain,
        ] {
            for i in 0..MAX_GATES {
                f = f.arg_ptr(pick(w, i));
            }
        }
        return f
            .arg_ptr(a.out)
            .arg_u32(rows)
            .arg_u32(u32_of(a.hidden, "hidden")?)
            .arg_u32(n as u32)
            .arg_u64(a.h_stride as u64)
            .arg_u64(a.m_stride as u64)
            .arg_u64(a.out_stride as u64)
            .arg_f32(a.eps)
            .launch(stream);
    }
    let mut z = KernelLaunch::new(gpu, kernels.msg_gate_z)
        .grid([
            u32_of(a.rank.div_ceil(Z_WARPS), "rank")?,
            rows.div_ceil(Z_ROWS),
            n as u32,
        ])
        .block([(32 * Z_WARPS) as u32, 1, 1])
        .arg_ptr(a.h)
        .arg_ptr(a.m);
    for i in 0..MAX_GATES {
        z = z.arg_ptr(pick(|g| g.down, i));
    }
    z.arg_ptr(a.z)
        .arg_u32(rows)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(u32_of(a.rank, "rank")?)
        .arg_u64(a.h_stride as u64)
        .arg_u64(a.m_stride as u64)
        .arg_f32(a.eps)
        .launch(stream)?;
    let mut out = KernelLaunch::new(gpu, kernels.msg_gate_out)
        .grid([
            u32_of(a.hidden.div_ceil(32), "hidden")?,
            rows.div_ceil(OUT_ROWS),
            1,
        ])
        .block([256, 1, 1])
        .arg_ptr(a.h)
        .arg_ptr(a.m);
    for i in 0..MAX_GATES {
        out = out.arg_ptr(pick(|g| g.forget, i));
    }
    for i in 0..MAX_GATES {
        out = out.arg_ptr(pick(|g| g.gain, i));
    }
    out.arg_ptr(a.z)
        .arg_ptr(a.out)
        .arg_u32(rows)
        .arg_u32(u32_of(a.hidden, "hidden")?)
        .arg_u32(u32_of(a.rank, "rank")?)
        .arg_u32(n as u32)
        .arg_u64(a.h_stride as u64)
        .arg_u64(a.m_stride as u64)
        .arg_u64(a.out_stride as u64)
        .launch(stream)
}

/// Per-head epilogue.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HeadNorm {
    /// L2 clip after an optional learned scale; log scaling when positions are given.
    Clip { threshold: f32 },
    /// gamma-free RMSNorm
    Rms { eps: f32 },
}

pub(crate) struct HeadNormArgs {
    pub x: DevicePtr,
    pub y: DevicePtr,
    pub scale: DevicePtr,
    pub positions: DevicePtr,
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub in_stride: usize,
    pub out_stride: usize,
    pub norm: HeadNorm,
    pub log_n_floor: f32,
    pub log_alpha: f32,
}

pub(crate) fn head_norm(
    gpu: &dyn GpuBackend,
    k: KernelHandle,
    a: &HeadNormArgs,
    stream: u64,
) -> Result<()> {
    ensure!(
        a.head_dim <= MAX_HEAD_DIM,
        "inkling2 head_dim {} over 128",
        a.head_dim
    );
    let (mode, value) = match a.norm {
        HeadNorm::Clip { threshold } => (0u32, threshold),
        HeadNorm::Rms { eps } => (1u32, eps),
    };
    let grid_x = if a.head_dim == 16 {
        u32_of((a.rows * a.heads).div_ceil(64), "heads")?
    } else {
        u32_of((a.rows * a.heads * 32).div_ceil(256), "warps")?
    };
    KernelLaunch::new(gpu, k)
        .grid([grid_x, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(a.x)
        .arg_ptr(a.y)
        .arg_ptr(a.scale)
        .arg_ptr(a.positions)
        .arg_u32(u32_of(a.rows, "rows")?)
        .arg_u32(u32_of(a.heads, "heads")?)
        .arg_u32(u32_of(a.head_dim, "head dim")?)
        .arg_u32(u32_of(a.in_stride, "in stride")?)
        .arg_u32(u32_of(a.out_stride, "out stride")?)
        .arg_u32(mode)
        .arg_f32(value)
        .arg_f32(a.log_n_floor)
        .arg_f32(a.log_alpha)
        .launch(stream)
}
