// SPDX-License-Identifier: AGPL-3.0-only

//! Spark NVFP4 W4A4 prefill projections (`wq/wk/wv/wr/gate`, `wo`) and
//! high-throughput barrier-free `BM=256` MoE prefill (`gate_up` + `down`).
//!
//! Dense prefill prefers native Blackwell `cuBLASLt` NVFP4 (`260-304 TFLOPS` on
//! GB10 via single-pass `128x4` swizzled quant + load-time swizzled weight SFB),
//! falling back to hand-written `inkling2_dense_gemm_w4a4` when unavailable.
//! Strict mode (BF16 dense weights) never enters the dense W4A4 path.

use std::sync::OnceLock;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::layer::Inkling2Layer;
use super::moe_ops::MoePrefill;
use super::ops::{Inkling2Kernels, u32_of};
use super::proj::Proj;
use super::weights::Linear;
use crate::weight_map::QuantizedWeight;

/// Fixed per-tensor `1 / g_a` for single-pass cuBLASLt NVFP4 dense activation
/// quantization:
/// - `IN_INV_G_A = 32.0` (`g_a = 1/32`): RMSNorm inputs (`wq/wk/wv/wr/gate`) cover
///   block absmax `[0.00037 .. 84.0]` (full normal UE4M3 down to `0.0029`, matching
///   the checkpoint's `0.01..13.5` input norm weights without clipping or underflow).
/// - `WO_INV_G_A = 128.0` (`g_a = 1/128`): `sigmoid(gate) * attn_out` is strictly
///   bounded by `sqrt(head_dim) = 11.31` (unit-RMS `V`), so `max = 21.0` never
///   saturates while keeping 16x finer UE4M3 precision (`normal >= 0.00073`).
const IN_INV_G_A: f32 = 32.0;
const IN_G_A: f32 = 1.0 / IN_INV_G_A;
const WO_INV_G_A: f32 = 128.0;
const WO_G_A: f32 = 1.0 / WO_INV_G_A;

/// Fixed outer scale for barrier-free `BM=128 BN=256` MoE SwiGLU NVFP4 activations:
/// `0.5` gives UE4M3 block scale range `[0.0059 .. 1344.0]` (never saturates softcap 30).
const MOE_BM256_OUTER: f32 = 0.5;
const BM128N256_SMEM_S2: u32 = 55_808;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillW4a4 {
    Off,
    All,
    NoKv,
}

pub(super) fn prefill_w4a4_mode() -> PrefillW4a4 {
    static MODE: OnceLock<PrefillW4a4> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("ATLAS_INKLING2_PREFILL_W4A4").ok().as_deref() {
        Some("0" | "off" | "false") => PrefillW4a4::Off,
        Some("no_kv" | "nokv") => PrefillW4a4::NoKv,
        _ => PrefillW4a4::All,
    })
}

fn cublaslt_nvfp4_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATLAS_NO_INKLING2_CUBLASLT_NVFP4").ok().as_deref() != Some("1")
    })
}

fn moe_bm256_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_INKLING2_MOE_BM256").ok().as_deref() != Some("1"))
}

fn w4a4_dense_eligible(q: &QuantizedWeight, n: usize, k: usize) -> bool {
    n.is_multiple_of(128)
        && k.is_multiple_of(128)
        && q.weight_scale_2_vec.is_null()
        && q.weight.0.is_multiple_of(16)
        && q.weight_scale.0.is_multiple_of(8)
}

#[allow(clippy::too_many_arguments)]
fn launch_quant_fp4(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    q: DevicePtr,
    s: DevicePtr,
    o: DevicePtr,
    rows: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    let r = u32_of(rows, "quant rows")?;
    KernelLaunch::new(gpu, kernel)
        .grid([r.div_ceil(4), 1, 1])
        .block([128, 1, 1])
        .arg_ptr(x)
        .arg_ptr(q)
        .arg_ptr(s)
        .arg_ptr(o)
        .arg_u32(r)
        .arg_u32(u32_of(k, "quant k")?)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
fn launch_quant_fp4_swizzled(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    q: DevicePtr,
    s_swz: DevicePtr,
    rows: usize,
    k: usize,
    inv_g_a: f32,
    stream: u64,
) -> Result<()> {
    let m_pad = rows.next_multiple_of(128);
    let k_pad = (k / 16).next_multiple_of(4);
    let total = u32_of(m_pad * k_pad, "swz quant elems")?;
    KernelLaunch::new(gpu, kernel)
        .grid([total.div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(q)
        .arg_ptr(s_swz)
        .arg_u32(u32_of(rows, "swz quant rows")?)
        .arg_u32(u32_of(k, "swz quant k")?)
        .arg_f32(inv_g_a)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
fn launch_dense_w4a4(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    aq: DevicePtr,
    as_: DevicePtr,
    ao: DevicePtr,
    q: &QuantizedWeight,
    out: DevicePtr,
    rows: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    let m_tiles = u32_of(rows.div_ceil(128), "w4a4 m tiles")?;
    let n_tiles = u32_of(n / 128, "w4a4 n tiles")?;
    KernelLaunch::new(gpu, kernel)
        .grid([m_tiles * n_tiles, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(aq)
        .arg_ptr(as_)
        .arg_ptr(ao)
        .arg_ptr(q.weight)
        .arg_ptr(q.weight_scale)
        .arg_f32(q.weight_scale_2)
        .arg_ptr(out)
        .arg_u32(u32_of(rows, "w4a4 rows")?)
        .arg_u32(u32_of(n, "w4a4 n")?)
        .arg_u32(u32_of(k, "w4a4 k")?)
        .launch(stream)
}

/// High-throughput barrier-free `BM=256` MoE prefill (`gate_up` S=2 + `down` S=3).
/// Returns `Ok(true)` when handled; falls back cleanly to `BM=128` for small batches.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_moe_prefill_bm256(
    gpu: &dyn GpuBackend,
    k: &Inkling2Kernels,
    a: &MoePrefill,
    sorted_rows: DevicePtr,
    offsets: DevicePtr,
    to_perm: DevicePtr,
    xq: DevicePtr,
    xs: DevicePtr,
    xo: DevicePtr,
    aq: DevicePtr,
    as_: DevicePtr,
    stream: u64,
) -> Result<bool> {
    if cfg!(atlas_scale)
        || a.rows < 256
        || !a.inter.is_multiple_of(128)
        || !a.hidden.is_multiple_of(256)
        || k.moe_fused_gate_up_fp4_bm256.0 == 0
        || k.moe_gemm_w4a4_bm256.0 == 0
        || !moe_bm256_enabled()
    {
        return Ok(false);
    }
    let e = a.experts;
    let te = a.rows * a.top_k;
    let tiles = to_perm.offset(te * 4);
    let m_tiles = u32_of(te.div_ceil(128) + a.num_experts, "bm128 row tiles")?;
    let (ne, h, i) = (
        u32_of(a.num_experts, "experts")?,
        u32_of(a.hidden, "hidden")?,
        u32_of(a.inter, "inter")?,
    );
    KernelLaunch::new(gpu, k.moe_tiles)
        .grid([1, 1, 1])
        .block([u32_of(a.num_experts.next_multiple_of(32), "experts")?, 1, 1])
        .arg_ptr(offsets)
        .arg_ptr(tiles)
        .arg_u32(ne)
        .arg_ptr(DevicePtr::NULL)
        .arg_u32(0)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.moe_fused_gate_up_fp4_bm256)
        .grid([(2 * i) / 256, m_tiles, 1])
        .block([512, 1, 1])
        .shared_mem(BM128N256_SMEM_S2)
        .arg_ptr(xq)
        .arg_ptr(xs)
        .arg_ptr(xo)
        .arg_ptr(e.w13)
        .arg_ptr(e.w13_scale)
        .arg_ptr(e.w13_global)
        .arg_ptr(aq)
        .arg_ptr(as_)
        .arg_ptr(offsets)
        .arg_ptr(tiles)
        .arg_ptr(sorted_rows)
        .arg_u32(2 * i)
        .arg_u32(h)
        .arg_f32(a.gate_softcap)
        .arg_f32(a.up_softcap)
        .arg_f32(MOE_BM256_OUTER)
        .launch(stream)?;
    KernelLaunch::new(gpu, k.moe_gemm_w4a4_bm256)
        .grid([h / 256, m_tiles, 1])
        .block([512, 1, 1])
        .shared_mem(BM128N256_SMEM_S2)
        .arg_ptr(aq)
        .arg_ptr(as_)
        .arg_f32(MOE_BM256_OUTER)
        .arg_ptr(e.w2)
        .arg_ptr(e.w2_scale)
        .arg_ptr(e.w2_global)
        .arg_ptr(a.y)
        .arg_ptr(offsets)
        .arg_ptr(tiles)
        .arg_u32(h)
        .arg_u32(i)
        .launch(stream)?;
    Ok(true)
}

impl Inkling2Layer {
    pub(super) fn try_prefill_w4a4_inputs(
        &self,
        gpu: &dyn GpuBackend,
        projs: &[Proj],
        rows: usize,
        stream: u64,
    ) -> Result<bool> {
        let mode = prefill_w4a4_mode();
        if rows < 128
            || cfg!(atlas_scale)
            || self.k.dense_gemm_w4a4.0 == 0
            || mode == PrefillW4a4::Off
            || !projs.iter().any(|p| matches!(p.w, Linear::Nvfp4 { .. }))
        {
            return Ok(false);
        }
        let k = self.dims.hidden;
        let split = self.inputs_split();
        let n_planes = if split && mode == PrefillW4a4::All { 3 } else { 1 };
        let use_lt = cublaslt_nvfp4_enabled()
            && spark_runtime::cublaslt::available()
            && self.k.quant_fp4_swizzled.0 != 0
            && projs.iter().all(|p| match p.w {
                Linear::Nvfp4 { sfb_swizzled, .. } => !sfb_swizzled.is_null(),
                Linear::Bf16(_) => true,
            });
        if use_lt {
            let q_plane = (rows * (k / 2)).next_multiple_of(256);
            let sf_plane = (rows.next_multiple_of(128) * (k / 16).next_multiple_of(4))
                .next_multiple_of(256);
            let stride = q_plane + sf_plane;
            for pi in 0..n_planes {
                let x_ptr = self.shared.normed3.offset(pi * rows * k * 2);
                let q_ptr = self.shared.y.offset(pi * stride);
                let sf_ptr = q_ptr.offset(q_plane);
                launch_quant_fp4_swizzled(
                    gpu,
                    self.k.quant_fp4_swizzled,
                    x_ptr,
                    q_ptr,
                    sf_ptr,
                    rows,
                    k,
                    IN_INV_G_A,
                    stream,
                )?;
            }
            let plane_bytes = rows * k * 2;
            for (idx, p) in projs.iter().enumerate() {
                let skip_kv = mode == PrefillW4a4::NoKv && (idx == 1 || idx == 2);
                let plane_idx = p
                    .x
                    .0
                    .checked_sub(self.shared.normed3.0)
                    .map(|off| off as usize)
                    .filter(|off| off.is_multiple_of(plane_bytes) && off / plane_bytes < n_planes)
                    .map(|off| off / plane_bytes);
                if !skip_kv
                    && let Linear::Nvfp4 { q, sfb_swizzled, .. } = p.w
                    && !sfb_swizzled.is_null()
                    && w4a4_dense_eligible(&q, p.n, k)
                    && let Some(pi) = plane_idx
                {
                    let q_ptr = self.shared.y.offset(pi * stride);
                    let sf_ptr = q_ptr.offset(q_plane);
                    spark_runtime::cublaslt::nvfp4_gemm_act_weight_t(
                        q_ptr.0,
                        sf_ptr.0,
                        q.weight.0,
                        sfb_swizzled.0,
                        IN_G_A * q.weight_scale_2,
                        p.y.0,
                        [
                            u32_of(rows, "lt nvfp4 m")?,
                            u32_of(p.n, "lt nvfp4 n")?,
                            u32_of(k, "lt nvfp4 k")?,
                        ],
                        stream,
                    )?;
                } else {
                    self.gk.proj(gpu, (rows, false), p.x, p.w, p.y, p.n, k, stream)?;
                }
            }
            return Ok(true);
        }
        let total_r = n_planes * rows;
        let q_base = self.shared.y;
        let s_base = q_base.offset(total_r * (k / 2));
        let o_base = s_base.offset(total_r * (k / 16));
        let q_kernel = if self.k.quant_fp4_fast.0 != 0 {
            self.k.quant_fp4_fast
        } else {
            self.k.quant_fp4
        };
        launch_quant_fp4(
            gpu,
            q_kernel,
            self.shared.normed3,
            q_base,
            s_base,
            o_base,
            total_r,
            k,
            stream,
        )?;
        let plane_ptrs = |x: DevicePtr| -> Option<(DevicePtr, DevicePtr, DevicePtr)> {
            let off = x.0.checked_sub(self.shared.normed3.0)? as usize;
            let plane_bytes = rows * k * 2;
            let pi = off / plane_bytes;
            if off.is_multiple_of(plane_bytes) && pi < n_planes {
                Some((
                    q_base.offset(pi * rows * (k / 2)),
                    s_base.offset(pi * rows * (k / 16)),
                    o_base.offset(pi * rows * 4),
                ))
            } else {
                None
            }
        };
        for (idx, p) in projs.iter().enumerate() {
            let skip_kv = mode == PrefillW4a4::NoKv && (idx == 1 || idx == 2);
            if !skip_kv
                && let Linear::Nvfp4 { q, .. } = p.w
                && w4a4_dense_eligible(&q, p.n, k)
                && let Some((aq, as_, ao)) = plane_ptrs(p.x)
            {
                launch_dense_w4a4(
                    gpu,
                    self.k.dense_gemm_w4a4,
                    aq,
                    as_,
                    ao,
                    &q,
                    p.y,
                    rows,
                    p.n,
                    k,
                    stream,
                )?;
            } else {
                self.gk.proj(gpu, (rows, false), p.x, p.w, p.y, p.n, k, stream)?;
            }
        }
        Ok(true)
    }

    pub(super) fn prefill_wo_nvfp4_dst(&self, rows: usize) -> Option<(DevicePtr, DevicePtr, f32)> {
        static FUSED_ON: OnceLock<bool> = OnceLock::new();
        let fused_on = *FUSED_ON
            .get_or_init(|| std::env::var("ATLAS_NO_FLASH_WO_NVFP4").ok().as_deref() != Some("1"));
        if !fused_on
            || rows < 128
            || cfg!(atlas_scale)
            || prefill_w4a4_mode() == PrefillW4a4::Off
            || !cublaslt_nvfp4_enabled()
            || !spark_runtime::cublaslt::available()
        {
            return None;
        }
        let Linear::Nvfp4 { q, sfb_swizzled, .. } = self.w.wo else {
            return None;
        };
        let (h, k) = (self.dims.hidden, self.dims.q_dim);
        if sfb_swizzled.is_null() || !w4a4_dense_eligible(&q, h, k) {
            return None;
        }
        let q_bytes = (rows * (k / 2)).next_multiple_of(256);
        Some((self.shared.y, self.shared.y.offset(q_bytes), WO_INV_G_A))
    }

    pub(super) fn launch_prefill_w4a4_wo_prequant(&self, rows: usize, stream: u64) -> Result<()> {
        let Linear::Nvfp4 { q, sfb_swizzled, .. } = self.w.wo else {
            anyhow::bail!("inkling2: prequant wo requires NVFP4 wo");
        };
        let (h, k) = (self.dims.hidden, self.dims.q_dim);
        let q_bytes = (rows * (k / 2)).next_multiple_of(256);
        let q_ptr = self.shared.y;
        let sf_ptr = q_ptr.offset(q_bytes);
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t(
            q_ptr.0,
            sf_ptr.0,
            q.weight.0,
            sfb_swizzled.0,
            WO_G_A * q.weight_scale_2,
            self.shared.proj.0,
            [u32_of(rows, "lt wo m")?, u32_of(h, "lt wo n")?, u32_of(k, "lt wo k")?],
            stream,
        )
    }

    pub(super) fn try_prefill_w4a4_wo(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        stream: u64,
    ) -> Result<bool> {
        let mode = prefill_w4a4_mode();
        let (s, d, h) = (&self.shared, &self.dims, self.dims.hidden);
        if rows < 128
            || cfg!(atlas_scale)
            || self.k.dense_gemm_w4a4.0 == 0
            || mode == PrefillW4a4::Off
        {
            return Ok(false);
        }
        let Linear::Nvfp4 { q, sfb_swizzled, .. } = self.w.wo else {
            return Ok(false);
        };
        if !w4a4_dense_eligible(&q, h, d.q_dim) {
            return Ok(false);
        }
        let k = d.q_dim;
        if cublaslt_nvfp4_enabled()
            && spark_runtime::cublaslt::available()
            && self.k.quant_fp4_swizzled.0 != 0
            && !sfb_swizzled.is_null()
        {
            let q_bytes = (rows * (k / 2)).next_multiple_of(256);
            let q_ptr = s.y;
            let sf_ptr = q_ptr.offset(q_bytes);
            launch_quant_fp4_swizzled(
                gpu, self.k.quant_fp4_swizzled, s.gated, q_ptr, sf_ptr, rows, k, WO_INV_G_A, stream,
            )?;
            self.launch_prefill_w4a4_wo_prequant(rows, stream)?;
            return Ok(true);
        }
        let q_base = s.y;
        let s_base = q_base.offset(rows * (k / 2));
        let o_base = s_base.offset(rows * (k / 16));
        let q_kernel = if self.k.quant_fp4_fast.0 != 0 {
            self.k.quant_fp4_fast
        } else {
            self.k.quant_fp4
        };
        launch_quant_fp4(gpu, q_kernel, s.gated, q_base, s_base, o_base, rows, k, stream)?;
        launch_dense_w4a4(
            gpu,
            self.k.dense_gemm_w4a4,
            q_base,
            s_base,
            o_base,
            &q,
            s.proj,
            rows,
            h,
            k,
            stream,
        )?;
        Ok(true)
    }
}
