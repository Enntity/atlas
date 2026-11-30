// SPDX-License-Identifier: AGPL-3.0-only

//! Fast lossless dense projection paths for Inkling 2 decode and verify:
//! - Lossless W4A16 (`inkling2_dense_gemm_w4a16`, 2-stage BM=64 BN=64 BK=64
//!   BF16-MMA with exact register NVFP4 dequant) on Spark NVFP4 weights for
//!   wide non-prefill batches (`C8..C128`), keeping BF16 activations lossless
//!   while cutting weight reads 4x vs BF16 cuBLASLt;
//! - 2-part fused `skinny_w4a16` (`wq+gate` and, on unsplit visits, `wk+wv`)
//!   for small/exact batches (`C1..C4` or below `w4a16_gemm_min_rows()`),
//!   bit-identical to separate `skinny_w4a16` launches;
//! - Small-N BF16 Tensor Core GEMM (`inkling2_small_bf16_gemm_{3,f32}`) for
//!   the tiny BF16 projections (`sink`, `dyn_k`, `dyn_v`, `router`) when
//!   `rows > BATCHM_MAX_ROWS`, replacing 160 inefficient cuBLASLt calls/step.

use std::sync::OnceLock;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::glue::{BATCHM_MAX_ROWS, passes, skinny_takes};
use super::layer::Inkling2Layer;
use super::ops::u32_of;
use super::proj::Proj;
use super::weights::Linear;
use crate::layers::ops::skinny_mma;
use crate::weight_map::QuantizedWeight;

/// Minimum rows for `inkling2_dense_gemm_w4a16` (`ATLAS_INKLING2_W4A16_GEMM_MIN`,
/// default `32`: covers C8 `R=40` through C128 `R=640`, while C1..C4 keep
/// zero-padding `skinny_w4a16`).
fn w4a16_gemm_min_rows() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("ATLAS_INKLING2_W4A16_GEMM_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
    })
}

fn wide_nvfp4_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_INKLING2_NVFP4_WIDE").ok().as_deref() != Some("1"))
}

pub(super) fn small_bf16_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_INKLING2_SMALL_BF16").ok().as_deref() != Some("1"))
}

fn skinny_pair_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_INKLING2_SKINNY_PAIR").ok().as_deref() != Some("1"))
}

fn w4a16_dense_eligible(q: &QuantizedWeight, x: DevicePtr, n: usize, k: usize) -> bool {
    n.is_multiple_of(64)
        && k.is_multiple_of(64)
        && q.weight_scale_2_vec.is_null()
        && x.0.is_multiple_of(16)
        && q.weight.0.is_multiple_of(16)
        && q.weight_scale.0.is_multiple_of(4)
}

#[allow(clippy::too_many_arguments)]
fn launch_dense_w4a16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    q: &QuantizedWeight,
    out: DevicePtr,
    rows: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([
            u32_of(n / 64, "w4a16 n tiles")?,
            u32_of(rows.div_ceil(64), "w4a16 m tiles")?,
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(x)
        .arg_ptr(q.weight)
        .arg_ptr(q.weight_scale)
        .arg_f32(q.weight_scale_2)
        .arg_ptr(out)
        .arg_u32(u32_of(rows, "w4a16 rows")?)
        .arg_u32(u32_of(n, "w4a16 n")?)
        .arg_u32(u32_of(k, "w4a16 k")?)
        .launch(stream)
}

#[allow(clippy::too_many_arguments)]
fn launch_skinny_chunked(
    gpu: &dyn GpuBackend,
    hook_kernel: KernelHandle,
    x: DevicePtr,
    parts: &[(&QuantizedWeight, DevicePtr, usize)],
    rows: usize,
    k: usize,
    c_stride: usize,
    stream: u64,
) -> Result<bool> {
    if !parts.iter().all(|(q, _, _)| q.weight_scale_2_vec.is_null()) {
        return Ok(false);
    }
    let max_chunk = skinny_mma::MAX_ROWS as usize;
    if !skinny_takes(rows.min(max_chunk), k) {
        return Ok(false);
    }
    let mut part_buf: [(&QuantizedWeight, DevicePtr, u32); 2] = [
        (parts[0].0, parts[0].1, parts[0].2 as u32),
        (parts[0].0, parts[0].1, parts[0].2 as u32),
    ];
    for (first, part_rows) in passes(rows, max_chunk) {
        for (idx, &(q, out, n)) in parts.iter().enumerate() {
            part_buf[idx] = (q, out.offset(first * c_stride * 2), n as u32);
        }
        let xo = x.offset(first * k * 2);
        if !skinny_mma::try_w4a16(
            gpu,
            hook_kernel,
            xo,
            &part_buf[..parts.len()],
            (part_rows as u32, k as u32),
            c_stride as u32,
            stream,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn launch_small_bf16_3(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    segs: &[Proj],
    rows: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    let entry = |idx: usize| -> (DevicePtr, DevicePtr, DevicePtr, u32) {
        match segs.get(idx) {
            Some(p) => {
                let Linear::Bf16(w) = p.w else { unreachable!() };
                (p.x, w, p.y, p.n as u32)
            }
            None => (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, 0),
        }
    };
    let (a0, w0, c0, n0) = entry(0);
    let (a1, w1, c1, n1) = entry(1);
    let (a2, w2, c2, n2) = entry(2);
    let n_tiles = n0.div_ceil(32) + n1.div_ceil(32) + n2.div_ceil(32);
    KernelLaunch::new(gpu, kernel)
        .grid([n_tiles, u32_of(rows.div_ceil(16), "small bf16 m tiles")?, 1])
        .block([128, 1, 1])
        .arg_ptr(a0)
        .arg_ptr(w0)
        .arg_ptr(c0)
        .arg_u32(n0)
        .arg_ptr(a1)
        .arg_ptr(w1)
        .arg_ptr(c1)
        .arg_u32(n1)
        .arg_ptr(a2)
        .arg_ptr(w2)
        .arg_ptr(c2)
        .arg_u32(n2)
        .arg_u32(u32_of(rows, "small bf16 rows")?)
        .arg_u32(u32_of(k, "small bf16 k")?)
        .launch(stream)
}

impl Inkling2Layer {
    /// Fast path for a visit's input projections (`wq/wk/wv/wr/gate` + tiny
    /// BF16 `sink`/`dyn_k`/`dyn_v`).
    pub(super) fn project_fast(
        &self,
        gpu: &dyn GpuBackend,
        projs: &[Proj],
        rows: usize,
        exact_small: bool,
        prefill: bool,
        stream: u64,
    ) -> Result<bool> {
        let k = self.dims.hidden;
        if prefill && self.try_prefill_w4a4_inputs(gpu, projs, rows, stream)? {
            return Ok(true);
        }
        let small_bf16_ok = !prefill
            && rows > BATCHM_MAX_ROWS
            && k.is_multiple_of(32)
            && self.k.small_bf16_gemm_3.0 != 0
            && small_bf16_enabled();
        let has_nvfp4 = projs.iter().any(|p| matches!(p.w, Linear::Nvfp4 { .. }));
        let handle_nvfp4 = !prefill && has_nvfp4 && (wide_nvfp4_enabled() || exact_small);
        if !handle_nvfp4 && !small_bf16_ok {
            return Ok(false);
        }
        let use_w4a16_gemm = handle_nvfp4
            && !exact_small
            && rows >= w4a16_gemm_min_rows()
            && self.k.dense_gemm_w4a16.0 != 0;
        let use_skinny = handle_nvfp4
            && !use_w4a16_gemm
            && skinny_takes(rows.min(skinny_mma::MAX_ROWS as usize), k);
        let pair_on = skinny_pair_enabled();

        let mut done = [false; 8];
        let mut small_bf16: [Option<Proj>; 3] = [None; 3];
        let mut n_small = 0usize;

        for i in 0..projs.len() {
            if done[i] {
                continue;
            }
            let p = projs[i];
            match p.w {
                Linear::Nvfp4 { q, .. } if use_w4a16_gemm && w4a16_dense_eligible(&q, p.x, p.n, k) => {
                    launch_dense_w4a16(gpu, self.k.dense_gemm_w4a16, p.x, &q, p.y, rows, p.n, k, stream)?;
                    done[i] = true;
                }
                Linear::Nvfp4 { q, .. } if use_skinny && q.weight_scale_2_vec.is_null() => {
                    if pair_on
                        && let Some(j) = ((i + 1)..projs.len()).find(|&j| {
                            !done[j]
                                && projs[j].x == p.x
                                && projs[j].n == p.n
                                && matches!(projs[j].w, Linear::Nvfp4 { q: q2, .. } if q2.weight_scale_2_vec.is_null())
                        })
                    {
                        let Linear::Nvfp4 { q: q2, .. } = projs[j].w else { unreachable!() };
                        if launch_skinny_chunked(
                            gpu,
                            self.gk.w4a16_gemv_b16,
                            p.x,
                            &[(&q, p.y, p.n), (&q2, projs[j].y, projs[j].n)],
                            rows,
                            k,
                            p.n,
                            stream,
                        )? {
                            done[i] = true;
                            done[j] = true;
                            continue;
                        }
                    }
                    if launch_skinny_chunked(
                        gpu,
                        self.gk.w4a16_gemv_b16,
                        p.x,
                        &[(&q, p.y, p.n)],
                        rows,
                        k,
                        p.n,
                        stream,
                    )? {
                        done[i] = true;
                        continue;
                    }
                    self.gk.proj(gpu, (rows, exact_small), p.x, p.w, p.y, p.n, k, stream)?;
                    done[i] = true;
                }
                Linear::Bf16(w)
                    if small_bf16_ok
                        && p.n <= 64
                        && n_small < 3
                        && p.x.0.is_multiple_of(16)
                        && w.0.is_multiple_of(16) =>
                {
                    small_bf16[n_small] = Some(p);
                    n_small += 1;
                    done[i] = true;
                }
                _ => {
                    self.gk.proj(gpu, (rows, exact_small), p.x, p.w, p.y, p.n, k, stream)?;
                    done[i] = true;
                }
            }
        }
        if n_small > 0 {
            let mut segs = Vec::with_capacity(n_small);
            for s in small_bf16.into_iter().take(n_small).flatten() {
                segs.push(s);
            }
            launch_small_bf16_3(gpu, self.k.small_bf16_gemm_3, &segs, rows, k, stream)?;
        }
        Ok(true)
    }

    /// Output projection `wo`: uses lossless `inkling2_dense_gemm_w4a16` (or
    /// `skinny_w4a16`) on non-prefill Spark batches, keeping BF16 on prefill.
    pub(super) fn project_wo(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        exact_small: bool,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, d, h) = (&self.shared, &self.dims, self.dims.hidden);
        if prefill && self.try_prefill_w4a4_wo(gpu, rows, stream)? {
            return Ok(());
        }
        if !prefill
            && (wide_nvfp4_enabled() || exact_small)
            && let Linear::Nvfp4 { q, .. } = self.w.wo
        {
            if !exact_small
                && rows >= w4a16_gemm_min_rows()
                && self.k.dense_gemm_w4a16.0 != 0
                && w4a16_dense_eligible(&q, s.gated, h, d.q_dim)
            {
                return launch_dense_w4a16(
                    gpu,
                    self.k.dense_gemm_w4a16,
                    s.gated,
                    &q,
                    s.proj,
                    rows,
                    h,
                    d.q_dim,
                    stream,
                );
            }
            if !exact_small
                && q.weight_scale_2_vec.is_null()
                && launch_skinny_chunked(
                    gpu,
                    self.gk.w4a16_gemv_b16,
                    s.gated,
                    &[(&q, s.proj, h)],
                    rows,
                    d.q_dim,
                    h,
                    stream,
                )?
            {
                return Ok(());
            }
        }
        self.gk.proj(gpu, (rows, exact_small), s.gated, self.w.wo, s.proj, h, d.q_dim, stream)
    }

    /// Router logits projection `[rows, experts]` FP32: uses our small-N BF16
    /// Tensor Core kernel (BN=32) for `!prefill && rows > BATCHM_MAX_ROWS`
    /// (kills cuBLASLt `Kernel2` across C2..C128 while prefill uses CUTLASS).
    pub(super) fn project_router(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        exact_small: bool,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, w, d) = (&self.shared, &self.w, &self.dims);
        if !prefill
            && rows > BATCHM_MAX_ROWS
            && d.hidden.is_multiple_of(32)
            && s.mlp_normed.0.is_multiple_of(16)
            && w.router.0.is_multiple_of(16)
            && self.k.small_bf16_gemm_f32.0 != 0
            && small_bf16_enabled()
        {
            return KernelLaunch::new(gpu, self.k.small_bf16_gemm_f32)
                .grid([
                    u32_of(d.experts.div_ceil(32), "router n tiles")?,
                    u32_of(rows.div_ceil(16), "router m tiles")?,
                    1,
                ])
                .block([128, 1, 1])
                .arg_ptr(s.mlp_normed)
                .arg_ptr(w.router)
                .arg_ptr(s.logits)
                .arg_u32(u32_of(rows, "router rows")?)
                .arg_u32(u32_of(d.experts, "router experts")?)
                .arg_u32(u32_of(d.hidden, "router k")?)
                .launch(stream);
        }
        self.gk.proj_f32(
            gpu,
            (rows, exact_small),
            s.mlp_normed,
            w.router,
            s.logits,
            d.experts,
            d.hidden,
            stream,
        )
    }
}
