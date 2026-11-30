// SPDX-License-Identifier: AGPL-3.0-only

//! Native NVFP4 (E2M1 + VEC16 UE4M3) cuBLASLt GEMM path on Blackwell (`sm_120+`).
//!
//! Maps row-major `out[M, N] = alpha * act[M, K] @ weight[N, K]^T` to column-major
//! cuBLASLt (`D[N, M] = alpha * opT(weight[K, N]) * opN(act[K, M])`), with
//! `128x4` swizzled UE4M3 block scales (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`).
//! Times heuristic candidates once per `(n, k, row_bucket)` and caches the fastest
//! valid algorithm (~260-304 TFLOPS on GB10 vs ~171 TFLOPS hand-written w4_tile).

use anyhow::{Result, bail};
use std::ffi::c_void;
use std::sync::Mutex;

use super::kchain_pin::RESULT_BYTES;
use super::*;

const NVFP4_CANDIDATES: usize = 8;
const ALGO_BYTES: usize = 64;
const WARM: usize = 2;
const TIMED: usize = 5;

type Algo = [u8; ALGO_BYTES];
type Key = (u32, u32, u32);
static CACHE: Mutex<Vec<(Key, Algo)>> = Mutex::new(Vec::new());

unsafe extern "C" {
    fn cuEventCreate(event: *mut u64, flags: u32) -> i32;
    fn cuEventRecord(event: u64, stream: u64) -> i32;
    fn cuEventSynchronize(event: u64) -> i32;
    fn cuEventElapsedTime(ms: *mut f32, start: u64, end: u64) -> i32;
    fn cuEventDestroy_v2(event: u64) -> i32;
    fn cuMemsetD8Async(dst: u64, value: u8, count: usize, stream: u64) -> i32;
}

const PREWARM_MS: [u32; 3] = [512, 2048, 8192];

fn bucket(m: u32) -> u32 {
    if m <= 512 {
        512
    } else if m <= 2048 {
        2048
    } else {
        8192
    }
}

struct Nvfp4Problem {
    desc: cublasLtMatmulDesc_t,
    la: cublasLtMatrixLayout_t,
    lb: cublasLtMatrixLayout_t,
    ld: cublasLtMatrixLayout_t,
}

impl Drop for Nvfp4Problem {
    fn drop(&mut self) {
        unsafe {
            if !self.ld.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.ld);
            }
            if !self.lb.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.lb);
            }
            if !self.la.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.la);
            }
            if !self.desc.is_null() {
                let _ = cublasLtMatmulDescDestroy(self.desc);
            }
        }
    }
}

impl Nvfp4Problem {
    fn new(m: u32, n: u32, k: u32, weight_sf: u64, act_sf: u64) -> Result<Self> {
        let mut p = Self {
            desc: std::ptr::null_mut(),
            la: std::ptr::null_mut(),
            lb: std::ptr::null_mut(),
            ld: std::ptr::null_mut(),
        };
        unsafe {
            chk(
                cublasLtMatmulDescCreate(&mut p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                "nvfp4 DescCreate",
            )?;
            let ta = CUBLAS_OP_T;
            let tb = CUBLAS_OP_N;
            let mode = SCALE_MODE_VEC16_UE4M3;
            let set = |attr: u32, val: *const c_void, sz: usize, what: &str| -> Result<()> {
                chk(cublasLtMatmulDescSetAttribute(p.desc, attr, val, sz), what)
            };
            set(DESC_TRANSA, &ta as *const i32 as *const c_void, 4, "TRANSA")?;
            set(DESC_TRANSB, &tb as *const i32 as *const c_void, 4, "TRANSB")?;
            set(
                DESC_A_SCALE_MODE,
                &mode as *const i32 as *const c_void,
                4,
                "A_SCALE_MODE",
            )?;
            set(
                DESC_B_SCALE_MODE,
                &mode as *const i32 as *const c_void,
                4,
                "B_SCALE_MODE",
            )?;
            set(
                DESC_A_SCALE_POINTER,
                &weight_sf as *const u64 as *const c_void,
                8,
                "A_SCALE_POINTER",
            )?;
            set(
                DESC_B_SCALE_POINTER,
                &act_sf as *const u64 as *const c_void,
                8,
                "B_SCALE_POINTER",
            )?;
            chk(
                cublasLtMatrixLayoutCreate(&mut p.la, CUDA_R_4F_E2M1, k as u64, n as u64, k as i64),
                "nvfp4 LayoutA",
            )?;
            chk(
                cublasLtMatrixLayoutCreate(&mut p.lb, CUDA_R_4F_E2M1, k as u64, m as u64, k as i64),
                "nvfp4 LayoutB",
            )?;
            chk(
                cublasLtMatrixLayoutCreate(&mut p.ld, CUDA_R_16BF, n as u64, m as u64, n as i64),
                "nvfp4 LayoutD",
            )?;
        }
        Ok(p)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_matmul(
    ctx: &Ctx,
    p: &Nvfp4Problem,
    algo: &Algo,
    alpha: f32,
    weight_fp4: u64,
    act_fp4: u64,
    out: u64,
    ws: u64,
    stream: u64,
) -> i32 {
    let beta: f32 = 0.0;
    unsafe {
        cublasLtMatmul(
            ctx.handle,
            p.desc,
            &alpha as *const f32 as *const c_void,
            weight_fp4 as *const c_void,
            p.la,
            act_fp4 as *const c_void,
            p.lb,
            &beta as *const f32 as *const c_void,
            out as *const c_void,
            p.ld,
            out as *mut c_void,
            p.ld,
            algo.as_ptr() as *const c_void,
            ws as *mut c_void,
            ctx.ws_size,
            stream as *mut c_void,
        )
    }
}

fn heuristic_algos(ctx: &Ctx, p: &Nvfp4Problem) -> Result<Vec<Algo>> {
    let mut results = vec![0u8; RESULT_BYTES * NVFP4_CANDIDATES];
    let mut returned: i32 = 0;
    unsafe {
        let mut pref: cublasLtMatmulPreference_t = std::ptr::null_mut();
        chk(cublasLtMatmulPreferenceCreate(&mut pref), "nvfp4 PrefCreate")?;
        let ws = ctx.ws_size;
        let st_pref = cublasLtMatmulPreferenceSetAttribute(
            pref,
            PREF_MAX_WORKSPACE_BYTES,
            &ws as *const usize as *const c_void,
            std::mem::size_of::<usize>(),
        );
        let st_h = if st_pref == 0 {
            cublasLtMatmulAlgoGetHeuristic(
                ctx.handle,
                p.desc,
                p.la,
                p.lb,
                p.ld,
                p.ld,
                pref,
                NVFP4_CANDIDATES as i32,
                results.as_mut_ptr() as *mut c_void,
                &mut returned,
            )
        } else {
            st_pref
        };
        let _ = cublasLtMatmulPreferenceDestroy(pref);
        chk(st_h, "nvfp4 AlgoGetHeuristic")?;
    }
    let count = (returned.max(0) as usize).min(NVFP4_CANDIDATES);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut algo = [0u8; ALGO_BYTES];
        algo.copy_from_slice(&results[i * RESULT_BYTES..i * RESULT_BYTES + ALGO_BYTES]);
        out.push(algo);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn select_best(
    ctx: &Ctx,
    p: &Nvfp4Problem,
    key: Key,
    alpha: f32,
    weight_fp4: u64,
    act_fp4: u64,
    out: u64,
    ws: u64,
    stream: u64,
) -> Result<Algo> {
    if let Some((_, algo)) = CACHE.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return Ok(*algo);
    }
    let cands = heuristic_algos(ctx, p)?;
    if cands.is_empty() {
        bail!("cuBLASLt NVFP4: no algorithm for {:?}", key);
    }
    let mut best_algo = cands[0];
    let mut best_ms = f32::INFINITY;
    let mut e0: u64 = 0;
    let mut e1: u64 = 0;
    unsafe {
        if cuEventCreate(&mut e0, 0) == 0 && cuEventCreate(&mut e1, 0) == 0 {
            for cand in &cands {
                if run_matmul(ctx, p, cand, alpha, weight_fp4, act_fp4, out, ws, stream) != 0 {
                    continue;
                }
                for _ in 1..WARM {
                    let _ = run_matmul(ctx, p, cand, alpha, weight_fp4, act_fp4, out, ws, stream);
                }
                let _ = cuEventRecord(e0, stream);
                for _ in 0..TIMED {
                    let _ = run_matmul(ctx, p, cand, alpha, weight_fp4, act_fp4, out, ws, stream);
                }
                let _ = cuEventRecord(e1, stream);
                if cuEventSynchronize(e1) == 0 {
                    let mut ms = 0.0f32;
                    if cuEventElapsedTime(&mut ms, e0, e1) == 0 && ms < best_ms {
                        best_ms = ms;
                        best_algo = *cand;
                    }
                }
            }
            let _ = cuEventDestroy_v2(e0);
            let _ = cuEventDestroy_v2(e1);
        }
    }
    let mut guard = CACHE.lock().unwrap();
    if !guard.iter().any(|(k, _)| *k == key) {
        guard.push((key, best_algo));
    }
    Ok(best_algo)
}

/// Native NVFP4 `out[m, n] = alpha * act[m, k] @ weight[n, k]^T` -> BF16.
/// `act_sf` and `weight_sf` are `128x4`-swizzled UE4M3 block scales (1 per 16 K).
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_gemm_act_weight_t(
    act_fp4: u64,
    act_sf: u64,
    weight_fp4: u64,
    weight_sf: u64,
    alpha: f32,
    out: u64,
    [m, n, k]: [u32; 3],
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        m > 0 && n > 0 && k > 0 && k.is_multiple_of(32) && n.is_multiple_of(16),
        "cuBLASLt NVFP4: invalid shape {m}x{n}x{k}"
    );
    let ctx = ctx()?;
    let ws = ctx.workspace()?;
    let p = Nvfp4Problem::new(m, n, k, weight_sf, act_sf)?;
    let key = (n, k, bucket(m));
    let algo = select_best(ctx, &p, key, alpha, weight_fp4, act_fp4, out, ws, stream)?;
    let st = run_matmul(ctx, &p, &algo, alpha, weight_fp4, act_fp4, out, ws, stream);
    if st == 0 {
        return Ok(());
    }
    // Fallback to fresh heuristic[0] if cached bucket algo rejects an unaligned m.
    let cands = heuristic_algos(ctx, &p)?;
    if let Some(first) = cands.first() {
        let st2 = run_matmul(ctx, &p, first, alpha, weight_fp4, act_fp4, out, ws, stream);
        if st2 == 0 {
            return Ok(());
        }
        chk(st2, "nvfp4 Matmul fallback")
    } else {
        chk(st, "nvfp4 Matmul")
    }
}

/// Pre-tune cuBLASLt NVFP4 algorithms for `shapes` (`(n, k)`) across all active
/// `M` buckets at model load so request 1 pays zero cold autotune latency.
pub fn prewarm_nvfp4(shapes: &[(u32, u32)], stream: u64) {
    if shapes.is_empty() {
        return;
    }
    let res = (|| -> Result<usize> {
        let ctx = ctx()?;
        let ws = ctx.workspace()?;
        let max_m = *PREWARM_MS.iter().max().unwrap_or(&8192) as usize;
        let max_n = shapes.iter().map(|&(n, _)| n as usize).max().unwrap_or(0);
        let max_k = shapes.iter().map(|&(_, k)| k as usize).max().unwrap_or(0);
        if max_n == 0 || max_k == 0 {
            return Ok(0);
        }
        let act_b = (max_m * (max_k / 2)).next_multiple_of(256);
        let asf_b = (max_m.next_multiple_of(128) * (max_k / 16).next_multiple_of(4))
            .next_multiple_of(256);
        let w_b = (max_n * (max_k / 2)).next_multiple_of(256);
        let wsf_b = (max_n.next_multiple_of(128) * (max_k / 16).next_multiple_of(4))
            .next_multiple_of(256);
        let out_b = (max_m * max_n * 2).next_multiple_of(256);
        let total = act_b + asf_b + w_b + wsf_b + out_b;
        let mut buf: u64 = 0;
        unsafe {
            chk(cuMemAlloc_v2(&mut buf, total), "nvfp4 prewarm alloc")?;
            let _ = cuMemsetD8Async(buf, 0, total, stream);
        }
        let act = buf;
        let asf = act + act_b as u64;
        let w = asf + asf_b as u64;
        let wsf = w + w_b as u64;
        let out = wsf + wsf_b as u64;
        let mut tuned = 0usize;
        let run_res = (|| -> Result<()> {
            for &(n, k) in shapes {
                if !k.is_multiple_of(32) || !n.is_multiple_of(16) {
                    continue;
                }
                for &m in &PREWARM_MS {
                    let p = Nvfp4Problem::new(m, n, k, wsf, asf)?;
                    let _ = select_best(ctx, &p, (n, k, m), 1.0, w, act, out, ws, stream)?;
                    tuned += 1;
                }
            }
            Ok(())
        })();
        unsafe {
            let _ = cuStreamSynchronize(stream);
            let _ = cuMemFree_v2(buf);
        }
        run_res?;
        Ok(tuned)
    })();
    match res {
        Ok(n) => tracing::info!("cuBLASLt NVFP4 pre-warmed ({n} shape/bucket entries)"),
        Err(e) => tracing::warn!("cuBLASLt NVFP4 pre-warm skipped: {e}"),
    }
}
