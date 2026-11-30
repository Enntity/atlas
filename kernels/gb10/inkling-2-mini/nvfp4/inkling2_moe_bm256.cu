// SPDX-License-Identifier: AGPL-3.0-only

// High-throughput Blackwell NVFP4 prefill kernels for Inkling 2 Mini:
//   1. `inkling2_moe_tiles_256`: expert row-tile list at BM=256 (retained for compatibility).
//   2. `inkling2_moe_fused_gate_up_fp4_bm256`: BM=128 BN=256 BK=128 STAGES=2 (512 thr,
//      55,808 B dyn SMEM keeping 44 KB L1, 0 spills / 120 regs), barrier-free register
//      SwiGLU + fixed-outer NVFP4 quantization -> coalesced uint4 packed q & uint2 scales.
//      BN=256 halves A gather traffic (9 N-tiles vs 18), keeps 5 row-tiles/expert sharing B
//      in L2, and halves skewed-expert tail waste vs BM=256!
//   3. `inkling2_moe_gemm_w4a4_bm256`: BM=128 BN=256 BK=128 STAGES=2 (512 thr, 55,808 B dyn
//      SMEM, 0 spills / 120 regs), contiguous-A (no sm.tok[]), scalar outer_scale * s2[e],
//      coalesced uint4 SMEM BF16 epilogue.
//   4. `inkling2_swizzle_sf_nvfp4`: one-time load-time swizzle of [R, K/16] UE4M3 scales
//      into cuBLASLt's 128x4 tiled layout.
//   5. `inkling2_quant_fp4_swizzled`: single-pass streaming BF16 -> NVFP4 packed codes +
//      128x4 cuBLASLt swizzled UE4M3 scales with fixed per-tensor outer scale.

#include "../../common/atlas_pdl.cuh"
#include <cuda_bf16.h>

#if defined(__SCALE__) || defined(__HIP_PLATFORM_AMD__)
extern "C" __global__ void inkling2_moe_fused_gate_up_fp4_bm256() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_moe_gemm_w4a4_bm256() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_swizzle_sf_nvfp4() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_quant_fp4_swizzled() { atlas_pdl_enter(); __builtin_trap(); }
#else
#include <cuda_fp8.h>

#define BM256_M 128u
#define BM256_N 256u
#define BM256_K 128u
#define BM256_ROW 64u
#define BM256_SROW 8u

template <int STAGES>
struct Bm256Smem {
    unsigned char a[STAGES][BM256_M][BM256_ROW];
    unsigned char b[STAGES][BM256_N][BM256_ROW];
    unsigned char as[STAGES][BM256_M][BM256_SROW];
    unsigned char bs[STAGES][BM256_N][BM256_SROW];
    int tok[BM256_M];
};

__device__ __forceinline__ unsigned int bm256_swz(unsigned int r, unsigned int j) {
    return j ^ ((r >> 1) & 3u);
}

__device__ __forceinline__ void bm256_cp16(void* dst, const void* src, bool pred) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(pred ? 16u : 0u));
}

__device__ __forceinline__ void bm256_cp16_full(void* dst, const void* src) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void bm256_cp8(void* dst, const void* src, bool pred) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(d), "l"(src), "r"(pred ? 8u : 0u));
}

__device__ __forceinline__ void bm256_cp8_full(void* dst, const void* src) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void bm256_ldsm4(const void* row, unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                            unsigned int& r3) {
    const unsigned int a = (unsigned int)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void bm256_mma(float (&c)[4], unsigned int a0, unsigned int a1, unsigned int a2,
                                          unsigned int a3, unsigned int b0, unsigned int b1, unsigned int sfa,
                                          unsigned int sfb) {
    const unsigned short z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

__device__ __forceinline__ float bm256_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float bm256_situ(float g, float u, float icg, float cg, float icu, float cu) {
    const float gs = cg * bm256_tanh(g * icg);
    const float us = cu * bm256_tanh(u * icu);
    return gs * __frcp_rn(1.0f + __expf(-gs)) * us;
}

// Common BM=128 BN=256 BK=128 W4A4 mainloop (512 threads = 2x8 warps, 0 spills / 120 regs).
// Warp (wm = warp & 1, wn = warp >> 1) computes rows wm*64..+63 and contiguous
// n-tiles (wn*4 + j)*8..+7 (j = 0..3) so the 4 lanes c=0..3 own 16 contiguous SwiGLU cols.
// CONTIG_A == true (MoE down) uses m_base + ar directly (skips sm.tok[]).
template <int STAGES, bool CONTIG_A>
__device__ __forceinline__ void bm256_tile(
    Bm256Smem<STAGES>& sm, float (&acc)[16][4],
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,
    const unsigned char* __restrict__ B, const unsigned char* __restrict__ S,
    const unsigned int n0, const unsigned int K, const unsigned int rows_left,
    const size_t m_base) {
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    const unsigned int steps = K / BM256_K, kh = K >> 1, ks = K >> 4;
    // A: 128 rows x 4 uint4 = 512 -> 1 cp16 per thread; B: 256 cols x 4 = 1024 -> 2 cp16f/thread.
    const unsigned int ar = tid >> 2, aj = tid & 3u;
    const bool va = ar < rows_left;
    const size_t aoff = (va ? (CONTIG_A ? (m_base + ar) : (size_t)sm.tok[ar]) : 0u) * kh + 16u * aj;
    const unsigned int aswz = 16u * bm256_swz(ar, aj);
    const unsigned int bc0 = tid >> 2, bc1 = bc0 + 128u, bj = tid & 3u;
    const size_t boff0 = (size_t)(n0 + bc0) * kh + 16u * bj;
    const size_t boff1 = (size_t)(n0 + bc1) * kh + 16u * bj;
    const unsigned int bswz0 = 16u * bm256_swz(bc0, bj), bswz1 = 16u * bm256_swz(bc1, bj);
    const bool is_as = tid < BM256_M;
    const bool is_bs = !is_as && tid < BM256_M + BM256_N;
    const bool vas = is_as && tid < rows_left;
    const size_t as_off = vas ? (CONTIG_A ? (m_base + tid) : (size_t)sm.tok[tid]) * ks : 0u;
    const size_t bs_off = is_bs ? (size_t)(n0 + (tid - BM256_M)) * ks : 0u;

    auto issue = [&](unsigned int s, unsigned int buf) {
        if (s < steps) {
            const unsigned int kb = s * BM256_ROW, so = s * BM256_SROW;
            bm256_cp16(&sm.a[buf][ar][aswz], A + aoff + kb, va);
            bm256_cp16_full(&sm.b[buf][bc0][bswz0], B + boff0 + kb);
            bm256_cp16_full(&sm.b[buf][bc1][bswz1], B + boff1 + kb);
            if (is_as) bm256_cp8(&sm.as[buf][tid][0], As + as_off + so, vas);
            else if (is_bs) bm256_cp8_full(&sm.bs[buf][tid - BM256_M][0], S + bs_off + so);
        }
        asm volatile("cp.async.commit_group;");
    };

#pragma unroll
    for (unsigned int i = 0; i + 1 < STAGES; ++i) issue(i, i);
    for (unsigned int s = 0; s < steps; ++s) {
        const unsigned int buf = s % STAGES;
        issue(s + STAGES - 1, (s + STAGES - 1) % STAGES);
        asm volatile("cp.async.wait_group %0;" ::"n"(STAGES - 1));
        __syncthreads();
#pragma unroll
        for (unsigned int kk = 0; kk < 2u; ++kk) {
            const unsigned int j0 = 2u * kk, j1 = j0 + 1u, sk = 4u * kk;
            unsigned int b[4][2], sfb[4];
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const unsigned int m = lane >> 3, nl = (wn * 4u + 2u * h + (m >> 1)) * 8u + (lane & 7u);
                bm256_ldsm4(&sm.b[buf][nl][16u * bm256_swz(nl, (m & 1u) ? j1 : j0)],
                            b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
            }
#pragma unroll
            for (unsigned int j = 0; j < 4u; ++j)
                sfb[j] = *(const unsigned int*)&sm.bs[buf][(wn * 4u + j) * 8u + q][sk];
#pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt) {
                if (wm * 64u + mt * 16u >= rows_left) break;
                const unsigned int ra = wm * 64u + mt * 16u + q;
                const unsigned int rl = wm * 64u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                unsigned int a0, a1, a2, a3;
                bm256_ldsm4(&sm.a[buf][rl][16u * bm256_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                const unsigned int sfa = *(const unsigned int*)&sm.as[buf][ra + 8u * (c & 1u)][sk];
#pragma unroll
                for (unsigned int j = 0; j < 4u; ++j)
                    bm256_mma(acc[mt * 4u + j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");
}

// Barrier-free BM=128 BN=256 fused gate_up + softcapped SwiGLU + fixed-outer NVFP4 quantization.
// grid (N / 256, max_row_tiles_128), block 512, dyn SMEM = sizeof(Bm256Smem<2>) = 55,808 B.
extern "C" __global__ void __launch_bounds__(512, 1) inkling2_moe_fused_gate_up_fp4_bm256(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As, const float* __restrict__ a_outer,
    const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales, const float* __restrict__ s2,
    unsigned char* __restrict__ q_out, unsigned char* __restrict__ s_out,
    const int* __restrict__ offsets, const int* __restrict__ tiles, const int* __restrict__ rows,
    const unsigned int N, const unsigned int K, const float cg, const float cu, const float outer_out) {
    atlas_pdl_enter();
    extern __shared__ __align__(16) unsigned char sm_raw[];
    Bm256Smem<2>& sm = *(Bm256Smem<2>*)sm_raw;
    const unsigned int n_tiles = (unsigned int)*(const volatile int*)&tiles[0];
    if (blockIdx.y >= n_tiles) return;
    const unsigned int t = (unsigned int)tiles[1 + blockIdx.y], e = t >> 16;
    const int m_start = offsets[e], m_count = offsets[e + 1] - m_start;
    const unsigned int m0 = (t & 0xFFFFu) * BM256_M;
    const unsigned int rows_left = min((unsigned int)m_count - m0, BM256_M);
    const unsigned int n0 = blockIdx.x * BM256_N;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    if (tid < BM256_M) {
        sm.tok[tid] = tid < rows_left ? (rows ? rows[m_start + m0 + tid] : (int)(m_start + m0 + tid)) : 0;
    }
    __syncthreads();

    const unsigned char* B = codes + (size_t)e * N * (K >> 1);
    const unsigned char* S = scales + (size_t)e * N * (K >> 4);
    float acc[16][4];
    bm256_tile<2, false>(sm, acc, A, As, B, S, n0, K, rows_left, 0u);

    // Stage packed NVFP4 (128 x 64 B = 8 KB) and scales (128 x 8 B = 1 KB) in sm_raw
    // for 100% coalesced uint4 / uint2 stores (512 threads = 1 uint4 each!).
    // sm.tok is at offset 55296, whereas s_q + s_s only use [0..9216), so sm.tok is untouched!
    __syncthreads();
    unsigned char (*s_q)[64] = (unsigned char (*)[64])sm_raw;
    unsigned char (*s_s)[8] = (unsigned char (*)[8])(sm_raw + BM256_M * 64u);
    const float g = s2[e];
    const float icg = __frcp_rn(cg), icu = __frcp_rn(cu);
    const float inv_scale_factor = __frcp_rn(outer_out * 6.0f);
#pragma unroll
    for (unsigned int h = 0; h < 2u; ++h) {
#pragma unroll
        for (unsigned int mt = 0; mt < 4u; ++mt) {
            const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
            const bool valid_r = lr < rows_left;
            const float rs = valid_r ? (a_outer ? __fmul_rn(a_outer[sm.tok[lr]], g) : g) : 0.0f;
            float sv[4], mx = 0.0f;
#pragma unroll
            for (unsigned int j = 0; j < 4u; ++j) {
                const float* a = acc[mt * 4u + j];
                sv[j] = valid_r ? bm256_situ(__fmul_rn(a[2 * h], rs), __fmul_rn(a[2 * h + 1], rs), icg, cg, icu, cu) : 0.0f;
                mx = fmaxf(mx, fabsf(sv[j]));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            __nv_fp8_e4m3 f8(mx * inv_scale_factor);
            const float sf_dec = __fmul_rn((float)f8, outer_out);
            const float inv = sf_dec > 0.0f ? __frcp_rn(sf_dec) : 0.0f;
            if (valid_r && c == 0u) s_s[lr][wn] = f8.__x;
#pragma unroll
            for (unsigned int j = 0; j < 4u; ++j) {
                const float v_me = __fmul_rn(sv[j], inv);
                const float v_peer = __shfl_xor_sync(0xffffffffu, v_me, 1);
                if (valid_r && (c & 1u) == 0u) {
                    unsigned int qb;
                    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b; }"
                        : "=r"(qb) : "f"(v_me), "f"(v_peer));
                    s_q[lr][wn * 8u + j * 2u + (c >> 1)] = (unsigned char)qb;
                }
            }
        }
    }
    __syncthreads();
    const unsigned int I = N >> 1;
    const unsigned int r = tid >> 2, seg = tid & 3u;
    if (r < rows_left) {
        const size_t grow = (size_t)m_start + m0 + r;
        *(uint4*)(q_out + grow * (I >> 1) + (n0 >> 2) + seg * 16u) = *(const uint4*)&s_q[r][seg * 16u];
    }
    if (tid < rows_left) {
        const size_t grow = (size_t)m_start + m0 + tid;
        *(uint2*)(s_out + grow * (I >> 4) + (n0 >> 5)) = *(const uint2*)&s_s[tid][0];
    }
}

// BM=128 BN=256 STAGES=2 MoE down W4A4 GEMM with scalar a_outer_const (matches gate_up_bm256).
// grid (N / 256, max_row_tiles_128), block 512, dyn SMEM = sizeof(Bm256Smem<2>) = 55,808 B.
extern "C" __global__ void __launch_bounds__(512, 1) inkling2_moe_gemm_w4a4_bm256(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As, const float a_outer_const,
    const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales, const float* __restrict__ s2,
    __nv_bfloat16* __restrict__ C, const int* __restrict__ offsets, const int* __restrict__ tiles,
    const unsigned int N, const unsigned int K) {
    atlas_pdl_enter();
    extern __shared__ __align__(16) unsigned char sm_raw[];
    Bm256Smem<2>& sm = *(Bm256Smem<2>*)sm_raw;
    const unsigned int n_tiles = (unsigned int)*(const volatile int*)&tiles[0];
    if (blockIdx.y >= n_tiles) return;
    const unsigned int t = (unsigned int)tiles[1 + blockIdx.y], e = t >> 16;
    const int m_start = offsets[e], m_count = offsets[e + 1] - m_start;
    const unsigned int m0 = (t & 0xFFFFu) * BM256_M;
    const unsigned int rows_left = min((unsigned int)m_count - m0, BM256_M);
    const unsigned int n0 = blockIdx.x * BM256_N;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const size_t m_base = (size_t)m_start + m0;

    const unsigned char* B = codes + (size_t)e * N * (K >> 1);
    const unsigned char* S = scales + (size_t)e * N * (K >> 4);
    float acc[16][4];
    bm256_tile<2, true>(sm, acc, A, As, B, S, n0, K, rows_left, m_base);

    const float g = __fmul_rn(a_outer_const, s2[e]);
    __nv_bfloat16 (*cs)[256] = (__nv_bfloat16 (*)[256])sm_raw; // 64 x 256 x 2 B = 32 KB
#pragma unroll
    for (unsigned int sl = 0; sl < 2u; ++sl) {
        const unsigned int r_lo = sl * 64u;
        if (r_lo >= rows_left) break;
        const unsigned int sl_rows = min(64u, rows_left - r_lo);
        __syncthreads();
        if (wm == sl) {
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
#pragma unroll
                for (unsigned int mt = 0; mt < 4u; ++mt) {
                    const unsigned int lr = mt * 16u + q + 8u * h;
                    if (lr >= sl_rows) continue;
#pragma unroll
                    for (unsigned int j = 0; j < 4u; ++j) {
                        const float* a = acc[mt * 4u + j];
                        *(__nv_bfloat162*)&cs[lr][(wn * 4u + j) * 8u + 2u * c] =
                            __floats2bfloat162_rn(__fmul_rn(a[2 * h], g), __fmul_rn(a[2 * h + 1], g));
                    }
                }
            }
        }
        __syncthreads();
        // 64 rows x 32 uint4/row = 2048 uint4 = 4 per thread
#pragma unroll
        for (unsigned int step = 0; step < 4u; ++step) {
            const unsigned int i = step * 512u + tid;
            const unsigned int lr = i >> 5, cv = (i & 31u) << 3;
            if (lr < sl_rows) {
                *(uint4*)(C + (size_t)(m_start + m0 + r_lo + lr) * N + n0 + cv) = *(const uint4*)&cs[lr][cv];
            }
        }
    }
}

__device__ __forceinline__ size_t bm256_sf_swz(unsigned int r, unsigned int kb, unsigned int k_blks_pad) {
    return ((size_t)(r >> 7) * (k_blks_pad >> 2) + (kb >> 2)) * 512u
           + (r & 31u) * 16u + ((r >> 5) & 3u) * 4u + (kb & 3u);
}

// One-time load-time swizzle of [R, K_blks] UE4M3 weight scales into cuBLASLt 128x4 layout.
// grid (ceil(R_pad * K_blks_pad / 256)), block 256.
extern "C" __global__ void inkling2_swizzle_sf_nvfp4(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
    const unsigned int R, const unsigned int K_blks) {
    atlas_pdl_enter();
    const unsigned int R_pad = (R + 127u) & ~127u;
    const unsigned int K_pad = (K_blks + 3u) & ~3u;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)R_pad * K_pad;
    if (idx >= total) return;
    const unsigned int r = (unsigned int)(idx / K_pad);
    const unsigned int kb = (unsigned int)(idx % K_pad);
    const unsigned char v = (r < R && kb < K_blks) ? src[(size_t)r * K_blks + kb] : 0u;
    dst[bm256_sf_swz(r, kb, K_pad)] = v;
}

// Single-pass streaming BF16 [rows, K] -> packed NVFP4 q [rows, K/2] + 128x4 swizzled
// cuBLASLt scale buffer s_swz [M_pad, K_blks_pad] with fixed per-tensor inv_g_a.
// One thread per 16-element block (handles padding rows/cols in the same pass).
// grid (ceil(M_pad * K_blks_pad / 256)), block 256.
extern "C" __global__ void __launch_bounds__(256) inkling2_quant_fp4_swizzled(
    const __nv_bfloat16* __restrict__ x, unsigned char* __restrict__ q, unsigned char* __restrict__ s_swz,
    const unsigned int rows, const unsigned int K, const float inv_g_a) {
    atlas_pdl_enter();
    const unsigned int k_blks = K >> 4;
    const unsigned int k_pad = (k_blks + 3u) & ~3u;
    const unsigned int m_pad = (rows + 127u) & ~127u;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)m_pad * k_pad) return;
    const unsigned int r = (unsigned int)(idx / k_pad);
    const unsigned int kb = (unsigned int)(idx % k_pad);
    if (r >= rows || kb >= k_blks) {
        s_swz[bm256_sf_swz(r, kb, k_pad)] = 0u;
        return;
    }
    const __nv_bfloat16* p = x + (size_t)r * K + (size_t)kb * 16u;
    const uint4 w0 = ((const uint4*)p)[0], w1 = ((const uint4*)p)[1];
    const unsigned int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[16], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[2 * k] = __uint_as_float(w[k] << 16);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    __nv_fp8_e4m3 f8(amax * (inv_g_a * (1.0f / 6.0f)));
    s_swz[bm256_sf_swz(r, kb, k_pad)] = f8.__x;
    const float dec = __fmul_rn((float)f8, __frcp_rn(inv_g_a));
    const float inv = dec > 0.0f ? __frcp_rn(dec) : 0.0f;
    unsigned int p0 = 0u, p1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int b;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b) : "f"(__fmul_rn(v[2 * k], inv)), "f"(__fmul_rn(v[2 * k + 1], inv)));
        p0 |= b << (8 * k);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int b;
        asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
            : "=r"(b) : "f"(__fmul_rn(v[8 + 2 * k], inv)), "f"(__fmul_rn(v[8 + 2 * k + 1], inv)));
        p1 |= b << (8 * k);
    }
    ((uint2*)(q + (size_t)r * (K >> 1)))[kb] = make_uint2(p0, p1);
}
#endif
