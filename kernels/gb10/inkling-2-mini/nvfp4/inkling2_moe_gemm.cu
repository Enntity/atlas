// SPDX-License-Identifier: AGPL-3.0-only

// Inkling 2 routed experts for prefill rows: grouped GEMMs C[m, n] = sum_k A[row(m), k] * W_e[n, k]
// over the rows m of each expert e (the moe_sort_by_expert order), at the checkpoint's
// declared numerics. The rows are quantized first (inkling2_moe_prefill.cu): NVFP4 rows
// for the NVFP4 experts (W4A4, mma.sync kind::mxf4nvf4) and MXFP8 rows for the MXFP8
// experts (W8A8, kind::mxf8f6f4), both against the experts as the checkpoint stores them
// (codes [E, N, K/2] or [E, N, K], block scales [E, N, K/16] or [E, N, K/32]), on the
// 128 x 128 tile of common/nvfp4_w4a4_tile.cuh. Rows are gathered through `rows` (sorted
// -> source row) or taken in order when it is NULL; inkling2_moe_tiles lists the CTAs'
// (expert, row tile) pairs.

#include "../../common/atlas_pdl.cuh"
#include "../../common/bf16mma_dequant.cuh"
#include "../../common/nvfp4_w4a4_tile.cuh"
#include <cuda_bf16.h>

// The row tiles of the experts' sorted rows, 128 rows each, for the grouped W4A4 / W8A8
// GEMMs: tiles[0] = their number, tiles[1 + t] = expert << 16 | tile index within the
// expert; done[0 .. n_done) zeroed (inkling2_moe_fused_gate_up_fp4's row-tile counters and
// work counter; done may be NULL). One block of up to 1024 experts. grid (1), block E rounded up to a warp.
extern "C" __global__ void __launch_bounds__(1024) inkling2_moe_tiles(const int* __restrict__ offsets,
                                                                       int* __restrict__ tiles, const unsigned int E,
                                                                       int* __restrict__ done, const unsigned int n_done) {
    atlas_pdl_enter();
    if (done)
        for (unsigned int i = threadIdx.x; i < n_done; i += blockDim.x) done[i] = 0;
    __shared__ int warp_sums[32];
    const unsigned int e = threadIdx.x, lane = e % 32, warp = e / 32;
    const int n = e < E ? (offsets[e + 1] - offsets[e] + W4_BM - 1) / W4_BM : 0;
    int incl = n;   // inclusive scan within the warp, then across warps
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)lane >= o) incl += v;
    }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    int before = 0;
    for (unsigned int w = 0; w < warp; w++) before += warp_sums[w];
    const int start = before + incl - n;
    for (int i = 0; i < n; i++) tiles[1 + start + i] = (int)(e << 16) | i;
    if (e == blockDim.x - 1) tiles[0] = start + n;
}

// The grouped W4A4 / W8A8 tile of one (column tile, row tile, expert): rows quantized
// by this file's quantizers, experts as stored; C = BF16(acc * outer[row] * s2[e]),
// or BF16(acc) for MXFP8 (no outer or global scales).
template <bool MX8>
__device__ __forceinline__ void ink_moe_lowp(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As, const float* __restrict__ outer,
    const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
    const float* __restrict__ s2, __nv_bfloat16* __restrict__ C, const int* __restrict__ offsets,
    const int* __restrict__ tiles, const int* __restrict__ rows, const unsigned int N, const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    atlas_pdl_enter();
    // this CTA's (expert, row tile) from inkling2_moe_tiles
    if (blockIdx.y >= (unsigned int)tiles[0]) return;
    const unsigned int t = (unsigned int)tiles[1 + blockIdx.y], e = t >> 16;
    const int m_start = offsets[e], m_count = offsets[e + 1] - m_start;
    const unsigned int m0 = (t & 0xFFFFu) * W4_BM;
    const unsigned int rows_left = min((unsigned int)m_count - m0, (unsigned int)W4_BM), n0 = blockIdx.x * 128;
    w4_rows(sm, rows, (unsigned int)m_start + m0, rows_left);
    const unsigned long long ne = (unsigned long long)e * N;
    const unsigned char* B = codes + ne * (MX8 ? K : K / 2);
    const unsigned char* S = scales + ne * (MX8 ? K / 32 : K / 16);
    float acc[16][4];
    w4_tile<MX8>(sm, acc, A, As, K, rows_left, B, S, n0, B, S, n0 + 64);
    // Coalesced SMEM-staged BF16 epilogue reusing sm.a + sm.b (32,768 B = 128 x 128 x 2 B)
    // to emit full 16-byte uint4 coalesced stores (eliminates 4x partial-sector write amplification).
    __syncthreads();
    __nv_bfloat16 (*c_smem)[128] = (__nv_bfloat16 (*)[128])&sm.a[0][0][0];
    const float g = MX8 ? 1.0f : s2[e];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
#pragma unroll
    for (unsigned int h = 0; h < 2; ++h) {
#pragma unroll
        for (unsigned int mt = 0; mt < 4; ++mt) {
            const unsigned int lr = wm * 64 + mt * 16 + q + 8 * h;
            if (lr >= rows_left) continue;
            const float rs = MX8 ? 1.0f : __fmul_rn(outer[sm.tok[lr]], g);
#pragma unroll
            for (unsigned int j = 0; j < 4; ++j) {
                const unsigned int col = w4_nt(wn, j) * 8 + 2 * c;
                const float* a = acc[mt * 4 + j];
                *(__nv_bfloat162*)&c_smem[lr][col] =
                    __floats2bfloat162_rn(__fmul_rn(a[2 * h], rs), __fmul_rn(a[2 * h + 1], rs));
            }
        }
    }
    __syncthreads();
    const unsigned int r_base = tid >> 4, c_vec = (tid & 15u) << 3;
#pragma unroll
    for (unsigned int step = 0; step < 8u; ++step) {
        const unsigned int lr = step * 16u + r_base;
        if (lr < rows_left) {
            *(uint4*)(C + ((unsigned long long)m_start + m0 + lr) * N + n0 + c_vec) =
                *(const uint4*)&c_smem[lr][c_vec];
        }
    }
}

// The checkpoint's own NVFP4 experts at its declared numerics (W4A4): rows
// quantized by inkling2_quant_fp4 / inkling2_moe_fused_gate_up_fp4 (codes [*, K/2],
// E4M3 scales [*, K/16], outer scales [*]) against the experts as stored, on
// the E2M1 tensor cores (nvfp4_w4a4_tile.cuh, 128 x 128 tiles);
// C[m, n] = BF16(acc * (outer[row(m)] * s2[e])), as vLLM's Inkling 2 expert
// GEMM scales it. grid (N / 128, ceil(rows / 128) + E), block 256: blockIdx.y indexes
// the row tiles inkling2_moe_tiles lists (the rest return).
extern "C" __global__ void __launch_bounds__(256, 2) inkling2_moe_gemm_w4a4(
    const unsigned char* __restrict__ A,       // [source rows, K/2]
    const unsigned char* __restrict__ As,      // [source rows, K/16]
    const float* __restrict__ outer,           // [source rows]
    const unsigned char* __restrict__ codes,   // [E, N, K/2]
    const unsigned char* __restrict__ scales,  // [E, N, K/16]
    const float* __restrict__ s2,              // [E]
    __nv_bfloat16* __restrict__ C,             // [sorted rows, N]
    const int* __restrict__ offsets,           // [E + 1]
    const int* __restrict__ tiles,             // inkling2_moe_tiles
    const int* __restrict__ rows,              // [sorted rows] -> source row, or NULL
    const unsigned int N,
    const unsigned int K
) {
    ink_moe_lowp<false>(A, As, outer, codes, scales, s2, C, offsets, tiles, rows, N, K);
}

// The checkpoint's MXFP8 experts at its declared numerics (W8A8): rows quantized by
// inkling2_quant_mxfp8 / inkling2_moe_fused_gate_up_mx8 (E4M3 [*, K], UE8M0 scales
// [*, K/32]) against the experts as stored (codes [E, N, K], scales [E, N, K/32]) on
// kind::mxf8f6f4; C[m, n] = BF16(acc). Same grid as inkling2_moe_gemm_w4a4.
extern "C" __global__ void __launch_bounds__(256, 2) inkling2_moe_gemm_w8a8(
    const unsigned char* __restrict__ A,       // [source rows, K]
    const unsigned char* __restrict__ As,      // [source rows, K/32]
    const unsigned char* __restrict__ codes,   // [E, N, K]
    const unsigned char* __restrict__ scales,  // [E, N, K/32]
    __nv_bfloat16* __restrict__ C,             // [sorted rows, N]
    const int* __restrict__ offsets,           // [E + 1]
    const int* __restrict__ tiles,             // inkling2_moe_tiles
    const int* __restrict__ rows,              // [sorted rows] -> source row, or NULL
    const unsigned int N,
    const unsigned int K
) {
    ink_moe_lowp<true>(A, As, nullptr, codes, scales, nullptr, C, offsets, tiles, rows, N, K);
}

// Lossless W4A16 dense projection: BF16 activations A[M, K] x untransposed NVFP4
// weights (codes[N, K/2], scales[N, K/16], scalar scale2) -> BF16 C[M, N].
// 2-stage cp.async pipeline over BM=64, BN=64, BK=64 (128 threads = 2x2 warps,
// 20.5 KB SMEM -> 4 CTAs/SM), exact register dequant via bm_dequant4 + m16n8k16
// BF16 MMA. Zero activation quantization, zero acceptance loss, 1/4 DRAM reads
// of BF16 cuBLASLt. Requires N % 64 == 0, K % 64 == 0, 16B-aligned A/codes,
// 4B-aligned scales. grid (N / 64, ceil(M / 64), 1), block 128.
struct W4A16DenseSmem {
    __nv_bfloat16 sa[2][64][64];
    unsigned char sb[2][64][32];
    unsigned char ss[2][64][4];
};

extern "C" __global__ void __launch_bounds__(128, 4) inkling2_dense_gemm_w4a16(
    const __nv_bfloat16* __restrict__ A,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float scale2,
    __nv_bfloat16* __restrict__ C,
    const unsigned int M,
    const unsigned int N,
    const unsigned int K
) {
    atlas_pdl_enter();
    __shared__ __align__(16) W4A16DenseSmem sm;
    const unsigned int m0 = blockIdx.y * 64u;
    if (m0 >= M) return;
    const unsigned int rows_left = min(64u, M - m0);
    const unsigned int n0 = blockIdx.x * 64u;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int wm = warp >> 1, wn = warp & 1u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int steps = K / 64u, kh = K / 2u, ks = K / 16u;

    auto issue = [&](unsigned int s, unsigned int buf) {
        if (s < steps) {
            const unsigned int ko = s * 64u;
#pragma unroll
            for (unsigned int i = tid; i < 64u * 8u; i += 128u) {
                const unsigned int r = i >> 3, j = i & 7u;
                const bool valid = r < rows_left;
                const void* src = A + (size_t)(m0 + (valid ? r : 0u)) * K + ko + 8u * j;
                w4_cp16(&sm.sa[buf][r][8u * (j ^ (r & 7u))], src, valid);
            }
            {
                const unsigned int col = tid >> 1, j = tid & 1u;
                const void* src = codes + (size_t)(n0 + col) * kh + s * 32u + 16u * j;
                w4_cp16(&sm.sb[buf][col][16u * j], src, true);
            }
            if (tid < 64u) {
                const void* src = scales + (size_t)(n0 + tid) * ks + s * 4u;
                w4_cps<4>(&sm.ss[buf][tid][0], src, true);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    issue(0u, 0u);
    for (unsigned int s = 0; s < steps; ++s) {
        const unsigned int buf = s & 1u;
        issue(s + 1u, buf ^ 1u);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

        unsigned int sc[4][4];
#pragma unroll
        for (unsigned int nt = 0; nt < 4; ++nt) {
            const unsigned int nc = wn * 32u + nt * 8u + g;
            const unsigned int s4 = *(const unsigned int*)&sm.ss[buf][nc][0];
            bm_scales(s4, sc[nt]);
        }
#pragma unroll
        for (unsigned int kk = 0; kk < 4; ++kk) {
            unsigned int a[2][4];
#pragma unroll
            for (unsigned int mt = 0; mt < 2; ++mt) {
                const unsigned int rl = wm * 32u + mt * 16u + (lane & 7u) + 8u * ((lane >> 3) & 1u);
                const unsigned int ch = 2u * kk + (lane >> 4);
                w4_ldsm_x4(&sm.sa[buf][rl][8u * (ch ^ (rl & 7u))], a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            }
#pragma unroll
            for (unsigned int p = 0; p < 2; ++p) {
                const unsigned int nt0 = 2u * p, nt1 = nt0 + 1u;
                const unsigned int nc0 = wn * 32u + nt0 * 8u + g;
                const unsigned int nc1 = wn * 32u + nt1 * 8u + g;
                const unsigned int bo = 8u * kk + c;
                const unsigned int w =
                    (unsigned int)sm.sb[buf][nc0][bo]
                    | ((unsigned int)sm.sb[buf][nc0][bo + 4u] << 8)
                    | ((unsigned int)sm.sb[buf][nc1][bo] << 16)
                    | ((unsigned int)sm.sb[buf][nc1][bo + 4u] << 24);
                const unsigned int svec[4] = {sc[nt0][kk], sc[nt0][kk], sc[nt1][kk], sc[nt1][kk]};
                unsigned int d[4];
                bm_dequant4(w, svec, d);
#pragma unroll
                for (unsigned int mt = 0; mt < 2; ++mt) {
                    bm_mma(acc[mt][nt0], a[mt][0], a[mt][1], a[mt][2], a[mt][3], d[0], d[1]);
                    bm_mma(acc[mt][nt1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], d[2], d[3]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    const float fscale = __fmul_rn(scale2, 256.0f);
#pragma unroll
    for (unsigned int mt = 0; mt < 2; ++mt) {
        const unsigned int r0 = wm * 32u + mt * 16u + g;
        const unsigned int r1 = r0 + 8u;
        const bool v0 = r0 < rows_left, v1 = r1 < rows_left;
        __nv_bfloat16* out0 = C + (size_t)(m0 + r0) * N;
        __nv_bfloat16* out1 = C + (size_t)(m0 + r1) * N;
#pragma unroll
        for (unsigned int nt = 0; nt < 4; ++nt) {
            const unsigned int col = n0 + wn * 32u + nt * 8u + 2u * c;
            if (v0)
                *(__nv_bfloat162*)&out0[col] = __floats2bfloat162_rn(
                    __fmul_rn(acc[mt][nt][0], fscale), __fmul_rn(acc[mt][nt][1], fscale));
            if (v1)
                *(__nv_bfloat162*)&out1[col] = __floats2bfloat162_rn(
                    __fmul_rn(acc[mt][nt][2], fscale), __fmul_rn(acc[mt][nt][3], fscale));
        }
    }
}

// Dense NVFP4 W4A4 prefill GEMM: pre-quantized NVFP4 activations A[M, K/2] (As[M, K/16],
// a_outer[M]) x Spark NVFP4 weights (codes[N, K/2], scales[N, K/16], scalar scale2) -> BF16 C[M, N].
// Uses fast BK=128 STAGES=2 pipeline (w4_tile<false>), GROUP_M=8 L2 swizzle, and coalesced uint4 SMEM epilogue.
// Requires N % 128 == 0, K % 128 == 0, 16B-aligned A/codes/C, 8B-aligned As/scales.
// grid (ceil(M / 128) * (N / 128), 1, 1), block 256.
extern "C" __global__ void __launch_bounds__(256, 2) inkling2_dense_gemm_w4a4(
    const unsigned char* __restrict__ A,
    const unsigned char* __restrict__ As,
    const float* __restrict__ a_outer,
    const unsigned char* __restrict__ codes,
    const unsigned char* __restrict__ scales,
    const float scale2,
    __nv_bfloat16* __restrict__ C,
    const unsigned int M,
    const unsigned int N,
    const unsigned int K
) {
    atlas_pdl_enter();
    __shared__ __align__(16) W4Smem sm;
    const unsigned int m_tiles = (M + W4_BM - 1u) / W4_BM;
    const unsigned int n_tiles = N / 128u;
    constexpr unsigned int GROUP_M = 8u;
    const unsigned int tiles_per_group = GROUP_M * n_tiles;
    const unsigned int group_id = blockIdx.x / tiles_per_group;
    const unsigned int first_m = group_id * GROUP_M;
    const unsigned int group_m = min(GROUP_M, m_tiles - first_m);
    const unsigned int in_group = blockIdx.x % tiles_per_group;
    const unsigned int mt_id = first_m + (in_group % group_m);
    const unsigned int nt_id = in_group / group_m;

    const unsigned int m0 = mt_id * W4_BM;
    const unsigned int n0 = nt_id * 128u;
    if (m0 >= M || n0 >= N) return;
    const unsigned int rows_left = min((unsigned int)W4_BM, M - m0);
    w4_rows(sm, nullptr, m0, rows_left);

    float acc[16][4];
    w4_tile<false>(sm, acc, A, As, K, rows_left, codes, scales, n0, codes, scales, n0 + 64u);

    // Coalesced SMEM-staged BF16 epilogue reusing sm.a + sm.b (32,768 B = 128 x 128 x 2 B).
    __syncthreads();
    __nv_bfloat16 (*c_smem)[128] = (__nv_bfloat16 (*)[128])&sm.a[0][0][0];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
#pragma unroll
    for (unsigned int h = 0; h < 2; ++h) {
#pragma unroll
        for (unsigned int mt = 0; mt < 4; ++mt) {
            const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
            if (lr >= rows_left) continue;
            const float rs = __fmul_rn(a_outer[m0 + lr], scale2);
#pragma unroll
            for (unsigned int j = 0; j < 4; ++j) {
                const unsigned int col = w4_nt(wn, j) * 8u + 2u * c;
                const float* a = acc[mt * 4 + j];
                *(__nv_bfloat162*)&c_smem[lr][col] =
                    __floats2bfloat162_rn(__fmul_rn(a[2 * h], rs), __fmul_rn(a[2 * h + 1], rs));
            }
        }
    }
    __syncthreads();
    const unsigned int r_base = tid >> 4, c_vec = (tid & 15u) << 3;
#pragma unroll
    for (unsigned int step = 0; step < 8u; ++step) {
        const unsigned int r = step * 16u + r_base;
        if (r < rows_left) {
            *(uint4*)(C + (size_t)(m0 + r) * N + n0 + c_vec) = *(const uint4*)&c_smem[r][c_vec];
        }
    }
}
