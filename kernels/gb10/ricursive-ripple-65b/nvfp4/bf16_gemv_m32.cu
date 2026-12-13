// SPDX-License-Identifier: AGPL-3.0-only
//
// Small-M BF16 GEMV for M <= 32 rows (DFlash verify width) on sm_121:
// C[m, n] (row stride ldc) = sum_k A[m, k] * W[n, k], FP32 accumulation.
// `qg_hd` > 0 splits a gated q_proj's per-head [Q_h | G_h] output columns into
// [Q_all | G_all] on store (fusing `deinterleave_qg`); 0 stores as computed.
//
// Ripple keeps attention in BF16 (Strict), and its q|gate (20480 x 5120) and
// o (5120 x 10240) projections dominate the verify step. cuBLASLt's 64x64
// tiles at M = 32 stream them at ~175 GB/s. Here a CTA owns 32 weight rows
// for all M rows: the weight panel streams through shared memory with 16-byte
// cp.async (stages of 256 K values in flight), activations are read from
// L2 (every CTA reads the same small A), and the 4 warps split each stage's
// K and reduce through shared memory. `mma.sync.m16n8k16` BF16. The tile
// macros are tuned on GB10 (examples: kbench sweep); the host op's grid uses
// the same B16G_BN.
//
// A: [M, K] row-major BF16. W: [N, K] row-major BF16. K % 256 == 0.
// Grid: (ceil(N/16)). Block: 128.

#include "atlas_pdl_touch.cuh"
#include <cuda_bf16.h>
#include <stdint.h>

#define B16G_TOUCH_CTAS 96u

#ifndef B16G_STAGES
#define B16G_STAGES 4
#endif
#ifndef B16G_BN
#define B16G_BN 16                       // GB10 sweep: 4 stages x 16 rows x KK 4 best
#endif
#ifndef B16G_KK
#define B16G_KK 4                        // k16 MMA steps per warp per stage
#endif
#define B16G_KS (4 * 16 * B16G_KK)       // K values per stage (4 warps)
#define B16G_PITCH (B16G_KS * 2 + 16)    // bytes; pad: 8 rows x 4 lanes -> 32 banks

__device__ __forceinline__ void b16g_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// L1-allocating copies (.ca): on GB10 the .cg (L2-only) form of this
// pipeline streams at ~192 GB/s, .ca at ~238 (pure-read roofline ~240).
__device__ __forceinline__ void b16g_cp16(void* dst, const void* src) {
    unsigned d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0],[%1],16;\n" : : "r"(d), "l"(src));
}

template <int MF, int BN = B16G_BN, int KK = B16G_KK, int STAGES = B16G_STAGES>
__device__ __forceinline__ void bf16_gemv_m32_impl(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, int ldc, int qg_hd,
    unsigned bx, uint8_t (&sW)[STAGES][BN][4 * 16 * KK * 2 + 16]) {
    constexpr int NF = BN / 8;
    constexpr int KS = 4 * 16 * KK;

    const unsigned t = threadIdx.x;
    const unsigned warp = t / 32, lane = t % 32;
    const unsigned gid = lane >> 2, tid = lane & 3u;
    const unsigned n0 = bx * BN;
    const unsigned Mm1 = (unsigned)(M - 1), Nm1 = (unsigned)(N - 1);
    const unsigned stages = (unsigned)K / KS;
    const uint8_t* Wb = reinterpret_cast<const uint8_t*>(W);
    const size_t row_bytes = (size_t)K * 2;

    auto load = [&](unsigned buf, unsigned st) {
        const size_t kb = (size_t)st * KS * 2;
        constexpr unsigned CPR = KS * 2 / 16;  // 16-byte chunks per row
#pragma unroll
        for (unsigned c = t; c < BN * CPR; c += 128u) {
            const unsigned r = c / CPR, off = (c % CPR) << 4;
            b16g_cp16(&sW[buf][r][off], Wb + (size_t)min(n0 + r, Nm1) * row_bytes + kb + off);
        }
    };

    const uint32_t* a_lo[MF];
    const uint32_t* a_hi[MF];
#pragma unroll
    for (int mf = 0; mf < MF; mf++) {
        a_lo[mf] = reinterpret_cast<const uint32_t*>(A + (size_t)min(mf * 16u + gid, Mm1) * K);
        a_hi[mf] = reinterpret_cast<const uint32_t*>(A + (size_t)min(mf * 16u + gid + 8u, Mm1) * K);
    }

    float acc[MF][NF][4];
#pragma unroll
    for (int mf = 0; mf < MF; mf++)
#pragma unroll
        for (int nf = 0; nf < NF; nf++)
            acc[mf][nf][0] = acc[mf][nf][1] = acc[mf][nf][2] = acc[mf][nf][3] = 0.0f;

#pragma unroll
    for (unsigned s = 0; s < (unsigned)(STAGES - 1); s++) {
        if (s < stages) load(s, s);
        asm volatile("cp.async.commit_group;");
    }
    for (unsigned st = 0; st < stages; st++) {
        asm volatile("cp.async.wait_group %0;" : : "n"(STAGES - 2));
        __syncthreads();
        const unsigned buf = st % STAGES;
#pragma unroll
        for (int kk = 0; kk < KK; kk++) {
            const unsigned kl = (warp * KK + kk) * 16u;      // K within the stage
            const unsigned kg = st * KS + kl;                // global K
            uint32_t a[MF][4];
#pragma unroll
            for (int mf = 0; mf < MF; mf++) {
                a[mf][0] = __ldg(a_lo[mf] + (kg + 2u * tid) / 2u);
                a[mf][1] = __ldg(a_hi[mf] + (kg + 2u * tid) / 2u);
                a[mf][2] = __ldg(a_lo[mf] + (kg + 8u + 2u * tid) / 2u);
                a[mf][3] = __ldg(a_hi[mf] + (kg + 8u + 2u * tid) / 2u);
            }
#pragma unroll
            for (int nf = 0; nf < NF; nf++) {
                const uint8_t* row = &sW[buf][nf * 8u + gid][0];
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (kl + 2u * tid) * 2u);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (kl + 8u + 2u * tid) * 2u);
#pragma unroll
                for (int mf = 0; mf < MF; mf++)
                    b16g_mma(acc[mf][nf], a[mf][0], a[mf][1], a[mf][2], a[mf][3], b0, b1);
            }
        }
        const unsigned nx = st + STAGES - 1;
        if (nx < stages) load(nx % STAGES, nx);
        asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    constexpr int PER_LANE = MF * NF * 4;
    static_assert(2 * PER_LANE * 32 * sizeof(float) <= sizeof(sW), "reduction scratch");
    static_assert(BN % 8 == 0, "panel rows");
    float (*red)[PER_LANE][32] = reinterpret_cast<float (*)[PER_LANE][32]>(&sW[0][0][0]);
    auto put = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int nf = 0; nf < NF; nf++)
#pragma unroll
                for (int j = 0; j < 4; j++) red[slot][(mf * NF + nf) * 4 + j][lane] = acc[mf][nf][j];
    };
    auto add = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int nf = 0; nf < NF; nf++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[mf][nf][j] += red[slot][(mf * NF + nf) * 4 + j][lane];
    };
    if (warp >= 2) put(warp - 2);
    __syncthreads();
    if (warp < 2) add(warp);
    __syncthreads();
    if (warp == 1) put(0);
    __syncthreads();
    if (warp != 0) return;
    add(0);

#pragma unroll
    for (int mf = 0; mf < MF; mf++)
#pragma unroll
        for (int nf = 0; nf < NF; nf++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const unsigned m = mf * 16u + gid + ((j & 2) ? 8u : 0u);
                const unsigned n = n0 + nf * 8u + tid * 2u + (j & 1);
                if (m < (unsigned)M && n < (unsigned)N) {
                    // qg_hd > 0: W rows are per-head [Q_h | G_h] (gated q_proj);
                    // store split as [Q_all | G_all], as deinterleave_qg would.
                    unsigned col = n;
                    if (qg_hd > 0) {
                        const unsigned g2 = 2u * (unsigned)qg_hd, h = n / g2, r = n % g2;
                        col = (r < (unsigned)qg_hd) ? h * qg_hd + r : (unsigned)N / 2u + h * qg_hd + (r - qg_hd);
                    }
                    C[(size_t)m * ldc + col] = __float2bfloat16(acc[mf][nf][j]);
                }
            }
}

// PDL entry: the first B16G_TOUCH_CTAS CTAs pull their panels' first
// B16G_STAGES stages into L2 while the predecessor finishes (weights only;
// the second region is empty).
extern "C" __global__ void __launch_bounds__(128) bf16_gemv_m32(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, int ldc, int qg_hd) {
    __shared__ __align__(16) uint8_t sW[B16G_STAGES][B16G_BN][B16G_PITCH];
    atlas_pdl_enter_touch({W, B16G_STAGES * B16G_KS * 2u, (unsigned long long)K * 2u}, {W, 0u, 0ull},
                          min((unsigned)N, B16G_TOUCH_CTAS * B16G_BN), blockIdx.x, B16G_TOUCH_CTAS);
    if (M <= 16) {
        bf16_gemv_m32_impl<1>(A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else if (M <= 32) {
        bf16_gemv_m32_impl<2>(A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else if (M <= 48) {
        bf16_gemv_m32_impl<3>(A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else {
        bf16_gemv_m32_impl<4>(A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    }
}

// Narrow-N (N <= 512: router, k/v, shared gate/up) exact twin with BN=8 (2x CTAs on 48 SMs,
// bit-identical K reduction to bf16_gemv_m32) and MF=1..4 specialization for M <= 64.
extern "C" __global__ void __launch_bounds__(128) bf16_gemv_m32_bn8(
    const __nv_bfloat16* __restrict__ A, const unsigned char* __restrict__ W,
    __nv_bfloat16* __restrict__ C, int M, int N, int K, int ldc, int qg_hd) {
    __shared__ __align__(16) uint8_t sW[B16G_STAGES][8][B16G_PITCH];
    atlas_pdl_enter_touch({W, B16G_STAGES * B16G_KS * 2u, (unsigned long long)K * 2u}, {W, 0u, 0ull},
                          min((unsigned)N, B16G_TOUCH_CTAS * 8u), blockIdx.x, B16G_TOUCH_CTAS);
    if (M <= 16) {
        bf16_gemv_m32_impl<1, 8, B16G_KK, B16G_STAGES>(
            A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else if (M <= 32) {
        bf16_gemv_m32_impl<2, 8, B16G_KK, B16G_STAGES>(
            A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else if (M <= 48) {
        bf16_gemv_m32_impl<3, 8, B16G_KK, B16G_STAGES>(
            A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    } else {
        bf16_gemv_m32_impl<4, 8, B16G_KK, B16G_STAGES>(
            A, reinterpret_cast<const __nv_bfloat16*>(W), C, M, N, K, ldc, qg_hd, blockIdx.x, sW);
    }
}

// Dual narrow-N (e.g. K + V projections) in a single launch: grid = (2 * ceil(N/8), 1, 1).
// Bit-identical to two bf16_gemv_m32_bn8 launches with better SM wave fill on 48 SMs.
extern "C" __global__ void __launch_bounds__(128) bf16_gemv_m32_dual_bn8(
    const __nv_bfloat16* __restrict__ A,
    const unsigned char* __restrict__ W0,
    const unsigned char* __restrict__ W1,
    __nv_bfloat16* __restrict__ C0,
    __nv_bfloat16* __restrict__ C1,
    int M, int N, int K, int ldc) {
    __shared__ __align__(16) uint8_t sW[B16G_STAGES][8][B16G_PITCH];
    atlas_pdl_enter();
    const unsigned n_ctas = ((unsigned)N + 7u) >> 3;
    const bool second = blockIdx.x >= n_ctas;
    const unsigned bx = second ? (blockIdx.x - n_ctas) : blockIdx.x;
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(second ? W1 : W0);
    __nv_bfloat16* C = second ? C1 : C0;
    if (M <= 16) {
        bf16_gemv_m32_impl<1, 8, B16G_KK, B16G_STAGES>(A, W, C, M, N, K, ldc, 0, bx, sW);
    } else if (M <= 32) {
        bf16_gemv_m32_impl<2, 8, B16G_KK, B16G_STAGES>(A, W, C, M, N, K, ldc, 0, bx, sW);
    } else if (M <= 48) {
        bf16_gemv_m32_impl<3, 8, B16G_KK, B16G_STAGES>(A, W, C, M, N, K, ldc, 0, bx, sW);
    } else {
        bf16_gemv_m32_impl<4, 8, B16G_KK, B16G_STAGES>(A, W, C, M, N, K, ldc, 0, bx, sW);
    }
}

// Fused shared-expert gate + up + SiLU*mul for M <= 32, BN = 8:
// reads A once for both projections and computes exact BF16-rounded
// silu(bf16(gate)) * bf16(up) in epilogue (bit-identical to two bf16_gemv_m32_bn8
// calls followed by moe_silu_mul). Grid: (ceil(N/8), 1, 1), Block: 128.
template <int MF>
__device__ __forceinline__ void bf16_gemv_m32_swiglu_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ Wg,
    const __nv_bfloat16* __restrict__ Wu,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int ldc,
    uint8_t (&sWg)[3][8][B16G_PITCH],
    uint8_t (&sWu)[3][8][B16G_PITCH]) {
    constexpr int BN = 8;
    constexpr int KK = B16G_KK;
    constexpr int STAGES = 3;
    constexpr int KS = 4 * 16 * KK;

    const unsigned t = threadIdx.x;
    const unsigned warp = t / 32, lane = t % 32;
    const unsigned gid = lane >> 2, tid = lane & 3u;
    const unsigned n0 = blockIdx.x * BN;
    const unsigned Mm1 = (unsigned)(M - 1), Nm1 = (unsigned)(N - 1);
    const unsigned stages = (unsigned)K / KS;
    const uint8_t* Wgb = reinterpret_cast<const uint8_t*>(Wg);
    const uint8_t* Wub = reinterpret_cast<const uint8_t*>(Wu);
    const size_t row_bytes = (size_t)K * 2;

    auto load = [&](unsigned buf, unsigned st) {
        const size_t kb = (size_t)st * KS * 2;
        constexpr unsigned CPR = KS * 2 / 16;
#pragma unroll
        for (unsigned c = t; c < BN * CPR; c += 128u) {
            const unsigned r = c / CPR, off = (c % CPR) << 4;
            const size_t roff = (size_t)min(n0 + r, Nm1) * row_bytes + kb + off;
            b16g_cp16(&sWg[buf][r][off], Wgb + roff);
            b16g_cp16(&sWu[buf][r][off], Wub + roff);
        }
    };

    const uint32_t* a_lo[MF];
    const uint32_t* a_hi[MF];
#pragma unroll
    for (int mf = 0; mf < MF; mf++) {
        a_lo[mf] = reinterpret_cast<const uint32_t*>(A + (size_t)min(mf * 16u + gid, Mm1) * K);
        a_hi[mf] = reinterpret_cast<const uint32_t*>(A + (size_t)min(mf * 16u + gid + 8u, Mm1) * K);
    }

    float acc_g[MF][4];
    float acc_u[MF][4];
#pragma unroll
    for (int mf = 0; mf < MF; mf++) {
        acc_g[mf][0] = acc_g[mf][1] = acc_g[mf][2] = acc_g[mf][3] = 0.0f;
        acc_u[mf][0] = acc_u[mf][1] = acc_u[mf][2] = acc_u[mf][3] = 0.0f;
    }

#pragma unroll
    for (unsigned s = 0; s < (unsigned)(STAGES - 1); s++) {
        if (s < stages) load(s, s);
        asm volatile("cp.async.commit_group;");
    }
    for (unsigned st = 0; st < stages; st++) {
        asm volatile("cp.async.wait_group %0;" : : "n"(STAGES - 2));
        __syncthreads();
        const unsigned buf = st % STAGES;
#pragma unroll
        for (int kk = 0; kk < KK; kk++) {
            const unsigned kl = (warp * KK + kk) * 16u;
            const unsigned kg = st * KS + kl;
            uint32_t a[MF][4];
#pragma unroll
            for (int mf = 0; mf < MF; mf++) {
                a[mf][0] = __ldg(a_lo[mf] + (kg + 2u * tid) / 2u);
                a[mf][1] = __ldg(a_hi[mf] + (kg + 2u * tid) / 2u);
                a[mf][2] = __ldg(a_lo[mf] + (kg + 8u + 2u * tid) / 2u);
                a[mf][3] = __ldg(a_hi[mf] + (kg + 8u + 2u * tid) / 2u);
            }
            const uint8_t* rg = &sWg[buf][gid][0];
            const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(rg + (kl + 2u * tid) * 2u);
            const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(rg + (kl + 8u + 2u * tid) * 2u);
            const uint8_t* ru = &sWu[buf][gid][0];
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(ru + (kl + 2u * tid) * 2u);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(ru + (kl + 8u + 2u * tid) * 2u);
#pragma unroll
            for (int mf = 0; mf < MF; mf++) {
                b16g_mma(acc_g[mf], a[mf][0], a[mf][1], a[mf][2], a[mf][3], bg0, bg1);
                b16g_mma(acc_u[mf], a[mf][0], a[mf][1], a[mf][2], a[mf][3], bu0, bu1);
            }
        }
        const unsigned nx = st + STAGES - 1;
        if (nx < stages) load(nx % STAGES, nx);
        asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    constexpr int PER_LANE = MF * 4;
    static_assert(4 * PER_LANE * 32 * sizeof(float) <= sizeof(sWg), "swiglu reduction scratch");
    float (*red)[PER_LANE][32] = reinterpret_cast<float (*)[PER_LANE][32]>(&sWg[0][0][0]);
    auto put = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                red[slot][mf * 4 + j][lane] = acc_g[mf][j];
                red[slot + 2u][mf * 4 + j][lane] = acc_u[mf][j];
            }
    };
    auto add = [&](unsigned slot) {
#pragma unroll
        for (int mf = 0; mf < MF; mf++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc_g[mf][j] += red[slot][mf * 4 + j][lane];
                acc_u[mf][j] += red[slot + 2u][mf * 4 + j][lane];
            }
    };
    if (warp >= 2) put(warp - 2);
    __syncthreads();
    if (warp < 2) add(warp);
    __syncthreads();
    if (warp == 1) put(0);
    __syncthreads();
    if (warp != 0) return;
    add(0);

#pragma unroll
    for (int mf = 0; mf < MF; mf++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned m = mf * 16u + gid + ((j & 2) ? 8u : 0u);
            const unsigned n = n0 + tid * 2u + (j & 1);
            if (m < (unsigned)M && n < (unsigned)N) {
                const float g = __bfloat162float(__float2bfloat16(acc_g[mf][j]));
                const float u = __bfloat162float(__float2bfloat16(acc_u[mf][j]));
                const float sig = 1.0f / (1.0f + __expf(-g));
                C[(size_t)m * ldc + n] = __float2bfloat16(g * sig * u);
            }
        }
}

extern "C" __global__ void __launch_bounds__(128) bf16_gemv_m32_swiglu_bn8(
    const __nv_bfloat16* __restrict__ A,
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, int ldc) {
    __shared__ __align__(16) uint8_t sWg[3][8][B16G_PITCH];
    __shared__ __align__(16) uint8_t sWu[3][8][B16G_PITCH];
    atlas_pdl_enter();
    if (M <= 16) {
        bf16_gemv_m32_swiglu_impl<1>(
            A, reinterpret_cast<const __nv_bfloat16*>(Wg),
            reinterpret_cast<const __nv_bfloat16*>(Wu), C, M, N, K, ldc, sWg, sWu);
    } else {
        bf16_gemv_m32_swiglu_impl<2>(
            A, reinterpret_cast<const __nv_bfloat16*>(Wg),
            reinterpret_cast<const __nv_bfloat16*>(Wu), C, M, N, K, ldc, sWg, sWu);
    }
}
