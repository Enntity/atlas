// SPDX-License-Identifier: AGPL-3.0-only
// Batched BF16 tensor-core GEMV for Nano routers (FP32 out) and BF16 projections
// (BF16 out), 1..64 rows. Uses 100% coalesced 32-lane uint4 weight loads staged
// into SMEM [16][264] (zero register spilling, 4+ CTAs/SM), reading weights once
// across all rows with identical K-chunks and warp reduction per row (row-invariant).
#pragma once

__device__ __forceinline__ void nano_bf16_tc_mma16(
    float (&acc)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NT, bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_sweep(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    constexpr unsigned int K_TILE = 256u;
    constexpr unsigned int S_STRIDE = 264u;
    __shared__ __align__(16) B s_w[16][S_STRIDE];
    __shared__ float s_red[8][32][4];

    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int c = lane & 3u;
    const unsigned int n_base = blockIdx.x * 16u;
    const unsigned int r0 = n_base + g;
    const unsigned int r1 = r0 + 8u;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (unsigned int k0 = 0u; k0 < K; k0 += K_TILE) {
        // 8 warps cooperatively load 16 rows x 256 BF16 (2 rows/warp, 100% coalesced 512B/warp).
        const unsigned int kl = k0 + lane * 8u;
        const bool k_in = kl < K;
        #pragma unroll
        for (unsigned int half = 0u; half < 2u; ++half) {
            const unsigned int lr = half * 8u + warp;
            const unsigned int gr = n_base + lr;
            uint4 v = zero;
            if (gr < N && k_in) {
                v = __ldcs(reinterpret_cast<const uint4*>(W + (size_t)gr * K + kl));
            }
            *reinterpret_cast<uint4*>(&s_w[lr][lane * 8u]) = v;
        }
        __syncthreads();

        // Each warp handles a 32-K slice (two m16n8k16 MMAs) from SMEM.
        const unsigned int ks = warp * 32u;
        const unsigned int kg = k0 + ks;
        if (kg < K) {
            #pragma unroll
            for (unsigned int sub = 0u; sub < 2u; ++sub) {
                const unsigned int off = ks + sub * 16u + 2u * c;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&s_w[g][off]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&s_w[g + 8u][off]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&s_w[g][off + 8u]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&s_w[g + 8u][off + 8u]);
                const unsigned int ak = k0 + off;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const unsigned int row = 8u * t + g;
                    unsigned int b0 = 0u, b1 = 0u;
                    if (row < M && ak < K) {
                        const B* ap = A + (size_t)row * K + ak;
                        b0 = *reinterpret_cast<const unsigned int*>(ap);
                        b1 = *reinterpret_cast<const unsigned int*>(ap + 8u);
                    }
                    nano_bf16_tc_mma16(acc[t], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_red[warp][lane][i] = acc[t][i];
        __syncthreads();
        if (warp == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) v += s_red[w][lane][i];
                const unsigned int n = (i < 2) ? r0 : r1;
                const unsigned int m = 8u * t + 2u * c + (i & 1u);
                if (n < N && m < M) {
                    if constexpr (F32Out) C[(size_t)m * N + n] = v;
                    else C[(size_t)m * N + n] = __float2bfloat16(v);
                }
            }
        }
    }
}

template <bool F32Out, typename OutT>
__device__ __forceinline__ void nano_bf16_tc_dispatch(
    const B* __restrict__ A, const B* __restrict__ W, OutT* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    for (unsigned int base = 0u; base < M; base += 32u) {
        const unsigned int rem = min(M - base, 32u);
        const B* Ab = A + (size_t)base * K;
        OutT* Cb = C + (size_t)base * N;
        switch ((rem + 7u) >> 3) {
            case 1: nano_bf16_tc_sweep<1, F32Out>(Ab, W, Cb, rem, N, K); break;
            case 2: nano_bf16_tc_sweep<2, F32Out>(Ab, W, Cb, rem, N, K); break;
            case 3: nano_bf16_tc_sweep<3, F32Out>(Ab, W, Cb, rem, N, K); break;
            default: nano_bf16_tc_sweep<4, F32Out>(Ab, W, Cb, rem, N, K); break;
        }
        if (base + 32u < M) __syncthreads();
    }
}

// Grid: (ceil(N / 16), 1, 1), Block: (256, 1, 1). K % 16 == 0.
extern "C" __global__ void __launch_bounds__(256, 4) nano_router_tc(
    const B* __restrict__ A, const B* __restrict__ W, float* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_dispatch<true>(A, W, C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_tc(
    const B* __restrict__ A, const B* __restrict__ W, B* __restrict__ C,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_bf16_tc_dispatch<false>(A, W, C, M, N, K);
}
