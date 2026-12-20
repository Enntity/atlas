// SPDX-License-Identifier: AGPL-3.0-only
// Zero-VRAM ReLU^2 sparse FC2 for shared_experts.w2 [3072, 4096] and dense ffn.ffn.w2 [3072, 12288].
// Supports both MXFP8 col-major (Spark + MTP) and BF16 col-major (Strict Native).
// Skipping exact-zero BF16 activations is 100% lossless (0 * w == 0).
#pragma once

namespace nano_sparse_ffn_ns {

__device__ __forceinline__ unsigned char ld_cs_u8(const unsigned char* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (unsigned char)v;
}

__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned char* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

template <int R>
__device__ __forceinline__ void mxfp8_sparse_w2_body(
    const B* __restrict__ x,
    const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col,
    B* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int n = blockIdx.x * 32u + lane;
    const unsigned int k_blocks = K >> 5;
    const unsigned char* wn = w_col + (size_t)n;
    const unsigned char* sn = s_col + (size_t)n;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    for (unsigned int kb = warp; kb < k_blocks; kb += 8u) {
        float xv[R];
        unsigned int any_nz = 0u;
        const unsigned int kl = (kb << 5) + lane;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if ((unsigned int)r < M) {
                const unsigned short bits = __ldg(
                    reinterpret_cast<const unsigned short*>(x + (size_t)r * K + kl));
                any_nz |= (bits & 0x7FFFu);
                xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else {
                xv[r] = 0.f;
            }
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const unsigned char sc_b = ld_cs_u8(sn + (size_t)kb * N);
        const unsigned int k_base = kb << 5;
        unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
        mask &= mask - 1u;
        unsigned char w_cur = ld_cs_u8(wn + (size_t)(k_base + b) * N);
        if constexpr (R <= 4) {
            float blk[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) blk[r] = 0.f;
            while (mask) {
                const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                mask &= mask - 1u;
                const unsigned char w_nxt = ld_cs_u8(wn + (size_t)(k_base + bn) * N);
                const float wf = ink_e4m3(w_cur);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    blk[r] = fmaf(xk, wf, blk[r]);
                }
                b = bn;
                w_cur = w_nxt;
            }
            {
                const float wf = ink_e4m3(w_cur);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    blk[r] = fmaf(xk, wf, blk[r]);
                }
            }
            const float sc = __uint_as_float((unsigned int)sc_b << 23);
            #pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = fmaf(blk[r], sc, acc[r]);
        } else {
            const float sc = __uint_as_float((unsigned int)sc_b << 23);
            while (mask) {
                const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
                mask &= mask - 1u;
                const unsigned char w_nxt = ld_cs_u8(wn + (size_t)(k_base + bn) * N);
                const float wf = ink_e4m3(w_cur) * sc;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    acc[r] = fmaf(xk, wf, acc[r]);
                }
                b = bn;
                w_cur = w_nxt;
            }
            {
                const float wf = ink_e4m3(w_cur) * sc;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                    acc[r] = fmaf(xk, wf, acc[r]);
                }
            }
        }
    }

    __shared__ float s_red[8][32];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if ((unsigned int)r < M) {
            if (r > 0) __syncthreads();
            s_red[warp][lane] = acc[r];
            __syncthreads();
            if (warp == 0u) {
                const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                              + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
                out[(size_t)r * N + n] = __float2bfloat16(v);
            }
        }
    }
}

template <int R>
__device__ __forceinline__ void bf16_sparse_w2_body(
    const B* __restrict__ x,
    const B* __restrict__ w_col,
    B* __restrict__ out,
    unsigned int M,
    unsigned int N,
    unsigned int K
) {
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int n = blockIdx.x * 32u + lane;
    const unsigned int k_blocks = K >> 5;
    const unsigned short* wn = reinterpret_cast<const unsigned short*>(w_col) + n;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    for (unsigned int kb = warp; kb < k_blocks; kb += 8u) {
        float xv[R];
        unsigned int any_nz = 0u;
        const unsigned int kl = (kb << 5) + lane;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if ((unsigned int)r < M) {
                const unsigned short bits = __ldg(
                    reinterpret_cast<const unsigned short*>(x + (size_t)r * K + kl));
                any_nz |= (bits & 0x7FFFu);
                xv[r] = __bfloat162float(__ushort_as_bfloat16(bits));
            } else {
                xv[r] = 0.f;
            }
        }
        unsigned int mask = __ballot_sync(0xffffffffu, any_nz != 0u);
        if (!mask) continue;

        const unsigned int k_base = kb << 5;
        unsigned int b = (unsigned int)__ffs((int)mask) - 1u;
        mask &= mask - 1u;
        unsigned short w_cur = ld_cs_u16(reinterpret_cast<const unsigned char*>(wn + (size_t)(k_base + b) * N));

        while (mask) {
            const unsigned int bn = (unsigned int)__ffs((int)mask) - 1u;
            mask &= mask - 1u;
            const unsigned short w_nxt =
                ld_cs_u16(reinterpret_cast<const unsigned char*>(wn + (size_t)(k_base + bn) * N));
            const float wf = __bfloat162float(__ushort_as_bfloat16(w_cur));
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                acc[r] = fmaf(xk, wf, acc[r]);
            }
            b = bn;
            w_cur = w_nxt;
        }
        {
            const float wf = __bfloat162float(__ushort_as_bfloat16(w_cur));
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float xk = __shfl_sync(0xffffffffu, xv[r], (int)b);
                acc[r] = fmaf(xk, wf, acc[r]);
            }
        }
    }

    __shared__ float s_red[8][32];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if ((unsigned int)r < M) {
            if (r > 0) __syncthreads();
            s_red[warp][lane] = acc[r];
            __syncthreads();
            if (warp == 0u) {
                const float v = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                              + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
                out[(size_t)r * N + n] = __float2bfloat16(v);
            }
        }
    }
}

} // namespace nano_sparse_ffn_ns

// Coalesced tiled byte transpose [N, K] -> [K, N] (N % 32 == 0, K % 32 == 0).
// Grid: (K / 32, N / 32, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_u8_transpose_col(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int N,
    unsigned int K
) {
    const unsigned int k0 = blockIdx.x * 32u;
    const unsigned int n0 = blockIdx.y * 32u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned char sm[32][36];

    const unsigned int r = tid >> 3, c4 = tid & 7u;
    *reinterpret_cast<unsigned int*>(&sm[r][c4 * 4u]) =
        *reinterpret_cast<const unsigned int*>(src + (size_t)(n0 + r) * K + k0 + c4 * 4u);
    __syncthreads();

    const unsigned int kk = tid >> 3, g4 = tid & 7u;
    const unsigned int word =
        (unsigned int)sm[g4 * 4u + 0u][kk]
        | ((unsigned int)sm[g4 * 4u + 1u][kk] << 8)
        | ((unsigned int)sm[g4 * 4u + 2u][kk] << 16)
        | ((unsigned int)sm[g4 * 4u + 3u][kk] << 24);
    *reinterpret_cast<unsigned int*>(dst + (size_t)(k0 + kk) * N + n0 + g4 * 4u) = word;
}

// Coalesced tiled BF16 transpose [N, K] -> [K, N] (N % 32 == 0, K % 32 == 0).
// Grid: (K / 32, N / 32, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_bf16_transpose_col(
    const B* __restrict__ src,
    B* __restrict__ dst,
    unsigned int N,
    unsigned int K
) {
    const unsigned int k0 = blockIdx.x * 32u;
    const unsigned int n0 = blockIdx.y * 32u;
    const unsigned int tid = threadIdx.x;
    __shared__ __align__(4) unsigned short sm[32][34];

    const unsigned short* s_u16 = reinterpret_cast<const unsigned short*>(src);
    unsigned short* d_u16 = reinterpret_cast<unsigned short*>(dst);

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int r = idx >> 4, c2 = idx & 15u;
        *reinterpret_cast<unsigned int*>(&sm[r][c2 * 2u]) =
            *reinterpret_cast<const unsigned int*>(s_u16 + (size_t)(n0 + r) * K + k0 + c2 * 2u);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int p = 0u; p < 2u; ++p) {
        const unsigned int idx = p * 256u + tid;
        const unsigned int kk = idx >> 4, g2 = idx & 15u;
        const unsigned int word =
            (unsigned int)sm[g2 * 2u][kk] | ((unsigned int)sm[g2 * 2u + 1u][kk] << 16);
        *reinterpret_cast<unsigned int*>(d_u16 + (size_t)(k0 + kk) * N + n0 + g2 * 2u) = word;
    }
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_mxfp8_sparse_w2_m1(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<1>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_mxfp8_sparse_w2_m4(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<4>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_mxfp8_sparse_w2_m8(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<8>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 3) nano_mxfp8_sparse_w2_m16(
    const B* __restrict__ x, const unsigned char* __restrict__ w_col,
    const unsigned char* __restrict__ s_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::mxfp8_sparse_w2_body<16>(x, w_col, s_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_bf16_sparse_w2_m1(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<1>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 6) nano_bf16_sparse_w2_m4(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<4>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4) nano_bf16_sparse_w2_m8(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<8>(x, w_col, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 3) nano_bf16_sparse_w2_m16(
    const B* __restrict__ x, const B* __restrict__ w_col, B* __restrict__ out,
    unsigned int M, unsigned int N, unsigned int K
) {
    nano_sparse_ffn_ns::bf16_sparse_w2_body<16>(x, w_col, out, M, N, K);
}
