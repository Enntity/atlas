// SPDX-License-Identifier: AGPL-3.0-only
// A visit's input projections (q, k, v, relative bias, output gate, sinks and the
// dynamic convs' taps) for up to MAX_M decode or verify rows in one launch. Each
// segment is one projection: its own input rows, BF16 weight and output; the
// blocks over all segments' outputs run together, and every output row is the
// chain dense_gemv_bf16_batchm computes for it (for one row, dense_gemv_bf16's).
// One launch instead of six to eight keeps more of the weight reads in flight:
// the projections are small (24 to 3,072 outputs over K = 2,304).

#include "../../common/atlas_pdl.cuh"
#if !(defined(__SCALE__) || defined(__HIP_PLATFORM_AMD__))
#include "../../common/bf16mma_dequant.cuh"
#endif
#include "../../common/dense_gemv_bf16_batchm.cu"
// w4a16_gemv.cu names template parameters MAX_M; the BF16 body above is already expanded.
#undef MAX_M
#undef VEC_SIZE
#include "../../common/w4a16_gemv.cu"

// The host's table entry (spark-model inkling2 `ProjSeg`): 32 bytes.
struct ProjSeg {
    const __nv_bfloat16* a;  // [M, K] input rows
    const __nv_bfloat16* w;  // [n, K]
    __nv_bfloat16* c;        // [M, n] output rows
    unsigned int n;          // outputs
    unsigned int block0;     // first block of this segment
};

// Grid: (sum over segments of ceil(n / 4), 1, 1)   Block: (256, 1, 1)
extern "C" __global__ void inkling2_proj_gemv(
    const ProjSeg* __restrict__ segs, unsigned int nseg, unsigned int M, unsigned int K
) {
    atlas_pdl_enter();
    unsigned int s = 0;
    while (s + 1 < nseg && blockIdx.x >= segs[s + 1].block0) s++;
    const ProjSeg g = segs[s];
    dense_gemv_bf16_batchm_body(g.a, g.w, g.c, M, g.n, K, g.n, blockIdx.x - g.block0);
}

// The same for one decode row when some projections are NVFP4 (the Spark overlay's q, k, v,
// relative bias and gate; sinks and the dynamic convs' taps stay BF16). The host's table
// entry (spark-model inkling2 `MixSeg`): 48 bytes, BF16 when `scale` is null.
struct MixSeg {
    const __nv_bfloat16* a;      // [1, K] input row
    const unsigned char* w;      // [n, K] BF16, or [n, K/2] packed E2M1 codes
    const unsigned char* scale;  // [n, K/16] E4M3 block scales; null: a BF16 weight
    __nv_bfloat16* c;            // [1, n] output row
    unsigned int n;              // outputs
    unsigned int block0;         // first block of this segment
    float scale2;                // the NVFP4 weight's global scale
    unsigned int pad;
};

// Every output is the chain its own kernel computes: dense_gemv_bf16's for a BF16 segment,
// w4a16_gemv's for an NVFP4 one (its body below, the block index taken within the segment).
// Grid: (sum over segments of ceil(n / 4), 1, 1)   Block: (256, 1, 1)
extern "C" __global__ void inkling2_proj_gemv_mixed(
    const MixSeg* __restrict__ segs, unsigned int nseg, unsigned int K
) {
    atlas_pdl_enter();
    unsigned int s = 0;
    while (s + 1 < nseg && blockIdx.x >= segs[s + 1].block0) s++;
    const MixSeg g = segs[s];
    const unsigned int blk = blockIdx.x - g.block0;
    if (g.scale == nullptr) {
        dense_gemv_bf16_batchm_body(g.a, (const __nv_bfloat16*)g.w, g.c, 1u, g.n, K, g.n, blk);
        return;
    }

    const unsigned int threads_per_out = BLOCK_SIZE / N_PER_BLOCK;  // 64
    const unsigned int local_out = threadIdx.x / threads_per_out;
    const unsigned int lane = threadIdx.x % threads_per_out;
    const unsigned int n = blk * N_PER_BLOCK + local_out;
    const unsigned int half_K = K / 2;
    const unsigned int num_groups = K / GROUP_SIZE;
    const unsigned int K16 = K / 16;

    __shared__ float s_lut[16];
    __shared__ float smem[N_PER_BLOCK * 2];
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ unsigned int s_lut2[256];
    stage_e2m1_lut2_block(s_lut2);
#else
    const unsigned int* s_lut2 = nullptr;
#endif
    if (threadIdx.x < 16) s_lut[threadIdx.x] = E2M1_LUT[threadIdx.x];
    __syncthreads();

    float acc = 0.0f;
    if (n < g.n) {
        acc = w4a16_gemv_partial(g.a, g.w, g.scale, g.scale2, n, half_K, num_groups, K16, lane, s_lut, s_lut2);
    }
    const unsigned int warp_lane = threadIdx.x % WARP_SIZE;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    }
    if (warp_lane == 0) smem[local_out * 2 + (lane / WARP_SIZE)] = acc;
    __syncthreads();
    if (lane == 0 && n < g.n) {
        g.c[n] = __float2bfloat16(smem[local_out * 2] + smem[local_out * 2 + 1]);
    }
}

#if !(defined(__SCALE__) || defined(__HIP_PLATFORM_AMD__))
// Small-N BF16 Tensor Core GEMM (BM=16, BN=32, 4 K-warps = 128 threads, 8 KB SMEM)
// replacing cuBLASLt on Inkling 2's tiny BF16 projections (sink N=24, dyn_k/v N=32,
// router N=128). BN=32 covers sink/dyn_k/dyn_v in 1 N-tile (reads A once!) and halves
// A traffic on router. Exact BF16 x BF16 -> FP32 MMA. Requires K % 32 == 0 and
// 16-byte aligned A/W rows.
template <bool F32Out>
__device__ __forceinline__ void ink_small_bf16_body(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ C,
    const unsigned int M,
    const unsigned int N,
    const unsigned int K,
    const unsigned int m0,
    const unsigned int n0
) {
    __shared__ float s_red[4][4][32][4];
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int g = lane >> 2, c = lane & 3u;
    const unsigned int r0 = m0 + g, r1 = r0 + 8u;
    const bool vr0 = r0 < M, vr1 = r1 < M;
    const unsigned int chunks = K / 32u;

    float acc[4][4];
#pragma unroll
    for (unsigned int nt = 0; nt < 4u; ++nt)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (unsigned int ch = warp; ch < chunks; ch += 4u) {
        const unsigned int kb = ch * 32u + 8u * c;
        const uint4 a0 = vr0 ? *(const uint4*)(A + (size_t)r0 * K + kb) : z;
        const uint4 a1 = vr1 ? *(const uint4*)(A + (size_t)r1 * K + kb) : z;
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            const unsigned int col = n0 + 8u * nt + g;
            const uint4 b = col < N ? *(const uint4*)(W + (size_t)col * K + kb) : z;
            bm_mma(acc[nt], a0.x, a1.x, a0.y, a1.y, b.x, b.y);
            bm_mma(acc[nt], a0.z, a1.z, a0.w, a1.w, b.z, b.w);
        }
    }

#pragma unroll
    for (unsigned int nt = 0; nt < 4u; ++nt)
#pragma unroll
        for (unsigned int i = 0; i < 4; ++i) s_red[warp][nt][lane][i] = acc[nt][i];
    __syncthreads();

    if (warp == 0u) {
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
            for (unsigned int w = 0; w < 4; ++w) {
                v0 += s_red[w][nt][lane][0];
                v1 += s_red[w][nt][lane][1];
                v2 += s_red[w][nt][lane][2];
                v3 += s_red[w][nt][lane][3];
            }
            const unsigned int col = n0 + 8u * nt + 2u * c;
            if constexpr (F32Out) {
                float* cf = (float*)C;
                if (vr0) {
                    if (col < N) cf[(size_t)r0 * N + col] = v0;
                    if (col + 1u < N) cf[(size_t)r0 * N + col + 1u] = v1;
                }
                if (vr1) {
                    if (col < N) cf[(size_t)r1 * N + col] = v2;
                    if (col + 1u < N) cf[(size_t)r1 * N + col + 1u] = v3;
                }
            } else {
                __nv_bfloat16* cb = (__nv_bfloat16*)C;
                if (vr0) {
                    if (col + 1u < N)
                        *(__nv_bfloat162*)&cb[(size_t)r0 * N + col] = __floats2bfloat162_rn(v0, v1);
                    else if (col < N)
                        cb[(size_t)r0 * N + col] = __float2bfloat16_rn(v0);
                }
                if (vr1) {
                    if (col + 1u < N)
                        *(__nv_bfloat162*)&cb[(size_t)r1 * N + col] = __floats2bfloat162_rn(v2, v3);
                    else if (col < N)
                        cb[(size_t)r1 * N + col] = __float2bfloat16_rn(v2);
                }
            }
        }
    }
}

// Router logits [M, N] FP32 from BF16 A[M, K] and W[N, K].
// grid (ceil(N / 32), ceil(M / 16), 1), block 128.
extern "C" __global__ void __launch_bounds__(128) inkling2_small_bf16_gemm_f32(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ C,
    const unsigned int M,
    const unsigned int N,
    const unsigned int K
) {
    atlas_pdl_enter();
    ink_small_bf16_body<true>(A, W, C, M, N, K, blockIdx.y * 16u, blockIdx.x * 32u);
}

// Up to three small BF16 projections (sink, dyn_k, dyn_v) fused into one launch.
// grid (ceil(N0/32) + ceil(N1/32) + ceil(N2/32), ceil(M / 16), 1), block 128.
extern "C" __global__ void __launch_bounds__(128) inkling2_small_bf16_gemm_3(
    const __nv_bfloat16* __restrict__ A0, const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ C0, unsigned int N0,
    const __nv_bfloat16* __restrict__ A1, const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ C1, unsigned int N1,
    const __nv_bfloat16* __restrict__ A2, const __nv_bfloat16* __restrict__ W2, __nv_bfloat16* __restrict__ C2, unsigned int N2,
    const unsigned int M,
    const unsigned int K
) {
    atlas_pdl_enter();
    const unsigned int t0 = (N0 + 31u) / 32u, t1 = (N1 + 31u) / 32u;
    const unsigned int bx = blockIdx.x, m0 = blockIdx.y * 16u;
    if (bx < t0) {
        ink_small_bf16_body<false>(A0, W0, C0, M, N0, K, m0, bx * 32u);
    } else if (bx < t0 + t1) {
        ink_small_bf16_body<false>(A1, W1, C1, M, N1, K, m0, (bx - t0) * 32u);
    } else {
        ink_small_bf16_body<false>(A2, W2, C2, M, N2, K, m0, (bx - t0 - t1) * 32u);
    }
}
#endif

