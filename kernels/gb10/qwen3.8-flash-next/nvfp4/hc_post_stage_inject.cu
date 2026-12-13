// SPDX-License-Identifier: AGPL-3.0-only

// Vectorized mHC prefill seam (`hc_post` + `hc_pre_stage_bf16` + fused `hc_inject`)
// for Qwen4-35B-A3B (`hc == 4`, `hidden_size == 2048`).
//
// WHY: In prefill, `hc_post_stage_bf16` writes the 4-stream FP32 highway and
// `normed`, then `hc_inject` launches a `[T, 8192] x [8192, 4]` BF16 GEMM that
// re-reads all of `normed` from DRAM just to produce 4 injection scalars per
// token (`68 ms` across 79 seams at 16K tokens).
//
// This kernel:
//   1. Runs 256 threads/CTA (`__launch_bounds__(256, 4)`) with `float4`
//      streaming (`ld.global.cs.v4.f32` / `st.global.cs.v4.f32`) highway
//      accesses so the 32 KB/token FP32 highway does not evict `normed` from
//      GB10's 24 MB L2 cache.
//   2. Computes `inj_out[t, 0..3] = 2 * sigmoid(dot(normed[t], inject_w) / 4)`
//      while the BF16-rounded `normed` values are still in registers (`inject_w`
//      is 64 KB, L1/L2 resident), eliminating the `hc_inject` GEMM launch.
//   3. Safely supports in-place `inj_in == inj_out` (each CTA loads row `t` of
//      `inj_in` into registers before the first barrier and writes row `t` of
//      `inj_out` after the final barrier).
//
// Grid: (T, 1, 1), Block: (256, 1, 1).

#include <cuda_bf16.h>
#include "../../common/mxfp8_act_quant.cuh"

__device__ __forceinline__ float qhpi_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

template <unsigned int H, unsigned int WARPS>
__device__ __forceinline__ void hc_post_stage_inject_impl(
    const __nv_bfloat16* __restrict__ block_out, // [T, H] BF16
    float* __restrict__ streams,                 // [T, 4, H] FP32 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [4*H] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 4*H] BF16
    __nv_bfloat16* __restrict__ normed_out,      // [T, 4*H] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != H || hc != 4u) return;

    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    constexpr unsigned int THREADS = WARPS * 32u;
    constexpr unsigned int HC_DIM = 4u * H;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    float* x = streams + (size_t)t * HC_DIM;
    __nv_bfloat16* out = normed_out + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][WARPS];

    // Load row t's previous-sublayer injection weights before anything writes inj_out.
    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    // THREADS threads x 4 floats/iter x 2 iters = H columns per stream.
    float4 v[2][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const unsigned int d4 = (tid + (unsigned int)k * THREADS) * 4u;
        const uint2 xb_u2 = *reinterpret_cast<const uint2*>(xb + d4);
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb_u2.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb_u2.y));

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float* sp = x + (size_t)s * H + d4;
            float4 sv;
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w)
                         : "l"(sp));
            const float ws = wv[s];
            sv.x += xf0.x * ws;
            sv.y += xf0.y * ws;
            sv.z += xf1.x * ws;
            sv.w += xf1.y * ws;
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(sp), "f"(sv.x), "f"(sv.y), "f"(sv.z), "f"(sv.w));
            v[k][s] = sv;
            acc[s] += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        }
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < WARPS; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const unsigned int d4 = (tid + (unsigned int)k * THREADS) * 4u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned int i = (unsigned int)s * H + d4;
            const float rms = smem_rms[s];
            const float4 nw = *reinterpret_cast<const float4*>(hc_norm_w + i);
            const float4 sv = v[k][s];
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                sv.x * rms * (1.0f + nw.x), sv.y * rms * (1.0f + nw.y));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                sv.z * rms * (1.0f + nw.z), sv.w * rms * (1.0f + nw.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&o0);
            packed.y = *reinterpret_cast<const unsigned int*>(&o1);
            *reinterpret_cast<uint2*>(out + i) = packed;

            // Dot exact BF16-rounded normed values against inject_w[0..3] in registers.
            const float2 n0 = __bfloat1622float2(o0);
            const float2 n1 = __bfloat1622float2(o1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 iw = *reinterpret_cast<const uint2*>(
                    inject_w + (size_t)j * HC_DIM + i);
                const float2 iw0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&iw.x));
                const float2 iw1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&iw.y));
                inj_acc[j] += n0.x * iw0.x + n0.y * iw0.y + n1.x * iw1.x + n1.y * iw1.y;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = inj_acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        }
        if (lane == 0u) smem_red[j][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < WARPS; ++w) tot += smem_red[tid][w];
        inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) hc_post_stage_inject_bf16(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16
    float* __restrict__ streams,                 // [T, 4, 2048] FP32 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16
    __nv_bfloat16* __restrict__ normed_out,      // [T, 8192] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    hc_post_stage_inject_impl<2048u, 8u>(
        block_out, streams, inj_in, hc_norm_w, inject_w, normed_out, inj_out,
        hidden_size, hc, eps);
}

extern "C" __global__ void __launch_bounds__(320, 4) hc_post_stage_inject_bf16_h2560(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2560] BF16
    float* __restrict__ streams,                 // [T, 4, 2560] FP32 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [10240] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 10240] BF16
    __nv_bfloat16* __restrict__ normed_out,      // [T, 10240] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    hc_post_stage_inject_impl<2560u, 10u>(
        block_out, streams, inj_in, hc_norm_w, inject_w, normed_out, inj_out,
        hidden_size, hc, eps);
}

// Contract the FP32 mHC highway with a still-pending deferred `hc_post` applied
// in registers: `out[t, d] = mean_s(streams[t, s, d] + post[t, s] * block_out[t, d])`.
// Eliminates `NoDefer` on DFlash capture layers so the deferred post still fuses
// into the next layer's mHC seam across all prompt rows.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void hc_contract_strided_pending(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ out,
    const unsigned int hidden_size,
    const unsigned int hc_mult,
    const unsigned int out_stride
) {
    const unsigned int t = blockIdx.x;
    const float* row = streams + (size_t)t * hc_mult * hidden_size;
    const __nv_bfloat16* blk = block_out + (size_t)t * hidden_size;
    const float* p = post + (size_t)t * hc_mult;
    __nv_bfloat16* dst = out + (size_t)t * out_stride;
    const float inv_hc = 1.0f / (float)hc_mult;
    for (unsigned int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        const float b = __bfloat162float(blk[d]);
        float sum = 0.0f;
        const float* x = row + d;
        for (unsigned int i = 0; i < hc_mult; ++i) {
            sum += x[(size_t)i * hidden_size] + p[i] * b;
        }
        dst[d] = __float2bfloat16(sum * inv_hc);
    }
}

// ── SP-scoped BF16 mHC prefill highway (ATLAS_QWEN4EXP_PREFILL_HC_BF16=1) ──
// Halves highway DRAM traffic (40 -> 20 KB/token read + write) across layers 2..47.

// Grid: (ceil(n_vec4 / 256), 1, 1), Block: (256, 1, 1); n_vec4 = n_elems / 4.
extern "C" __global__ void hc_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const unsigned int n_vec4
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int*>(&b0);
    out.y = *reinterpret_cast<const unsigned int*>(&b1);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

// Grid: (ceil(n_vec4 / 256), 1, 1), Block: (256, 1, 1); n_vec4 = n_elems / 4.
extern "C" __global__ void hc_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    const unsigned int n_vec4
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const uint2 v = reinterpret_cast<const uint2*>(src)[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    reinterpret_cast<float4*>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Vectorized BF16-highway hc_post for H=2560, hc=4.
// Grid: (T, 1, 1), Block: (320, 1, 1) -> 8 BF16s (1 uint4) per thread per stream.
extern "C" __global__ void __launch_bounds__(320, 4) hc_post_bf16_hw_h2560(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2560] BF16
    const __nv_bfloat16* __restrict__ residual,  // [T, 4, 2560] BF16
    const float* __restrict__ inj,               // [T, 4] FP32
    __nv_bfloat16* __restrict__ out,             // [T, 4, 2560] BF16 (may alias residual)
    const unsigned int hidden_size,
    const unsigned int hc
) {
    if (hidden_size != 2560u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int d8 = threadIdx.x * 8u;
    const float4 w4 = *reinterpret_cast<const float4*>(inj + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(block_out + (size_t)t * 2560u + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }
    const __nv_bfloat16* rbase = residual + (size_t)t * 10240u + d8;
    __nv_bfloat16* obase = out + (size_t)t * 10240u + d8;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(rbase + (size_t)s * 2560u));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        unsigned int ow[4];
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            ow[p] = *reinterpret_cast<const unsigned int*>(&b);
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(obase + (size_t)s * 2560u), "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3]));
    }
}

// Vectorized BF16-highway hc_pre_stage for H=2560, hc=4.
// Grid: (T, 1, 1), Block: (320, 1, 1).
extern "C" __global__ void __launch_bounds__(320, 4) hc_pre_stage_bf16_hw_h2560(
    const __nv_bfloat16* __restrict__ streams,   // [T, 4, 2560] BF16
    const float* __restrict__ hc_norm_w,         // [10240] FP32
    __nv_bfloat16* __restrict__ normed_out,      // [T, 10240] BF16
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2560u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;

    const __nv_bfloat16* x = streams + (size_t)t * 10240u;
    __nv_bfloat16* out = normed_out + (size_t)t * 10240u;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][10];

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(x + (size_t)s * 2560u + d8));
        sv_bf[s][0] = sv.x; sv_bf[s][1] = sv.y; sv_bf[s][2] = sv.z; sv_bf[s][3] = sv.w;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            acc[s] += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * 2560u + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        unsigned int ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                f.x * rms * (1.0f + nw[2 * p]), f.y * rms * (1.0f + nw[2 * p + 1]));
            ow[p] = *reinterpret_cast<const unsigned int*>(&o);
        }
        *reinterpret_cast<uint4*>(out + i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// Vectorized BF16-highway fused hc_post + hc_pre_stage + optional hc_inject for H=2560, hc=4.
// Reads & writes 20 KB/tok BF16 highway with single uint4 loads/stores per stream.
// Grid: (T, 1, 1), Block: (320, 1, 1).
extern "C" __global__ void __launch_bounds__(320, 4) hc_post_stage_inject_bf16_hw_h2560(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2560] BF16
    __nv_bfloat16* __restrict__ streams,         // [T, 4, 2560] BF16 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [10240] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 10240] BF16 or NULL
    __nv_bfloat16* __restrict__ normed_out,      // [T, 10240] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in, ignored if inject_w==NULL)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2560u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    constexpr unsigned int H = 2560u;
    constexpr unsigned int HC_DIM = 10240u;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    __nv_bfloat16* out = normed_out + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][10];

    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(xb + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* sp = x + (size_t)s * H + d8;
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(sp));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            sv_bf[s][p] = *reinterpret_cast<const unsigned int*>(&b);
            const float2 rb = __bfloat1622float2(b);
            acc[s] += rb.x * rb.x + rb.y * rb.y;
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sp), "r"(sv_bf[s][0]), "r"(sv_bf[s][1]), "r"(sv_bf[s][2]), "r"(sv_bf[s][3]));
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        unsigned int ow[4];
        float2 nf[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                f.x * rms * (1.0f + nw[2 * p]), f.y * rms * (1.0f + nw[2 * p + 1]));
            ow[p] = *reinterpret_cast<const unsigned int*>(&o);
            nf[p] = __bfloat1622float2(o);
        }
        *reinterpret_cast<uint4*>(out + i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);

        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += nf[p].x * iwf.x + nf[p].y * iwf.y;
                }
            }
        }
    }

    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// ── Wave 2E: MXFP8 / FP8 mHC prefill pipeline (ATLAS_QWEN4EXP_PREFILL_HC_MX8=1) ──

// Load-time per-row E4M3 quantizer for up_w in its original [hc*H, rank] layout.
// Grid: (n_rows, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void hc_quant_up_row_fp8(
    const __nv_bfloat16* __restrict__ src,  // [n_rows, rank] BF16
    unsigned char* __restrict__ dst,        // [n_rows, rank] E4M3
    float* __restrict__ row_scale,          // [n_rows] FP32
    const unsigned int n_rows,
    const unsigned int rank
) {
    const unsigned int r = blockIdx.x;
    if (r >= n_rows) return;
    const unsigned int lane = threadIdx.x;
    const __nv_bfloat16* srow = src + (size_t)r * rank;
    unsigned char* drow = dst + (size_t)r * rank;

    float amax = 0.0f;
    for (unsigned int k = lane; k < rank; k += 32u) {
        amax = fmaxf(amax, fabsf(__bfloat162float(srow[k])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0u) row_scale[r] = sc;
    for (unsigned int k = lane; k < rank; k += 32u) {
        const float v = __bfloat162float(srow[k]);
        drow[k] = static_cast<unsigned char>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

// Fused silu(low * inv_hc) + per-row E4M3 quantize for [T, rank].
// Grid: (T, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void hc_silu_scale_fp8(
    const __nv_bfloat16* __restrict__ low_in, // [T, rank] BF16
    unsigned char* __restrict__ low_fp8,      // [T, rank] E4M3
    float* __restrict__ low_scale,            // [T] FP32
    const unsigned int T,
    const unsigned int rank,
    const float inv_hc
) {
    const unsigned int t = blockIdx.x;
    if (t >= T) return;
    const unsigned int lane = threadIdx.x;
    const __nv_bfloat16* srow = low_in + (size_t)t * rank;
    unsigned char* drow = low_fp8 + (size_t)t * rank;

    // Cache up to 16 elements/lane in registers (rank <= 512; Q3.8-FN rank=320 -> 10).
    float vals[16];
    unsigned int n = 0u;
    float amax = 0.0f;
    for (unsigned int k = lane; k < rank; k += 32u) {
        const float x = __bfloat162float(srow[k]) * inv_hc;
        const float y = x / (1.0f + __expf(-x));
        if (n < 16u) vals[n] = y;
        ++n;
        amax = fmaxf(amax, fabsf(y));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0u) low_scale[t] = sc;
    unsigned int idx = 0u;
    for (unsigned int k = lane; k < rank; k += 32u) {
        const float y = (idx < 16u) ? vals[idx] : 0.0f;
        ++idx;
        drow[k] = static_cast<unsigned char>(__nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3));
    }
}

// BF16-highway hc_pre_stage (+ optional exact BF16 inject) emitting MXFP8 normed.
// Grid: (T, 1, 1), Block: (320, 1, 1).
extern "C" __global__ void __launch_bounds__(320, 4) hc_pre_stage_bf16_hw_h2560_mx(
    const __nv_bfloat16* __restrict__ streams,   // [T, 4, 2560] BF16
    const float* __restrict__ hc_norm_w,         // [10240] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 10240] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 10240] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=320)
    float* __restrict__ inj_out,                 // [T, 4] FP32 (ignored if inject_w==NULL)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2560u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int HC_DIM = 10240u;

    const __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][10];

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(x + (size_t)s * 2560u + d8));
        sv_bf[s][0] = sv.x; sv_bf[s][1] = sv.y; sv_bf[s][2] = sv.z; sv_bf[s][3] = sv.w;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            acc[s] += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * 2560u + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            v[2 * p] = f.x * rms * (1.0f + nw[2 * p]);
            v[2 * p + 1] = f.y * rms * (1.0f + nw[2 * p + 1]);
        }
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 80u + blk_s, 320u)] = e8m0;
        }
        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }
    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// BF16-highway fused hc_post + hc_pre_stage + exact BF16 inject emitting MXFP8 normed.
// Halves normed write from 20 KB/tok -> 10.3 KB/tok while feeding 200-TFLOPS SM120 MXFP8 hc_low.
// Grid: (T, 1, 1), Block: (320, 1, 1).
extern "C" __global__ void __launch_bounds__(320, 4) hc_post_stage_inject_bf16_hw_h2560_mx(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2560] BF16
    __nv_bfloat16* __restrict__ streams,         // [T, 4, 2560] BF16 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [10240] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 10240] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 10240] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=320)
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2560u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int H = 2560u;
    constexpr unsigned int HC_DIM = 10240u;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][10];

    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(xb + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* sp = x + (size_t)s * H + d8;
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(sp));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            sv_bf[s][p] = *reinterpret_cast<const unsigned int*>(&b);
            const float2 rb = __bfloat1622float2(b);
            acc[s] += rb.x * rb.x + rb.y * rb.y;
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sp), "r"(sv_bf[s][0]), "r"(sv_bf[s][1]), "r"(sv_bf[s][2]), "r"(sv_bf[s][3]));
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2560.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            v[2 * p] = f.x * rms * (1.0f + nw[2 * p]);
            v[2 * p + 1] = f.y * rms * (1.0f + nw[2 * p + 1]);
        }
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 80u + blk_s, 320u)] = e8m0;
        }

        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }

    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 10u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}


// FP32-highway hc_pre_stage + exact BF16 inject emitting MXFP8 normed for H=2048 (Qwen4-35B-A3B).
// Keeps the 4-stream highway in exact FP32 (preserving DFlash/DSpark capture and layer-slice yield)
// while feeding SM120 MXFP8 hc_low and FP8 hc_up_mix_fp8_nt[_mx].
// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_pre_stage_f32_h2048_mx(
    const float* __restrict__ streams,           // [T, 4, 2048] FP32
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 8192] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=256)
    float* inj_out,                              // [T, 4] FP32
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 8192u;

    const float* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    float sv[4][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float* sp = x + (size_t)s * H + d8;
        const float4 a0 = *reinterpret_cast<const float4*>(sp);
        const float4 a1 = *reinterpret_cast<const float4*>(sp + 4u);
        sv[s][0] = a0.x; sv[s][1] = a0.y; sv[s][2] = a0.z; sv[s][3] = a0.w;
        sv[s][4] = a1.x; sv[s][5] = a1.y; sv[s][6] = a1.z; sv[s][7] = a1.w;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[s] += sv[s][j] * sv[s][j];
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = sv[s][j] * rms * (1.0f + nw[j]);
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 64u + blk_s, 256u)] = e8m0;
        }
        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }
    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// FP32-highway fused hc_post + hc_pre_stage + exact BF16 inject emitting MXFP8 normed for H=2048.
// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_post_stage_inject_f32_h2048_mx(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16
    float* __restrict__ streams,                 // [T, 4, 2048] FP32 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 8192] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=256)
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 8192u;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    float* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(xb + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float xf[8];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
        xf[2 * p] = f.x;
        xf[2 * p + 1] = f.y;
    }

    float sv[4][8];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float* sp = x + (size_t)s * H + d8;
        const float4 a0 = *reinterpret_cast<const float4*>(sp);
        const float4 a1 = *reinterpret_cast<const float4*>(sp + 4u);
        const float ws = wv[s];
        sv[s][0] = a0.x + xf[0] * ws;
        sv[s][1] = a0.y + xf[1] * ws;
        sv[s][2] = a0.z + xf[2] * ws;
        sv[s][3] = a0.w + xf[3] * ws;
        sv[s][4] = a1.x + xf[4] * ws;
        sv[s][5] = a1.y + xf[5] * ws;
        sv[s][6] = a1.z + xf[6] * ws;
        sv[s][7] = a1.w + xf[7] * ws;
        *reinterpret_cast<float4*>(sp) = make_float4(sv[s][0], sv[s][1], sv[s][2], sv[s][3]);
        *reinterpret_cast<float4*>(sp + 4u) = make_float4(sv[s][4], sv[s][5], sv[s][6], sv[s][7]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[s] += sv[s][j] * sv[s][j];
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = sv[s][j] * rms * (1.0f + nw[j]);
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 64u + blk_s, 256u)] = e8m0;
        }
        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }

    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// ── BF16-highway kernels for H=2048, hc=4 (Qwen4-35B-A3B TP=1 prefill) ──

extern "C" __global__ void hc_contract_strided_bf16_hw(
    const __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ out,
    const unsigned int hidden_size,
    const unsigned int hc_mult,
    const unsigned int out_stride
) {
    const unsigned int t = blockIdx.x;
    const __nv_bfloat16* row = streams + (size_t)t * hc_mult * hidden_size;
    __nv_bfloat16* dst = out + (size_t)t * out_stride;
    const float inv_hc = 1.0f / (float)hc_mult;
    for (unsigned int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float sum = 0.0f;
        const __nv_bfloat16* x = row + d;
        for (unsigned int i = 0; i < hc_mult; ++i) {
            sum += __bfloat162float(x[(size_t)i * hidden_size]);
        }
        dst[d] = __float2bfloat16(sum * inv_hc);
    }
}

extern "C" __global__ void hc_contract_strided_pending_bf16_hw(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block_out,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ out,
    const unsigned int hidden_size,
    const unsigned int hc_mult,
    const unsigned int out_stride
) {
    const unsigned int t = blockIdx.x;
    const __nv_bfloat16* row = streams + (size_t)t * hc_mult * hidden_size;
    const __nv_bfloat16* blk = block_out + (size_t)t * hidden_size;
    const float* p = post + (size_t)t * hc_mult;
    __nv_bfloat16* dst = out + (size_t)t * out_stride;
    const float inv_hc = 1.0f / (float)hc_mult;
    for (unsigned int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        const float b = __bfloat162float(blk[d]);
        float sum = 0.0f;
        const __nv_bfloat16* x = row + d;
        for (unsigned int i = 0; i < hc_mult; ++i) {
            sum += __bfloat162float(x[(size_t)i * hidden_size]) + p[i] * b;
        }
        dst[d] = __float2bfloat16(sum * inv_hc);
    }
}

// Grid: (T, 1, 1), Block: (256, 1, 1) -> 8 BF16s (1 uint4) per thread per stream.
extern "C" __global__ void __launch_bounds__(256, 4) hc_post_bf16_hw_h2048(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16
    const __nv_bfloat16* __restrict__ residual,  // [T, 4, 2048] BF16
    const float* __restrict__ inj,               // [T, 4] FP32
    __nv_bfloat16* __restrict__ out,             // [T, 4, 2048] BF16 (may alias residual)
    const unsigned int hidden_size,
    const unsigned int hc
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int d8 = threadIdx.x * 8u;
    const float4 w4 = *reinterpret_cast<const float4*>(inj + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(block_out + (size_t)t * 2048u + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }
    const __nv_bfloat16* rbase = residual + (size_t)t * 8192u + d8;
    __nv_bfloat16* obase = out + (size_t)t * 8192u + d8;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(rbase + (size_t)s * 2048u));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        unsigned int ow[4];
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            ow[p] = *reinterpret_cast<const unsigned int*>(&b);
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(obase + (size_t)s * 2048u), "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3]));
    }
}

// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_pre_stage_bf16_hw_h2048(
    const __nv_bfloat16* __restrict__ streams,   // [T, 4, 2048] BF16
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    __nv_bfloat16* __restrict__ normed_out,      // [T, 8192] BF16
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;

    const __nv_bfloat16* x = streams + (size_t)t * 8192u;
    __nv_bfloat16* out = normed_out + (size_t)t * 8192u;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(x + (size_t)s * 2048u + d8));
        sv_bf[s][0] = sv.x; sv_bf[s][1] = sv.y; sv_bf[s][2] = sv.z; sv_bf[s][3] = sv.w;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            acc[s] += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * 2048u + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        unsigned int ow[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                f.x * rms * (1.0f + nw[2 * p]), f.y * rms * (1.0f + nw[2 * p + 1]));
            ow[p] = *reinterpret_cast<const unsigned int*>(&o);
        }
        *reinterpret_cast<uint4*>(out + i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_post_stage_inject_bf16_hw_h2048(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16
    __nv_bfloat16* __restrict__ streams,         // [T, 4, 2048] BF16 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or NULL
    __nv_bfloat16* __restrict__ normed_out,      // [T, 8192] BF16
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 8192u;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    __nv_bfloat16* out = normed_out + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(xb + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* sp = x + (size_t)s * H + d8;
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(sp));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            sv_bf[s][p] = *reinterpret_cast<const unsigned int*>(&b);
            const float2 rb = __bfloat1622float2(b);
            acc[s] += rb.x * rb.x + rb.y * rb.y;
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sp), "r"(sv_bf[s][0]), "r"(sv_bf[s][1]), "r"(sv_bf[s][2]), "r"(sv_bf[s][3]));
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        unsigned int ow[4];
        float2 nf[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            const __nv_bfloat162 o = __floats2bfloat162_rn(
                f.x * rms * (1.0f + nw[2 * p]), f.y * rms * (1.0f + nw[2 * p + 1]));
            ow[p] = *reinterpret_cast<const unsigned int*>(&o);
            nf[p] = __bfloat1622float2(o);
        }
        *reinterpret_cast<uint4*>(out + i) = make_uint4(ow[0], ow[1], ow[2], ow[3]);

        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += nf[p].x * iwf.x + nf[p].y * iwf.y;
                }
            }
        }
    }

    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_pre_stage_bf16_hw_h2048_mx(
    const __nv_bfloat16* __restrict__ streams,   // [T, 4, 2048] BF16
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 8192] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=256)
    float* inj_out,                              // [T, 4] FP32
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 8192u;

    const __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(x + (size_t)s * H + d8));
        sv_bf[s][0] = sv.x; sv_bf[s][1] = sv.y; sv_bf[s][2] = sv.z; sv_bf[s][3] = sv.w;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            acc[s] += f.x * f.x + f.y * f.y;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            v[2 * p] = f.x * rms * (1.0f + nw[2 * p]);
            v[2 * p + 1] = f.y * rms * (1.0f + nw[2 * p + 1]);
        }
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 64u + blk_s, 256u)] = e8m0;
        }
        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }
    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}

// Grid: (T, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) hc_post_stage_inject_bf16_hw_h2048_mx(
    const __nv_bfloat16* __restrict__ block_out, // [T, 2048] BF16
    __nv_bfloat16* __restrict__ streams,         // [T, 4, 2048] BF16 (in-place)
    const float* inj_in,                         // [T, 4] FP32 (may alias inj_out)
    const float* __restrict__ hc_norm_w,         // [8192] FP32
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or NULL
    unsigned char* __restrict__ normed_q,        // [T, 8192] E4M3
    unsigned char* __restrict__ normed_sf,       // tiled UE8M0 scales (inner_pad=256)
    float* inj_out,                              // [T, 4] FP32 (may alias inj_in)
    const unsigned int hidden_size,
    const unsigned int hc,
    const float eps
) {
    if (hidden_size != 2048u || hc != 4u) return;
    const unsigned int t = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int d8 = tid * 8u;
    const unsigned int blk_s = tid >> 2;
    const bool write_sf = (tid & 3u) == 0u;
    constexpr unsigned int H = 2048u;
    constexpr unsigned int HC_DIM = 8192u;

    const __nv_bfloat16* xb = block_out + (size_t)t * H;
    __nv_bfloat16* x = streams + (size_t)t * HC_DIM;
    unsigned char* qout = normed_q + (size_t)t * HC_DIM;

    __shared__ float smem_rms[4];
    __shared__ float smem_red[4][8];

    const float4 w4 = *reinterpret_cast<const float4*>(inj_in + (size_t)t * 4u);
    const float wv[4] = {w4.x, w4.y, w4.z, w4.w};

    const uint4 xbu = *reinterpret_cast<const uint4*>(xb + d8);
    const unsigned int xbw[4] = {xbu.x, xbu.y, xbu.z, xbu.w};
    float2 xf[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        xf[p] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xbw[p]));
    }

    unsigned int sv_bf[4][4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* sp = x + (size_t)s * H + d8;
        uint4 sv;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(sv.x), "=r"(sv.y), "=r"(sv.z), "=r"(sv.w)
                     : "l"(sp));
        const unsigned int sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const float ws = wv[s];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[p]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x + xf[p].x * ws, f.y + xf[p].y * ws);
            sv_bf[s][p] = *reinterpret_cast<const unsigned int*>(&b);
            const float2 rb = __bfloat1622float2(b);
            acc[s] += rb.x * rb.x + rb.y * rb.y;
        }
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(sp), "r"(sv_bf[s][0]), "r"(sv_bf[s][1]), "r"(sv_bf[s][2]), "r"(sv_bf[s][3]));
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0u) smem_red[s][warp] = a;
    }
    __syncthreads();
    if (tid < 4u) {
        float tot = 0.0f;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
        smem_rms[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned int i = (unsigned int)s * H + d8;
        const float rms = smem_rms[s];
        const float4 nw0 = *reinterpret_cast<const float4*>(hc_norm_w + i);
        const float4 nw1 = *reinterpret_cast<const float4*>(hc_norm_w + i + 4u);
        const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv_bf[s][p]));
            v[2 * p] = f.x * rms * (1.0f + nw[2 * p]);
            v[2 * p + 1] = f.y * rms * (1.0f + nw[2 * p + 1]);
        }
        uint2 packed;
        const unsigned char e8m0 = mx_quant8_quad(v, packed);
        *reinterpret_cast<uint2*>(qout + i) = packed;
        if (write_sf) {
            normed_sf[mx_sf_offset(t, (unsigned int)s * 64u + blk_s, 256u)] = e8m0;
        }
        if (inject_w != nullptr) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w + (size_t)j * HC_DIM + i);
                const unsigned int iww[4] = {iw.x, iw.y, iw.z, iw.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 iwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&iww[p]));
                    inj_acc[j] += v[2 * p] * iwf.x + v[2 * p + 1] * iwf.y;
                }
            }
        }
    }

    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (lane == 0u) smem_red[j][warp] = a;
        }
        __syncthreads();
        if (tid < 4u) {
            float tot = 0.0f;
            #pragma unroll
            for (unsigned int w = 0u; w < 8u; ++w) tot += smem_red[tid][w];
            inj_out[(size_t)t * 4u + tid] = 2.0f * qhpi_sigmoid(tot * 0.25f);
        }
    }
}
