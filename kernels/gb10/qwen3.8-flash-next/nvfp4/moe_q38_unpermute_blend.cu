// SPDX-License-Identifier: AGPL-3.0-only

// Fused `moe_q38_unpermute_local` + `moe_batched_blend` for prefill.
//
// Accumulates the local routed experts' weighted down outputs and adds
// `sigmoid(dot(normed[t], gate_weight)) * shared_out[t]` in one pass over
// `output`, eliminating the separate `moe_batched_blend` read-modify-write
// (~48 ms across 40 layers at 16K tokens on GB10).
//
// Numerics: routed sum is rounded to BF16 before adding the gated shared
// output, matching `moe_q38_unpermute_local` followed by `moe_batched_blend`.
//
// Grid: (num_tokens, 1, 1), Block: (hidden / 8, 1, 1); hidden % 8 == 0,
// hidden / 8 <= 1024 and multiple of 32.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ uint4 mub_ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float2 mub_e2m1x2_f2(unsigned int byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned int h2;
    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "r"(byte));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(LUT[byte & 0xFu], LUT[(byte >> 4) & 0xFu]);
#endif
}

extern "C" __global__ void moe_q38_unpermute_blend(
    const __nv_bfloat16* __restrict__ expert_output, // [rows, hidden]
    __nv_bfloat16* __restrict__ output,              // [tokens, hidden]
    const int* __restrict__ token_to_perm,           // [tokens, topk]
    const int* __restrict__ topk_ids,                // [tokens, topk]
    const float* __restrict__ topk_weights,          // [tokens, topk]
    const __nv_bfloat16* __restrict__ shared_out,    // [tokens, hidden]
    const __nv_bfloat16* __restrict__ normed,        // [tokens, hidden]
    const __nv_bfloat16* __restrict__ gate_weight,   // [hidden] or NULL
    const unsigned int hidden,
    const unsigned int num_tokens,
    const unsigned int topk,
    const unsigned int local_start,
    const unsigned int local_end
) {
    const unsigned int token = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int c = tid * 8u;
    if (token >= num_tokens || c >= hidden) return;

    __shared__ float s_dot_partial[32];
    __shared__ float s_scale;
    __shared__ int s_perm[16];
    __shared__ float s_wt[16];
    __shared__ unsigned int s_nlocal;

    // Preload this token's local routed slots once into shared memory (avoids 256x redundant reads).
    if (tid == 0u) {
        unsigned int nl = 0u;
        const unsigned int base = token * topk;
        const unsigned int cap = (topk <= 16u) ? topk : 16u;
        for (unsigned int k = 0u; k < cap; ++k) {
            const int expert = topk_ids[base + k];
            if (expert >= (int)local_start && expert < (int)local_end) {
                s_perm[nl] = token_to_perm[base + k];
                s_wt[nl] = topk_weights[base + k];
                ++nl;
            }
        }
        s_nlocal = nl;
    }

    // Phase 1: shared expert sigmoid gate = sigmoid(dot(normed[token], gate_weight)).
    if (gate_weight != nullptr) {
        const uint4 nraw = *reinterpret_cast<const uint4*>(normed + (size_t)token * hidden + c);
        const uint4 graw = *reinterpret_cast<const uint4*>(gate_weight + c);
        const unsigned int nw[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
        const unsigned int gw[4] = {graw.x, graw.y, graw.z, graw.w};
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[j]));
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
            dot += nf.x * gf.x + nf.y * gf.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if ((tid & 31u) == 0u) s_dot_partial[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            const unsigned int nwarps = blockDim.x >> 5;
            for (unsigned int w = 0u; w < nwarps; ++w) tot += s_dot_partial[w];
            s_scale = 1.0f / (1.0f + expf(-tot));
        }
        __syncthreads();
    } else {
        if (tid == 0u) s_scale = 1.0f;
        __syncthreads();
    }
    const float scale = s_scale;

    // Phase 2: weighted local routed-expert unpermute reduction (streaming .cs loads).
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    if (topk <= 16u) {
        const unsigned int nl = s_nlocal;
        for (unsigned int k = 0u; k < nl; ++k) {
            const int perm_row = s_perm[k];
            const float w = s_wt[k];
            const uint4 raw = mub_ld_cs_u4(expert_output + (size_t)perm_row * hidden + c);
            const unsigned int wd[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd[j]));
                acc[2 * j]     += w * ef.x;
                acc[2 * j + 1] += w * ef.y;
            }
        }
    } else {
        for (unsigned int k = 0u; k < topk; ++k) {
            const unsigned int slot = token * topk + k;
            const int expert = topk_ids[slot];
            if (expert < (int)local_start || expert >= (int)local_end) continue;
            const int perm_row = token_to_perm[slot];
            const float w = topk_weights[slot];
            const uint4 raw = mub_ld_cs_u4(expert_output + (size_t)perm_row * hidden + c);
            const unsigned int wd[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd[j]));
                acc[2 * j]     += w * ef.x;
                acc[2 * j + 1] += w * ef.y;
            }
        }
    }

    // Phase 3: blend gated shared expert output and store once.
    const uint4 sraw = *reinterpret_cast<const uint4*>(shared_out + (size_t)token * hidden + c);
    const unsigned int sw[4] = {sraw.x, sraw.y, sraw.z, sraw.w};
    uint4 o;
    unsigned int* ow = reinterpret_cast<unsigned int*>(&o);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float r0 = __bfloat162float(__float2bfloat16(acc[2 * j]));
        const float r1 = __bfloat162float(__float2bfloat16(acc[2 * j + 1]));
        const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[j]));
        const __nv_bfloat162 out2 = __floats2bfloat162_rn(r0 + scale * sf.x, r1 + scale * sf.y);
        ow[j] = *reinterpret_cast<const unsigned int*>(&out2);
    }
    *reinterpret_cast<uint4*>(output + (size_t)token * hidden + c) = o;
}

// Compact per-16 E2M1 + UE8M0 unpermute + gated shared-expert blend (3.55x less DRAM read).
// Grid: (num_tokens, 1, 1), Block: (hidden / 16, 1, 1); hidden % 16 == 0, hidden / 16 <= 1024.
extern "C" __global__ void moe_q38_unpermute_blend_fp4(
    const unsigned char* __restrict__ slot_q,        // [rows, hidden/2]
    const unsigned char* __restrict__ slot_s,        // [rows, hidden/16] UE8M0
    __nv_bfloat16* __restrict__ output,              // [tokens, hidden]
    const int* __restrict__ token_to_perm,           // [tokens, topk]
    const int* __restrict__ topk_ids,                // [tokens, topk]
    const float* __restrict__ topk_weights,          // [tokens, topk]
    const __nv_bfloat16* __restrict__ shared_out,    // [tokens, hidden]
    const __nv_bfloat16* __restrict__ normed,        // [tokens, hidden]
    const __nv_bfloat16* __restrict__ gate_weight,   // [hidden] or NULL
    const unsigned int hidden,
    const unsigned int num_tokens,
    const unsigned int topk,
    const unsigned int local_start,
    const unsigned int local_end
) {
    const unsigned int token = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int c = tid * 16u;
    if (token >= num_tokens || c >= hidden) return;

    __shared__ float s_dot_partial[32];
    __shared__ float s_scale;
    __shared__ int s_perm[16];
    __shared__ float s_wt[16];
    __shared__ unsigned int s_nlocal;

    if (tid == 0u) {
        unsigned int nl = 0u;
        const unsigned int base = token * topk;
        const unsigned int cap = (topk <= 16u) ? topk : 16u;
        for (unsigned int k = 0u; k < cap; ++k) {
            const int expert = topk_ids[base + k];
            if (expert >= (int)local_start && expert < (int)local_end) {
                s_perm[nl] = token_to_perm[base + k];
                s_wt[nl] = topk_weights[base + k];
                ++nl;
            }
        }
        s_nlocal = nl;
    }

    if (gate_weight != nullptr) {
        const uint4 n0 = *reinterpret_cast<const uint4*>(normed + (size_t)token * hidden + c);
        const uint4 n1 = *reinterpret_cast<const uint4*>(normed + (size_t)token * hidden + c + 8u);
        const uint4 g0 = *reinterpret_cast<const uint4*>(gate_weight + c);
        const uint4 g1 = *reinterpret_cast<const uint4*>(gate_weight + c + 8u);
        const unsigned int nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        const unsigned int gw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[j]));
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[j]));
            dot += nf.x * gf.x + nf.y * gf.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if ((tid & 31u) == 0u) s_dot_partial[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            const unsigned int nwarps = blockDim.x >> 5;
            for (unsigned int w = 0u; w < nwarps; ++w) tot += s_dot_partial[w];
            s_scale = 1.0f / (1.0f + expf(-tot));
        }
        __syncthreads();
    } else {
        if (tid == 0u) s_scale = 1.0f;
        __syncthreads();
    }
    const float scale = s_scale;

    float acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    const size_t q_stride = hidden >> 1;
    const size_t s_stride = hidden >> 4;
    const unsigned int nl = (topk <= 16u) ? s_nlocal : topk;
    for (unsigned int k = 0u; k < nl; ++k) {
        int perm_row;
        float w;
        if (topk <= 16u) {
            perm_row = s_perm[k];
            w = s_wt[k];
        } else {
            const unsigned int slot = token * topk + k;
            const int expert = topk_ids[slot];
            if (expert < (int)local_start || expert >= (int)local_end) continue;
            perm_row = token_to_perm[slot];
            w = topk_weights[slot];
        }
        const unsigned char sf = slot_s[(size_t)perm_row * s_stride + tid];
        if (sf == 0u) continue;
        const float sw = w * __uint_as_float((unsigned int)sf << 23);
        uint2 q2;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                     : "=r"(q2.x), "=r"(q2.y)
                     : "l"(slot_q + (size_t)perm_row * q_stride + (size_t)tid * 8u));
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 f0 = mub_e2m1x2_f2((q2.x >> (8 * b)) & 0xFFu);
            acc[2 * b + 0] = fmaf(sw, f0.x, acc[2 * b + 0]);
            acc[2 * b + 1] = fmaf(sw, f0.y, acc[2 * b + 1]);
            const float2 f1 = mub_e2m1x2_f2((q2.y >> (8 * b)) & 0xFFu);
            acc[8 + 2 * b + 0] = fmaf(sw, f1.x, acc[8 + 2 * b + 0]);
            acc[8 + 2 * b + 1] = fmaf(sw, f1.y, acc[8 + 2 * b + 1]);
        }
    }

    const uint4 s0 = *reinterpret_cast<const uint4*>(shared_out + (size_t)token * hidden + c);
    const uint4 s1 = *reinterpret_cast<const uint4*>(shared_out + (size_t)token * hidden + c + 8u);
    const unsigned int sw_arr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    uint4 o0, o1;
    unsigned int* ow0 = reinterpret_cast<unsigned int*>(&o0);
    unsigned int* ow1 = reinterpret_cast<unsigned int*>(&o1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw_arr[j]));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[2 * j] + scale * sf0.x, acc[2 * j + 1] + scale * sf0.y);
        ow0[j] = *reinterpret_cast<const unsigned int*>(&b0);
        const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw_arr[4 + j]));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[8 + 2 * j] + scale * sf1.x, acc[8 + 2 * j + 1] + scale * sf1.y);
        ow1[j] = *reinterpret_cast<const unsigned int*>(&b1);
    }
    *reinterpret_cast<uint4*>(output + (size_t)token * hidden + c) = o0;
    *reinterpret_cast<uint4*>(output + (size_t)token * hidden + c + 8u) = o1;
}
