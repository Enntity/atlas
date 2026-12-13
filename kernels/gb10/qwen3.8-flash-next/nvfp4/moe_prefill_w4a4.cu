// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen3.8-Flash-Next routed-MoE PREFILL on native FP4 tensor cores, at the
// numerics of the engine NVIDIA's FP4-Local card names (eugr/spark-vllm-b12x:
// VLLM_B12X_MOE_FP4_FORCE_A16=1, B12X_W4A16_A4_PREFILL=1,
// VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 -> flashinfer b12x
// `moe/_shared/kernels/w4a16/prefill_a4.py`). Prompt rows contract NVFP4
// activations with the checkpoint's NVFP4 weights, both as stored:
//
//  1. moe_w4a4_quant_input: the token-major BF16 input to NVFP4 once, under
//     ONE global scale for the layer, g1 = 1 / max_e w13 input_scale (b12x's
//     amin of 1 / w13_input_scale); `nvfp4_block_quant.cuh`.
//  2. moe_w4a4_gate_up_silu: per expert, gate and up of a 64-column
//     intermediate slice in one CTA on mma.sync kind::mxf4nvf4 m16n8k64
//     (E2M1 x E2M1, the activation's and the checkpoint's E4M3 block scales);
//     gate = bf16(acc * alpha_gate[e]), up likewise (alpha = weight_scale_2 /
//     g1); act = bf16(bf16(gate * sigmoid(gate)) * up) with the reference's
//     approximate exp / reciprocal and no clamp (the checkpoint declares no
//     swiglu_limit); act to NVFP4 under the expert's g2 = 1 / w2 input_scale.
//  3. moe_w4a4_down: act x down on the same MMA, C = bf16(acc * alpha_down[e])
//     (weight_scale_2 / g2) into the expert-sorted rows of `expert_down_out`.
//
// The weights are read in the checkpoint's own planes -- packed [N, K/2]
// (low nibble = even k) and scales [N, K/16] -- which is the m16n8k64 B
// fragment's order (eight consecutive k per register, four group scales per
// k64), so no prefill copy of the experts exists. The activations use the
// same layout ([rows, K/2] + [rows, K/16]).
//
// ROW INVARIANT: the quantization is per row (16-value groups along K, a
// layer- or expert-constant global scale) and every output is one FP32
// accumulator over the k64 MMAs in increasing k, so a row's bytes do not
// depend on which rows share its launch.
//
// Rows of a remote expert (EP: null tables) are skipped, as in the other
// prefill MoE kernels; the local unpermute never reads them.
//
// MEASURED (GB10 clock-capped, 256 local experts of 512, top-10 lognormal,
// 16000 tokens = 81K local rows; scripts/dev/qwen4exp_moe_w4a4_bench.sh):
//   W4A4 8.36 ms = quant 0.48 + gate_up+silu 4.09 + down 3.79 (96 TFLOP/s)
//   the E4M3 chain it replaces (moe_prefill_q38 W2, N-major) 14.71 ms
//   the BF16 TC chain (qwen4exp_moe_tcp) 20.25 ms
// BK = 64 with 3 / 4 / 5 stages measured 11.0 / 10.8 / 10.5 ms.

#include <cuda_bf16.h>
#include "../../common/nvfp4_block_quant.cuh"
#include "../../common/nvfp4_w4a4_tile.cuh"

// The reference's BF16 rounding (cvt.rn.satfinite.bf16x2.f32), back to float.
__device__ __forceinline__ float w4_bf16(float x) {
    unsigned int p;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(0.0f), "f"(x));
    return __uint_as_float(p << 16);
}
__device__ __forceinline__ unsigned int w4_bf16x2(float lo, float hi) {
    unsigned int p;
    asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
}

// silu(g) * u as the reference's epilogue forms it from BF16 g and u:
// bf16(bf16(g * rcp.approx(1 + ex2.approx(-g * log2 e))) * u).
__device__ __forceinline__ float w4_silu_mul(float g, float u) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-g, 1.4426950408889634f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(1.0f, e)));
    return w4_bf16(__fmul_rn(w4_bf16(__fmul_rn(g, r)), u));
}

// ── 1. BF16 -> NVFP4, one 16-value group a thread ──
// Grid: ceil(groups / 256), Block 256; groups = rows * K / 16.
extern "C" __global__ void moe_w4a4_quant_input(
    const __nv_bfloat16* __restrict__ x,     // [rows, K]
    unsigned char* __restrict__ packed,      // [rows, K/2]
    unsigned char* __restrict__ scale,       // [rows, K/16]
    const float g,                           // global scale
    const unsigned int groups
) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const uint4* src = reinterpret_cast<const uint4*>(x) + 2 * (size_t)i;
    const uint4 w0 = src[0], w1 = src[1];
    const unsigned int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[2 * k] = __uint_as_float(w[k] << 16);
        v[2 * k + 1] = __uint_as_float(w[k] & 0xFFFF0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    Nvfp4qGrid grid;
    scale[i] = (unsigned char)nvfp4q_block_scale(amax, g, &grid);
    unsigned int lo = 0, hi = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo |= nvfp4q_pack2(v[2 * k], v[2 * k + 1], grid) << (8 * k);
        hi |= nvfp4q_pack2(v[8 + 2 * k], v[9 + 2 * k], grid) << (8 * k);
    }
    reinterpret_cast<uint2*>(packed)[i] = make_uint2(lo, hi);
}

// ── 2. gate + up + SiLU*mul -> NVFP4 ──
// Grid: (N / 64, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_gate_up_silu(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,   // [tokens, K/2], [tokens, K/16]
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_alpha,                                       // weight_scale_2 / g1
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_alpha,
    const float* __restrict__ act_gscale,                                       // g2[e]
    unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,     // [rows, N/2], [rows, N/16]
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int num_experts,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* Bg = (const unsigned char*)gate_packed_ptrs[e];
    const unsigned char* Bu = (const unsigned char*)up_packed_ptrs[e];
    if (M <= 0 || Bg == nullptr || Bu == nullptr) return;
    const unsigned char* Sg = (const unsigned char*)gate_scale_ptrs[e];
    const unsigned char* Su = (const unsigned char*)up_scale_ptrs[e];
    const float ag = gate_alpha[e], au = up_alpha[e], g2 = act_gscale[e];
    const unsigned int n0 = blockIdx.x * 64;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, sorted_token_ids, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, A, As, K, rows_left, Bg, Sg, n0, Bu, Su, n0);
        // This warp's gate columns n0 + 16 wn .. +15 are one NVFP4 group; the
        // quad's four lanes hold its 16 values of a row (j = 0, 1 x two).
        const unsigned int grp = (n0 + 16 * wn) / 16;
        #pragma unroll
        for (unsigned int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                float v[4];
                float amax = 0.0f;
                #pragma unroll
                for (unsigned int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (unsigned int t = 0; t < 2; ++t) {
                        const float gv = w4_bf16(__fmul_rn(acc[mt * 4 + j][2 * h + t], ag));
                        const float uv = w4_bf16(__fmul_rn(acc[mt * 4 + j + 2][2 * h + t], au));
                        v[2 * j + t] = w4_silu_mul(gv, uv);
                        amax = fmaxf(amax, fabsf(v[2 * j + t]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                Nvfp4qGrid gridq;
                const unsigned int sf = nvfp4q_block_scale(amax, g2, &gridq);
                // Lane c holds group bytes c (columns 2c, 2c+1) and 4 + c.
                const unsigned int mine = nvfp4q_pack2(v[0], v[1], gridq) | (nvfp4q_pack2(v[2], v[3], gridq) << 16);
                const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);   // c even: c, c+1
                const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);                // from c + 2
                const unsigned int lr = wm * 64 + mt * 16 + q + 8 * h;
                if (c == 0 && lr < rows_left) {
                    const size_t row = (size_t)m_start + m0 + lr;
                    const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                    const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                    *reinterpret_cast<uint2*>(act + row * (N / 2) + grp * 8) = make_uint2(lo, hi);
                    act_scale[row * (N / 16) + grp] = (unsigned char)sf;
                }
            }
        }
    }
}

// ── 3. down ──
// Grid: (N / 128, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,   // [rows, K/2], [rows, K/16]
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,                                                    // weight_scale_2 / g2[e]
    __nv_bfloat16* __restrict__ C,                                                      // [rows, N]
    const int* __restrict__ expert_offsets,
    const unsigned int num_experts,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (M <= 0 || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64);
        #pragma unroll
        for (unsigned int i = 0; i < 16; ++i) {
            const unsigned int col = n0 + w4_nt(wn, i & 3u) * 8 + 2 * c;
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                const unsigned int lr = wm * 64 + (i >> 2) * 16 + q + 8 * h;
                if (lr >= rows_left) continue;
                const size_t row = (size_t)m_start + m0 + lr;
                *reinterpret_cast<unsigned int*>(C + row * N + col) =
                    w4_bf16x2(__fmul_rn(acc[i][2 * h], a), __fmul_rn(acc[i][2 * h + 1], a));
            }
        }
    }
}

// Per-16-element E2M1 + UE8M0 quantization helper for compact W4A4 down slot output.
// Quantizes 16 floats held across lanes c = 0..3 (4 values/lane) into 8 packed bytes
// + 1 power-of-2 UE8M0 scale (full FP32 exponent range, zero saturation/underflow).
__device__ __forceinline__ unsigned int w4_e2m1x2_pack(float lo, float hi) {
    unsigned int out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(out) : "f"(lo), "f"(hi));
#else
    auto q1 = [](float x) -> unsigned int {
        const float m = fabsf(x);
        unsigned int c = (m <= 0.25f) ? 0u : (m < 0.75f) ? 1u : (m <= 1.25f) ? 2u
                       : (m < 1.75f) ? 3u : (m <= 2.5f) ? 4u : (m < 3.5f) ? 5u
                       : (m <= 5.0f) ? 6u : 7u;
        return (c != 0u && x < 0.0f) ? (c | 8u) : c;
    };
    out = q1(lo) | (q1(hi) << 4);
#endif
    return out;
}

__device__ __forceinline__ void w4_st_u64_ef(void* dst, unsigned int lo, unsigned int hi,
                                             unsigned long long pol_ef) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(dst), "r"(lo), "r"(hi), "l"(pol_ef) : "memory");
#else
    (void)pol_ef;
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
#endif
}

__device__ __forceinline__ void w4_st_u128_ef(void* dst, uint4 v, unsigned long long pol_ef) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol_ef) : "memory");
#else
    (void)pol_ef;
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

// ── 3a-fp4. Compact per-16 E2M1 + UE8M0 down output (3.55x smaller than BF16) ──
// Writes slot_q [rows, N/2] and slot_s [rows, N/16] inside existing expert_down_out,
// cutting down-write + unpermute-read DRAM traffic from 86 GB -> 24 GB per 32K prefill.
// Grid: (N / 128, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_fp4(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    unsigned char* __restrict__ slot_q,                                                 // [rows, N/2]
    unsigned char* __restrict__ slot_s,                                                 // [rows, N/16]
    const int* __restrict__ expert_offsets,
    const unsigned int num_experts,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (M <= 0 || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128u;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const unsigned int grp0 = (n0 + 16u * wn) >> 4;
    const unsigned int grp1 = (n0 + 64u + 16u * wn) >> 4;
    const size_t q_stride = N >> 1;
    const size_t s_stride = N >> 4;
    const unsigned long long pol_ef = w4_pol_ef();

    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64u);
        #pragma unroll
        for (unsigned int mt = 0; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                const bool live = (lr < rows_left);
                const size_t row = (size_t)m_start + m0 + lr;
                #pragma unroll
                for (unsigned int blk = 0; blk < 2u; ++blk) {
                    const unsigned int jb = blk * 2u;
                    const float v0 = __fmul_rn(acc[mt * 4u + jb + 0u][2u * h + 0u], a);
                    const float v1 = __fmul_rn(acc[mt * 4u + jb + 0u][2u * h + 1u], a);
                    const float v2 = __fmul_rn(acc[mt * 4u + jb + 1u][2u * h + 0u], a);
                    const float v3 = __fmul_rn(acc[mt * 4u + jb + 1u][2u * h + 1u], a);
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    unsigned int sf = 0u;
                    float inv_s = 0.0f;
                    if (amax > 0.0f) {
                        const unsigned int bits = __float_as_uint(amax * (1.0f / 6.0f));
                        unsigned int exp_b = (bits + 0x007FFFFFu) >> 23;
                        exp_b = min(max(exp_b, 1u), 253u);
                        sf = exp_b;
                        inv_s = __uint_as_float((254u - exp_b) << 23);
                    }
                    const unsigned int b_lo = w4_e2m1x2_pack(v0 * inv_s, v1 * inv_s);
                    const unsigned int b_hi = w4_e2m1x2_pack(v2 * inv_s, v3 * inv_s);
                    const unsigned int mine = b_lo | (b_hi << 16);
                    const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                    const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                    if (c == 0u && live) {
                        const unsigned int grp = (blk == 0u) ? grp0 : grp1;
                        const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                        const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                        w4_st_u64_ef(slot_q + row * q_stride + (size_t)grp * 8u, lo, hi, pol_ef);
                        slot_s[row * s_stride + grp] = (unsigned char)sf;
                    }
                }
            }
        }
    }
}

// ── 3b. Initialize `moe_output` with gated shared-expert output before direct scatter ──
// Grid: (num_tokens, 1, 1), Block: 256.
extern "C" __global__ void moe_w4a4_init_shared_out(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ gate_weight,
    const unsigned int hidden_size,
    const unsigned int num_tokens
) {
    __shared__ float s_dot[8];
    const unsigned int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5, lane = tid & 31u;
    const __nv_bfloat16* my_normed = normed + (size_t)tok * hidden_size;
    const __nv_bfloat16* my_shared = shared_out + (size_t)tok * hidden_size;
    __nv_bfloat16* my_out = output + (size_t)tok * hidden_size;

    float scale = 1.0f;
    if (gate_weight != nullptr) {
        float acc = 0.0f;
        const unsigned int n8 = hidden_size >> 3;
        const uint4* nv = reinterpret_cast<const uint4*>(my_normed);
        const uint4* gv = reinterpret_cast<const uint4*>(gate_weight);
        for (unsigned int i = tid; i < n8; i += 256) {
            const uint4 nw = nv[i], gw = gv[i];
            const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 nf = __bfloat1622float2(nb[k]);
                const float2 gf = __bfloat1622float2(gb[k]);
                acc = fmaf(nf.x, gf.x, fmaf(nf.y, gf.y, acc));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) s_dot[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_dot[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (lane == 0) s_dot[0] = 1.0f / (1.0f + __expf(-tot));
        }
        __syncthreads();
        scale = s_dot[0];
    }

    const unsigned int n8 = hidden_size >> 3;
    const uint4* sv = reinterpret_cast<const uint4*>(my_shared);
    uint4* ov = reinterpret_cast<uint4*>(my_out);
    for (unsigned int i = tid; i < n8; i += 256) {
        const uint4 sw = sv[i];
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sw);
        uint4 out_w;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 sf = __bfloat1622float2(sb[k]);
            ob[k] = __floats2bfloat162_rn(sf.x * scale, sf.y * scale);
        }
        ov[i] = out_w;
    }
}

// ── 3c. Direct-scatter W4A4 down projection via SM120 128-bit BF16 atomic reduction ──
// Eliminates the `[rows, H]` `expert_down_out` write + `moe_unpermute_reduce` read
// (~86 GB LPDDR5X round-trip per 32K prefill on Qwen4-35B-A3B).
// Grid: (N / 128, row tiles (strided), num_experts), Block 256.
extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_scatter(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    __nv_bfloat16* __restrict__ out,                                                    // [tokens, N]
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const unsigned int num_experts,
    const unsigned int top_k,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    __shared__ int s_tok[W4_BM];
    __shared__ float s_wt[W4_BM];
    const unsigned int e = blockIdx.z;
    if (e >= num_experts) return;
    const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
    const unsigned char* B = (const unsigned char*)packed_ptrs[e];
    if (M <= 0 || B == nullptr) return;
    const unsigned char* S = (const unsigned char*)scale_ptrs[e];
    const float a = alpha[e];
    const unsigned int n0 = blockIdx.x * 128;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (unsigned int m0 = blockIdx.y * W4_BM; m0 < (unsigned int)M; m0 += gridDim.y * W4_BM) {
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        if (threadIdx.x < W4_BM) {
            const unsigned int r = threadIdx.x;
            if (r < rows_left) {
                const int tok = sorted_token_ids[(size_t)m_start + m0 + r];
                s_tok[r] = tok;
                float w = 0.0f;
                const int* ids = topk_ids + (size_t)tok * top_k;
                const float* wts = topk_weights + (size_t)tok * top_k;
                for (unsigned int k = 0; k < top_k; ++k) {
                    if (ids[k] == (int)e) {
                        w = wts[k];
                        break;
                    }
                }
                s_wt[r] = __fmul_rn(w, a);
            } else {
                s_tok[r] = 0;
                s_wt[r] = 0.0f;
            }
        }
        __syncthreads();
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64);
        #pragma unroll
        for (unsigned int i = 0; i < 16; ++i) {
            const unsigned int col0 = n0 + w4_nt(wn, i & 3u) * 8;
            #pragma unroll
            for (unsigned int h = 0; h < 2; ++h) {
                const unsigned int lr = wm * 64 + (i >> 2) * 16 + q + 8 * h;
                const bool live = lr < rows_left;
                const float aw = live ? s_wt[lr] : 0.0f;
                const unsigned int u0 = w4_bf16x2(
                    __fmul_rn(acc[i][2 * h], aw), __fmul_rn(acc[i][2 * h + 1], aw));
                const unsigned int u1 = __shfl_xor_sync(0xffffffffu, u0, 1);
                const unsigned int u2 = __shfl_xor_sync(0xffffffffu, u0, 2);
                const unsigned int u3 = __shfl_xor_sync(0xffffffffu, u1, 2);
                if (c == 0 && live) {
                    const size_t tok = (size_t)s_tok[lr];
                    __nv_bfloat16* dst = out + tok * N + col0;
                    #if __CUDA_ARCH__ >= 900
                    asm volatile(
                        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
                        :: "l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(u3) : "memory");
                    #else
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 0),
                              *reinterpret_cast<const __nv_bfloat162*>(&u0));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 2),
                              *reinterpret_cast<const __nv_bfloat162*>(&u1));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 4),
                              *reinterpret_cast<const __nv_bfloat162*>(&u2));
                    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst + 6),
                              *reinterpret_cast<const __nv_bfloat162*>(&u3));
                    #endif
                }
            }
        }
    }
}

// ── 4. Compacted worklist wrappers (bit-identical to 2 & 3a-fp4, zero empty CTAs / tail stall) ──
// Worklist contract: built by `moe_build_tile_worklist(..., m_tile = W4_BM, n_tiles = N / tile)`.
// Each item is `(word0 = expert, word1 = (m_tile << 6) | n_tile)` ordered `(expert, m_tile, n_tile)`
// so consecutive CTAs reuse both the 128 activation rows and the expert weights in L2.

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_gate_up_silu_wl(
    const unsigned char* __restrict__ A, const unsigned char* __restrict__ As,
    const unsigned long long* __restrict__ gate_packed_ptrs,
    const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_alpha,
    const unsigned long long* __restrict__ up_packed_ptrs,
    const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_alpha,
    const float* __restrict__ act_gscale,
    unsigned char* __restrict__ act, unsigned char* __restrict__ act_scale,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids,
    const unsigned int* __restrict__ worklist,
    const int* __restrict__ total_tiles,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const int tot = total_tiles[0];
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    for (int w = (int)blockIdx.x; w < tot; w += (int)gridDim.x) {
        const unsigned int e = worklist[(size_t)w * 2u];
        const unsigned int pack = worklist[(size_t)w * 2u + 1u];
        const unsigned int m0 = (pack >> 6) * W4_BM;
        const unsigned int n0 = (pack & 63u) * 64u;
        const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
        const unsigned char* Bg = (const unsigned char*)gate_packed_ptrs[e];
        const unsigned char* Bu = (const unsigned char*)up_packed_ptrs[e];
        if ((int)m0 >= M || Bg == nullptr || Bu == nullptr) continue;
        const unsigned char* Sg = (const unsigned char*)gate_scale_ptrs[e];
        const unsigned char* Su = (const unsigned char*)up_scale_ptrs[e];
        const float ag = gate_alpha[e], au = up_alpha[e], g2 = act_gscale[e];
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, sorted_token_ids, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, A, As, K, rows_left, Bg, Sg, n0, Bu, Su, n0);
        __syncthreads();
        uint2* const s_act_q = reinterpret_cast<uint2*>(&sm);
        unsigned char* const s_act_s = reinterpret_cast<unsigned char*>(&sm) + 4096u;
        #pragma unroll
        for (unsigned int mt = 0; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                float v[4];
                float amax = 0.0f;
                #pragma unroll
                for (unsigned int j = 0; j < 2u; ++j) {
                    #pragma unroll
                    for (unsigned int t = 0; t < 2u; ++t) {
                        const float gv = w4_bf16(__fmul_rn(acc[mt * 4u + j][2u * h + t], ag));
                        const float uv = w4_bf16(__fmul_rn(acc[mt * 4u + j + 2u][2u * h + t], au));
                        v[2u * j + t] = w4_silu_mul(gv, uv);
                        amax = fmaxf(amax, fabsf(v[2u * j + t]));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                Nvfp4qGrid gridq;
                const unsigned int sf = nvfp4q_block_scale(amax, g2, &gridq);
                const unsigned int mine = nvfp4q_pack2(v[0], v[1], gridq) | (nvfp4q_pack2(v[2], v[3], gridq) << 16);
                const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                if (c == 0u) {
                    const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                    const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                    s_act_q[lr * 4u + wn] = make_uint2(lo, hi);
                    s_act_s[lr * 4u + wn] = (unsigned char)sf;
                }
            }
        }
        __syncthreads();
        const unsigned int r_out = threadIdx.x >> 1;
        const unsigned int c_out = threadIdx.x & 1u;
        if (r_out < rows_left) {
            const size_t row = (size_t)m_start + m0 + r_out;
            const uint4 v = reinterpret_cast<const uint4*>(s_act_q)[threadIdx.x];
            *reinterpret_cast<uint4*>(act + row * (N / 2u) + (size_t)(n0 >> 1) + (size_t)c_out * 16u) = v;
            if (c_out == 0u) {
                *reinterpret_cast<unsigned int*>(act_scale + row * (N / 16u) + (n0 >> 4)) =
                    reinterpret_cast<const unsigned int*>(s_act_s)[r_out];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_w4a4_down_fp4_wl(
    const unsigned char* __restrict__ act, const unsigned char* __restrict__ act_scale,
    const unsigned long long* __restrict__ packed_ptrs,
    const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ alpha,
    unsigned char* __restrict__ slot_q,
    unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets,
    const unsigned int* __restrict__ worklist,
    const int* __restrict__ total_tiles,
    const unsigned int N,
    const unsigned int K
) {
    __shared__ __align__(16) W4Smem sm;
    const int tot = total_tiles[0];
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2, c = lane & 3u, wm = warp & 1u, wn = warp >> 1;
    const size_t q_stride = N >> 1;
    const size_t s_stride = N >> 4;
    const unsigned long long pol_ef = w4_pol_ef();
    for (int w = (int)blockIdx.x; w < tot; w += (int)gridDim.x) {
        const unsigned int e = worklist[(size_t)w * 2u];
        const unsigned int pack = worklist[(size_t)w * 2u + 1u];
        const unsigned int m0 = (pack >> 6) * W4_BM;
        const unsigned int n0 = (pack & 63u) * 128u;
        const int m_start = expert_offsets[e], M = expert_offsets[e + 1] - m_start;
        const unsigned char* B = (const unsigned char*)packed_ptrs[e];
        if ((int)m0 >= M || B == nullptr) continue;
        const unsigned char* S = (const unsigned char*)scale_ptrs[e];
        const float a = alpha[e];
        const unsigned int rows_left = (unsigned int)M - m0;
        w4_rows(sm, nullptr, (unsigned int)m_start + m0, rows_left);
        float acc[16][4];
        w4_tile(sm, acc, act, act_scale, K, rows_left, B, S, n0, B, S, n0 + 64u);
        __syncthreads();
        uint2* const s_sq = reinterpret_cast<uint2*>(&sm);
        unsigned char* const s_ss = reinterpret_cast<unsigned char*>(&sm) + 8192u;
        #pragma unroll
        for (unsigned int mt = 0; mt < 4u; ++mt) {
            #pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const unsigned int lr = wm * 64u + mt * 16u + q + 8u * h;
                #pragma unroll
                for (unsigned int blk = 0; blk < 2u; ++blk) {
                    const unsigned int jb = blk * 2u;
                    const float v0 = __fmul_rn(acc[mt * 4u + jb + 0u][2u * h + 0u], a);
                    const float v1 = __fmul_rn(acc[mt * 4u + jb + 0u][2u * h + 1u], a);
                    const float v2 = __fmul_rn(acc[mt * 4u + jb + 1u][2u * h + 0u], a);
                    const float v3 = __fmul_rn(acc[mt * 4u + jb + 1u][2u * h + 1u], a);
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    unsigned int sf = 0u;
                    float inv_s = 0.0f;
                    if (amax > 0.0f) {
                        const unsigned int bits = __float_as_uint(amax * (1.0f / 6.0f));
                        unsigned int exp_b = (bits + 0x007FFFFFu) >> 23;
                        exp_b = min(max(exp_b, 1u), 253u);
                        sf = exp_b;
                        inv_s = __uint_as_float((254u - exp_b) << 23);
                    }
                    const unsigned int b_lo = w4_e2m1x2_pack(v0 * inv_s, v1 * inv_s);
                    const unsigned int b_hi = w4_e2m1x2_pack(v2 * inv_s, v3 * inv_s);
                    const unsigned int mine = b_lo | (b_hi << 16);
                    const unsigned int pair = mine | (__shfl_xor_sync(0xffffffffu, mine, 1) << 8);
                    const unsigned int other = __shfl_xor_sync(0xffffffffu, pair, 2);
                    if (c == 0u) {
                        const unsigned int g_loc = blk * 4u + wn;
                        const unsigned int lo = (pair & 0xFFFFu) | (other << 16);
                        const unsigned int hi = (pair >> 16) | (other & 0xFFFF0000u);
                        s_sq[lr * 8u + g_loc] = make_uint2(lo, hi);
                        s_ss[lr * 8u + g_loc] = (unsigned char)sf;
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int pass = 0u; pass < 2u; ++pass) {
            const unsigned int idx = pass * 256u + threadIdx.x;
            const unsigned int r_out = idx >> 2;
            const unsigned int c_out = idx & 3u;
            if (r_out < rows_left) {
                const size_t row = (size_t)m_start + m0 + r_out;
                const uint4 v = reinterpret_cast<const uint4*>(s_sq)[idx];
                w4_st_u128_ef(slot_q + row * q_stride + (size_t)(n0 >> 1) + (size_t)c_out * 16u, v, pol_ef);
                if (c_out == 0u) {
                    const uint2 sv = reinterpret_cast<const uint2*>(s_ss)[r_out];
                    w4_st_u64_ef(slot_s + row * s_stride + (n0 >> 4), sv.x, sv.y, pol_ef);
                }
            }
        }
        __syncthreads();
    }
}
