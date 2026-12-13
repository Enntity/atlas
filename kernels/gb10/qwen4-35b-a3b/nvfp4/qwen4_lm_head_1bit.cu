// SPDX-License-Identifier: AGPL-3.0-only
//
// Adapted from Flux Engine `qwen4_lm_head_1bit.cu` (AGPL-3.0-only) and
// ALDRISE Engine `q4_core_kernels.cuh` / `q4_weight_loader.cpp` (Apache-2.0).
//
// Qwen4-35B-A3B (`H=2048, V=248320`) Tiered 3-bit Hot + 1.008-bit Cold
// Hadamard-32 Pass-1 + Exact BF16 Top-128 Refinement + Bit-Exact Gumbel/Argmax
// Target LM-Head Kernels for Blackwell (`sm_121a` / `sm_121f`).
//
// Adapted from ALDRISE Engine `q4_core_kernels.cuh` / `q4_weight_loader.cpp`
// (Apache-2.0 License) into standalone `extern "C"` CUDA entry points for
// Flux Engine (zero external `.cuh` includes, zero dynamic SMEM, zero register
// spills, 100% CUDA-graph-capturable).
//
// Exported entry points:
//   Load-time GPU quantizer (runs once on resident BF16 `lm_head.weight`):
//   - `qwen4_lm_head_hot_amax_k`
//   - `qwen4_lm_head_quant_hot_3bit_k`
//   - `qwen4_lm_head_quant_cold_1bit_k`
//   Runtime decode/verify Pass-1 + Merge + Exact BF16 Pass-2 + Sampler/Argmax:
//   - `qwen4_lm_head_had32_prerot_k`
//   - `qwen4_lm_head_1bit_tc_top32_m8`
//   - `qwen4_lm_head_1bit_tc_top32_m16`
//   - `qwen4_lm_head_1bit_tc_top32_m24`
//   - `qwen4_lm_head_merge_top128_k`
//   - `qwen4_lm_head_bf16_refine_k`
//   - `qwen4_lm_head_argmax_top128_k`
//   - `qwen4_lm_head_gumbel_top128_k`

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdint.h>

namespace qwen4_lm1bit {

static constexpr int CTA_GRID = 240;
static constexpr uint32_t SKIP_SENTINEL = 0xFFFFFFFFu;

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t b) {
    __nv_fp8_e4m3 f;
    memcpy(&f, &b, 1);
    return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t encode_fp8_e4m3_nonneg(float x) {
    __nv_fp8_e4m3 f = __nv_fp8_e4m3(fminf(fmaxf(x, 0.0f), 448.0f));
    uint8_t b = 0u;
    memcpy(&b, &f, 1);
    return b;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float had32_warp(float x, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.17677669529663688f; // 1 / sqrt(32)
}

// Optimal Gaussian Lloyd-Max 3-bit sign-magnitude decode.
__device__ __forceinline__ float decode_u3_lm(uint32_t q) {
    float a = (q & 1u) ? 0.75601f : 0.24509f;
    float b = (q & 1u) ? 2.15195f : 1.34391f;
    float w = (q & 2u) ? b : a;
    return (q & 4u) ? -w : w;
}

__device__ __forceinline__ uint32_t quant_u3_lm(float x, float& dq_out) {
    const uint32_t sgn = (x < 0.0f) ? 4u : 0u;
    const float a = fabsf(x);
    uint32_t mag;
    if (a < 0.50055f)      mag = 0u;
    else if (a < 1.04996f) mag = 1u;
    else if (a < 1.74793f) mag = 2u;
    else                   mag = 3u;
    const uint32_t q = sgn | mag;
    dq_out = decode_u3_lm(q);
    return q;
}

__device__ __forceinline__ void init_lm3_lut_h2(__half2 sLUT[64], int tid) {
    if (tid < 64) {
        sLUT[tid] = __floats2half2_rn(decode_u3_lm(tid & 7u), decode_u3_lm((tid >> 3) & 7u));
    }
}

__device__ __forceinline__ void unpack16_u3_lut_lo(
    uint32_t u0, uint32_t u1, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[u0 & 63u];
    wh[1] = sLUT[(u0 >> 6) & 63u];
    wh[2] = sLUT[(u0 >> 12) & 63u];
    wh[3] = sLUT[(u0 >> 18) & 63u];
    wh[4] = sLUT[(u0 >> 24) & 63u];
    wh[5] = sLUT[u1 & 63u];
    wh[6] = sLUT[(u1 >> 6) & 63u];
    wh[7] = sLUT[(u1 >> 12) & 63u];
}

__device__ __forceinline__ void unpack16_u3_lut_hi(
    uint32_t u0, uint32_t u1, uint32_t u2, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[(u1 >> 18) & 63u];
    wh[1] = sLUT[(u1 >> 24) & 63u];
    wh[2] = sLUT[u2 & 63u];
    wh[3] = sLUT[(u2 >> 6) & 63u];
    wh[4] = sLUT[(u2 >> 12) & 63u];
    wh[5] = sLUT[(u2 >> 18) & 63u];
    wh[6] = sLUT[(u2 >> 24) & 63u];
    uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
    uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
    wh[7] = sLUT[q30 | (q31 << 3)];
}

__device__ __forceinline__ uint32_t u1_pair_h2_u32(uint32_t w16, int shift) {
    const uint32_t b2 = (w16 >> shift);
    return 0x3C003C00u | ((b2 & 1u) << 15) | ((b2 & 2u) << 30);
}

__device__ __forceinline__ void store16_u1_sW(uint32_t w16, __half2* sW_row, int sw_lane) {
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = make_uint4(
        u1_pair_h2_u32(w16, 0), u1_pair_h2_u32(w16, 2),
        u1_pair_h2_u32(w16, 4), u1_pair_h2_u32(w16, 6));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        u1_pair_h2_u32(w16, 8),  u1_pair_h2_u32(w16, 10),
        u1_pair_h2_u32(w16, 12), u1_pair_h2_u32(w16, 14));
}

__device__ __forceinline__ uint64_t pack_max_val_id(float val, uint32_t id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | id;
}

__device__ __forceinline__ uint64_t warp_bitonic_desc32(uint64_t val, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, val, j);
            bool dir = ((lane & k) == 0);
            bool lo  = ((lane & j) == 0);
            bool take_max = (dir == lo);
            val = take_max ? (val >= other ? val : other) : (val <= other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_merge_top32_desc(uint64_t a, uint64_t b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t v = (a >= b_rev) ? a : b_rev;
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        bool lo = ((lane & j) == 0);
        v = lo ? (v >= o ? v : o) : (v <= o ? v : o);
    }
    return v;
}

__device__ __forceinline__ void warp_split_desc32(uint64_t& a, uint64_t& b, int lane) {
    uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t top32 = (a >= b_rev) ? a : b_rev;
    uint64_t bot32 = (a >= b_rev) ? b_rev : a;
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint64_t o_t = __shfl_xor_sync(0xffffffffu, top32, j);
        uint64_t o_b = __shfl_xor_sync(0xffffffffu, bot32, j);
        bool lo_lane = ((lane & j) == 0);
        top32 = lo_lane ? (top32 >= o_t ? top32 : o_t) : (top32 <= o_t ? top32 : o_t);
        bot32 = lo_lane ? (bot32 >= o_b ? bot32 : o_b) : (bot32 <= o_b ? bot32 : o_b);
    }
    a = top32;
    b = bot32;
}

__device__ __forceinline__ void warp_merge_top128_desc(
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3, uint64_t inc, int lane
) {
    warp_split_desc32(r0, inc, lane);
    warp_split_desc32(r1, inc, lane);
    warp_split_desc32(r2, inc, lane);
    r3 = warp_merge_top32_desc(r3, inc, lane);
}

// Bit-exact SplitMix64 + Gumbel-Max matching `sampler_topk_candidates.cu` & `spark_runtime::sampler::gumbel`.
__device__ __forceinline__ unsigned long long splitmix64_mix_dev(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long gumbel_pos_base_dev(
    unsigned long long seed, unsigned long long abs_pos
) {
    return splitmix64_mix_dev(
        splitmix64_mix_dev(seed + 0x9E3779B97F4A7C15ull) ^ (abs_pos * 0xD1B54A32D192ED03ull)
    );
}

__device__ __forceinline__ float gumbel_from_base_f32_dev(
    unsigned long long pos_base, unsigned int token_id
) {
    const unsigned long long bits = splitmix64_mix_dev(pos_base ^ (unsigned long long)token_id);
    const float u = fminf((float)(bits >> 40) * 0x1.0p-24f + 0x1.0p-25f, 0x1.fffffep-1f);
    return -logf(-logf(u));
}

template <int M_TILES>
__device__ __forceinline__ void run_1bit_tc_top32(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total,
    float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M,
    int V_r
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + 3) >> 2;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + 3) >> 2;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];
    __shared__ __half2 s_W[4][32][8];
    __shared__ __half2 s_X[SX_M][64];
    __shared__ uint64_t s_cta_top[SX_M][32];
    __shared__ uint64_t s_inc[4][32];
    __shared__ uint64_t s_min_top[SX_M];

    init_lm3_lut_h2(sLUT3, tid);
    for (int m = wid; m < SX_M; m += 4) s_cta_top[m][lane] = 0ULL;
    if (tid < SX_M) s_min_top[tid] = 0ULL;
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r = lane >> 2, t4 = lane & 3;
    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto flush_top32 = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
        #pragma unroll 1
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const float xsc = X_sc ? X_sc[m] : 1.0f;
            const uint64_t pkt = valid_w
                ? pack_max_val_id(my_out[ml * 32 + lane] * row_sc * xsc, vocab_gid)
                : 0ULL;
            if (!__syncthreads_or(pkt > s_min_top[m])) continue;
            s_inc[wid][lane] = warp_bitonic_desc32(pkt, lane);
            __syncthreads();
            if (wid == 0) {
                uint64_t top = s_cta_top[m][lane];
                top = warp_merge_top32_desc(top, s_inc[0][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[1][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[2][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[3][lane], lane);
                s_cta_top[m][lane] = top;
                if (lane == 31) s_min_top[m] = top;
            }
            __syncthreads();
        }
    };

    // Tier 1: Hot rows in 3-bit Lloyd-Max Had-32
    #pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * 4 + wid;
        const bool valid_w = (h_vblk < hot_total_vblk);
        const int64_t qb = static_cast<int64_t>(h_vblk) * 16 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * 16 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
            uint32_t sp = 0u;
            if (valid_w) {
                const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
                q0 = ld_cs_u4(W_q3_hot + qoff + 0 * 32);
                q1 = ld_cs_u4(W_q3_hot + qoff + 1 * 32);
                q2 = ld_cs_u4(W_q3_hot + qoff + 2 * 32);
                sp = ld_cs_u32(W_s3_hot + sb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m = idx >> 4;
                int g4 = (idx >> 2) & 3;
                int c4 = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
                #pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                    else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                    else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                    else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                    const __half2 sc = __float2half2_rn(decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]) : 0u;
        flush_top32(vgid, valid_w, ws2_3b, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) { if (M > 8)  { __syncthreads(); flush_top32(vgid, valid_w, ws2_3b, 8,  min(8, M - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); } }
        if constexpr (M_TILES >= 3) { if (M > 16) { __syncthreads(); flush_top32(vgid, valid_w, ws2_3b, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); } }
        if constexpr (M_TILES >= 4) { if (M > 24) { __syncthreads(); flush_top32(vgid, valid_w, ws2_3b, 24, M - 24,         f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); } }
        __syncthreads();
    }

    // Tier 2: Cold rows in unbiased 1.008-bit Had-32
    const int c_start = (blockIdx.x + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
    #pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * 4 + wid;
        const bool valid_w = (c_vblk < cold_vblk);
        const int64_t qb = static_cast<int64_t>(c_vblk) * 16 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        #pragma unroll 1
        for (int sg = 0; sg < 16; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0);
            if (valid_w) {
                q0 = ld_cs_u4(W_q1 + qb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                int m = idx >> 4;
                int g4 = (idx >> 2) & 3;
                int c4 = idx & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
                #pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                    const int xoff = g4 * 16;
                    {
                        store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 3) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 3) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const int c_row = c_vblk * 32 + lane;
        const int32_t raw_gid = valid_w ? W_cold_ids[c_row] : -1;
        const bool row_valid = valid_w && (raw_gid >= 0);
        const uint32_t vgid = row_valid ? static_cast<uint32_t>(raw_gid) : 0u;
        const float row_sc = row_valid ? __half2float(W_rs1[c_row]) : 0.0f;
        flush_top32(vgid, row_valid, row_sc, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) { if (M > 8)  { __syncthreads(); flush_top32(vgid, row_valid, row_sc, 8,  min(8, M - 8),  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3); } }
        if constexpr (M_TILES >= 3) { if (M > 16) { __syncthreads(); flush_top32(vgid, row_valid, row_sc, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3); } }
        if constexpr (M_TILES >= 4) { if (M > 24) { __syncthreads(); flush_top32(vgid, row_valid, row_sc, 24, M - 24,         f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3); } }
        __syncthreads();
    }

    for (int m = wid; m < M; m += 4) {
        const int64_t dst = (static_cast<int64_t>(m) * CTA_GRID + blockIdx.x) * 32;
        cta_top32[dst + lane] = s_cta_top[m][lane];
    }
}

__device__ __forceinline__ bool cand_before(float va, uint32_t ia, float vb, uint32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

} // namespace qwen4_lm1bit

// ============================================================================
// Load-Time GPU Quantizers (1 warp per row; builds entire tiered index in ~8 ms)
// ============================================================================

extern "C" __global__ void qwen4_lm_head_hot_amax_k(
    const __nv_bfloat16* __restrict__ lm_bf16, // [V, 2048]
    const int32_t* __restrict__ hot_ids,       // [hot_total]
    uint32_t* __restrict__ out_amax_bits,      // [1] zero-initialized uint32
    int hot_total
) {
    const int r = blockIdx.x;
    if (r >= hot_total) return;
    const int lane = threadIdx.x;
    const int32_t gid = hot_ids[r];
    const __nv_bfloat16* row = lm_bf16 + static_cast<int64_t>(gid) * 2048;
    float am = 0.0f;
    #pragma unroll 4
    for (int g = 0; g < 64; ++g) {
        float v = __bfloat162float(row[g * 32 + lane]);
        float h = qwen4_lm1bit::had32_warp(v, lane);
        am = fmaxf(am, fabsf(h));
    }
    am = qwen4_lm1bit::warp_max(am);
    if (lane == 0 && isfinite(am) && am > 0.0f) {
        atomicMax(out_amax_bits, __float_as_uint(am));
    }
}

extern "C" __global__ void qwen4_lm_head_quant_hot_3bit_k(
    const __nv_bfloat16* __restrict__ lm_bf16, // [V, 2048]
    const int32_t* __restrict__ hot_ids,       // [hot_total]
    uint4* __restrict__ dst_q3,                // [hot_total/32, 16, 3, 32]
    uint32_t* __restrict__ dst_s3,             // [hot_total/32, 16, 32]
    int hot_total,
    float ws2_3b
) {
    const int r = blockIdx.x;
    if (r >= hot_total) return;
    const int lane = threadIdx.x;
    const int32_t gid = hot_ids[r];
    const int n_blk = r >> 5;
    const int row_lane = r & 31;
    const __nv_bfloat16* row = lm_bf16 + static_cast<int64_t>(gid) * 2048;
    static constexpr float MULTS[9] = {0.55f, 0.65f, 0.74f, 0.82f, 0.90f, 0.96f, 1.02f, 1.10f, 1.20f};

    __shared__ uint32_t s_q[32];

    for (int sg = 0; sg < 16; ++sg) {
        uint32_t words[12];
        uint32_t sc_pack = 0u;
        for (int g4 = 0; g4 < 4; ++g4) {
            float v = __bfloat162float(row[(sg * 4 + g4) * 32 + lane]);
            float h = qwen4_lm1bit::had32_warp(v, lane);
            float g_amax = qwen4_lm1bit::warp_max(fabsf(h));

            uint8_t best_sfp8 = 0u;
            uint32_t best_q = 0u;
            if (g_amax > 1e-20f) {
                const float base_s = g_amax / (2.15195f * ws2_3b);
                float best_err = 1e30f;
                best_sfp8 = qwen4_lm1bit::encode_fp8_e4m3_nonneg(base_s);
                uint8_t prev_sfp8 = 255u;
                for (int mi = 0; mi < 9; ++mi) {
                    const uint8_t s_fp8 = qwen4_lm1bit::encode_fp8_e4m3_nonneg(base_s * MULTS[mi]);
                    if (mi > 0 && s_fp8 == prev_sfp8) continue;
                    prev_sfp8 = s_fp8;
                    const float eff_s = qwen4_lm1bit::decode_fp8_e4m3(s_fp8) * ws2_3b;
                    if (eff_s <= 1e-20f) continue;
                    float dq = 0.0f;
                    const uint32_t q = qwen4_lm1bit::quant_u3_lm(h / eff_s, dq);
                    const float d = h - dq * eff_s;
                    const float err = qwen4_lm1bit::warp_sum(d * d);
                    if (err < best_err) {
                        best_err = err;
                        best_sfp8 = s_fp8;
                        best_q = q;
                    }
                }
            }
            s_q[lane] = best_q;
            __syncwarp();
            if (lane == 0) {
                sc_pack |= static_cast<uint32_t>(best_sfp8) << (8 * g4);
                uint32_t a = 0u, b = 0u, c = 0u;
                #pragma unroll
                for (int j = 0; j < 10; ++j) {
                    a |= (s_q[j]      & 7u) << (3 * j);
                    b |= (s_q[10 + j] & 7u) << (3 * j);
                    c |= (s_q[20 + j] & 7u) << (3 * j);
                }
                a |= (s_q[30] & 3u) << 30;
                b |= (s_q[31] & 3u) << 30;
                c |= ((s_q[30] >> 2) & 1u) << 30;
                c |= ((s_q[31] >> 2) & 1u) << 31;
                words[g4 * 3 + 0] = a;
                words[g4 * 3 + 1] = b;
                words[g4 * 3 + 2] = c;
            }
            __syncwarp();
        }
        if (lane == 0) {
            const int64_t q_base = (static_cast<int64_t>(n_blk) * 16 + sg) * 96;
            dst_q3[q_base + 0 * 32 + row_lane] = make_uint4(words[0], words[1], words[2],  words[3]);
            dst_q3[q_base + 1 * 32 + row_lane] = make_uint4(words[4], words[5], words[6],  words[7]);
            dst_q3[q_base + 2 * 32 + row_lane] = make_uint4(words[8], words[9], words[10], words[11]);
            dst_s3[(static_cast<int64_t>(n_blk) * 16 + sg) * 32 + row_lane] = sc_pack;
        }
    }
}

extern "C" __global__ void qwen4_lm_head_quant_cold_1bit_k(
    const __nv_bfloat16* __restrict__ lm_bf16, // [V, 2048]
    const int32_t* __restrict__ cold_ids,      // [cold_rows]
    uint4* __restrict__ dst_q1,                // [cold_rows/32, 16, 32]
    __half* __restrict__ dst_rs1,              // [cold_rows]
    int cold_rows
) {
    const int r = blockIdx.x;
    if (r >= cold_rows) return;
    const int lane = threadIdx.x;
    const int32_t gid = cold_ids[r];
    const int n_blk = r >> 5;
    const int row_lane = r & 31;
    if (gid < 0) {
        if (lane == 0) {
            for (int sg = 0; sg < 16; ++sg) {
                dst_q1[(static_cast<int64_t>(n_blk) * 16 + sg) * 32 + row_lane] =
                    make_uint4(0u, 0u, 0u, 0u);
            }
            dst_rs1[r] = __float2half(0.0f);
        }
        return;
    }
    const __nv_bfloat16* row = lm_bf16 + static_cast<int64_t>(gid) * 2048;

    float sum_sq = 0.0f;
    float sum_abs = 0.0f;
    for (int sg = 0; sg < 16; ++sg) {
        uint32_t words[4];
        #pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            float v = __bfloat162float(row[(sg * 4 + g4) * 32 + lane]);
            float h = qwen4_lm1bit::had32_warp(v, lane);
            sum_sq += h * h;
            sum_abs += fabsf(h);
            words[g4] = __ballot_sync(0xffffffffu, h < 0.0f);
        }
        if (lane == 0) {
            dst_q1[(static_cast<int64_t>(n_blk) * 16 + sg) * 32 + row_lane] =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
    sum_sq = qwen4_lm1bit::warp_sum(sum_sq);
    sum_abs = qwen4_lm1bit::warp_sum(sum_abs);
    if (lane == 0) {
        const float rs = (sum_abs > 1e-12f) ? (sum_sq / sum_abs) : 0.0f;
        dst_rs1[r] = __float2half(rs);
    }
}

// ============================================================================
// Runtime Pass-1 Had-32 Pre-Rotation + Persistent 240-CTA TC Top-32 + Merge
// ============================================================================

extern "C" __global__ void qwen4_lm_head_had32_prerot_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had_h2,
    float* __restrict__ X_sc,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;
    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float v = __bfloat162float(row[g * 32 + lane]);
        float h = qwen4_lm1bit::had32_warp(v, lane);
        hv[p] = h;
        am = fmaxf(am, fabsf(h));
    }
    am = qwen4_lm1bit::warp_max(am);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        }
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float vs = hv[p] * inv;
        float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6)
qwen4_lm_head_1bit_tc_top32_m8(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total,
    float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M,
    int V_r
) {
    qwen4_lm1bit::run_1bit_tc_top32<1>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r
    );
}

extern "C" __global__ void __launch_bounds__(128, 6)
qwen4_lm_head_1bit_tc_top32_m16(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total,
    float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M,
    int V_r
) {
    qwen4_lm1bit::run_1bit_tc_top32<2>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r
    );
}

extern "C" __global__ void __launch_bounds__(128, 5)
qwen4_lm_head_1bit_tc_top32_m24(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total,
    float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M,
    int V_r
) {
    qwen4_lm1bit::run_1bit_tc_top32<3>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r
    );
}

extern "C" __global__ void __launch_bounds__(128, 4)
qwen4_lm_head_1bit_tc_top32_m32(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total,
    float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M,
    int V_r
) {
    qwen4_lm1bit::run_1bit_tc_top32<4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r
    );
}

extern "C" __global__ void qwen4_lm_head_merge_top128_k(
    const uint64_t* __restrict__ cta_top32, // [M, 240, 32]
    int32_t* __restrict__ cand_ids,         // [M, 128]
    int M
) {
    constexpr int B_PER_W = qwen4_lm1bit::CTA_GRID / 8; // 30
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * qwen4_lm1bit::CTA_GRID * 32;

    __shared__ uint64_t s_w[8][4][32];
    uint64_t r0 = cta_top32[base + (wid * B_PER_W + 0) * 32 + lane];
    uint64_t r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
    #pragma unroll 1
    for (int blk = 1; blk < B_PER_W; ++blk) {
        qwen4_lm1bit::warp_merge_top128_desc(
            r0, r1, r2, r3, cta_top32[base + (wid * B_PER_W + blk) * 32 + lane], lane
        );
    }
    s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    __syncthreads();
    if (wid < 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qwen4_lm1bit::warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 4][k][lane], lane);
        }
        s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid < 2) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qwen4_lm1bit::warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 2][k][lane], lane);
        }
        s_w[wid][0][lane] = r0; s_w[wid][1][lane] = r1; s_w[wid][2][lane] = r2; s_w[wid][3][lane] = r3;
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            qwen4_lm1bit::warp_merge_top128_desc(r0, r1, r2, r3, s_w[1][k][lane], lane);
        }
        cand_ids[m * 128 + lane]      = static_cast<int32_t>(r0 & 0xFFFFFFFFull);
        cand_ids[m * 128 + 32 + lane] = static_cast<int32_t>(r1 & 0xFFFFFFFFull);
        cand_ids[m * 128 + 64 + lane] = static_cast<int32_t>(r2 & 0xFFFFFFFFull);
        cand_ids[m * 128 + 96 + lane] = static_cast<int32_t>(r3 & 0xFFFFFFFFull);
    }
}

// ============================================================================
// Pass-2 Exact BF16 Top-128 Refinement + Bit-Exact Argmax / Gumbel Sampler
// ============================================================================

extern "C" __global__ void qwen4_lm_head_bf16_refine_k(
    const __nv_bfloat16* __restrict__ X,       // [M, 2048]
    const __nv_bfloat16* __restrict__ lm_bf16, // [V, 2048]
    const int32_t* __restrict__ cand_ids,      // [M, r_cand]
    float* __restrict__ cand_vals,             // [M, r_cand]
    int vocab_size,
    int r_cand
) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int32_t gid = cand_ids[m * r_cand + c];
    if (gid < 0 || gid >= vocab_size) {
        if (lane == 0) cand_vals[m * r_cand + c] = -CUDART_INF_F;
        return;
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * 2048);
    const uint4* w4 = reinterpret_cast<const uint4*>(lm_bf16 + static_cast<int64_t>(gid) * 2048);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        const uint4 xv = x4[idx];
        const uint4 wv = w4[idx];
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf = __bfloat1622float2(xb[k]);
            const float2 wf = __bfloat1622float2(wb[k]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    acc = qwen4_lm1bit::warp_sum(acc);
    if (lane == 0) {
        cand_vals[m * r_cand + c] = acc;
    }
}

extern "C" __global__ void qwen4_lm_head_argmax_top128_k(
    const float* __restrict__ cand_vals,  // [M, r_cand]
    const int32_t* __restrict__ cand_ids, // [M, r_cand]
    uint32_t* __restrict__ out_tokens,    // [M]
    int r_cand
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5, lane = tid & 31;

    float best_v = -CUDART_INF_F;
    uint32_t best_id = 0xFFFFFFFFu;
    if (tid < r_cand) {
        const float v = cand_vals[m * r_cand + tid];
        const int32_t id = cand_ids[m * r_cand + tid];
        if (isfinite(v) && id >= 0) {
            best_v = v;
            best_id = static_cast<uint32_t>(id);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const uint32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
        if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(ov, oid, best_v, best_id))) {
            best_v = ov;
            best_id = oid;
        }
    }
    __shared__ float s_wv[4];
    __shared__ uint32_t s_wid[4];
    if (lane == 0) {
        s_wv[wid] = best_v;
        s_wid[wid] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0];
        uint32_t bi = s_wid[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float ov = s_wv[w];
            const uint32_t oid = s_wid[w];
            if (oid != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(ov, oid, bv, bi))) {
                bv = ov;
                bi = oid;
            }
        }
        out_tokens[m] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

extern "C" __global__ void qwen4_lm_head_gumbel_top128_k(
    const float* __restrict__ cand_vals,       // [M, 128]
    const int32_t* __restrict__ cand_ids,      // [M, 128]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ positions,    // [M]
    const float* __restrict__ temperatures,    // [M]
    const uint32_t* __restrict__ top_ks,       // [M]
    const float* __restrict__ top_ps,          // [M]
    uint32_t* __restrict__ out_tokens,         // [M]
    int r_cand
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5, lane = tid & 31;

    const float temp_raw = temperatures[row];
    if (temp_raw < 0.0f) {
        if (tid == 0) out_tokens[row] = qwen4_lm1bit::SKIP_SENTINEL;
        return;
    }

    __shared__ float s_val[128];
    __shared__ uint32_t s_id[128];
    __shared__ float s_scaled[128];
    __shared__ float s_weight[128];
    __shared__ float s_wv[4];
    __shared__ uint32_t s_wid[4];
    __shared__ uint32_t s_kept;
    __shared__ unsigned long long s_pos_base;

    float v_in = -CUDART_INF_F;
    uint32_t id_in = 0xFFFFFFFFu;
    if (tid < r_cand) {
        const float v = cand_vals[row * r_cand + tid];
        const int32_t id = cand_ids[row * r_cand + tid];
        if (isfinite(v) && id >= 0) {
            v_in = v;
            id_in = static_cast<uint32_t>(id);
        }
    }

    // Mode 2: Greedy (`temp == 0` or non-finite).
    if (!(temp_raw > 0.0f) || !isfinite(temp_raw)) {
        float best_v = v_in;
        uint32_t best_id = id_in;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const uint32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
            if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(ov, oid, best_v, best_id))) {
                best_v = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            s_wv[wid] = best_v;
            s_wid[wid] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0];
            uint32_t bi = s_wid[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float ov = s_wv[w];
                const uint32_t oid = s_wid[w];
                if (oid != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(ov, oid, bv, bi))) {
                    bv = ov;
                    bi = oid;
                }
            }
            out_tokens[row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
        }
        return;
    }

    // Mode 3: Stochastic Gumbel-Max with exact top_k & top_p over sorted Top-128 exact BF16 logits.
    s_val[tid] = v_in;
    s_id[tid] = id_in;
    if (tid == 0) {
        s_pos_base = qwen4_lm1bit::gumbel_pos_base_dev(seeds[row], positions[row]);
    }
    __syncthreads();

    // 7-stage parallel bitonic sort descending by (val DESC, id ASC) over 128 items.
    for (uint32_t size = 2u; size <= 128u; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < 64) {
                const uint32_t block_lo = tid & (stride - 1u);
                const uint32_t i = ((tid - block_lo) << 1u) + block_lo;
                const uint32_t j = i + stride;
                const bool want_desc = ((i & size) == 0u);
                const float va = s_val[i];
                const uint32_t ida = s_id[i];
                const float vb = s_val[j];
                const uint32_t idb = s_id[j];
                const bool a_before_b =
                    (ida != 0xFFFFFFFFu) &&
                    (idb == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(va, ida, vb, idb));
                if (want_desc ? !a_before_b : a_before_b) {
                    s_val[i] = vb; s_val[j] = va;
                    s_id[i] = idb; s_id[j] = ida;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t top_k = top_ks[row];
    const float top_p = top_ps[row];
    const float eff_temp = fmaxf(temp_raw, 1.0e-6f);
    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    const uint32_t eff_k = (top_k > 0u && top_k < static_cast<uint32_t>(r_cand))
        ? top_k
        : static_cast<uint32_t>(r_cand);

    uint32_t kept = eff_k;
    if (has_top_p) {
        const float max_sc = __fdiv_rn(s_val[0], eff_temp);
        if (tid < eff_k && s_id[tid] != 0xFFFFFFFFu) {
            const float sc = __fdiv_rn(s_val[tid], eff_temp);
            s_scaled[tid] = sc;
            s_weight[tid] = expf(sc - max_sc);
        } else {
            s_scaled[tid] = -CUDART_INF_F;
            s_weight[tid] = 0.0f;
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) sum += s_weight[i];
            uint32_t k_out = eff_k;
            if (sum > 0.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += __fdiv_rn(s_weight[i], sum);
                    if (cum >= top_p) {
                        k_out = i + 1u;
                        break;
                    }
                }
            }
            s_kept = k_out;
        }
        __syncthreads();
        kept = s_kept;
    } else {
        if (tid < eff_k && s_id[tid] != 0xFFFFFFFFu) {
            s_scaled[tid] = __fdiv_rn(s_val[tid], eff_temp);
        } else {
            s_scaled[tid] = -CUDART_INF_F;
        }
        __syncthreads();
    }

    float best_score = -CUDART_INF_F;
    uint32_t best_id = 0xFFFFFFFFu;
    if (static_cast<uint32_t>(tid) < kept && s_id[tid] != 0xFFFFFFFFu) {
        const uint32_t gid = s_id[tid];
        best_score = s_scaled[tid] + qwen4_lm1bit::gumbel_from_base_f32_dev(s_pos_base, gid);
        best_id = gid;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float os = __shfl_down_sync(0xffffffffu, best_score, off);
        const uint32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
        if (oid != 0xFFFFFFFFu && (best_id == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(os, oid, best_score, best_id))) {
            best_score = os;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_wv[wid] = best_score;
        s_wid[wid] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bs = s_wv[0];
        uint32_t bi = s_wid[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float os = s_wv[w];
            const uint32_t oid = s_wid[w];
            if (oid != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || qwen4_lm1bit::cand_before(os, oid, bs, bi))) {
                bs = os;
                bi = oid;
            }
        }
        out_tokens[row] = (bi == 0xFFFFFFFFu) ? (s_id[0] == 0xFFFFFFFFu ? 0u : s_id[0]) : bi;
    }
}
