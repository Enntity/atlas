// SPDX-License-Identifier: AGPL-3.0-only
//
// 4-CTA cluster-fused MXFP8 mHC prefill collapse for Qwen4-35B-A3B
// (H=2048, hc=4, rank=256), adapted from Flux Engine's `hc_bm64_mxfp8.cuh`
// (AGPL-3.0-only).
//
// Fuses the entire per-site mHC prefill chain into ONE 4-CTA cluster launch
// (`grid = (4, ceil(T/64), 1)`, `block = (512, 1, 1)`, `smem = 75,776 B`):
//   1. Optional `hc_post` (`hyper' = hyper + block_out * inj_in`, BF16 highway)
//   2. Stream RMSNorm + in-register MXFP8 quantization (no `normed` DRAM roundtrip)
//   3. Phase 1 MXFP8 TC GEMM: `hyper' @ folded_{down,inject}` -> DSMEM cluster
//      reduce -> `low = silu(down / 4)` quantized to MXFP8 in SMEM + `inj_out`
//   4. Phase 2 MXFP8 TC GEMM: `low @ up` -> `sigmoid * normed` -> `y_out` BF16
//      (+ optional cuBLASLt-swizzled MXFP8 `y_q`/`y_sf` epilogue).
//
// Also provides two load-time weight preparation kernels (run once per site):
//   - `hc_prep_folded_mxfp8_bf16`: folds `(1 + norm_w)` into `down_w` + `inject_w`
//     and quantizes to MXFP8 `[4][260][2048]` + scales `[4][64][288]`.
//   - `hc_prep_up_mxfp8_bf16`: quantizes pre-transpose `up_w` `[8192, 256]` into
//     Phase-2 pre-swizzled MXFP8 `[64][2][128][128]` + scales `[64][2][128][8]`.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "../../common/mxfp8_act_quant.cuh"

namespace hc_cl_mx {

constexpr int kHidden = 2048;
constexpr int kStreams = 4;
constexpr int kWidth = kHidden * kStreams;  // 8192
constexpr int kRank = 256;
constexpr int kNTotal = kRank + kStreams;   // 260
constexpr int kBM = 64;
constexpr int kBK = 32;
constexpr int kSteps = kHidden / kBK;       // 64
constexpr int kThreads = 512;
constexpr int kProducers = 256;
constexpr int kFrags = ((kNTotal + 31) / 32) * 2;  // 18
constexpr int kNPad = 2 * kFrags * 8;              // 288
constexpr int kSlots = 16;
constexpr int kStagesB = 3;
constexpr int kRowsPerRank = kBM / kStreams;       // 16

constexpr int kRankHalf = kRank / 2;        // 128
constexpr int kRankGroups4 = kRank / 16;    // 16
constexpr int kRankGroups8 = kRank / 32;    // 8
constexpr int kBlocksK = kHidden / 32;      // 64
constexpr int kBH2 = 32;
constexpr int kBN2 = kStreams * kBH2;       // 128
constexpr int kHTiles = kHidden / kBH2;     // 64
constexpr int kHTilesPerGroup = kHTiles / 8;  // 8

constexpr size_t kFoldedScaleOff = (size_t)kStreams * kNTotal * kHidden;  // 2,129,920 B
constexpr size_t kUpStageBytes = (size_t)kBN2 * kRankHalf;                // 16,384 B
constexpr size_t kUpStageScaleBytes = (size_t)kBN2 * 8;                   // 1,024 B
constexpr size_t kUpScaleOff = (size_t)kHTiles * 2u * kUpStageBytes;      // 2,097,152 B

// Phase 1 SMEM layout (total 65,472 B <= 66,560 B kSmemQ)
constexpr int kBK1 = 64;
constexpr int kSteps1 = kHidden / kBK1;     // 32
constexpr int kOffB1 = 0;
constexpr int kSubB1 = kNPad * 32;          // 9,216 B
constexpr int kStageB1 = 2 * kSubB1;        // 18,432 B
constexpr int kSizeB1 = kStagesB * kStageB1;  // 55,296 B
constexpr int kOffSB1 = kOffB1 + kSizeB1;   // 55,296 B
constexpr int kStageSB1 = 2 * kNPad;        // 576 B (36 x 16B)
constexpr int kSizeSB1 = kStagesB * kStageSB1;  // 1,728 B
constexpr int kOffA1 = kOffSB1 + kSizeSB1;  // 57,024 B
constexpr int kSubA1 = kBM * 32;            // 2,048 B
constexpr int kStageA1 = 2 * kSubA1;        // 4,096 B
constexpr int kSizeA1 = 2 * kStageA1;       // 8,192 B
constexpr int kOffSA1 = kOffA1 + kSizeA1;   // 65,216 B
constexpr int kStageSA1 = 2 * kBM;          // 128 B
constexpr int kSizeSA1 = 2 * kStageSA1;     // 256 B
constexpr int kSmemQ = kBM * kNTotal * 4;   // 66,560 B
static_assert(kOffSA1 + kSizeSA1 <= kSmemQ, "Phase 1 ring fits in sQ");

// Phase 1 DSMEM handoff [66,560 .. 75,008)
constexpr int kOffDownOwn = kSmemQ;                           // 66,560 B (16*256*2 = 8,192 B)
constexpr int kOffDownFp8 = kOffDownOwn;                      // 66,560 B (16*256 = 4,096 B)
constexpr int kOffDownSc8 = kOffDownFp8 + kRowsPerRank * kRank;  // 70,656 B (16*12 = 192 B)
constexpr int kOffRstd = kOffDownOwn + kRowsPerRank * kRank * 2;  // 74,752 B (64*4 = 256 B)

// Phase 2 SMEM layout [0 .. 73,472)
constexpr int kOffA2 = 0;                                     // [8][64][32] = 16,384 B
constexpr int kSizeA2 = kRankGroups8 * kBM * 32;
constexpr int kOffSA2 = kOffA2 + kSizeA2;                     // [64][12] = 768 B
constexpr int kSizeSA2 = kBM * 12;
constexpr int kOffRstd2 = kOffSA2 + kSizeSA2;                 // [64][4] f32 = 1,024 B
constexpr int kSizeRstd2 = kBM * kStreams * 4;
constexpr int kOffB2 = kOffRstd2 + kSizeRstd2;                // [2][128][128] = 32,768 B
constexpr int kStageB2 = kBN2 * kRankHalf;                    // 16,384 B
constexpr int kSizeB2 = 2 * kStageB2;
constexpr int kOffSB2 = kOffB2 + kSizeB2;                     // [2][128][8] = 2,048 B
constexpr int kStageSB2 = kBN2 * 8;                           // 1,024 B
constexpr int kSizeSB2 = 2 * kStageSB2;
constexpr int kOffH2 = kOffSB2 + kSizeSB2;                    // 16,384 B
constexpr int kSizeH2 = kBM * kStreams * kBH2 * 2;
constexpr int kOffO2 = kOffH2 + kSizeH2;                      // 4,096 B
constexpr int kSizeO2 = kBM * kBH2 * 2;
constexpr int kSmemBytes = 75776;                             // >= max(75,008, 73,472)
static_assert(kOffRstd2 + kSizeRstd2 <= kOffDownFp8, "Phase 2 DSMEM dst disjoint from Phase 1");
static_assert(kOffO2 + kSizeO2 <= kSmemBytes, "Phase 2 SMEM fits");
static_assert(kOffRstd + kBM * 4 <= kSmemBytes, "Phase 1 SMEM fits");

constexpr int kMixedPinWindow = 2048;

union Vec8 {
    uint4 raw;
    __nv_bfloat16 h[8];
};

__device__ __forceinline__ uint64_t policy_evict_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t policy_evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_prev() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void pipe_barrier() { asm volatile("bar.sync 1, 512;\n" ::: "memory"); }

__device__ __forceinline__ void cp16_hint_u32(unsigned int dst, const void* src, bool pred, uint64_t pol) {
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "l"(pol));
}

__device__ __forceinline__ uint4 load_row16_l2(const __nv_bfloat16* p) {
    uint4 v;
    asm volatile("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_row16_stream(const __nv_bfloat16* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void store_row16_stream(void* p, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

__device__ __forceinline__ void store_row8_hint(void* g, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                 :: "l"(g), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

__device__ __forceinline__ unsigned int ld_su32(unsigned int addr) {
    unsigned int v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ unsigned int ld_su8(unsigned int addr) {
    unsigned int v;
    asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ void st_sv2(unsigned int addr, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(addr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_sv4(unsigned int addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ unsigned int swz_h2(int row, int st, int piece) {
    return static_cast<unsigned int>(row * 256 + (((st * 4 + piece) ^ (row & 7)) << 4));
}

__device__ __forceinline__ unsigned int swz_o2(int row, int piece) {
    return static_cast<unsigned int>(row * 64 + ((piece ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ float hc_div_approx(float a, float b) {
    float q;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
    return q;
}

__device__ __forceinline__ float hc_fast_rcp_rn_1p_exp(float x) {
    float y;
    asm("{\n\t"
        ".reg .f32 z, t, den;\n\t"
        "mul.rn.ftz.f32 z, %1, 0fbfb8aa3b;\n\t"
        "ex2.approx.ftz.f32 t, z;\n\t"
        "add.rn.ftz.f32 den, t, 0f3f800000;\n\t"
        "rcp.approx.ftz.f32 %0, den;\n\t"
        "}"
        : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float hc_fast_div_rn_1p_exp(float x) {
    float q;
    asm("{\n\t"
        ".reg .f32 z, t, den;\n\t"
        "mul.rn.ftz.f32 z, %1, 0fbfb8aa3b;\n\t"
        "ex2.approx.ftz.f32 t, z;\n\t"
        "add.rn.ftz.f32 den, t, 0f3f800000;\n\t"
        "div.approx.ftz.f32 %0, %1, den;\n\t"
        "}"
        : "=f"(q) : "f"(x));
    return q;
}

__device__ __forceinline__ float hc_fast_sigmoid_tanh(float x_half) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x_half));
    return __fmaf_rn(0.5f, t, 0.5f);
}

__device__ __forceinline__ unsigned int pack_e4m3x4_f32(float a, float b, float c, float d) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}

__device__ __forceinline__ void mxfp8_quant_quad(
    const float (&fv)[8], uint2& q_out, unsigned char& s_out) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, mx_abs_clamped(fv[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    unsigned int qq0 = 0u, qq1 = 0u, ss = 127u;
    if (amax > 0.0f) {
        const unsigned int bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
        const int k = (bits <= 0x00800000u)
                          ? -127
                          : ((bits >= 0x7f000000u)
                                 ? 127
                                 : (static_cast<int>((bits + 0x007fffffu) >> 23) - 127));
        const float inv = __int_as_float((127 - k) << 23);
        qq0 = pack_e4m3x4_f32(fv[0] * inv, fv[1] * inv, fv[2] * inv, fv[3] * inv);
        qq1 = pack_e4m3x4_f32(fv[4] * inv, fv[5] * inv, fv[6] * inv, fv[7] * inv);
        ss = static_cast<unsigned int>(k + 127);
    }
    q_out = make_uint2(qq0, qq1);
    s_out = static_cast<unsigned char>(ss);
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float (&d)[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ __nv_bfloat162 mix_pair_gated(
    const float (&gate)[kStreams][4], int half,
    const __nv_bfloat162 (&h2)[kStreams], const float (&r)[kStreams],
    const float (&w1)[kStreams][2]) {
    float pair[2][2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        pair[p][0] = 0.0f;
        pair[p][1] = 0.0f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int st = 2 * p + q;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float g = gate[st][half * 2 + e];
                const float x = __bfloat162float(e == 0 ? h2[st].x : h2[st].y) * r[st] * w1[st][e];
                pair[p][e] += g * __bfloat162float(__float2bfloat16(x));
            }
        }
    }
    __nv_bfloat162 out;
    out.x = __float2bfloat16((pair[0][0] + pair[1][0]) * 0.25f);
    out.y = __float2bfloat16((pair[0][1] + pair[1][1]) * 0.25f);
    return out;
}

template <bool kHasCore>
__device__ __forceinline__ float produce_rows_bm64_mxfp8(
    unsigned char* smem,
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    const float* inj_in,
    int s, int t0, unsigned int num_tokens, float eps) {
    const unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    const int pr = threadIdx.x >> 2;
    const int pv = threadIdx.x & 3;
    const int ptoken = t0 + pr;
    const bool prow = ptoken < (int)num_tokens;
    const size_t row_idx = prow ? (size_t)ptoken : 0;
    __nv_bfloat16* hrow = hyper + row_idx * kWidth + s * kHidden + pv * 8;
    const __nv_bfloat16* crow = kHasCore ? (core + row_idx * kHidden + pv * 8) : nullptr;
    const float scale = (kHasCore && prow) ? inj_in[row_idx * (size_t)kStreams + (size_t)s] : 0.0f;
    const uint64_t pol_ef = policy_evict_first();
    const uint64_t pol_el = policy_evict_last();

    const unsigned int swz_ch = static_cast<unsigned int>((pv >> 1) ^ ((pr >> 2) & 1));
    const unsigned int sa_row_off =
        sbase + kOffA1 + static_cast<unsigned int>(pr * 32) + (swz_ch << 4) + static_cast<unsigned int>((pv & 1) << 3);
    unsigned char* const ssa_base = smem + kOffSA1 + pr;

    float sums[kSlots];
#pragma unroll
    for (int j = 0; j < kSlots; ++j) sums[j] = 0.0f;
    Vec8 rh[4], rc[4];
    const uint4 zero = make_uint4(0, 0, 0, 0);

    auto load_stage = [&](int q, int stg) {
        if constexpr (kHasCore) {
            rh[stg].raw = prow ? load_row16_l2(hrow + q * kBK) : zero;
            rc[stg].raw = prow ? load_row16_stream(crow + q * kBK, pol_ef) : zero;
        } else {
            rh[stg].raw = prow ? load_row16_stream(hrow + q * kBK, pol_el) : zero;
        }
    };

    auto produce_sub = [&](int q, int slot, int buf, int sub, int stg) {
        Vec8 out;
        if constexpr (kHasCore) {
            const __nv_bfloat162* rc_p = reinterpret_cast<const __nv_bfloat162*>(&rc[stg]);
            const __nv_bfloat162* rh_p = reinterpret_cast<const __nv_bfloat162*>(&rh[stg]);
            __nv_bfloat162* out_p = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a = __bfloat1622float2(rc_p[j]);
                const float2 h = __bfloat1622float2(rh_p[j]);
                out_p[j] = __floats2bfloat162_rn(h.x + a.x * scale, h.y + a.y * scale);
            }
            if (prow) store_row16_stream(hrow + q * kBK, out.raw, pol_el);
        } else {
            out = rh[stg];
        }
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&out);
        float fv[8];
        float acc = sums[slot];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            fv[2 * j] = f.x;
            fv[2 * j + 1] = f.y;
            acc += f.x * f.x + f.y * f.y;
        }
        sums[slot] = acc;

        uint2 q_out;
        unsigned char s_out;
        mxfp8_quant_quad(fv, q_out, s_out);
        st_sv2(sa_row_off + static_cast<unsigned int>(buf * kStageA1 + sub * kSubA1), q_out);
        if (pv == 0) ssa_base[buf * kStageSA1 + sub * kBM] = s_out;
    };

    load_stage(0, 0);
    load_stage(1, 1);
    load_stage(2, 2);
    load_stage(3, 3);
    produce_sub(0, 0, 0, 0, 0);
    produce_sub(1, 1, 0, 1, 1);
    load_stage(4, 0);
    load_stage(5, 1);
    for (int step0 = 0; step0 < kSteps1; step0 += 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int step = step0 + u;
            pipe_barrier();
            if (step + 1 < kSteps1) {
                const int next_q0 = 2 * (step + 1);
                const int next_buf = (u + 1) & 1;
                const int stg0 = next_buf * 2;
                const int slot0 = (2 * (u + 1)) & (kSlots - 1);
                produce_sub(next_q0, slot0, next_buf, 0, stg0);
                produce_sub(next_q0 + 1, slot0 + 1, next_buf, 1, stg0 + 1);
                if (next_q0 + 4 < kSteps) {
                    load_stage(next_q0 + 4, stg0);
                    load_stage(next_q0 + 5, stg0 + 1);
                }
            }
        }
    }
    float half[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float* v = sums + 8 * g;
        const float x0 = v[0] + v[4], x1 = v[1] + v[5], x2 = v[2] + v[6], x3 = v[3] + v[7];
        const float y0 = x0 + x2, y1 = x1 + x3;
        float wsum = y0 + y1;
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        half[g] = wsum;
    }
    return rsqrtf(hc_div_approx(half[0] + half[1], (float)kHidden) + eps);
}

__device__ __forceinline__ void multiply_rows_mxfp8_u32(
    unsigned char* smem,
    const unsigned char* __restrict__ folded_mxfp8,
    int s,
    float (&acc)[kFrags][4]) {
    unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sbase));
    const int mt = threadIdx.x - kProducers;
    const int mw = mt >> 5;
    const int lane = mt & 31;
    const int wm = mw >> 1;
    const int wn = mw & 1;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int fr0 = wm * 16 + group_id;
    const int fr1 = fr0 + 8;
    const unsigned int a_c0 = static_cast<unsigned int>((((fr0 >> 2) & 1) << 4) + tid4 * 4);
    const unsigned int a_c1 = a_c0 ^ 16u;

    const int n0 = mt >> 1;
    const int ch = mt & 1;
    const unsigned char* const fq_base =
        folded_mxfp8 + (static_cast<size_t>(s) * kNTotal + static_cast<size_t>(n0)) * kHidden + ch * 16;
    const unsigned char* const fs_base =
        folded_mxfp8 + kFoldedScaleOff + static_cast<size_t>(s) * kBlocksK * kNPad;
    const unsigned int sb_swz0 = static_cast<unsigned int>((ch ^ ((n0 >> 2) & 1)) << 4);
    const unsigned int sb_dst0 = sbase + kOffB1 + static_cast<unsigned int>(n0 * 32) + sb_swz0;
    const bool pad2 = (n0 + 256) < kNPad;
    const bool ok2 = (n0 + 256) < kNTotal;

    const uint64_t pol_el = policy_evict_last();
    auto load_b = [&](int step, int bslot) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int q = 2 * step + sub;
            const unsigned char* src = fq_base + q * 32;
            unsigned int dst = sb_dst0 + static_cast<unsigned int>(bslot * kStageB1 + sub * kSubB1);
            cp16_hint_u32(dst, src, true, pol_el);
            dst += static_cast<unsigned int>(128 * 32);
            src += static_cast<size_t>(128) * kHidden;
            cp16_hint_u32(dst, src, true, pol_el);
            if (pad2) {
                dst += static_cast<unsigned int>(128 * 32);
                src += static_cast<size_t>(128) * kHidden;
                cp16_hint_u32(dst, ok2 ? src : fq_base, ok2, pol_el);
            }
        }
        if (mt < (kStageSB1 / 16)) {
            cp16_hint_u32(
                sbase + kOffSB1 + static_cast<unsigned int>(bslot * kStageSB1 + mt * 16),
                fs_base + static_cast<size_t>(2 * step) * kNPad + mt * 16,
                true, pol_el);
        }
        cp_async_commit();
    };

#pragma unroll
    for (int f = 0; f < kFrags; ++f)
#pragma unroll
        for (int x = 0; x < 4; ++x) acc[f][x] = 0.0f;

    load_b(0, 0);
    load_b(1, 1);

    auto step_mma = [&](int step, int buf, int bslot, int next_bslot) {
        cp_async_wait_prev();
        pipe_barrier();
        if (step + 2 < kSteps1) {
            load_b(step + 2, next_bslot);
        } else {
            cp_async_commit();
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const unsigned int sa_buf =
                sbase + kOffA1 + static_cast<unsigned int>(buf * kStageA1 + sub * kSubA1);
            const unsigned int ssa_buf =
                sbase + kOffSA1 + static_cast<unsigned int>(buf * kStageSA1 + sub * kBM);
            const unsigned int sb_buf =
                sbase + kOffB1 + static_cast<unsigned int>(bslot * kStageB1 + sub * kSubB1);
            const unsigned int ssb_buf =
                sbase + kOffSB1 + static_cast<unsigned int>(bslot * kStageSB1 + sub * kNPad);

            const unsigned int a0 = ld_su32(sa_buf + static_cast<unsigned int>(fr0 * 32) + a_c0);
            const unsigned int a1 = ld_su32(sa_buf + static_cast<unsigned int>(fr1 * 32) + a_c0);
            const unsigned int a2 = ld_su32(sa_buf + static_cast<unsigned int>(fr0 * 32) + a_c1);
            const unsigned int a3 = ld_su32(sa_buf + static_cast<unsigned int>(fr1 * 32) + a_c1);
            const unsigned int sfa = ld_su8(ssa_buf + static_cast<unsigned int>(fr0 + 8 * (lane & 1)));
#pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                const int nc = wn * (kFrags * 8) + f * 8 + group_id;
                const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                const unsigned int b_c1 = b_c0 ^ 16u;
                const unsigned int b0 = ld_su32(sb_buf + static_cast<unsigned int>(nc * 32) + b_c0);
                const unsigned int b1 = ld_su32(sb_buf + static_cast<unsigned int>(nc * 32) + b_c1);
                const unsigned int sfb = ld_su8(ssb_buf + static_cast<unsigned int>(nc));
                mma_mxfp8_m16n8k32(acc[f], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
    };

    for (int step0 = 0; step0 < 30; step0 += 6) {
#pragma unroll
        for (int u = 0; u < 6; ++u) {
            step_mma(step0 + u, u & 1, u % kStagesB, (u + 2) % kStagesB);
        }
    }
    step_mma(30, 0, 0, 2);
    step_mma(31, 1, 1, 0);
}

template <bool kHasCore, bool kEmitMx>
__device__ __forceinline__ void cluster_bm64_mxfp8_body(
    unsigned char* smem,
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    const float* inj_in,
    float* inj_out,
    const unsigned char* __restrict__ folded_mxfp8,
    const unsigned char* __restrict__ up_mxfp8,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_out,
    unsigned char* __restrict__ y_q,
    unsigned char* __restrict__ y_sf,
    unsigned int num_tokens,
    float eps,
    unsigned int sf_inner_pad) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int t0_tile = static_cast<int>(blockIdx.y) * kBM;
    const unsigned char* const up_q = up_mxfp8;
    const unsigned char* const up_s = up_mxfp8 + kUpScaleOff;

    // ---- Phase 1: Optional hc_post + rstd + MXFP8 folded GEMM + in-place MXFP8 down quant ----
    {
        const int tid = threadIdx.x;
        float* srstd = reinterpret_cast<float*>(smem + kOffRstd);
        float p1_acc[kFrags][4];
        if (tid < kProducers) {
            const float r = produce_rows_bm64_mxfp8<kHasCore>(
                smem, hyper, core, inj_in, blockIdx.x, t0_tile, num_tokens, eps);
            if ((tid & 3) == 0) srstd[tid >> 2] = r;
        } else {
            multiply_rows_mxfp8_u32(smem, folded_mxfp8, blockIdx.x, p1_acc);
        }
        __syncthreads();

        float* __restrict__ sq = reinterpret_cast<float*>(smem);
        if (tid >= kProducers) {
            const int mt = tid - kProducers;
            const int lane = mt & 31;
            const int wm = (mt >> 5) >> 1;
            const int wn = (mt >> 5) & 1;
            const int row0 = wm * 16 + (lane >> 2);
            const int row1 = row0 + 8;
            const float rs0 = srstd[row0];
            const float rs1 = srstd[row1];
#pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                const int n = wn * (kFrags * 8) + f * 8 + 2 * (lane & 3);
                if (n >= kNTotal) continue;
                *reinterpret_cast<float2*>(&sq[row0 * kNTotal + n]) =
                    make_float2(rs0 * p1_acc[f][0], rs0 * p1_acc[f][1]);
                *reinterpret_cast<float2*>(&sq[row1 * kNTotal + n]) =
                    make_float2(rs1 * p1_acc[f][2], rs1 * p1_acc[f][3]);
            }
        }
        cluster.sync();

        const int s = blockIdx.x;
        const int t0 = t0_tile;
        const float2* const sq2 = reinterpret_cast<const float2*>(sq);
        const float2* const rq1 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 1) & 3));
        const float2* const rq2 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 2) & 3));
        const float2* const rq3 = reinterpret_cast<const float2*>(cluster.map_shared_rank(sq, (s + 3) & 3));
        __nv_bfloat16* const sdown_own = reinterpret_cast<__nv_bfloat16*>(smem + kOffDownOwn);
        constexpr int kPairsPerRow = kNTotal / 2;
        constexpr int kPairsPerRank = kRowsPerRank * kPairsPerRow;
        for (int idx = tid; idx < kPairsPerRank; idx += kThreads) {
            const int r_local = idx / kPairsPerRow;
            const int p = idx - r_local * kPairsPerRow;
            const int row = s * kRowsPerRank + r_local;
            const int t = t0 + row;
            const unsigned int n = (unsigned int)(2 * p);
            const int q_pair_idx = row * kPairsPerRow + p;
            const float2 vs = sq2[q_pair_idx], v1 = rq1[q_pair_idx], v2 = rq2[q_pair_idx], v3 = rq3[q_pair_idx];
            float2 q0, q1, q2, q3;
            if (s == 0) {
                q0 = vs; q1 = v1; q2 = v2; q3 = v3;
            } else if (s == 1) {
                q0 = v3; q1 = vs; q2 = v1; q3 = v2;
            } else if (s == 2) {
                q0 = v2; q1 = v3; q2 = vs; q3 = v1;
            } else {
                q0 = v1; q1 = v2; q2 = v3; q3 = vs;
            }
            const float sum0 = (((0.0f + q0.x) + q1.x) + q2.x) + q3.x;
            const float sum1 = (((0.0f + q0.y) + q1.y) + q2.y) + q3.y;
            if (n < (unsigned int)kRank) {
                const float x0 = sum0 * 0.25f;
                const float x1 = sum1 * 0.25f;
                const __nv_bfloat162 dval =
                    __floats2bfloat162_rn(hc_fast_div_rn_1p_exp(x0), hc_fast_div_rn_1p_exp(x1));
                *reinterpret_cast<__nv_bfloat162*>(&sdown_own[r_local * kRank + n]) =
                    (t < (int)num_tokens) ? dval : __floats2bfloat162_rn(0.0f, 0.0f);
            } else if (inj_out != nullptr && t < (int)num_tokens) {
                const float x0 = sum0 * 0.25f;
                const float x1 = sum1 * 0.25f;
                float* idst = inj_out + (size_t)t * (size_t)kStreams + (size_t)(n - (unsigned int)kRank);
                idst[0] = 2.0f * hc_fast_rcp_rn_1p_exp(x0);
                idst[1] = 2.0f * hc_fast_rcp_rn_1p_exp(x1);
            }
        }
        __syncthreads();

        // 16 warps quantize 16 owned `down` rows in-place -> MXFP8.
        {
            const int r_local = tid >> 5;
            const int lane = tid & 31;
            float fv[16];
            float amax16 = 0.0f;
            if (lane < kRankGroups4) {
                const __nv_bfloat162* src =
                    reinterpret_cast<const __nv_bfloat162*>(sdown_own + r_local * kRank + lane * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f = __bfloat1622float2(src[j]);
                    fv[2 * j] = f.x;
                    fv[2 * j + 1] = f.y;
                    amax16 = fmaxf(amax16, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            const float amax32 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
            uint4 q16 = make_uint4(0u, 0u, 0u, 0u);
            unsigned char ss = 127u;
            if (lane < kRankGroups4 && amax32 > 0.0f) {
                const unsigned int bits = __float_as_uint(__fmul_rn(amax32, 1.0f / 448.0f));
                const int k = (bits <= 0x00800000u)
                                  ? -127
                                  : ((bits >= 0x7f000000u)
                                         ? 127
                                         : (static_cast<int>((bits + 0x007fffffu) >> 23) - 127));
                const float inv = __int_as_float((127 - k) << 23);
                q16.x = pack_e4m3x4_f32(fv[0] * inv, fv[1] * inv, fv[2] * inv, fv[3] * inv);
                q16.y = pack_e4m3x4_f32(fv[4] * inv, fv[5] * inv, fv[6] * inv, fv[7] * inv);
                q16.z = pack_e4m3x4_f32(fv[8] * inv, fv[9] * inv, fv[10] * inv, fv[11] * inv);
                q16.w = pack_e4m3x4_f32(fv[12] * inv, fv[13] * inv, fv[14] * inv, fv[15] * inv);
                ss = static_cast<unsigned char>(k + 127);
            }
            __syncthreads();
            if (lane < kRankGroups4) {
                reinterpret_cast<uint4*>(smem + kOffDownFp8)[r_local * kRankGroups4 + lane] = q16;
                if ((lane & 1) == 0) {
                    (smem + kOffDownSc8)[r_local * 12 + (lane >> 1)] = ss;
                }
            }
        }
        asm volatile("fence.proxy.async.global;\n\tfence.acq_rel.cluster;\n" ::: "memory");
        cluster.sync();
    }

    // ---- Phase 2 Setup: DSMEM copy MXFP8 A -> swizzled [8][64][32] + sSA2 + sRstd2 ----
    const int s = blockIdx.x;
    const int t0 = t0_tile;
    int tid;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(tid));
    unsigned int sbase = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(sbase));
    {
        const uint4* fp0 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 0));
        const uint4* fp1 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 1));
        const uint4* fp2 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 2));
        const uint4* fp3 = reinterpret_cast<const uint4*>(cluster.map_shared_rank(smem + kOffDownFp8, 3));
        for (int idx = tid; idx < kBM * kRankGroups4; idx += kThreads) {
            const int row = idx / kRankGroups4;
            const int rem = idx - row * kRankGroups4;
            const int kb = rem >> 1;
            const int ch = rem & 1;
            const int sr = row >> 4;
            const int rl = row & 15;
            const uint4* src = (sr == 0) ? fp0 : ((sr == 1) ? fp1 : ((sr == 2) ? fp2 : fp3));
            const uint4 v = src[rl * kRankGroups4 + rem];
            const unsigned int dst = sbase + kOffA2 +
                                     static_cast<unsigned int>(kb * (kBM * 32) + row * 32) +
                                     static_cast<unsigned int>((ch ^ ((row >> 2) & 1)) << 4);
            st_sv4(dst, v);
        }
        if (tid < kBM * 3) {
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 0));
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 1));
            const uint32_t* sc2 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 2));
            const uint32_t* sc3 = reinterpret_cast<const uint32_t*>(cluster.map_shared_rank(smem + kOffDownSc8, 3));
            const int row = tid / 3;
            const int c = tid - row * 3;
            const int sr = row >> 4;
            const int rl = row & 15;
            const uint32_t* src = (sr == 0) ? sc0 : ((sr == 1) ? sc1 : ((sr == 2) ? sc2 : sc3));
            reinterpret_cast<uint32_t*>(smem + kOffSA2)[tid] = src[rl * 3 + c];
        }
        if (tid < kBM * kStreams) {
            const float* rs0 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 0));
            const float* rs1 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 1));
            const float* rs2 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 2));
            const float* rs3 = reinterpret_cast<const float*>(cluster.map_shared_rank(smem + kOffRstd, 3));
            const int rrow = tid >> 2;
            const int rst = tid & 3;
            const float* src = (rst == 0) ? rs0 : ((rst == 1) ? rs1 : ((rst == 2) ? rs2 : rs3));
            reinterpret_cast<float*>(smem + kOffRstd2)[rrow * kStreams + rst] = src[rrow];
        }
    }
    cluster.sync();

    // ---- Phase 2: 16 strided H-tiles/rank with 2-stage double-buffered MXFP8 TC ----
    const uint64_t pol_el_up = policy_evict_last();
    auto cp_async_up_half = [&](int ht, int kh, int slot) {
        const size_t slice = static_cast<size_t>(ht) * 2u + static_cast<size_t>(kh);
        const uint8_t* const q_src = up_q + slice * static_cast<size_t>(kStageB2);
        const uint8_t* const s_src = up_s + slice * static_cast<size_t>(kStageSB2);
        const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(slot * kStageB2);
        const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(slot * kStageSB2);
        cp16_hint_u32(
            sb_slot + static_cast<unsigned int>(tid * 16), q_src + static_cast<size_t>(tid) * 16u, true, pol_el_up);
        cp16_hint_u32(
            sb_slot + static_cast<unsigned int>((tid + kThreads) * 16),
            q_src + static_cast<size_t>(tid + kThreads) * 16u, true, pol_el_up);
        if (tid < 64) {
            cp16_hint_u32(
                ssb_slot + static_cast<unsigned int>(tid * 16),
                s_src + static_cast<size_t>(tid) * 16u, true, pol_el_up);
        }
        cp_async_commit();
    };

    cp_async_up_half(s, 0, 0);
    asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n" ::: "memory");

    int cur_slot = 0;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const int warp_id = s + 4 * g;
#pragma unroll 1
        for (int ti = 0; ti < kHTilesPerGroup; ++ti) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp >> 2;
            const int wh = warp & 3;
            const int group_id = lane >> 2;
            const int tid4 = lane & 3;
            const int fr0 = wm * 16 + group_id;
            const int fr1 = fr0 + 8;
            const int m_sfa = fr0 + 8 * (lane & 1);
            const unsigned int a_c0 = static_cast<unsigned int>((((fr0 >> 2) & 1) << 4) + tid4 * 4);
            const unsigned int a_c1 = a_c0 ^ 16u;
            const int ht = warp_id + 8 * ti;
            const int h0 = ht * kBH2;
            const bool full_tile = ((unsigned int)(t0 + kBM) <= num_tokens);
            const uint64_t pol_ef = policy_evict_first();

            bool has_next_ht = false;
            int next_ht = ht;
            if (ti + 1 < kHTilesPerGroup) {
                has_next_ht = true;
                next_ht = warp_id + 8 * (ti + 1);
            } else if (g == 0) {
                has_next_ht = true;
                next_ht = s + 4;
            }

            float acc[kStreams][4];
#pragma unroll
            for (int st = 0; st < kStreams; ++st)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[st][e] = 0.0f;

            // Step 1 (kh = 0): prefetch up(ht, kh=1) and hyper sH(ht)
            cp_async_up_half(ht, 1, cur_slot ^ 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + j * kThreads;
                const int piece = idx & 3;
                const int st = (idx >> 2) & 3;
                const int row = idx >> 4;
                const int t = t0 + row;
                const bool ok = full_tile || (t < (int)num_tokens);
                const unsigned int dst = sbase + kOffH2 + swz_h2(row, st, piece);
                const __nv_bfloat16* src =
                    hyper + (size_t)(ok ? t : 0) * kWidth + st * kHidden + h0 + piece * 8;
                cp16_hint_u32(dst, src, ok, pol_ef);
            }
            cp_async_commit();

            {
                const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(cur_slot * kStageB2);
                const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(cur_slot * kStageSB2);
#pragma unroll
                for (int kb_local = 0; kb_local < (kRankGroups8 / 2); ++kb_local) {
                    const int kb = kb_local;
                    const unsigned int sa_kb = sbase + kOffA2 + static_cast<unsigned int>(kb * (kBM * 32));
                    const unsigned int a0 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c0);
                    const unsigned int a1 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c0);
                    const unsigned int a2 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c1);
                    const unsigned int a3 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c1);
                    const unsigned int sfa = ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(m_sfa * 12 + kb));
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const int nc = st * 32 + wh * 8 + group_id;
                        const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                        const unsigned int b_c1 = b_c0 ^ 16u;
                        const unsigned int b_base = sb_slot + static_cast<unsigned int>(nc * kRankHalf + kb_local * 32);
                        const unsigned int b0 = ld_su32(b_base + b_c0);
                        const unsigned int b1 = ld_su32(b_base + b_c1);
                        const unsigned int sfb = ld_su8(ssb_slot + static_cast<unsigned int>(nc * 8 + kb_local));
                        mma_mxfp8_m16n8k32(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            asm volatile("cp.async.wait_group 1;\n\tbar.sync 0;\n" ::: "memory");
            cur_slot ^= 1;

            if (has_next_ht) cp_async_up_half(next_ht, 0, cur_slot ^ 1);
            {
                const unsigned int sb_slot = sbase + kOffB2 + static_cast<unsigned int>(cur_slot * kStageB2);
                const unsigned int ssb_slot = sbase + kOffSB2 + static_cast<unsigned int>(cur_slot * kStageSB2);
#pragma unroll
                for (int kb_local = 0; kb_local < (kRankGroups8 / 2); ++kb_local) {
                    const int kb = (kRankGroups8 / 2) + kb_local;
                    const unsigned int sa_kb = sbase + kOffA2 + static_cast<unsigned int>(kb * (kBM * 32));
                    const unsigned int a0 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c0);
                    const unsigned int a1 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c0);
                    const unsigned int a2 = ld_su32(sa_kb + static_cast<unsigned int>(fr0 * 32) + a_c1);
                    const unsigned int a3 = ld_su32(sa_kb + static_cast<unsigned int>(fr1 * 32) + a_c1);
                    const unsigned int sfa = ld_su8(sbase + kOffSA2 + static_cast<unsigned int>(m_sfa * 12 + kb));
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const int nc = st * 32 + wh * 8 + group_id;
                        const unsigned int b_c0 = static_cast<unsigned int>((((nc >> 2) & 1) << 4) + tid4 * 4);
                        const unsigned int b_c1 = b_c0 ^ 16u;
                        const unsigned int b_base = sb_slot + static_cast<unsigned int>(nc * kRankHalf + kb_local * 32);
                        const unsigned int b0 = ld_su32(b_base + b_c0);
                        const unsigned int b1 = ld_su32(b_base + b_c1);
                        const unsigned int sfb = ld_su8(ssb_slot + static_cast<unsigned int>(nc * 8 + kb_local));
                        mma_mxfp8_m16n8k32(acc[st], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            float w1[kStreams][2];
            const int hl = wh * 8 + 2 * (lane & 3);
#pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const float2 w2 = *reinterpret_cast<const float2*>(norm_w + (size_t)st * kHidden + h0 + hl);
                w1[st][0] = 1.0f + w2.x;
                w1[st][1] = 1.0f + w2.y;
            }
#pragma unroll
            for (int st = 0; st < kStreams; ++st) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[st][e] = hc_fast_sigmoid_tanh(acc[st][e] * 0.5f);
                }
            }
            cur_slot ^= 1;

            if (has_next_ht) {
                asm volatile("cp.async.wait_group 1;\n\tbar.sync 0;\n"
                             : "+f"(acc[kStreams - 1][3]) :: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n"
                             : "+f"(acc[kStreams - 1][3]) :: "memory");
            }

            const unsigned int in_piece = static_cast<unsigned int>((lane & 3) * 4);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm * 16 + (lane >> 2) + half * 8;
                const bool ok_row = full_tile || (t0 + row < (int)num_tokens);
                const unsigned int o_addr = sbase + kOffO2 + swz_o2(row, wh) + in_piece;
                if (ok_row) {
                    const float4 r4 = *reinterpret_cast<const float4*>(smem + kOffRstd2 + row * 16);
                    const float r[kStreams] = {r4.x, r4.y, r4.z, r4.w};
                    __nv_bfloat162 h2[kStreams];
#pragma unroll
                    for (int st = 0; st < kStreams; ++st) {
                        const unsigned int raw_h =
                            ld_su32(sbase + kOffH2 + swz_h2(row, st, wh) + in_piece);
                        h2[st] = *reinterpret_cast<const __nv_bfloat162*>(&raw_h);
                    }
                    const __nv_bfloat162 out = mix_pair_gated(acc, half, h2, r, w1);
                    const unsigned int raw_o = *reinterpret_cast<const unsigned int*>(&out);
                    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(o_addr), "r"(raw_o) : "memory");
                } else {
                    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(o_addr) : "memory");
                }
            }

            if constexpr (kEmitMx) {
                __syncthreads();
                if (tid < 256) {
                    const int row = tid >> 2;
                    const int piece = tid & 3;
                    const int t = t0 + row;
                    const bool ok = full_tile || (t < (int)num_tokens);
                    const unsigned int o_addr = sbase + kOffO2 + swz_o2(row, piece);
                    uint4 v;
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(o_addr));
                    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                    float fv[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f2 = __bfloat1622float2(p2[j]);
                        fv[2 * j] = f2.x;
                        fv[2 * j + 1] = f2.y;
                    }
                    uint2 q_out;
                    unsigned char s_out;
                    mxfp8_quant_quad(fv, q_out, s_out);
                    if (ok) {
                        if (y_out != nullptr) {
                            __nv_bfloat16* dst = y_out + (size_t)t * kHidden + h0 + piece * 8;
                            if (t + kMixedPinWindow >= (int)num_tokens) {
                                *reinterpret_cast<uint4*>(dst) = v;
                            } else {
                                store_row16_stream(dst, v, pol_ef);
                            }
                        }
                        uint2* qptr = reinterpret_cast<uint2*>(y_q + (size_t)t * kHidden + h0 + piece * 8);
                        store_row8_hint(qptr, q_out, pol_ef);
                        if (piece == 0) {
                            y_sf[mx_sf_offset((unsigned int)t, (unsigned int)ht, sf_inner_pad)] = s_out;
                            if (ht + 1 == kHTiles) {
                                mx_sf_zero_pad(y_sf, (unsigned int)t, (unsigned int)kHTiles, sf_inner_pad);
                            }
                        }
                    }
                }
            } else {
                __syncthreads();
                if (tid < 256) {
                    const int row = tid >> 2;
                    const int piece = tid & 3;
                    const int t = t0 + row;
                    if (full_tile || (t < (int)num_tokens)) {
                        const unsigned int o_addr = sbase + kOffO2 + swz_o2(row, piece);
                        uint4 v;
                        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(o_addr));
                        __nv_bfloat16* dst = y_out + (size_t)t * kHidden + h0 + piece * 8;
                        if (t + kMixedPinWindow >= (int)num_tokens) {
                            *reinterpret_cast<uint4*>(dst) = v;
                        } else {
                            store_row16_stream(dst, v, pol_ef);
                        }
                    }
                }
            }

            if (has_next_ht) {
                asm volatile("cp.async.wait_group 0;\n\tbar.sync 0;\n" ::: "memory");
            }
        }
    }
}

}  // namespace hc_cl_mx

// ── Load-time weight prep 1: fold (1 + norm_w) into down_w + inject_w -> MXFP8 ──
// Grid: (ceil((4 * 260 * 64 + 4 * 64 * 7) / 256), 1, 1) -> 1 thread per (s, n, kb) 32-elem block.
extern "C" __global__ void __launch_bounds__(256) hc_prep_folded_mxfp8_bf16(
    const __nv_bfloat16* __restrict__ down_w,    // [256, 8192] BF16
    const __nv_bfloat16* __restrict__ inject_w,  // [4, 8192] BF16 or nullptr
    const float* __restrict__ norm_w,            // [8192] FP32
    unsigned char* __restrict__ folded_mxfp8     // 2,203,648 B ([4][260][2048] + [4][64][288])
) {
    using namespace hc_cl_mx;
    constexpr unsigned int kTotalBlocks = (unsigned int)(kStreams * kNTotal * kBlocksK);
    constexpr unsigned int kPadCols = (unsigned int)(kNPad - kNTotal);  // 28
    constexpr unsigned int kPadTotal = (unsigned int)(kStreams * kBlocksK) * kPadCols;
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned char* const folded_s = folded_mxfp8 + kFoldedScaleOff;

    if (g >= kTotalBlocks) {
        const unsigned int p = g - kTotalBlocks;
        if (p < kPadTotal) {
            const unsigned int skb = p / kPadCols;
            const unsigned int col = p - skb * kPadCols;
            folded_s[(size_t)skb * kNPad + (size_t)kNTotal + col] = 0u;
        }
        return;
    }

    const unsigned int kb = g % (unsigned int)kBlocksK;
    const unsigned int tmp = g / (unsigned int)kBlocksK;
    const unsigned int n = tmp % (unsigned int)kNTotal;
    const unsigned int s = tmp / (unsigned int)kNTotal;

    const unsigned int col0 = s * (unsigned int)kHidden + kb * 32u;
    const __nv_bfloat16* wrow = nullptr;
    if (n < (unsigned int)kRank) {
        wrow = down_w + (size_t)n * kWidth + col0;
    } else if (inject_w != nullptr) {
        wrow = inject_w + (size_t)(n - (unsigned int)kRank) * kWidth + col0;
    }

    float fv[32];
    float amax = 0.0f;
    if (wrow != nullptr) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = __bfloat162float(wrow[i]) * (1.0f + norm_w[col0 + (unsigned int)i]);
            fv[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) fv[i] = 0.0f;
    }

    unsigned char ss = 127u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const unsigned int bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
        const int k = (bits <= 0x00800000u)
                          ? -127
                          : ((bits >= 0x7f000000u)
                                 ? 127
                                 : (static_cast<int>((bits + 0x007fffffu) >> 23) - 127));
        inv = __int_as_float((127 - k) << 23);
        ss = static_cast<unsigned char>(k + 127);
    }

    unsigned int* dst_u32 = reinterpret_cast<unsigned int*>(
        folded_mxfp8 + ((size_t)s * kNTotal + n) * kHidden + (size_t)kb * 32u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_u32[i] = pack_e4m3x4_f32(
            fv[4 * i + 0] * inv, fv[4 * i + 1] * inv, fv[4 * i + 2] * inv, fv[4 * i + 3] * inv);
    }
    folded_s[((size_t)s * kBlocksK + kb) * kNPad + n] = ss;
}

// ── Load-time weight prep 2: pre-swizzled MXFP8 up_w `[8192, 256]` BF16 ──
// Grid: (64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) hc_prep_up_mxfp8_bf16(
    const __nv_bfloat16* __restrict__ up_w_orig,  // [8192, 256] BF16 (pre-transpose)
    unsigned char* __restrict__ up_mxfp8          // 2,228,224 B
) {
    using namespace hc_cl_mx;
    const unsigned int ht = blockIdx.x;
    if (ht >= (unsigned int)kHTiles) return;
    const unsigned int kh = threadIdx.x >> 7;     // 0..1
    const unsigned int br = threadIdx.x & 127u;   // 0..127
    const unsigned int bst = br >> 5;             // 0..3
    const unsigned int bh = br & 31u;             // 0..31
    const size_t row_id = (size_t)bst * kHidden + (size_t)ht * 32u + bh;
    const __nv_bfloat16* src = up_w_orig + row_id * kRank + (size_t)kh * kRankHalf;

    const size_t slice = (size_t)ht * 2u + kh;
    unsigned char* q_dst_row = up_mxfp8 + slice * kUpStageBytes + (size_t)br * kRankHalf;
    unsigned char* s_dst_row = up_mxfp8 + kUpScaleOff + slice * kUpStageScaleBytes + (size_t)br * 8u;
    const unsigned int swz0 = ((br >> 2) & 1u) << 4;
    const unsigned int swz1 = swz0 ^ 16u;

    unsigned int sc_lo = 0u;
    constexpr unsigned int kKbHalf = kRank / 64u;  // 4
#pragma unroll
    for (unsigned int kb = 0u; kb < kKbHalf; ++kb) {
        float fv[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = __bfloat162float(src[kb * 32u + (unsigned int)i]);
            fv[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        unsigned int ss = 127u;
        float inv = 0.0f;
        if (amax > 0.0f) {
            const unsigned int bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
            const int k = (bits <= 0x00800000u)
                              ? -127
                              : ((bits >= 0x7f000000u)
                                     ? 127
                                     : (static_cast<int>((bits + 0x007fffffu) >> 23) - 127));
            inv = __int_as_float((127 - k) << 23);
            ss = static_cast<unsigned int>(k + 127) & 0xffu;
        }
        uint4 q0, q1;
        q0.x = pack_e4m3x4_f32(fv[0] * inv, fv[1] * inv, fv[2] * inv, fv[3] * inv);
        q0.y = pack_e4m3x4_f32(fv[4] * inv, fv[5] * inv, fv[6] * inv, fv[7] * inv);
        q0.z = pack_e4m3x4_f32(fv[8] * inv, fv[9] * inv, fv[10] * inv, fv[11] * inv);
        q0.w = pack_e4m3x4_f32(fv[12] * inv, fv[13] * inv, fv[14] * inv, fv[15] * inv);
        q1.x = pack_e4m3x4_f32(fv[16] * inv, fv[17] * inv, fv[18] * inv, fv[19] * inv);
        q1.y = pack_e4m3x4_f32(fv[20] * inv, fv[21] * inv, fv[22] * inv, fv[23] * inv);
        q1.z = pack_e4m3x4_f32(fv[24] * inv, fv[25] * inv, fv[26] * inv, fv[27] * inv);
        q1.w = pack_e4m3x4_f32(fv[28] * inv, fv[29] * inv, fv[30] * inv, fv[31] * inv);
        *reinterpret_cast<uint4*>(q_dst_row + kb * 32u + swz0) = q0;
        *reinterpret_cast<uint4*>(q_dst_row + kb * 32u + swz1) = q1;
        sc_lo |= (ss << (kb * 8u));
    }
    *reinterpret_cast<uint2*>(s_dst_row) = make_uint2(sc_lo, 0u);
}

// ── Runtime 4-CTA cluster kernels ──
// Grid: (4, ceil(T / 64), 1), Block: (512, 1, 1), Shared: 75,776 B.

extern "C" __global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
hc_cluster_bm64_mxfp8(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    const float* inj_in,
    float* inj_out,
    const unsigned char* __restrict__ folded_mxfp8,
    const unsigned char* __restrict__ up_mxfp8,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int num_tokens,
    float eps
) {
    extern __shared__ __align__(16) unsigned char smem[];
    hc_cl_mx::cluster_bm64_mxfp8_body<true, false>(
        smem, hyper, core, inj_in, inj_out, folded_mxfp8, up_mxfp8, norm_w,
        y_out, nullptr, nullptr, num_tokens, eps, 0u);
}

extern "C" __global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
hc_cluster_bm64_mxfp8_mx(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ core,
    const float* inj_in,
    float* inj_out,
    const unsigned char* __restrict__ folded_mxfp8,
    const unsigned char* __restrict__ up_mxfp8,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_out,
    unsigned char* __restrict__ y_q,
    unsigned char* __restrict__ y_sf,
    unsigned int num_tokens,
    float eps,
    unsigned int sf_inner_pad
) {
    extern __shared__ __align__(16) unsigned char smem[];
    hc_cl_mx::cluster_bm64_mxfp8_body<true, true>(
        smem, hyper, core, inj_in, inj_out, folded_mxfp8, up_mxfp8, norm_w,
        y_out, y_q, y_sf, num_tokens, eps, sf_inner_pad);
}

extern "C" __global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
hc_cluster_bm64_mxfp8_nocore(
    __nv_bfloat16* __restrict__ hyper,
    float* inj_out,
    const unsigned char* __restrict__ folded_mxfp8,
    const unsigned char* __restrict__ up_mxfp8,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_out,
    unsigned int num_tokens,
    float eps
) {
    extern __shared__ __align__(16) unsigned char smem[];
    hc_cl_mx::cluster_bm64_mxfp8_body<false, false>(
        smem, hyper, nullptr, nullptr, inj_out, folded_mxfp8, up_mxfp8, norm_w,
        y_out, nullptr, nullptr, num_tokens, eps, 0u);
}

extern "C" __global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
hc_cluster_bm64_mxfp8_nocore_mx(
    __nv_bfloat16* __restrict__ hyper,
    float* inj_out,
    const unsigned char* __restrict__ folded_mxfp8,
    const unsigned char* __restrict__ up_mxfp8,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_out,
    unsigned char* __restrict__ y_q,
    unsigned char* __restrict__ y_sf,
    unsigned int num_tokens,
    float eps,
    unsigned int sf_inner_pad
) {
    extern __shared__ __align__(16) unsigned char smem[];
    hc_cl_mx::cluster_bm64_mxfp8_body<false, true>(
        smem, hyper, nullptr, nullptr, inj_out, folded_mxfp8, up_mxfp8, norm_w,
        y_out, y_q, y_sf, num_tokens, eps, sf_inner_pad);
}
