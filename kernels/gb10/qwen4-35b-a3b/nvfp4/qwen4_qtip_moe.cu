// SPDX-License-Identifier: AGPL-3.0-only
//
// Adapted from ALDRISE Engine `q4_qtip_kernels.cuh` / `q4_core_kernels.cuh`
// (Apache-2.0) and Flux Engine `qwen4_qtip_moe.cu` (Apache-2.0 / AGPL-3.0-only).
//
// Qwen4-35B-A3B (`H=2048, I=512, E=256, TOP_K=8, L=40`) Native 3.25-bpw
// Hadamard-64 QTIP L=16 HYB-2048 Blackwell (`sm_121f` / `sm_121a`) MoE Kernels.
//
// Adapted from ALDRISE Engine `q4_qtip_kernels.cuh` / `q4_core_kernels.cuh`
// (Apache-2.0 License) into standalone `extern "C"` CUDA entry points for
// Flux Engine (zero external `.cuh` includes, zero host runtime headers,
// zero dynamic SMEM, zero register spills, 100% CUDA-graph-capturable).
//
// Exported entry points:
//   - `qwen4_qtip_had64_prerot_k2048`         — Exact Sylvester Had-64 + per-token FP16 scaling (`K=2048`)
//   - `qwen4_qtip_build_buckets`              — Zero-sync 1-CTA bucketer (`indices_dev`, `weights_dev`) + optional `pf_tiles` & `inter_amax` zeroing
//   - `qwen4_qtip_prerot_and_buckets`         — Fused concurrent Had-64 pre-rotation (`blockIdx.x >= 1`) + 1-CTA bucketer (`blockIdx.x == 0`)
//   - `qwen4_qtip_buckets_from_offsets`       — Zero-sync 1-CTA bucketer from `moe_sort_by_expert`'s `expert_offsets`
//   - `qwen4_qtip_reduce_slots8_bf16`         — Vectorized 128-bit weighted 8-slot BF16 reduction (`[M, 8, 2048] -> [M, 2048]`)
//   - `qwen4_qtip_reduce_slots8_blend_bf16`   — Fused 8-slot BF16 reduction + sigmoid-gated shared-expert blend (`[M, 8, 2048] + [M, 2048] -> [M, 2048]`)
//   - `qwen4_qtip_stage1_b{4,5,6,7}_m{8,16,24,32}`   — Small-M (`M=1..=64`) W13 + SwiGLU (`cnt==1` warp-dot + TC `mma.m16n8k16`)
//   - `qwen4_qtip_stage2_b{4,5,6,7}_m{8,16,24,32}`   — Small-M (`M=1..=64`) W2 + in-warp Had-64 (`cnt==1` warp-dot + TC `mma.m16n8k16`)
//   - `qwen4_qtip_stage1_pf64_8w_b{4,5,6,7}`         — Prefill (`M=65..=8192`) 8-warp `PF64_8W` W13 + fused in-SMEM FP16 Had-64
//   - `qwen4_qtip_stage2_pf64_8w_b{4,5,6,7}`         — Prefill (`M=65..=8192`) 8-warp `PF64_8W` W2 (`ld.global.cs`, `cp.async` double-buffered)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace qwen4_qtip {

struct MoePfTile {
    int32_t aidx;
    int32_t c0;
};

__device__ __forceinline__ float qtip_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 qtip_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 qtip_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t qtip_ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float qtip_ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void qtip_atomic_max_pos_f32(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
    }
}

__device__ __forceinline__ void qtip_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void qtip_ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void qtip_mma_m16n8k16_f32_f16(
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

__device__ __forceinline__ void qtip_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred
) {
    if (pred) {
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr)
                     : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void qtip_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void qtip_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Exact Sylvester Had-64 warp butterfly (`a` = elements 0..31, `b` = elements 32..63, 1/sqrt(64) = 0.125f).
__device__ __forceinline__ void qtip_had64_warp(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, o);
        a = (lane & o) ? (oa - a) : (a + oa);
        float ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = (lane & o) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ uint32_t qtip_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ uint32_t qtip_decode_hyb2048_u32(
    uint32_t win, const uint32_t* __restrict__ sLUT_u32
) {
    uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT_u32[(h >> 23) & 0xFFu];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

__device__ __forceinline__ uint32_t qtip_decode_hyb2048_u32_lut4(
    uint32_t win, const uint32_t* __restrict__ sLUT4_u32, int bank_q
) {
    uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT4_u32[(((h >> 23) & 0xFFu) << 2) + bank_q];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

__device__ __forceinline__ __half2 qtip_u32_as_half2(uint32_t u) {
    union {
        uint32_t raw;
        __half2 h2;
    } cvt;
    cvt.raw = u;
    return cvt.h2;
}

template <int BITS_X2>
__device__ __forceinline__ void qtip_store_row16_sW_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) {
                win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            } else {
                win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
            }
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        return qtip_decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ void qtip_store_row16_sW(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT_u32,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) {
                win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            } else {
                win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
            }
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        return qtip_decode_hyb2048_u32(win, sLUT_u32);
    };
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ float qtip_dot_row16_f32(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT_u32,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) {
                win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            } else {
                win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
            }
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        const uint32_t u = qtip_decode_hyb2048_u32(win, sLUT_u32);
        const float2 wf = __half22float2(qtip_u32_as_half2(u));
        const float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

template <int BITS_X2>
__device__ __forceinline__ float qtip_dot_row16_f32_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 >= 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if (bit_off < 64) {
            if constexpr (BITS_X2 >= 7) {
                win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
            } else {
                win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
            }
        } else {
            win = (ex32 >> (bit_off - 64)) & 0xFFFFu;
        }
        const uint32_t u = qtip_decode_hyb2048_u32_lut4(win, sLUT4_u32, bank_q);
        const float2 wf = __half22float2(qtip_u32_as_half2(u));
        const float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// ============================================================================
// Small-M (`M = 1..=64`) QTIP Stage 1 (`W13` + SwiGLU + `inter_amax`)
// ============================================================================
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void stage1_tc_body(
    const __half2* __restrict__ X_had_h2,   // [M, 1024] pre-rotated Had-64 scaled __half2
    const float* __restrict__ X_sc,         // [M] per-token scale
    const uint4* __restrict__ W13_q,        // [256, n_blks, 128, 2 * BITS_X2] uint4
    const __half* __restrict__ W13_rs,      // [256, n_blks, 32] __half (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,  // [256] canonical HYB-2048 __half2 LUT (1 KB)
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    float* __restrict__ inter_out,          // [M * 8, I_r] float32
    float* __restrict__ inter_amax,         // [M * 8] float32 (nullable)
    int I_r,
    int n_blks
) {
    const int aidx = blockIdx.y;
    if (aidx >= qtip_ld_cg_i32(num_active)) return;
    const int e = qtip_ld_cg_i32(active_exps + aidx);
    const int cnt = qtip_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = qtip_ld_cg_i32(active_offsets + aidx);
    const int n_blk = blockIdx.x;

    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }

    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_BURSTS_W = 16;

    W13_q += ((static_cast<int64_t>(e) * n_blks + n_blk) * 128 + kwid * 32) * U4_PAIR;

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];

    __syncthreads();

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    // Fast single-token warp-dot path (`cnt == 1`, zero `s_W` writes, `ld.global.cs`).
    if (cnt == 1) {
        const int tok = qtip_ld_cg_i32(exp_toks + off_base);
        const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024;
        float acc = 0.0f;
        uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
        if (lane < BURST_U4) {
            pref_q = qtip_ld_cs_u4(W13_q + lane);
        }
        if constexpr (BURST_U4 > 32) {
            if (lane + 32 < BURST_U4) pref_q2 = qtip_ld_cs_u4(W13_q + lane + 32);
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            if constexpr (BURST_U4 > 32) {
                if (lane + 32 < BURST_U4) s_B[kwid][lane + 32] = pref_q2;
            }
            const int next_b = burst + 1;
            if (next_b < N_BURSTS_W) {
                if (lane < BURST_U4) pref_q = qtip_ld_cs_u4(W13_q + next_b * BURST_U4 + lane);
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) {
                        pref_q2 = qtip_ld_cs_u4(W13_q + next_b * BURST_U4 + lane + 32);
                    }
                }
            }
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();

            const __half2* sx_burst = &s_X[kwid][0][0];
            acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, sx_burst);
            acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, sx_burst + 8);
            __syncwarp();
        }
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();
        if (kwid == 0) {
            const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
            const float rs = __half2float(W13_rs[rs_base + lane]);
            const float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                               s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * X_sc[tok];
            const float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            const float y = (lane < 16) ? (qtip_silu(val) * partner) : 0.0f;
            if (lane < 16) {
                inter_out[static_cast<int64_t>(off_base) * I_r + n_blk * 16 + lane] = y;
            }
            if (inter_amax != nullptr) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) qtip_atomic_max_pos_f32(&inter_amax[off_base], am);
            }
        }
        return;
    }

    // Tensor Core path (`mma.m16n8k16`, single-read `M_TILE` in `{8, 16, 24, 32}`).
    const __half2* X_had_w = X_had_h2 + kwid * 256;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1);
        uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
        if (lane < BURST_U4) {
            pref_q = keep_l2 ? qtip_ld_ca_u4(W13_q + lane) : qtip_ld_cs_u4(W13_q + lane);
        }
        if constexpr (BURST_U4 > 32) {
            if (lane + 32 < BURST_U4) {
                pref_q2 = keep_l2 ? qtip_ld_ca_u4(W13_q + lane + 32) : qtip_ld_cs_u4(W13_q + lane + 32);
            }
        }
        if (tid < nc) s_toks[tid] = qtip_ld_cg_i32(exp_toks + off_base + c0 + tid);
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int x_off = burst * 16;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            if constexpr (BURST_U4 > 32) {
                if (lane + 32 < BURST_U4) s_B[kwid][lane + 32] = pref_q2;
            }
            const int next_b = burst + 1;
            if (next_b < N_BURSTS_W) {
                if (lane < BURST_U4) {
                    pref_q = keep_l2 ? qtip_ld_ca_u4(W13_q + next_b * BURST_U4 + lane)
                                     : qtip_ld_cs_u4(W13_q + next_b * BURST_U4 + lane);
                }
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) {
                        pref_q2 = keep_l2 ? qtip_ld_ca_u4(W13_q + next_b * BURST_U4 + lane + 32)
                                          : qtip_ld_cs_u4(W13_q + next_b * BURST_U4 + lane + 32);
                    }
                }
            }
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * 1024 + x_off)[c4]
                            : make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            qtip_store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        qtip_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                        qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();

            qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], (lane >> 2) & 1);
            __syncwarp();
            {
                const int xb_c1 = xb_c0 ^ 8;
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[kwid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        qtip_ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                        qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + n_blk) * 32;
        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        float* my_r = s_red + kwid * 256;

        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncthreads();
            const int c = tid >> 4;
            const int col = tid & 15;
            float y = 0.0f;
            if (c < m_cnt) {
                const float rs_g = __half2float(W13_rs[rs_base + col]);
                const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
                const float sc_t = X_sc[s_toks[m_off + c]];
                const float gv = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                                  s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
                const float uv = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                                  s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
                y = qtip_silu(gv) * uv;
                inter_out[static_cast<int64_t>(off_base + c0 + m_off + c) * I_r + n_blk * 16 + col] = y;
            }
            if (inter_amax != nullptr) {
                float am = (c < m_cnt) ? fabsf(y) : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (c < m_cnt && col == 0) {
                    qtip_atomic_max_pos_f32(&inter_amax[off_base + c0 + m_off + c], am);
                }
            }
        };

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

// ============================================================================
// Small-M (`M = 1..=64`) QTIP Stage 2 (`W2` + in-warp Had-64)
//   - `exp_wts != nullptr`: weighted scatter to `out_bf16[(tok * 8 + slt) * 2048 + h]`
//   - `exp_wts == nullptr`: unweighted linear store to `out_bf16[(off_base + c0 + c) * 2048 + h]`
// ============================================================================
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void stage2_tc_body(
    const float* __restrict__ inter_in,     // [M * 8, 512] float32 SwiGLU outputs
    const float* __restrict__ inter_amax,   // [M * 8] float32 (nullable)
    const uint4* __restrict__ W2_q,         // [256, 64, 32, 2 * BITS_X2] uint4
    const __half* __restrict__ W2_rs,       // [256, 2048] __half
    const uint32_t* __restrict__ d_lut256,  // [256] canonical HYB-2048 __half2 LUT
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,   // nullable when `exp_wts == nullptr`
    const int32_t* __restrict__ exp_slots,  // nullable when `exp_wts == nullptr`
    const float* __restrict__ exp_wts,      // nullable -> unweighted sorted output
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const int aidx = blockIdx.y;
    if (aidx >= qtip_ld_cg_i32(num_active)) return;
    const int e = qtip_ld_cg_i32(active_exps + aidx);
    const int cnt = qtip_ld_cg_i32(exp_counts + e);
    const int c0_start = static_cast<int>(blockIdx.z) * M_TILE;
    if (c0_start >= cnt) return;
    const int off_base = qtip_ld_cg_i32(active_offsets + aidx);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = blockIdx.x * 4 + wid;
    const int h = h_blk * 32 + lane;

    constexpr int G_DOWN = 32;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_HAD64 = G_DOWN / 4;         // 8
    constexpr int HAD64_PER_KTILE = 2;          // 128 elements per k-tile
    constexpr int N_KTILES = N_HAD64 / HAD64_PER_KTILE; // 4
    constexpr int N_BURSTS_KT = HAD64_PER_KTILE * 2;    // 4
    constexpr int N_BURSTS_TOT = G_DOWN / BURST_K;      // 16
    constexpr int K_TILE_E = HAD64_PER_KTILE * 64;      // 128
    constexpr int K_TILE_H2 = K_TILE_E / 2 + 4;         // 68

    W2_q += (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * U4_PAIR;

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_toks[M_TILE];
    __shared__ int s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][BURST_U4];

    const int bank_q = lane & 3;
    {
        const uint32_t lv0 = d_lut256[tid];
        const uint32_t lv1 = d_lut256[tid + 128];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv0, lv0, lv0, lv0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(lv1, lv1, lv1, lv1);
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

    if (cnt == 1) {
        uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
        if (lane < BURST_U4) pref_q = qtip_ld_cs_u4(W2_q + lane);
        if constexpr (BURST_U4 > 32) {
            if (lane + 32 < BURST_U4) pref_q2 = qtip_ld_cs_u4(W2_q + lane + 32);
        }
        __syncthreads();

        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_r;
        float sc;
        if (inter_amax != nullptr) {
            sc = fmaxf(qtip_ld_cg_f32(inter_amax + off_base) * (1.0f / 256.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_r; i += 128) am = fmaxf(am, fabsf(qtip_ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[wid] = am;
            __syncthreads();
            if (tid == 0) {
                s_Isc[0] = fmaxf(
                    fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 256.0f),
                    1e-6f
                );
            }
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (wid < HAD64_PER_KTILE) {
                const int hb = kt * HAD64_PER_KTILE + wid;
                float a = qtip_ld_cg_f32(pin + hb * 64 + lane);
                float b = qtip_ld_cg_f32(pin + hb * 64 + 32 + lane);
                qtip_had64_warp(a, b, lane);
                a *= inv;
                b *= inv;
                const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[0][wid * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[0][wid * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) s_B[wid][lane + 32] = pref_q2;
                }
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT) {
                    if (lane < BURST_U4) {
                        pref_q = qtip_ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                    }
                    if constexpr (BURST_U4 > 32) {
                        if (lane + 32 < BURST_U4) {
                            pref_q2 = qtip_ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane + 32);
                        }
                    }
                }
                __syncwarp();
                const int k16_0 = b_loc * 2;
                acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_I[0][k16_0 * 8]);
                acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_I[0][(k16_0 + 1) * 8]);
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        if (exp_wts != nullptr) {
            const int tok = qtip_ld_cg_i32(exp_toks + off_base);
            const int slt = qtip_ld_cg_i32(exp_slots + off_base);
            const float wt = qtip_ld_cg_f32(exp_wts + off_base) * row_sc * sc;
            out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(acc * wt);
        } else {
            out_bf16[static_cast<int64_t>(off_base) * 2048 + h] = __float2bfloat16_rn(acc * (row_sc * sc));
        }
        return;
    }

    __syncthreads();

    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    const int c0_step = static_cast<int>(gridDim.z) * M_TILE;
    for (int c0 = c0_start; c0 < cnt; c0 += c0_step) {
        const int nc = min(M_TILE, cnt - c0);
        const bool keep_l2 = (c0 + c0_step < cnt) || (gridDim.z > 1);
        uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
        if (lane < BURST_U4) {
            pref_q = keep_l2 ? qtip_ld_ca_u4(W2_q + lane) : qtip_ld_cs_u4(W2_q + lane);
        }
        if constexpr (BURST_U4 > 32) {
            if (lane + 32 < BURST_U4) {
                pref_q2 = keep_l2 ? qtip_ld_ca_u4(W2_q + lane + 32) : qtip_ld_cs_u4(W2_q + lane + 32);
            }
        }

        if (exp_wts != nullptr && tid < nc) {
            s_toks[tid]  = qtip_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = qtip_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = qtip_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        }
        if (inter_amax != nullptr) {
            if (tid < M_TILE) {
                s_Isc[tid] = (tid < nc)
                    ? fmaxf(qtip_ld_cg_f32(inter_amax + off_base + c0 + tid) * (1.0f / 256.0f), 1e-6f)
                    : 1.0f;
            }
        } else {
            for (int c = wid; c < nc; c += 4) {
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r;
                float am = 0.0f;
                for (int i = lane; i < I_r; i += 32) am = fmaxf(am, fabsf(qtip_ld_cg_f32(pin + i)));
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
            }
            if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
        }
        const int pad_c = min(M_TILE, (nc + 7) & ~7);
        if (nc < pad_c) {
            for (int c = nc + wid; c < pad_c; c += 4) {
                if (lane < K_TILE_H2 / 4) {
                    reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        constexpr int NG = M_TILE / 8;
        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            for (int c = wid; c < nc; c += 4) {
                const float inv = 1.0f / s_Isc[c];
                const float* pin = inter_in + static_cast<int64_t>(off_base + c0 + c) * I_r + kt * K_TILE_E;
                #pragma unroll 1
                for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                    float a = qtip_ld_cg_f32(pin + hb * 64 + lane);
                    float b = qtip_ld_cg_f32(pin + hb * 64 + 32 + lane);
                    qtip_had64_warp(a, b, lane);
                    a *= inv;
                    b *= inv;
                    const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                    const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                    if ((lane & 1) == 0) {
                        s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                        s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                    }
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) s_B[wid][lane + 32] = pref_q2;
                }
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT) {
                    if (lane < BURST_U4) {
                        pref_q = keep_l2 ? qtip_ld_ca_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane)
                                         : qtip_ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                    }
                    if constexpr (BURST_U4 > 32) {
                        if (lane + 32 < BURST_U4) {
                            pref_q2 = keep_l2 ? qtip_ld_ca_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane + 32)
                                              : qtip_ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane + 32);
                        }
                    }
                }
                __syncwarp();

                qtip_store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col0 = b_loc * 16 + i_half_off;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            qtip_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                            qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();

                qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
                __syncwarp();
                {
                    const int i_col1 = b_loc * 16 + i_half_off + 8;
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            qtip_ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                            qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            if (exp_wts != nullptr) {
                for (int c = 0; c < m_cnt; ++c) {
                    const int tok = s_toks[m_off + c];
                    const int slt = s_slots[m_off + c];
                    const float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc * s_Isc[m_off + c];
                    out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
                }
            } else {
                for (int c = 0; c < m_cnt; ++c) {
                    const float val = s_out[c * 32 + lane] * row_sc * s_Isc[m_off + c];
                    out_bf16[static_cast<int64_t>(off_base + c0 + m_off + c) * 2048 + h] = __float2bfloat16_rn(val);
                }
            }
        };

        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                flush_8(g * 8, min(8, nc - g * 8),
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
        if (c0 + c0_step < cnt) __syncthreads();
    }
}

// ============================================================================
// Prefill (`M = 65..=8192`) 8-Warp `PF64_8W` Stage 1 (`W13` + Fused In-SMEM FP16 Had-64)
// ============================================================================
template <int BITS_X2>
__device__ __forceinline__ void stage1_pf64_8w_body(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q,
    const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,
    __half2* __restrict__ inter_had_out,
    int I_r,
    int n_blks
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_KTILES = 32;
    constexpr int N_BURSTS_KT = 2;
    constexpr int N_BURSTS_TOT = 64;
    constexpr int K_TILE_H2 = 36;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const bool valid_n = (n_blk < n_blks);
    const int e = qtip_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = qtip_ld_cg_i32(exp_counts + e);
    const int off_base = qtip_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_X[2][M_TILE][K_TILE_H2];
    __shared__ float s_Xsc[M_TILE];
    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[8][32][8];
    __shared__ uint4 s_B[8][BURST_U4];

    {
        const uint32_t lv = d_lut256[tid];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv, lv, lv, lv);
    }
    if (tid < M_TILE) {
        const int tok = (tid < nc) ? qtip_ld_cg_i32(exp_toks + off_base + c0 + tid) : 0;
        s_toks[tid] = tok;
        s_Xsc[tid] = (tid < nc) ? X_sc[tok] : 0.0f;
    }

    const uint4* w_ptr = W13_q + (static_cast<int64_t>(e) * n_blks + (valid_n ? n_blk : 0)) * 128 * U4_PAIR;
    uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
    if (valid_n && lane < BURST_U4) {
        pref_q = qtip_ld_cs_u4(w_ptr + lane);
    }
    if constexpr (BURST_U4 > 32) {
        if (valid_n && lane + 32 < BURST_U4) {
            pref_q2 = qtip_ld_cs_u4(w_ptr + lane + 32);
        }
    }
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3;
    const int u_col = tid & 7;
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_X = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    X_had_h2 + static_cast<int64_t>(s_toks[c]) * 1024 + kt_idx * 32);
                qtip_cp_async_cg_16(&reinterpret_cast<uint4*>(s_X[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        qtip_cp_async_commit();
    };

    issue_cp_X(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        qtip_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_X(cur_s ^ 1, kt + 1);
        }

        if (valid_n) {
            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) s_B[wid][lane + 32] = pref_q2;
                }
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT) {
                    if (lane < BURST_U4) {
                        pref_q = qtip_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                    }
                    if constexpr (BURST_U4 > 32) {
                        if (lane + 32 < BURST_U4) {
                            pref_q2 = qtip_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane + 32);
                        }
                    }
                }
                __syncwarp();

                auto run_sub16 = [&](int w_off, int i_col) {
                    qtip_store_row16_sW_lut4<BITS_X2>(
                        my_sB + (w_off + tile_half) * WORDS_TILE,
                        r_in_tile,
                        sLUT4,
                        bank_q,
                        &s_W[wid][lane][0],
                        sw_l
                    );
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                    qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                    if (nc == M_TILE) {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            qtip_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                            qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    } else {
                        #pragma unroll
                        for (int g = 0; g < NG; ++g) {
                            if (g == 0 || nc > g * 8) {
                                qtip_ldmatrix_x2(b0, b1, &s_X[cur_s][g * 8 + xb_r][i_col]);
                                qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                                qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                            }
                        }
                    }
                    __syncwarp();
                };

                run_sub16(0, b_loc * 16 + i_half_off);
                run_sub16(2, b_loc * 16 + i_half_off + 8);
            }
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    float (*s_h64)[2][65] = reinterpret_cast<float (*)[2][65]>(&s_X[0][0][0]);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int col = lane & 15;
    const int sub = lane >> 4;
    const int hb_loc = wid >> 2;
    const int w_loc = wid & 3;
    const int hb_glb = static_cast<int>(blockIdx.x) * 2 + hb_loc;
    const int64_t rs_base = (static_cast<int64_t>(e) * n_blks + (valid_n ? n_blk : 0)) * 32;
    const float rs_g = valid_n ? __half2float(W13_rs[rs_base + col])      : 0.0f;
    const float rs_u = valid_n ? __half2float(W13_rs[rs_base + 16 + col]) : 0.0f;
    const int half_ir = I_r >> 1;

    __syncthreads();
    auto flush_8_had64 = [&](int m_off, int m_cnt,
                             float r0_0, float r0_1, float r0_2, float r0_3,
                             float r1_0, float r1_1, float r1_2, float r1_3) {
        if (valid_n) {
            __syncwarp();
            s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
            s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
            s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
            s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
            __syncwarp();
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + sub;
                if (c < m_cnt) {
                    const float sc_t = s_Xsc[m_off + c];
                    const float gv = s_out[c * 32 + col]      * rs_g * sc_t;
                    const float uv = s_out[c * 32 + 16 + col] * rs_u * sc_t;
                    s_h64[c][hb_loc][w_loc * 16 + col] = qtip_silu(gv) * uv;
                }
            }
        } else {
            for (int c_base = 0; c_base < m_cnt; c_base += 2) {
                const int c = c_base + sub;
                if (c < m_cnt) s_h64[c][hb_loc][w_loc * 16 + col] = 0.0f;
            }
        }
        __syncthreads();
        if (hb_glb * 64 < I_r) {
            for (int c = w_loc; c < m_cnt; c += 4) {
                float a = s_h64[c][hb_loc][lane];
                float b = s_h64[c][hb_loc][32 + lane];
                qtip_had64_warp(a, b, lane);
                a = fminf(fmaxf(a, -65500.0f), 65500.0f);
                b = fminf(fmaxf(b, -65500.0f), 65500.0f);
                const float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                const float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    __half2* dst = inter_had_out + static_cast<int64_t>(off_base + c0 + m_off + c) * half_ir + hb_glb * 32;
                    dst[lane >> 1]        = __floats2half2_rn(a, ap);
                    dst[16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
        }
        __syncthreads();
    };
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8_had64(g * 8, min(8, nc - g * 8),
                          acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                          acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
}

// ============================================================================
// Prefill (`M = 65..=8192`) 8-Warp `PF64_8W` Stage 2 (`W2`)
//   - `exp_wts != nullptr`: weighted scatter to `out_bf16[(tok * 8 + slt) * 2048 + h]`
//   - `exp_wts == nullptr`: unweighted linear store to `out_bf16[(off_base + c0 + c) * 2048 + h]`
// ============================================================================
template <int BITS_X2>
__device__ __forceinline__ void stage2_pf64_8w_body(
    const __half2* __restrict__ inter_had_h2,
    const uint4* __restrict__ W2_q,
    const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256,
    const MoePfTile* __restrict__ pf_tiles,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_toks,   // nullable when `exp_wts == nullptr`
    const int32_t* __restrict__ exp_slots,  // nullable when `exp_wts == nullptr`
    const float* __restrict__ exp_wts,      // nullable -> unweighted sorted output
    __nv_bfloat16* __restrict__ out_bf16,
    int I_r
) {
    const MoePfTile tile = pf_tiles[blockIdx.y];
    if (tile.aidx < 0) return;

    constexpr int M_TILE = 64;
    constexpr int G_DOWN = 32;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_KTILES = G_DOWN / 4;      // 8
    constexpr int N_BURSTS_KT = 2;
    constexpr int N_BURSTS_TOT = G_DOWN / 2;  // 16
    constexpr int K_TILE_H2 = 36;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int h = h_blk * 32 + lane;
    const int e = qtip_ld_cg_i32(active_exps + tile.aidx);
    const int cnt = qtip_ld_cg_i32(exp_counts + e);
    const int off_base = qtip_ld_cg_i32(active_offsets + tile.aidx);
    const int c0 = tile.c0;
    const int nc = min(M_TILE, cnt - c0);

    alignas(16) __shared__ uint32_t sLUT4[256 * 4];
    alignas(16) __shared__ __half2 s_I[2][M_TILE][K_TILE_H2];
    __shared__ int s_toks[M_TILE];
    __shared__ int s_slots[M_TILE];
    __shared__ float s_wts[M_TILE];
    alignas(16) __shared__ __half2 s_W[8][32][8];
    __shared__ uint4 s_B[8][BURST_U4];

    {
        const uint32_t lv = d_lut256[tid];
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(lv, lv, lv, lv);
    }
    if (exp_wts != nullptr && tid < M_TILE) {
        if (tid < nc) {
            s_toks[tid]  = qtip_ld_cg_i32(exp_toks  + off_base + c0 + tid);
            s_slots[tid] = qtip_ld_cg_i32(exp_slots + off_base + c0 + tid);
            s_wts[tid]   = qtip_ld_cg_f32(exp_wts   + off_base + c0 + tid);
        } else {
            s_toks[tid] = 0;
            s_slots[tid] = 0;
            s_wts[tid] = 0.0f;
        }
    }

    const uint4* w_ptr = W2_q + (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * U4_PAIR;
    uint4 pref_q = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_q2 = make_uint4(0u, 0u, 0u, 0u);
    if (lane < BURST_U4) pref_q = qtip_ld_cs_u4(w_ptr + lane);
    if constexpr (BURST_U4 > 32) {
        if (lane + 32 < BURST_U4) pref_q2 = qtip_ld_cs_u4(w_ptr + lane + 32);
    }
    __syncthreads();

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const int sw_l = (lane >> 2) & 1;
    const int bank_q = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);
    const int r_grp = tid >> 3;
    const int u_col = tid & 7;
    const int half_ir = I_r >> 1;
    const int pad_c = min(M_TILE, (nc + 7) & ~7);

    auto issue_cp_I = [&](int slot, int kt_idx) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int c = s * 32 + r_grp;
            if (c < pad_c) {
                const int safe_row = off_base + c0 + ((c < nc) ? c : 0);
                const uint4* src = reinterpret_cast<const uint4*>(
                    inter_had_h2 + static_cast<int64_t>(safe_row) * half_ir + kt_idx * 32);
                qtip_cp_async_cg_16(&reinterpret_cast<uint4*>(s_I[slot][c])[u_col], src + u_col, c < nc);
            }
        }
        qtip_cp_async_commit();
    };

    issue_cp_I(0, 0);

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        const int cur_s = kt & 1;
        qtip_cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < N_KTILES) {
            issue_cp_I(cur_s ^ 1, kt + 1);
        }

        const int b_base = kt * N_BURSTS_KT;
        #pragma unroll 1
        for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
            if (lane < BURST_U4) s_B[wid][lane] = pref_q;
            if constexpr (BURST_U4 > 32) {
                if (lane + 32 < BURST_U4) s_B[wid][lane + 32] = pref_q2;
            }
            const int next_b = b_base + b_loc + 1;
            if (next_b < N_BURSTS_TOT) {
                if (lane < BURST_U4) {
                    pref_q = qtip_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                if constexpr (BURST_U4 > 32) {
                    if (lane + 32 < BURST_U4) {
                        pref_q2 = qtip_ld_cs_u4(w_ptr + static_cast<int64_t>(next_b) * BURST_U4 + lane + 32);
                    }
                }
            }
            __syncwarp();

            auto run_sub16 = [&](int w_off, int i_col) {
                qtip_store_row16_sW_lut4<BITS_X2>(
                    my_sB + (w_off + tile_half) * WORDS_TILE,
                    r_in_tile,
                    sLUT4,
                    bank_q,
                    &s_W[wid][lane][0],
                    sw_l
                );
                __syncwarp();
                uint32_t a0, a1, a2, a3, u0, u1, u2, u3, b0, b1;
                qtip_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                qtip_ldmatrix_x4(u0, u1, u2, u3, &s_W[wid][16 + ld_r][ld_c]);
                if (nc == M_TILE) {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        qtip_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                        qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                    }
                } else {
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            qtip_ldmatrix_x2(b0, b1, &s_I[cur_s][g * 8 + xb_r][i_col]);
                            qtip_mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                            qtip_mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            };

            run_sub16(0, b_loc * 16 + i_half_off);
            run_sub16(2, b_loc * 16 + i_half_off + 8);
        }
    }

    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);

    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (exp_wts != nullptr) {
            for (int c = 0; c < m_cnt; ++c) {
                const int tok = s_toks[m_off + c];
                const int slt = s_slots[m_off + c];
                const float val = s_out[c * 32 + lane] * s_wts[m_off + c] * row_sc;
                out_bf16[(static_cast<int64_t>(tok) * 8 + slt) * 2048 + h] = __float2bfloat16_rn(val);
            }
        } else {
            for (int c = 0; c < m_cnt; ++c) {
                const float val = s_out[c * 32 + lane] * row_sc;
                out_bf16[static_cast<int64_t>(off_base + c0 + m_off + c) * 2048 + h] = __float2bfloat16_rn(val);
            }
        }
    };

    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            flush_8(g * 8, min(8, nc - g * 8),
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
}

struct BuildBucketsSmem {
    int s_cnt[256];
    int s_off[256];
    int s_wc[8];
    int s_wa[8];
    int s_nact;
    uint16_t s_act_ids[256];
    int s_active_exps[256];
    int s_tier_cnt[3];
    int s_tile_off[257];
};

__device__ __forceinline__ void had64_prerot_row_k2048(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had64_h2,
    float* __restrict__ X_sc,
    float* sw,
    int m
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;
    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int blk64 = wid * 4 + q;
        float a = __bfloat162float(row[blk64 * 64 + lane]);
        float b = __bfloat162float(row[blk64 * 64 + 32 + lane]);
        qtip_had64_warp(a, b, lane);
        hv[2 * q]     = a;
        hv[2 * q + 1] = b;
        am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        }
        if (lane == 0) {
            const float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc != nullptr) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = (X_sc != nullptr) ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had64_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = hv[p] * inv;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

__device__ __forceinline__ void build_buckets_body(
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    MoePfTile* __restrict__ pf_tiles,
    float* __restrict__ inter_amax,
    BuildBucketsSmem& sm,
    int M,
    int max_tiles,
    int zero_amax_picks
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = M * 8;

    sm.s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = static_cast<int>(topk_ids[i]);
        if (e >= 0 && e < 256) atomicAdd(&sm.s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = sm.s_cnt[tid];
    exp_counts[tid] = cnt;

    const int act = (cnt > 0) ? 1 : 0;
    int c_scan = cnt;
    int a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, c_scan, off);
        const int va = __shfl_up_sync(0xffffffffu, a_scan, off);
        if (lane >= off) { c_scan += vc; a_scan += va; }
    }
    if (lane == 31) { sm.s_wc[wid] = c_scan; sm.s_wa[wid] = a_scan; }
    __syncthreads();

    if (wid == 0) {
        int wc = (lane < 8) ? sm.s_wc[lane] : 0;
        int wa = (lane < 8) ? sm.s_wa[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int vc = __shfl_up_sync(0xffffffffu, wc, off);
            const int va = __shfl_up_sync(0xffffffffu, wa, off);
            if (lane >= off) { wc += vc; wa += va; }
        }
        if (lane < 8) { sm.s_wc[lane] = wc; sm.s_wa[lane] = wa; }
    }
    __syncthreads();

    const int c_base = (wid > 0) ? sm.s_wc[wid - 1] : 0;
    const int a_base = (wid > 0) ? sm.s_wa[wid - 1] : 0;
    const int my_off = c_base + c_scan - cnt;
    const int my_pos = a_base + a_scan - act;
    sm.s_off[tid] = my_off;

    if (tid == 255) {
        const int na = a_base + a_scan;
        *num_active_out = na;
        sm.s_nact = na;
    }
    if (act) sm.s_act_ids[my_pos] = static_cast<uint16_t>(tid);
    __syncthreads();

    const int n_act_tot = sm.s_nact;
    if (M >= 32 && n_act_tot > 1 && n_act_tot <= 64) {
        if (act) {
            int rk = 0;
            #pragma unroll 4
            for (int j = 0; j < n_act_tot; ++j) {
                const int oe = static_cast<int>(sm.s_act_ids[j]);
                const int oc = sm.s_cnt[oe];
                if (oc > cnt || (oc == cnt && oe < tid)) ++rk;
            }
            active_exps[rk] = tid;
            active_offsets[rk] = my_off;
            sm.s_active_exps[rk] = tid;
        }
    } else if (M > 24) {
        if (tid < 3) sm.s_tier_cnt[tid] = 0;
        __syncthreads();
        const int tier = (cnt >= 32) ? 0 : ((cnt >= 16) ? 1 : 2);
        int t_local = 0;
        if (act) t_local = atomicAdd(&sm.s_tier_cnt[tier], 1);
        __syncthreads();
        if (act) {
            const int t_base = (tier == 0)
                ? 0
                : ((tier == 1) ? sm.s_tier_cnt[0] : (sm.s_tier_cnt[0] + sm.s_tier_cnt[1]));
            const int pos_hf = t_base + t_local;
            active_exps[pos_hf] = tid;
            active_offsets[pos_hf] = my_off;
            sm.s_active_exps[pos_hf] = tid;
        }
    } else if (act) {
        active_exps[my_pos] = tid;
        active_offsets[my_pos] = my_off;
        sm.s_active_exps[my_pos] = tid;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = static_cast<int>(topk_ids[i]);
        if (e >= 0 && e < 256) {
            const int dst = atomicAdd(&sm.s_off[e], 1);
            exp_toks[dst]  = i >> 3;
            exp_slots[dst] = i & 7;
            exp_wts[dst]   = topk_wts[i];
        }
    }

    if (pf_tiles != nullptr && max_tiles > 0) {
        int nt = 0;
        if (tid < n_act_tot) {
            const int ae = sm.s_active_exps[tid];
            nt = (sm.s_cnt[ae] + 63) / 64;
        }
        sm.s_tile_off[tid] = nt;
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int i = 0; i < 256; ++i) {
                const int v = sm.s_tile_off[i];
                sm.s_tile_off[i] = sum;
                sum += v;
            }
            sm.s_tile_off[256] = sum;
        }
        __syncthreads();
        const int base = sm.s_tile_off[tid];
        for (int t = 0; t < nt; ++t) {
            if (base + t < max_tiles) {
                pf_tiles[base + t] = MoePfTile{tid, t * 64};
            }
        }
        const int tot = sm.s_tile_off[256];
        for (int idx = tot + tid; idx < max_tiles; idx += 256) {
            pf_tiles[idx] = MoePfTile{-1, 0};
        }
    }

    if (inter_amax != nullptr && zero_amax_picks > 0) {
        for (int i = tid; i < zero_amax_picks; i += 256) {
            inter_amax[i] = 0.0f;
        }
    }
}

} // namespace qwen4_qtip

// ============================================================================
// 1. Exact Sylvester Had-64 Pre-Rotation + Per-Token FP16 Scaling (`K = 2048`)
//    Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_had64_prerot_k2048(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had64_h2,
    float* __restrict__ X_sc,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float sw[8];
    qwen4_qtip::had64_prerot_row_k2048(X, X_had64_h2, X_sc, sw, m);
}

// ============================================================================
// 2. Zero-Sync 1-CTA Bucketer (`indices_dev`, `weights_dev`) + Optional `pf_tiles`
//    Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_build_buckets(
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    qwen4_qtip::MoePfTile* __restrict__ pf_tiles,
    float* __restrict__ inter_amax,
    int M,
    int max_tiles,
    int zero_amax_picks
) {
    __shared__ qwen4_qtip::BuildBucketsSmem sm;
    qwen4_qtip::build_buckets_body(
        topk_ids, topk_wts, active_exps, active_offsets, num_active_out,
        exp_counts, exp_toks, exp_slots, exp_wts, pf_tiles, inter_amax,
        sm, M, max_tiles, zero_amax_picks
    );
}

// ============================================================================
// 2b. Fused Concurrent Had-64 Pre-Rotation + 1-CTA Bucketer
//     Grid: `(M + 1, 1, 1)`, Block: `(256, 1, 1)`.
//     - `blockIdx.x == 0`: runs `build_buckets_body`
//     - `blockIdx.x >= 1`: runs `had64_prerot_row_k2048` on row `blockIdx.x - 1`
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_prerot_and_buckets(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had64_h2,
    float* __restrict__ X_sc,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_toks,
    int32_t* __restrict__ exp_slots,
    float* __restrict__ exp_wts,
    qwen4_qtip::MoePfTile* __restrict__ pf_tiles,
    float* __restrict__ inter_amax,
    int M,
    int max_tiles,
    int zero_amax_picks
) {
    __shared__ union {
        float sw[8];
        qwen4_qtip::BuildBucketsSmem bkt;
    } smem;

    if (blockIdx.x == 0) {
        qwen4_qtip::build_buckets_body(
            topk_ids, topk_wts, active_exps, active_offsets, num_active_out,
            exp_counts, exp_toks, exp_slots, exp_wts, pf_tiles, inter_amax,
            smem.bkt, M, max_tiles, zero_amax_picks
        );
    } else {
        const int m = static_cast<int>(blockIdx.x) - 1;
        if (m < M) {
            qwen4_qtip::had64_prerot_row_k2048(X, X_had64_h2, X_sc, smem.sw, m);
        }
    }
}

// ============================================================================
// 3. Zero-Sync 1-CTA Prefill Bucketer from `moe_sort_by_expert`'s `expert_offsets`
//    Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_buckets_from_offsets(
    const uint32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ exp_counts,
    qwen4_qtip::MoePfTile* __restrict__ pf_tiles,
    float* __restrict__ inter_amax,
    int max_tiles,
    int zero_amax_picks
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int my_off = static_cast<int>(expert_offsets[tid]);
    const int next_off = static_cast<int>(expert_offsets[tid + 1]);
    const int cnt = next_off - my_off;
    exp_counts[tid] = cnt;

    __shared__ int s_cnt[256];
    __shared__ int s_wa[8];
    __shared__ int s_nact;
    __shared__ uint16_t s_act_ids[256];
    __shared__ int s_active_exps[256];

    s_cnt[tid] = cnt;
    const int act = (cnt > 0) ? 1 : 0;
    int a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int va = __shfl_up_sync(0xffffffffu, a_scan, off);
        if (lane >= off) a_scan += va;
    }
    if (lane == 31) s_wa[wid] = a_scan;
    __syncthreads();

    if (wid == 0) {
        int wa = (lane < 8) ? s_wa[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int va = __shfl_up_sync(0xffffffffu, wa, off);
            if (lane >= off) wa += va;
        }
        if (lane < 8) s_wa[lane] = wa;
    }
    __syncthreads();

    const int a_base = (wid > 0) ? s_wa[wid - 1] : 0;
    const int my_pos = a_base + a_scan - act;
    if (tid == 255) {
        const int na = a_base + a_scan;
        *num_active_out = na;
        s_nact = na;
    }
    if (act) s_act_ids[my_pos] = static_cast<uint16_t>(tid);
    __syncthreads();

    const int n_act_tot = s_nact;
    if (n_act_tot > 1 && n_act_tot <= 64) {
        if (act) {
            int rk = 0;
            #pragma unroll 4
            for (int j = 0; j < n_act_tot; ++j) {
                const int oe = static_cast<int>(s_act_ids[j]);
                const int oc = s_cnt[oe];
                if (oc > cnt || (oc == cnt && oe < tid)) ++rk;
            }
            active_exps[rk] = tid;
            active_offsets[rk] = my_off;
            s_active_exps[rk] = tid;
        }
    } else if (n_act_tot > 64) {
        __shared__ int s_tier_cnt[3];
        if (tid < 3) s_tier_cnt[tid] = 0;
        __syncthreads();
        const int tier = (cnt >= 32) ? 0 : ((cnt >= 16) ? 1 : 2);
        int t_local = 0;
        if (act) t_local = atomicAdd(&s_tier_cnt[tier], 1);
        __syncthreads();
        if (act) {
            const int t_base = (tier == 0)
                ? 0
                : ((tier == 1) ? s_tier_cnt[0] : (s_tier_cnt[0] + s_tier_cnt[1]));
            const int pos_hf = t_base + t_local;
            active_exps[pos_hf] = tid;
            active_offsets[pos_hf] = my_off;
            s_active_exps[pos_hf] = tid;
        }
    } else if (act) {
        active_exps[my_pos] = tid;
        active_offsets[my_pos] = my_off;
        s_active_exps[my_pos] = tid;
    }
    __syncthreads();

    if (pf_tiles != nullptr && max_tiles > 0) {
        int nt = 0;
        if (tid < n_act_tot) {
            const int ae = s_active_exps[tid];
            nt = (s_cnt[ae] + 63) / 64;
        }
        __shared__ int s_tile_off[257];
        s_tile_off[tid] = nt;
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int i = 0; i < 256; ++i) {
                const int v = s_tile_off[i];
                s_tile_off[i] = sum;
                sum += v;
            }
            s_tile_off[256] = sum;
        }
        __syncthreads();
        const int base = s_tile_off[tid];
        for (int t = 0; t < nt; ++t) {
            if (base + t < max_tiles) {
                pf_tiles[base + t] = qwen4_qtip::MoePfTile{tid, t * 64};
            }
        }
        const int tot = s_tile_off[256];
        for (int idx = tot + tid; idx < max_tiles; idx += 256) {
            pf_tiles[idx] = qwen4_qtip::MoePfTile{-1, 0};
        }
    }

    if (inter_amax != nullptr && zero_amax_picks > 0) {
        for (int i = tid; i < zero_amax_picks; i += 256) {
            inter_amax[i] = 0.0f;
        }
    }
}

// ============================================================================
// 4. Vectorized 8-Slot Pre-Weighted BF16 Reduction (`[M, 8, 2048] -> [M, 2048]`)
//    Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_reduce_slots8_bf16(
    const __nv_bfloat16* __restrict__ slot_out_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x; // 0..255 -> 8 consecutive BF16 elements (1 uint4 = 16 bytes)

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int64_t tok_base = static_cast<int64_t>(tok) * 8 * 2048 + tid * 8;
    #pragma unroll
    for (int slt = 0; slt < 8; ++slt) {
        const uint4 raw = *reinterpret_cast<const uint4*>(slot_out_bf16 + tok_base + slt * 2048);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        a0 += f0.x; a1 += f0.y;
        a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y;
        a6 += f3.x; a7 += f3.y;
    }

    uint4 packed;
    __nv_bfloat162* dst_b2 = reinterpret_cast<__nv_bfloat162*>(&packed);
    dst_b2[0] = __floats2bfloat162_rn(a0, a1);
    dst_b2[1] = __floats2bfloat162_rn(a2, a3);
    dst_b2[2] = __floats2bfloat162_rn(a4, a5);
    dst_b2[3] = __floats2bfloat162_rn(a6, a7);
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(tok) * 2048 + tid * 8) = packed;
}

// ============================================================================
// 4b. Fused 8-Slot BF16 Reduction + Sigmoid-Gated Shared-Expert Blend
//     `out[tok] = sum_{s=0..7} slot_out[tok, s] + sigmoid(dot(normed[tok], gate_w)) * shared_out[tok]`
//     Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void qwen4_qtip_reduce_slots8_blend_bf16(
    const __nv_bfloat16* __restrict__ slot_out_bf16,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ gate_weight,
    __nv_bfloat16* __restrict__ out_bf16,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_dot[8];
    float gate_scale = 1.0f;
    if (gate_weight != nullptr) {
        const uint4 n_raw = *reinterpret_cast<const uint4*>(normed + static_cast<int64_t>(tok) * 2048 + tid * 8);
        const uint4 g_raw = *reinterpret_cast<const uint4*>(gate_weight + tid * 8);
        const __nv_bfloat162* nb2 = reinterpret_cast<const __nv_bfloat162*>(&n_raw);
        const __nv_bfloat162* gb2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __bfloat1622float2(nb2[j]);
            const float2 gf = __bfloat1622float2(gb2[j]);
            local_dot = fmaf(nf.x, gf.x, local_dot);
            local_dot = fmaf(nf.y, gf.y, local_dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_dot += __shfl_xor_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0) s_dot[wid] = local_dot;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) s_dot[0] = 1.0f / (1.0f + __expf(-v));
        }
        __syncthreads();
        gate_scale = s_dot[0];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int64_t tok_base = static_cast<int64_t>(tok) * 8 * 2048 + tid * 8;
    #pragma unroll
    for (int slt = 0; slt < 8; ++slt) {
        const uint4 raw = *reinterpret_cast<const uint4*>(slot_out_bf16 + tok_base + slt * 2048);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        a0 += f0.x; a1 += f0.y;
        a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y;
        a6 += f3.x; a7 += f3.y;
    }

    const uint4 sh_raw = *reinterpret_cast<const uint4*>(shared_out + static_cast<int64_t>(tok) * 2048 + tid * 8);
    const __nv_bfloat162* sh_b2 = reinterpret_cast<const __nv_bfloat162*>(&sh_raw);
    const float2 s0 = __bfloat1622float2(sh_b2[0]);
    const float2 s1 = __bfloat1622float2(sh_b2[1]);
    const float2 s2 = __bfloat1622float2(sh_b2[2]);
    const float2 s3 = __bfloat1622float2(sh_b2[3]);
    a0 = fmaf(gate_scale, s0.x, a0); a1 = fmaf(gate_scale, s0.y, a1);
    a2 = fmaf(gate_scale, s1.x, a2); a3 = fmaf(gate_scale, s1.y, a3);
    a4 = fmaf(gate_scale, s2.x, a4); a5 = fmaf(gate_scale, s2.y, a5);
    a6 = fmaf(gate_scale, s3.x, a6); a7 = fmaf(gate_scale, s3.y, a7);

    uint4 packed;
    __nv_bfloat162* dst_b2 = reinterpret_cast<__nv_bfloat162*>(&packed);
    dst_b2[0] = __floats2bfloat162_rn(a0, a1);
    dst_b2[1] = __floats2bfloat162_rn(a2, a3);
    dst_b2[2] = __floats2bfloat162_rn(a4, a5);
    dst_b2[3] = __floats2bfloat162_rn(a6, a7);
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(tok) * 2048 + tid * 8) = packed;
}

// ============================================================================
// 5. Instantiated `extern "C"` Entry Points for BITS_X2 in {4, 5, 6, 7, 8}
// ============================================================================
#define DEFINE_QTIP_S1(B, M, MIN_BLOCKS)                                               \
    extern "C" __global__ __launch_bounds__(128, MIN_BLOCKS)                           \
    void qwen4_qtip_stage1_b##B##_m##M(                                                \
        const __half2* __restrict__ X_had_h2,                                          \
        const float* __restrict__ X_sc,                                                \
        const uint4* __restrict__ W13_q,                                               \
        const __half* __restrict__ W13_rs,                                             \
        const uint32_t* __restrict__ d_lut256,                                         \
        const int32_t* __restrict__ active_exps,                                       \
        const int32_t* __restrict__ active_offsets,                                    \
        const int32_t* __restrict__ num_active,                                        \
        const int32_t* __restrict__ exp_counts,                                        \
        const int32_t* __restrict__ exp_toks,                                          \
        float* __restrict__ inter_out,                                                 \
        float* __restrict__ inter_amax,                                                \
        int I_r,                                                                       \
        int n_blks                                                                     \
    ) {                                                                                \
        qwen4_qtip::stage1_tc_body<B, M>(                                              \
            X_had_h2, X_sc, W13_q, W13_rs, d_lut256,                                   \
            active_exps, active_offsets, num_active, exp_counts, exp_toks,             \
            inter_out, inter_amax, I_r, n_blks                                         \
        );                                                                             \
    }

#define DEFINE_QTIP_S2(B, M, MIN_BLOCKS)                                               \
    extern "C" __global__ __launch_bounds__(128, MIN_BLOCKS)                           \
    void qwen4_qtip_stage2_b##B##_m##M(                                                \
        const float* __restrict__ inter_in,                                            \
        const float* __restrict__ inter_amax,                                          \
        const uint4* __restrict__ W2_q,                                                \
        const __half* __restrict__ W2_rs,                                              \
        const uint32_t* __restrict__ d_lut256,                                         \
        const int32_t* __restrict__ active_exps,                                       \
        const int32_t* __restrict__ active_offsets,                                    \
        const int32_t* __restrict__ num_active,                                        \
        const int32_t* __restrict__ exp_counts,                                        \
        const int32_t* __restrict__ exp_toks,                                          \
        const int32_t* __restrict__ exp_slots,                                         \
        const float* __restrict__ exp_wts,                                             \
        __nv_bfloat16* __restrict__ out_bf16,                                          \
        int I_r                                                                        \
    ) {                                                                                \
        qwen4_qtip::stage2_tc_body<B, M>(                                              \
            inter_in, inter_amax, W2_q, W2_rs, d_lut256,                               \
            active_exps, active_offsets, num_active, exp_counts,                       \
            exp_toks, exp_slots, exp_wts, out_bf16, I_r                                \
        );                                                                             \
    }

#define DEFINE_QTIP_PF64_S1(B)                                                         \
    extern "C" __global__ __launch_bounds__(256, 2)                                    \
    void qwen4_qtip_stage1_pf64_8w_b##B(                                               \
        const __half2* __restrict__ X_had_h2,                                          \
        const float* __restrict__ X_sc,                                                \
        const uint4* __restrict__ W13_q,                                               \
        const __half* __restrict__ W13_rs,                                             \
        const uint32_t* __restrict__ d_lut256,                                         \
        const qwen4_qtip::MoePfTile* __restrict__ pf_tiles,                            \
        const int32_t* __restrict__ active_exps,                                       \
        const int32_t* __restrict__ active_offsets,                                    \
        const int32_t* __restrict__ exp_counts,                                        \
        const int32_t* __restrict__ exp_toks,                                          \
        __half2* __restrict__ inter_had_out,                                           \
        int I_r,                                                                       \
        int n_blks                                                                     \
    ) {                                                                                \
        qwen4_qtip::stage1_pf64_8w_body<B>(                                            \
            X_had_h2, X_sc, W13_q, W13_rs, d_lut256,                                   \
            pf_tiles, active_exps, active_offsets, exp_counts, exp_toks,               \
            inter_had_out, I_r, n_blks                                                 \
        );                                                                             \
    }

#define DEFINE_QTIP_PF64_S2(B)                                                         \
    extern "C" __global__ __launch_bounds__(256, 2)                                    \
    void qwen4_qtip_stage2_pf64_8w_b##B(                                               \
        const __half2* __restrict__ inter_had_h2,                                      \
        const uint4* __restrict__ W2_q,                                                \
        const __half* __restrict__ W2_rs,                                              \
        const uint32_t* __restrict__ d_lut256,                                         \
        const qwen4_qtip::MoePfTile* __restrict__ pf_tiles,                            \
        const int32_t* __restrict__ active_exps,                                       \
        const int32_t* __restrict__ active_offsets,                                    \
        const int32_t* __restrict__ exp_counts,                                        \
        const int32_t* __restrict__ exp_toks,                                          \
        const int32_t* __restrict__ exp_slots,                                         \
        const float* __restrict__ exp_wts,                                             \
        __nv_bfloat16* __restrict__ out_bf16,                                          \
        int I_r                                                                        \
    ) {                                                                                \
        qwen4_qtip::stage2_pf64_8w_body<B>(                                            \
            inter_had_h2, W2_q, W2_rs, d_lut256,                                       \
            pf_tiles, active_exps, active_offsets, exp_counts,                         \
            exp_toks, exp_slots, exp_wts, out_bf16, I_r                                \
        );                                                                             \
    }

#define DEFINE_QTIP_FOR_BITS(B)                                                        \
    DEFINE_QTIP_S1(B, 8,  8)                                                           \
    DEFINE_QTIP_S1(B, 16, 8)                                                           \
    DEFINE_QTIP_S1(B, 24, 6)                                                           \
    DEFINE_QTIP_S1(B, 32, 4)                                                           \
    DEFINE_QTIP_S2(B, 8,  6)                                                           \
    DEFINE_QTIP_S2(B, 16, 6)                                                           \
    DEFINE_QTIP_S2(B, 24, 6)                                                           \
    DEFINE_QTIP_S2(B, 32, 4)                                                           \
    DEFINE_QTIP_PF64_S1(B)                                                             \
    DEFINE_QTIP_PF64_S2(B)

DEFINE_QTIP_FOR_BITS(4)
DEFINE_QTIP_FOR_BITS(5)
DEFINE_QTIP_FOR_BITS(6)
DEFINE_QTIP_FOR_BITS(7)
DEFINE_QTIP_FOR_BITS(8)
DEFINE_QTIP_FOR_BITS(9)
DEFINE_QTIP_FOR_BITS(10)

#undef DEFINE_QTIP_FOR_BITS
#undef DEFINE_QTIP_PF64_S2
#undef DEFINE_QTIP_PF64_S1
#undef DEFINE_QTIP_S2
#undef DEFINE_QTIP_S1
