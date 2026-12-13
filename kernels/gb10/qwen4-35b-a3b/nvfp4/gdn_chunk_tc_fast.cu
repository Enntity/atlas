// SPDX-License-Identifier: AGPL-3.0-only
//
// Single-pass BF16 Tensor-Core Chunk-WY Gated DeltaNet (GDN) prefill kernel
// for Qwen4-35B-A3B (`ATLAS_GDN_CHUNK_TC_FAST=1`, Spark mode), adapted from
// Flux Engine's `qwen4_gdn_chunk_tc.cu` (AGPL-3.0-only) to Atlas's BF16 I/O,
// varlen, midchunk `_capn` checkpoint contracts, and optional fused sigmoid
// gated-RMSNorm -> MXFP8 (`out_proj` W8A8) epilogue.
//
// Uses BF16 TC tiles (full FP32 exponent range -> zero exp(G) underflow on
// fast-decay heads, identical SM121 TC throughput to FP16).
//
// Grid:  (num_v_heads, batch_size, 1) — 32 CTAs on GB10 (1 wave on 48 SMs)
// Block: (512, 1, 1)                  — 16 warps/CTA; warp w owns V-cols [8w..8w+7]
// SMEM:  95,488 B dynamic             — 0 static SMEM, 0 spills

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "../../common/mxfp8_act_quant.cuh"

namespace gdn_tc_fast {

constexpr int C = 64;
constexpr int DK = 128;
constexpr int DV = 128;
constexpr int THREADS = 512;
constexpr int T32_LD = 65;
constexpr float L2_EPS = 1e-6f;
constexpr float GATE_FLOOR = 1e-30f;

constexpr uint32_t OFF_SK = 0u;                      // 16,384 B: sK [64][128] bf16
constexpr uint32_t OFF_SQ = OFF_SK + 16384u;         // 16,384 B: sQ [64][128] bf16 / sRawVBody
constexpr uint32_t OFF_SV = OFF_SQ + 16384u;         // 16,384 B: sV/U [64][128] bf16
constexpr uint32_t OFF_SW = OFF_SV + 16384u;         // 16,640 B: sW [64][128] bf16 or sT32 [64][65] f32
constexpr uint32_t OFF_STV = 66048u;                 //  8,192 B: sTV [64][64] bf16 (or sO_stage lo)
constexpr uint32_t OFF_STW = OFF_STV + 8192u;        //  8,192 B: sTW [64][64] bf16 (or sO_stage hi)
constexpr uint32_t OFF_SA = OFF_STW + 8192u;         //  8,192 B: sA [64][64] bf16
constexpr uint32_t OFF_SG = OFF_SA + 8192u;          //    256 B: sG [64] f32
constexpr uint32_t OFF_SBETA = OFF_SG + 256u;        //    256 B: sBeta [64] f32
constexpr uint32_t OFF_SEXPG = OFF_SBETA + 256u;     //    256 B: sExpG [64] f32
constexpr uint32_t OFF_SEXPL = OFF_SEXPG + 256u;     //    256 B: sExpLastMinus [64] f32
constexpr uint32_t OFF_SINVEXPG = OFF_SEXPL + 256u;  //    256 B: sInvExpG [64] f32
constexpr uint32_t OFF_SNW = OFF_SINVEXPG + 256u;    //    512 B: sNormW [128] f32 (FUSE_MX)
constexpr uint32_t OFF_SCW = OFF_SNW + 512u;         //  3,072 B: sConvW [3][128][4] bf16
constexpr uint32_t SMEM_BYTES = OFF_SCW + 3072u;     // 95,488 B

static_assert(OFF_SW + (uint32_t)(C * T32_LD * 4) <= OFF_STV, "sT32 fits before sTV");
static_assert(SMEM_BYTES == 95488u && SMEM_BYTES <= 99328u, "fits in GB10 99 KB dynamic SMEM");

constexpr int CAP_MAX = 16;
struct Caps {
    unsigned long long dst[CAP_MAX];
    unsigned int chunk[CAP_MAX];
    unsigned int n;
    unsigned int pad;
};

__device__ __forceinline__ int swz128(int row, int col) {
    const int c8 = (col >> 3) ^ (row & 7);
    return row * 128 + (c8 << 3) + (col & 7);
}

__device__ __forceinline__ int swz64(int row, int col) {
    const int c8 = (col >> 3) ^ (row & 7);
    return row * 64 + (c8 << 3) + (col & 7);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ uint32_t f32_to_tf32(float v) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ void mma_tf32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t raw, float sc) {
    const float a = __uint_as_float(raw << 16);
    const float b = __uint_as_float(raw & 0xffff0000u);
    return pack_bf16x2(a * sc, b * sc);
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ void state_tile_to_b_bf16(
    const float (&s)[4], int gid, int tig, uint32_t& b0, uint32_t& b1
) {
    const uint32_t p01 = pack_bf16x2(s[0], s[1]);
    const uint32_t p23 = pack_bf16x2(s[2], s[3]);
    const int src0 = ((2 * tig) << 2) | (gid >> 1);
    const int src1 = ((2 * tig + 1) << 2) | (gid >> 1);
    const uint32_t u0 = __shfl_sync(0xffffffffu, p01, src0);
    const uint32_t u1 = __shfl_sync(0xffffffffu, p01, src1);
    const uint32_t v0 = __shfl_sync(0xffffffffu, p23, src0);
    const uint32_t v1 = __shfl_sync(0xffffffffu, p23, src1);
    const uint32_t sel = (gid & 1) ? 0x7632u : 0x5410u;
    b0 = prmt_b32(u0, u1, sel);
    b1 = prmt_b32(v0, v1, sel);
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t s = smem_u32(smem_ptr);
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(bytes));
}

__device__ __forceinline__ void cp_async_16_hint(
    void* smem_ptr, const void* gmem_ptr, bool pred, uint64_t pol
) {
    uint32_t s = smem_u32(smem_ptr);
    asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                 : "+r"(s));
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s), "l"(gmem_ptr), "r"(bytes), "l"(pol));
}

__device__ __forceinline__ void cp_async_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t s = smem_u32(smem_ptr);
    const int bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void named_bar(unsigned int id, unsigned int nthreads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
}

__device__ __forceinline__ void store_u2_hint(void* g, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                 :: "l"(g), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

__device__ __forceinline__ void unpack_bf16x8(uint4 w, float (&out)[8]) {
    out[0] = __uint_as_float(w.x << 16);
    out[1] = __uint_as_float(w.x & 0xffff0000u);
    out[2] = __uint_as_float(w.y << 16);
    out[3] = __uint_as_float(w.y & 0xffff0000u);
    out[4] = __uint_as_float(w.z << 16);
    out[5] = __uint_as_float(w.z & 0xffff0000u);
    out[6] = __uint_as_float(w.w << 16);
    out[7] = __uint_as_float(w.w & 0xffff0000u);
}

__device__ __forceinline__ float exact_silu(float a) {
    return a / (1.0f + __expf(-a));
}

__device__ __forceinline__ unsigned char mx_quant8_quad_mask(
    const float v[8], uint2& packed, unsigned int mask
) {
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, mx_abs_clamped(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    const int e = mx_e8m0_exponent(amax);
    const float inv = mx_inv_scale(e);
    unsigned int w[2] = {0u, 0u};
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j / 4] |= (unsigned int)mx_e4m3(v[j], inv) << (8 * (j % 4));
    packed = make_uint2(w[0], w[1]);
    return (unsigned char)(e + 127);
}

template <bool FUSE_CONV, bool CAPN, bool FUSE_MX = false>
__device__ __forceinline__ void body(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query_or_raw,
    const __nv_bfloat16* __restrict__ key_ptr,
    const __nv_bfloat16* __restrict__ val_ptr,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int num_k_heads,
    unsigned int num_v_heads,
    unsigned int qk_stride,
    unsigned int v_stride,
    unsigned int gb_stride,
    unsigned int h_state_is_table,
    const int* __restrict__ cu_seqlens,
    unsigned int is_varlen,
    const float* const* __restrict__ h_init,
    const Caps* __restrict__ caps,
    const __nv_bfloat16* __restrict__ norm_weight = nullptr,
    unsigned char* __restrict__ mx_q = nullptr,
    unsigned char* __restrict__ mx_sf = nullptr,
    float norm_eps = 1e-6f,
    unsigned int sf_inner_pad = 0u
) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* const sK = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SK);
    __nv_bfloat16* const sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SQ);
    __nv_bfloat16* const sV = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SV);
    __nv_bfloat16* const sW = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW);
    float* const sT32 = reinterpret_cast<float*>(smem_raw + OFF_SW);
    __nv_bfloat16* const sTV = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_STV);
    __nv_bfloat16* const sTW = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_STW);
    __nv_bfloat16* const sA = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SA);
    float* const sG = reinterpret_cast<float*>(smem_raw + OFF_SG);
    float* const sBeta = reinterpret_cast<float*>(smem_raw + OFF_SBETA);
    float* const sExpG = reinterpret_cast<float*>(smem_raw + OFF_SEXPG);
    float* const sExpLastMinus = reinterpret_cast<float*>(smem_raw + OFF_SEXPL);
    float* const sInvExpG = reinterpret_cast<float*>(smem_raw + OFF_SINVEXPG);
    float* const sNormW = reinterpret_cast<float*>(smem_raw + OFF_SNW);
    uint4* const sConvW = reinterpret_cast<uint4*>(smem_raw + OFF_SCW);

    const int vh = blockIdx.x;
    const int b = blockIdx.y;
    if (vh >= (int)num_v_heads || b >= (int)batch_size) return;

    unsigned int tok0 = 0u, num_tokens = seq_len;
    if (!FUSE_CONV && is_varlen) {
        tok0 = (unsigned int)cu_seqlens[b];
        num_tokens = (unsigned int)cu_seqlens[b + 1] - tok0;
    } else if (!FUSE_CONV) {
        tok0 = (unsigned int)b * seq_len;
    }
    if (num_tokens == 0u) return;

    const int kh = vh / ((int)num_v_heads / (int)num_k_heads);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const unsigned int hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    uint64_t pol_ef = 0ull;
    if constexpr (FUSE_MX) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_ef));
        if (tid < DV) {
            sNormW[tid] = __bfloat162float(norm_weight[tid]);
        }
    }

    float* const H_head = h_state_is_table
        ? reinterpret_cast<float* const*>(h_state)[b] + (unsigned long long)vh * DK * DV
        : h_state + ((unsigned long long)b * num_v_heads + (unsigned long long)vh) * DK * DV;
    const float* const H0_head = (h_init != nullptr)
        ? h_init[b] + (unsigned long long)vh * DK * DV
        : H_head;

    float S[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int r0 = ks * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = wid * 8 + 2 * tig;
        S[ks][0] = H0_head[r0 * DV + c0];
        S[ks][1] = H0_head[r0 * DV + c0 + 1];
        S[ks][2] = H0_head[r1 * DV + c0];
        S[ks][3] = H0_head[r1 * DV + c0 + 1];
    }

    const int k_base_off = (int)num_k_heads * DK;
    const int v_base_off = 2 * k_base_off;
    const unsigned int conv_dim = (unsigned int)(v_base_off + (int)num_v_heads * DV);
    const unsigned long long out_stride = (unsigned long long)num_v_heads * DV;
    const float inv_sqrt_d = rsqrtf((float)DK);

    const float* const gg = gate + (unsigned long long)tok0 * gb_stride + vh;
    const float* const bg = beta + (unsigned long long)tok0 * gb_stride + vh;
    __nv_bfloat16* const og = (!FUSE_MX)
        ? (output + (unsigned long long)tok0 * out_stride + (unsigned long long)vh * DV)
        : nullptr;
    const __nv_bfloat16* const z_base = FUSE_MX ? (query_or_raw + conv_dim) : nullptr;

    constexpr int CONV_ROWS = C + 3;
    constexpr unsigned int RAW_HEAD_BYTES = (unsigned int)(CONV_ROWS * DK * 2);
    constexpr unsigned int RAW_HALO_BYTES = (unsigned int)(3 * DK * 2);
    static_assert(OFF_SW + 2u * RAW_HEAD_BYTES + RAW_HALO_BYTES <= OFF_SG,
                  "Raw Q/K + V-halo conv staging fits in [OFF_SW .. OFF_SG)");
    __nv_bfloat16* const sRawQ = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW);
    __nv_bfloat16* const sRawK = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW + RAW_HEAD_BYTES);
    __nv_bfloat16* const sRawVHalo =
        reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SW + 2u * RAW_HEAD_BYTES);
    __nv_bfloat16* const sRawVBody = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SQ);

    auto load_raw_head_nocommit = [&](__nv_bfloat16* sRaw, int ch_base, unsigned int chunk_t0) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + it * THREADS;
            if (idx < CONV_ROWS * 16) {
                const int rr = idx >> 4;
                const int c8 = idx & 15;
                const int g_row = (int)chunk_t0 - 3 + rr;
                __nv_bfloat16* const dst = sRaw + rr * DK + c8 * 8;
                if (g_row >= 0 && g_row < (int)num_tokens) {
                    const __nv_bfloat16* const src =
                        query_or_raw + (unsigned long long)g_row * qk_stride + ch_base + c8 * 8;
                    cp_async_16(dst, src, true);
                } else if (g_row < 0) {
                    const unsigned int slot = (unsigned int)(g_row + 4);
                    __nv_bfloat162 h2[4];
                    #pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        const int c = ch_base + c8 * 8 + 2 * bb;
                        h2[bb] = __floats2bfloat162_rn(
                            conv_state[(unsigned long long)c * 4ull + slot],
                            conv_state[(unsigned long long)(c + 1) * 4ull + slot]);
                    }
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h2);
                } else {
                    cp_async_16(dst, query_or_raw, false);
                }
            }
        }
    };

    auto load_raw_v_split_nocommit = [&](int ch_base, unsigned int chunk_t0) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + it * THREADS;
            if (idx < CONV_ROWS * 16) {
                const int rr = idx >> 4;
                const int c8 = idx & 15;
                const int g_row = (int)chunk_t0 - 3 + rr;
                __nv_bfloat16* const dst = (rr < 3)
                    ? (sRawVHalo + rr * DK + c8 * 8)
                    : (sRawVBody + (rr - 3) * DK + c8 * 8);
                if (g_row >= 0 && g_row < (int)num_tokens) {
                    const __nv_bfloat16* const src =
                        query_or_raw + (unsigned long long)g_row * qk_stride + ch_base + c8 * 8;
                    cp_async_16(dst, src, true);
                } else if (g_row < 0) {
                    const unsigned int slot = (unsigned int)(g_row + 4);
                    __nv_bfloat162 h2[4];
                    #pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        const int c = ch_base + c8 * 8 + 2 * bb;
                        h2[bb] = __floats2bfloat162_rn(
                            conv_state[(unsigned long long)c * 4ull + slot],
                            conv_state[(unsigned long long)(c + 1) * 4ull + slot]);
                    }
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h2);
                } else {
                    cp_async_16(dst, query_or_raw, false);
                }
            }
        }
    };

    auto prefetch_gate_beta = [&](unsigned int chunk_t0) {
        if (tid < C) {
            const bool ok = chunk_t0 + (unsigned int)tid < num_tokens;
            const unsigned long long r_idx =
                ok ? ((unsigned long long)(chunk_t0 + tid) * gb_stride) : 0ull;
            cp_async_4(&sG[tid], gg + r_idx, ok);
            cp_async_4(&sBeta[tid], bg + r_idx, ok);
        }
    };

    if constexpr (FUSE_CONV) {
        if (tid < 192) {
            const int slot = tid >> 6;
            const int widx = tid & 63;
            const int base_ch = (slot == 0) ? (kh * DK)
                              : (slot == 1) ? (k_base_off + kh * DK)
                                            : (v_base_off + vh * DV);
            const uint4* wp =
                reinterpret_cast<const uint4*>(conv_weight + (unsigned long long)base_ch * 4ull);
            sConvW[tid] = __ldg(wp + widx);
        }
        load_raw_head_nocommit(sRawQ, kh * DK, 0u);
        load_raw_head_nocommit(sRawK, k_base_off + kh * DK, 0u);
        load_raw_v_split_nocommit(v_base_off + vh * DV, 0u);
        prefetch_gate_beta(0u);
        cp_async_commit();
    }

    const __nv_bfloat16* const qg = (!FUSE_CONV)
        ? (query_or_raw + (unsigned long long)tok0 * qk_stride + kh * DK) : nullptr;
    const __nv_bfloat16* const kg = (!FUSE_CONV)
        ? (key_ptr + (unsigned long long)tok0 * qk_stride + kh * DK) : nullptr;
    const __nv_bfloat16* const vg = (!FUSE_CONV)
        ? (val_ptr + (unsigned long long)tok0 * v_stride + vh * DV) : nullptr;

    #pragma unroll 1
    for (unsigned int t0 = 0u; t0 < num_tokens; t0 += C) {
        const int n_tok = min(C, (int)(num_tokens - t0));

        if constexpr (CAPN) {
            #pragma unroll 1
            for (unsigned int j = 0u; j < caps->n; ++j) {
                if (t0 != caps->chunk[j] * (unsigned int)C) continue;
                float* const Hc = reinterpret_cast<float*>(caps->dst[j])
                    + ((unsigned long long)b * num_v_heads + (unsigned long long)vh) * DK * DV;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int r0 = ks * 16 + gid;
                    const int r1 = r0 + 8;
                    const int c0 = wid * 8 + 2 * tig;
                    Hc[r0 * DV + c0] = S[ks][0];
                    Hc[r0 * DV + c0 + 1] = S[ks][1];
                    Hc[r1 * DV + c0] = S[ks][2];
                    Hc[r1 * DV + c0 + 1] = S[ks][3];
                }
            }
        }

        // ── 1. Stage Q, K, V (with conv1d+SiLU+L2 or direct L2+cast) and gates ──
        if constexpr (FUSE_CONV) {
            auto conv_silu_l2_head = [&](const __nv_bfloat16* sHalo, const __nv_bfloat16* sBody,
                                         __nv_bfloat16* sDst, int cw_slot, bool do_l2) {
                const int hwid = tid >> 4;
                const int q = tid & 15;
                const int c0 = q * 8;

                float wt[4][8];
                const uint4* wp = sConvW + cw_slot * 64 + q * 4;
                #pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const uint4 v = wp[bb];
                    const int ci = 2 * bb;
                    wt[0][ci]     = __uint_as_float(v.x << 16);
                    wt[1][ci]     = __uint_as_float(v.x & 0xffff0000u);
                    wt[2][ci]     = __uint_as_float(v.y << 16);
                    wt[3][ci]     = __uint_as_float(v.y & 0xffff0000u);
                    wt[0][ci + 1] = __uint_as_float(v.z << 16);
                    wt[1][ci + 1] = __uint_as_float(v.z & 0xffff0000u);
                    wt[2][ci + 1] = __uint_as_float(v.w << 16);
                    wt[3][ci + 1] = __uint_as_float(v.w & 0xffff0000u);
                }

                auto load_raw_row = [&](int rr) -> uint4 {
                    if (sHalo == nullptr) {
                        return *reinterpret_cast<const uint4*>(sBody + rr * DK + c0);
                    }
                    return (rr < 3)
                        ? *reinterpret_cast<const uint4*>(sHalo + rr * DK + c0)
                        : *reinterpret_cast<const uint4*>(sBody + (rr - 3) * DK + c0);
                };

                auto emit_conv_row = [&](int r, const float (&a0)[8], const float (&a1)[8],
                                         const float (&a2)[8], const float (&a3)[8]) {
                    float silu[8];
                    float sq = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float a = __fmaf_rn(a0[c], wt[0][c], 0.0f);
                        a = __fmaf_rn(a1[c], wt[1][c], a);
                        a = __fmaf_rn(a2[c], wt[2][c], a);
                        a = __fmaf_rn(a3[c], wt[3][c], a);
                        const float sv = exact_silu(a);
                        silu[c] = sv;
                        if (do_l2) sq = __fmaf_rn(sv, sv, sq);
                    }
                    if (do_l2) {
                        sq += __shfl_xor_sync(hmask, sq, 8);
                        sq += __shfl_xor_sync(hmask, sq, 4);
                        sq += __shfl_xor_sync(hmask, sq, 2);
                        sq += __shfl_xor_sync(hmask, sq, 1);
                        const float inv = rsqrtf(sq + L2_EPS);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) silu[c] *= inv;
                    }
                    uint4 out_u4;
                    out_u4.x = pack_bf16x2(silu[0], silu[1]);
                    out_u4.y = pack_bf16x2(silu[2], silu[3]);
                    out_u4.z = pack_bf16x2(silu[4], silu[5]);
                    out_u4.w = pack_bf16x2(silu[6], silu[7]);
                    *reinterpret_cast<uint4*>(sDst + swz128(r, c0)) = out_u4;
                };

                const int r0 = hwid * 2;
                const int r1 = r0 + 1;
                if (r0 < n_tok) {
                    float x0[8], x1[8], x2[8], x3[8];
                    unpack_bf16x8(load_raw_row(r0 + 0), x0);
                    unpack_bf16x8(load_raw_row(r0 + 1), x1);
                    unpack_bf16x8(load_raw_row(r0 + 2), x2);
                    unpack_bf16x8(load_raw_row(r0 + 3), x3);
                    emit_conv_row(r0, x0, x1, x2, x3);
                    if (r1 < n_tok) {
                        unpack_bf16x8(load_raw_row(r0 + 4), x0);
                        emit_conv_row(r1, x1, x2, x3, x0);
                    } else {
                        *reinterpret_cast<uint4*>(sDst + swz128(r1, c0)) = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    *reinterpret_cast<uint4*>(sDst + swz128(r0, c0)) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sDst + swz128(r1, c0)) = make_uint4(0u, 0u, 0u, 0u);
                }
            };

            cp_async_wait<0>();
            __syncthreads();

            if (wid == 0) {
                float x0 = 0.0f, x1 = 0.0f;
                if (lane < n_tok) x0 = logf(fminf(fmaxf(sG[lane], GATE_FLOOR), 1.0f));
                if (lane + 32 < n_tok) x1 = logf(fminf(fmaxf(sG[lane + 32], GATE_FLOOR), 1.0f));
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float u0 = __shfl_up_sync(0xffffffffu, x0, off);
                    const float u1 = __shfl_up_sync(0xffffffffu, x1, off);
                    if (lane >= off) { x0 += u0; x1 += u1; }
                }
                const float sum_lo = __shfl_sync(0xffffffffu, x0, 31);
                x1 += sum_lo;
                sG[lane] = x0;
                sG[lane + 32] = x1;
                sExpG[lane] = expf(x0);
                sExpG[lane + 32] = expf(x1);
                sInvExpG[lane] = expf(-x0);
                sInvExpG[lane + 32] = expf(-x1);
                const int last_idx = n_tok - 1;
                const float g_last = __shfl_sync(0xffffffffu, (last_idx < 32) ? x0 : x1, last_idx & 31);
                sExpLastMinus[lane] = (lane < n_tok) ? expf(g_last - x0) : 0.0f;
                sExpLastMinus[lane + 32] = (lane + 32 < n_tok) ? expf(g_last - x1) : 0.0f;
            }
            conv_silu_l2_head(sRawVHalo, sRawVBody, sV, 2, false);
            __syncthreads();
            conv_silu_l2_head(nullptr, sRawQ, sQ, 0, true);
            conv_silu_l2_head(nullptr, sRawK, sK, 1, true);
            __syncthreads();
        } else {
            const int hwid = tid >> 4;
            const int q = tid & 15;
            const int c0 = q * 8;
            auto load_l2_cast = [&](const __nv_bfloat16* src_base, unsigned int stride, __nv_bfloat16* sDst, bool do_l2) {
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = hwid * 2 + rr;
                    if (r < n_tok) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            src_base + (unsigned long long)(t0 + r) * stride + c0));
                        if (!do_l2) {
                            *reinterpret_cast<uint4*>(sDst + swz128(r, c0)) = raw;
                        } else {
                            float vals[8];
                            unpack_bf16x8(raw, vals);
                            float sq = 0.0f;
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) sq = __fmaf_rn(vals[c], vals[c], sq);
                            sq += __shfl_xor_sync(hmask, sq, 8);
                            sq += __shfl_xor_sync(hmask, sq, 4);
                            sq += __shfl_xor_sync(hmask, sq, 2);
                            sq += __shfl_xor_sync(hmask, sq, 1);
                            const float inv = rsqrtf(sq + L2_EPS);
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) vals[c] *= inv;
                            uint4 out_u4;
                            out_u4.x = pack_bf16x2(vals[0], vals[1]);
                            out_u4.y = pack_bf16x2(vals[2], vals[3]);
                            out_u4.z = pack_bf16x2(vals[4], vals[5]);
                            out_u4.w = pack_bf16x2(vals[6], vals[7]);
                            *reinterpret_cast<uint4*>(sDst + swz128(r, c0)) = out_u4;
                        }
                    } else {
                        *reinterpret_cast<uint4*>(sDst + swz128(r, c0)) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            load_l2_cast(qg, qk_stride, sQ, true);
            load_l2_cast(kg, qk_stride, sK, true);
            load_l2_cast(vg, v_stride, sV, false);
            if (tid < C) {
                float lg = 0.0f, bt = 0.0f;
                if (tid < n_tok) {
                    const unsigned long long r_idx = (unsigned long long)(t0 + tid) * gb_stride;
                    lg = logf(fminf(fmaxf(__ldg(&gg[r_idx]), GATE_FLOOR), 1.0f));
                    bt = __ldg(&bg[r_idx]);
                }
                sG[tid] = lg;
                sBeta[tid] = bt;
            }
            __syncthreads();
            if (wid == 0) {
                float x0 = sG[lane], x1 = sG[lane + 32];
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float u0 = __shfl_up_sync(0xffffffffu, x0, off);
                    const float u1 = __shfl_up_sync(0xffffffffu, x1, off);
                    if (lane >= off) { x0 += u0; x1 += u1; }
                }
                x1 += __shfl_sync(0xffffffffu, x0, 31);
                sG[lane] = x0;
                sG[lane + 32] = x1;
                sExpG[lane] = expf(x0);
                sExpG[lane + 32] = expf(x1);
                sInvExpG[lane] = expf(-x0);
                sInvExpG[lane + 32] = expf(-x1);
                const int last_idx = n_tok - 1;
                const float g_last = __shfl_sync(0xffffffffu, (last_idx < 32) ? x0 : x1, last_idx & 31);
                sExpLastMinus[lane] = (lane < n_tok) ? expf(g_last - x0) : 0.0f;
                sExpLastMinus[lane + 32] = (lane + 32 < n_tok) ? expf(g_last - x1) : 0.0f;
            }
            __syncthreads();
        }

        // ── 2. Parallel KK^T (warps 0..7 -> sT32) and QK^T (warps 8..15 -> sA) ──
        {
            const int is_qk = wid >> 3;
            const int lwid = wid & 7;
            static constexpr int kM0[8] = {0, 16, 16, 32, 32, 48, 48, 48};
            static constexpr int kN0[8] = {0,  0, 16,  0, 24,  0, 24, 48};
            static constexpr int kNJ[8] = {2,  2,  2,  3,  3,  3,  3,  2};
            const int m0 = kM0[lwid];
            const int n0 = kN0[lwid];
            const int n_j = kNJ[lwid];
            const __nv_bfloat16* const sLhs = is_qk ? sQ : sK;

            float acc[3][4];
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

            const int a_r = m0 + (lane & 15);
            const int a_c = (lane >> 4) * 8;
            const int b_r_off = lane & 7;
            const int b_c_off = ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int k0 = 0; k0 < DK; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(sLhs + swz128(a_r, k0 + a_c)));
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    if (j < n_j) {
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, smem_u32(sK + swz128(n0 + j * 8 + b_r_off, k0 + b_c_off)));
                        mma_bf16(acc[j], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            const int row0 = m0 + gid;
            const int row1 = row0 + 8;
            const bool fast_exp = (sG[n_tok - 1] > -40.0f);
            if (!is_qk) {
                const float b_r0 = sBeta[row0];
                const float b_r1 = sBeta[row1];
                if (fast_exp) {
                    const float beg_r0 = b_r0 * sExpG[row0];
                    const float beg_r1 = b_r1 * sExpG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            const float ie0 = sInvExpG[col0];
                            const float ie1 = sInvExpG[col1];
                            sT32[row0 * T32_LD + col0] = (row0 > col0) ? (beg_r0 * ie0 * acc[j][0]) : 0.0f;
                            sT32[row0 * T32_LD + col1] = (row0 > col1) ? (beg_r0 * ie1 * acc[j][1]) : 0.0f;
                            sT32[row1 * T32_LD + col0] = (row1 > col0) ? (beg_r1 * ie0 * acc[j][2]) : 0.0f;
                            sT32[row1 * T32_LD + col1] = (row1 > col1) ? (beg_r1 * ie1 * acc[j][3]) : 0.0f;
                        }
                    }
                } else {
                    const float g_r0 = sG[row0], g_r1 = sG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            sT32[row0 * T32_LD + col0] = (row0 > col0) ? (b_r0 * __expf(g_r0 - sG[col0]) * acc[j][0]) : 0.0f;
                            sT32[row0 * T32_LD + col1] = (row0 > col1) ? (b_r0 * __expf(g_r0 - sG[col1]) * acc[j][1]) : 0.0f;
                            sT32[row1 * T32_LD + col0] = (row1 > col0) ? (b_r1 * __expf(g_r1 - sG[col0]) * acc[j][2]) : 0.0f;
                            sT32[row1 * T32_LD + col1] = (row1 > col1) ? (b_r1 * __expf(g_r1 - sG[col1]) * acc[j][3]) : 0.0f;
                        }
                    }
                }
            } else {
                if (fast_exp) {
                    const float seg_r0 = inv_sqrt_d * sExpG[row0];
                    const float seg_r1 = inv_sqrt_d * sExpG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            const float ie0 = sInvExpG[col0], ie1 = sInvExpG[col1];
                            const float v00 = (row0 >= col0) ? (acc[j][0] * (seg_r0 * ie0)) : 0.0f;
                            const float v01 = (row0 >= col1) ? (acc[j][1] * (seg_r0 * ie1)) : 0.0f;
                            const float v10 = (row1 >= col0) ? (acc[j][2] * (seg_r1 * ie0)) : 0.0f;
                            const float v11 = (row1 >= col1) ? (acc[j][3] * (seg_r1 * ie1)) : 0.0f;
                            *reinterpret_cast<uint32_t*>(sA + swz64(row0, col0)) = pack_bf16x2(v00, v01);
                            *reinterpret_cast<uint32_t*>(sA + swz64(row1, col0)) = pack_bf16x2(v10, v11);
                        }
                    }
                } else {
                    const float g_r0 = sG[row0], g_r1 = sG[row1];
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        if (j < n_j) {
                            const int col0 = n0 + j * 8 + 2 * tig;
                            const int col1 = col0 + 1;
                            const float v00 = (row0 >= col0) ? (acc[j][0] * __expf(g_r0 - sG[col0]) * inv_sqrt_d) : 0.0f;
                            const float v01 = (row0 >= col1) ? (acc[j][1] * __expf(g_r0 - sG[col1]) * inv_sqrt_d) : 0.0f;
                            const float v10 = (row1 >= col0) ? (acc[j][2] * __expf(g_r1 - sG[col0]) * inv_sqrt_d) : 0.0f;
                            const float v11 = (row1 >= col1) ? (acc[j][3] * __expf(g_r1 - sG[col1]) * inv_sqrt_d) : 0.0f;
                            *reinterpret_cast<uint32_t*>(sA + swz64(row0, col0)) = pack_bf16x2(v00, v01);
                            *reinterpret_cast<uint32_t*>(sA + swz64(row1, col0)) = pack_bf16x2(v10, v11);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // ── 3. Warps 0..3 invert (I + M) via TF32 TC while warps 4..15 run Q @ S_w ──
        float o_acc[4][4];
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            o_acc[m][0] = o_acc[m][1] = o_acc[m][2] = o_acc[m][3] = 0.0f;
        const bool inv_warp = (wid < 4);
        const int qs_a_r_off = lane & 15;
        const int qs_a_c_off = (lane >> 4) * 8;
        auto accumulate_q_s = [&]() {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                state_tile_to_b_bf16(S[ks], gid, tig, b0, b1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_u32(sQ + swz128(m * 16 + qs_a_r_off, ks * 16 + qs_a_c_off)));
                    mma_bf16(o_acc[m], a0, a1, a2, a3, b0, b1);
                }
            }
        };
        if (inv_warp) {
            if (lane < 16) {
                const int b0 = wid * 16;
                const int c = lane;
                float mrow[16];
                mrow[0] = 0.0f;
                #pragma unroll
                for (int r = 1; r < 16; ++r)
                    mrow[r] = (c < r) ? sT32[(b0 + r) * T32_LD + (b0 + c)] : 0.0f;
                float t[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) t[i] = (i == c) ? 1.0f : 0.0f;
                if (c == 0) sT32[b0 * T32_LD + b0] = 1.0f;
                #pragma unroll
                for (int r = 1; r < 16; ++r) {
                    const float m_rc = mrow[r];
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < r; ++k) {
                        const float m_rk = __shfl_sync(0x0000ffffu, m_rc, k);
                        sum = __fmaf_rn(m_rk, t[k], sum);
                    }
                    if (c < r) t[r] = -sum;
                    if (c <= r) sT32[(b0 + r) * T32_LD + (b0 + c)] = t[r];
                }
            }
            named_bar(1u, 128u);

            const int pair = wid >> 1;
            const int n_tile = wid & 1;
            const int pb0 = pair * 32;
            const int pb1 = pb0 + 16;
            const int pc_base = n_tile * 8;
            {
                float p_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = f32_to_tf32(sT32[(pb1 + gid) * T32_LD + (pb1 + k0 + tig)]);
                    const uint32_t a1 = f32_to_tf32(sT32[(pb1 + gid + 8) * T32_LD + (pb1 + k0 + tig)]);
                    const uint32_t a2 = f32_to_tf32(sT32[(pb1 + gid) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const uint32_t a3 = f32_to_tf32(sT32[(pb1 + gid + 8) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const uint32_t lb0 = f32_to_tf32(sT32[(pb1 + k0 + tig) * T32_LD + (pb0 + pc_base + gid)]);
                    const uint32_t lb1 = f32_to_tf32(sT32[(pb1 + k0 + tig + 4) * T32_LD + (pb0 + pc_base + gid)]);
                    mma_tf32(p_acc, a0, a1, a2, a3, lb0, lb1);
                }
                sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2)]         = -p_acc[0];
                sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2 + 1)]     = -p_acc[1];
                sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2)]     = -p_acc[2];
                sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2 + 1)] = -p_acc[3];
            }
            named_bar(1u, 128u);
            {
                float q_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = f32_to_tf32(sT32[(pb0 + gid) * T32_LD + (pb1 + k0 + tig)]);
                    const uint32_t a1 = f32_to_tf32(sT32[(pb0 + gid + 8) * T32_LD + (pb1 + k0 + tig)]);
                    const uint32_t a2 = f32_to_tf32(sT32[(pb0 + gid) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const uint32_t a3 = f32_to_tf32(sT32[(pb0 + gid + 8) * T32_LD + (pb1 + k0 + tig + 4)]);
                    const uint32_t lb0 = f32_to_tf32(sT32[(pb0 + k0 + tig) * T32_LD + (pb0 + pc_base + gid)]);
                    const uint32_t lb1 = f32_to_tf32(sT32[(pb0 + k0 + tig + 4) * T32_LD + (pb0 + pc_base + gid)]);
                    mma_tf32(q_acc, a0, a1, a2, a3, lb0, lb1);
                }
                sT32[(pb1 + gid) * T32_LD + (pb0 + pc_base + tig * 2)]         = q_acc[0];
                sT32[(pb1 + gid) * T32_LD + (pb0 + pc_base + tig * 2 + 1)]     = q_acc[1];
                sT32[(pb1 + gid + 8) * T32_LD + (pb0 + pc_base + tig * 2)]     = q_acc[2];
                sT32[(pb1 + gid + 8) * T32_LD + (pb0 + pc_base + tig * 2 + 1)] = q_acc[3];
            }
            named_bar(1u, 128u);
            sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2)]         = 0.0f;
            sT32[(pb0 + gid) * T32_LD + (pb1 + pc_base + tig * 2 + 1)]     = 0.0f;
            sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2)]     = 0.0f;
            sT32[(pb0 + gid + 8) * T32_LD + (pb1 + pc_base + tig * 2 + 1)] = 0.0f;
            named_bar(1u, 128u);

            const int cc_base = wid * 8;
            {
                float p_acc[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    p_acc[h][0] = p_acc[h][1] = p_acc[h][2] = p_acc[h][3] = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    const uint32_t lb0 = f32_to_tf32(sT32[(32 + k0 + tig) * T32_LD + (cc_base + gid)]);
                    const uint32_t lb1 = f32_to_tf32(sT32[(32 + k0 + tig + 4) * T32_LD + (cc_base + gid)]);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r_base = h * 16;
                        const uint32_t a0 = f32_to_tf32(sT32[(32 + r_base + gid) * T32_LD + (32 + k0 + tig)]);
                        const uint32_t a1 = f32_to_tf32(sT32[(32 + r_base + gid + 8) * T32_LD + (32 + k0 + tig)]);
                        const uint32_t a2 = f32_to_tf32(sT32[(32 + r_base + gid) * T32_LD + (32 + k0 + tig + 4)]);
                        const uint32_t a3 = f32_to_tf32(sT32[(32 + r_base + gid + 8) * T32_LD + (32 + k0 + tig + 4)]);
                        mma_tf32(p_acc[h], a0, a1, a2, a3, lb0, lb1);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_base = h * 16;
                    sT32[(r_base + gid) * T32_LD + (32 + cc_base + tig * 2)]         = -p_acc[h][0];
                    sT32[(r_base + gid) * T32_LD + (32 + cc_base + tig * 2 + 1)]     = -p_acc[h][1];
                    sT32[(r_base + gid + 8) * T32_LD + (32 + cc_base + tig * 2)]     = -p_acc[h][2];
                    sT32[(r_base + gid + 8) * T32_LD + (32 + cc_base + tig * 2 + 1)] = -p_acc[h][3];
                }
            }
            named_bar(1u, 128u);
            {
                float q_acc[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    q_acc[h][0] = q_acc[h][1] = q_acc[h][2] = q_acc[h][3] = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 32; k0 += 8) {
                    const uint32_t lb0 = f32_to_tf32(sT32[(k0 + tig) * T32_LD + (cc_base + gid)]);
                    const uint32_t lb1 = f32_to_tf32(sT32[(k0 + tig + 4) * T32_LD + (cc_base + gid)]);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int r_base = h * 16;
                        const uint32_t a0 = f32_to_tf32(sT32[(r_base + gid) * T32_LD + (32 + k0 + tig)]);
                        const uint32_t a1 = f32_to_tf32(sT32[(r_base + gid + 8) * T32_LD + (32 + k0 + tig)]);
                        const uint32_t a2 = f32_to_tf32(sT32[(r_base + gid) * T32_LD + (32 + k0 + tig + 4)]);
                        const uint32_t a3 = f32_to_tf32(sT32[(r_base + gid + 8) * T32_LD + (32 + k0 + tig + 4)]);
                        mma_tf32(q_acc[h], a0, a1, a2, a3, lb0, lb1);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_base = h * 16;
                    sT32[(32 + r_base + gid) * T32_LD + (cc_base + tig * 2)]         = q_acc[h][0];
                    sT32[(32 + r_base + gid) * T32_LD + (cc_base + tig * 2 + 1)]     = q_acc[h][1];
                    sT32[(32 + r_base + gid + 8) * T32_LD + (cc_base + tig * 2)]     = q_acc[h][2];
                    sT32[(32 + r_base + gid + 8) * T32_LD + (cc_base + tig * 2 + 1)] = q_acc[h][3];
                }
            }
        } else {
            accumulate_q_s();
        }
        __syncthreads();

        // ── 4. Pack T_V = T * diag(beta) and T_W = T * diag(beta * exp(G)) ──
        {
            const int r = tid >> 3;
            const int c0 = (tid & 7) * 8;
            __nv_bfloat16 hv[8], hw[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = c0 + e;
                const float tv = (r >= col) ? (sT32[r * T32_LD + col] * sBeta[col]) : 0.0f;
                hv[e] = __float2bfloat16_rn(tv);
                hw[e] = __float2bfloat16_rn(tv * sExpG[col]);
            }
            *reinterpret_cast<uint4*>(sTV + swz64(r, c0)) = *reinterpret_cast<const uint4*>(hv);
            *reinterpret_cast<uint4*>(sTW + swz64(r, c0)) = *reinterpret_cast<const uint4*>(hw);
        }
        __syncthreads();

        // ── 5. Compute W = sTW @ sK -> sW[64][128] ──
        {
            const int grp = wid >> 3;
            const int n0 = (wid & 7) * 16;
            const int m_lo = grp * 16;
            const int m_hi = (3 - grp) * 16;
            float w_lo[2][4], w_hi[2][4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                w_lo[j][0] = w_lo[j][1] = w_lo[j][2] = w_lo[j][3] = 0.0f;
                w_hi[j][0] = w_hi[j][1] = w_hi[j][2] = w_hi[j][3] = 0.0f;
            }
            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                if (k0 <= m_hi) {
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x2_trans(b00, b01, smem_u32(sK + swz128(k0 + b_r_off, n0)));
                    ldmatrix_x2_trans(b10, b11, smem_u32(sK + swz128(k0 + b_r_off, n0 + 8)));
                    if (k0 <= m_lo) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTW + swz64(m_lo + a_r_off, k0 + a_c_off)));
                        mma_bf16(w_lo[0], a0, a1, a2, a3, b00, b01);
                        mma_bf16(w_lo[1], a0, a1, a2, a3, b10, b11);
                    }
                    {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTW + swz64(m_hi + a_r_off, k0 + a_c_off)));
                        mma_bf16(w_hi[0], a0, a1, a2, a3, b00, b01);
                        mma_bf16(w_hi[1], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            const int rlo0 = m_lo + gid, rlo1 = rlo0 + 8;
            const int rhi0 = m_hi + gid, rhi1 = rhi0 + 8;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = n0 + j * 8 + 2 * tig;
                *reinterpret_cast<uint32_t*>(sW + swz128(rlo0, col)) = pack_bf16x2(w_lo[j][0], w_lo[j][1]);
                *reinterpret_cast<uint32_t*>(sW + swz128(rlo1, col)) = pack_bf16x2(w_lo[j][2], w_lo[j][3]);
                *reinterpret_cast<uint32_t*>(sW + swz128(rhi0, col)) = pack_bf16x2(w_hi[j][0], w_hi[j][1]);
                *reinterpret_cast<uint32_t*>(sW + swz128(rhi1, col)) = pack_bf16x2(w_hi[j][2], w_hi[j][3]);
            }
        }
        __syncthreads();

        // ── 6. Compute U_w = sTV @ sV_w - sW @ S_w -> overwrite sV[:, 8*wid..8*wid+7] ──
        {
            float u_acc[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                u_acc[m][0] = u_acc[m][1] = u_acc[m][2] = u_acc[m][3] = 0.0f;
            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128(k0 + b_r_off, wid * 8)));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m * 16 + 15 >= k0) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sTV + swz64(m * 16 + a_r_off, k0 + a_c_off)));
                        mma_bf16(u_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                u_acc[m][0] = -u_acc[m][0]; u_acc[m][1] = -u_acc[m][1];
                u_acc[m][2] = -u_acc[m][2]; u_acc[m][3] = -u_acc[m][3];
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                state_tile_to_b_bf16(S[ks], gid, tig, b0, b1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(sW + swz128(m * 16 + a_r_off, ks * 16 + a_c_off)));
                    mma_bf16(u_acc[m], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncwarp();
            const int col = wid * 8 + 2 * tig;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r0 = m * 16 + gid, r1 = r0 + 8;
                *reinterpret_cast<uint32_t*>(sV + swz128(r0, col)) = pack_bf16x2(-u_acc[m][0], -u_acc[m][1]);
                *reinterpret_cast<uint32_t*>(sV + swz128(r1, col)) = pack_bf16x2(-u_acc[m][2], -u_acc[m][3]);
            }
        }
        __syncwarp();

        // ── 7. Compute O_w = diag(exp(G)/sqrt(D)) * (sQ @ S_w) + sA @ U_w -> BF16 or MXFP8 ──
        if constexpr (FUSE_MX) {
            __syncthreads();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * THREADS;
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const bool ok = (r < n_tok);
                const unsigned long long z_off = ok
                    ? ((unsigned long long)(t0 + r) * qk_stride + (unsigned int)vh * DV + c8 * 8)
                    : 0ull;
                cp_async_16_hint(sW + r * DV + c8 * 8, z_base + z_off, ok, pol_ef);
            }
            cp_async_commit();
        }
        {
            if (inv_warp) accumulate_q_s();
            const int a_r_off = lane & 15;
            const int a_c_off = (lane >> 4) * 8;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sc0 = sExpG[m * 16 + gid] * inv_sqrt_d;
                const float sc1 = sExpG[m * 16 + gid + 8] * inv_sqrt_d;
                o_acc[m][0] *= sc0; o_acc[m][1] *= sc0;
                o_acc[m][2] *= sc1; o_acc[m][3] *= sc1;
            }
            const int b_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128(k0 + b_r_off, wid * 8)));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m * 16 + 15 >= k0) {
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, smem_u32(sA + swz64(m * 16 + a_r_off, k0 + a_c_off)));
                        mma_bf16(o_acc[m], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if constexpr (FUSE_MX) {
                // Stage O[64][128] linearly into dead sTV+sTW (16 KiB contiguous).
                __nv_bfloat16* const sO_stage = sTV;
                const int l_col = wid * 8 + 2 * tig;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid, r1 = r0 + 8;
                    *reinterpret_cast<uint32_t*>(sO_stage + r0 * DV + l_col) =
                        pack_bf16x2(o_acc[m][0], o_acc[m][1]);
                    *reinterpret_cast<uint32_t*>(sO_stage + r1 * DV + l_col) =
                        pack_bf16x2(o_acc[m][2], o_acc[m][3]);
                }
                cp_async_wait<0>();
                __syncthreads();

                const unsigned int hwid = (unsigned int)tid >> 4;
                const unsigned int q = (unsigned int)tid & 15u;
                const unsigned int blk = (unsigned int)vh * 4u + (q >> 2);
                const unsigned int total_blks = (unsigned int)out_stride >> 5;
                #pragma unroll 1
                for (int r = (int)hwid; r < n_tok; r += 32) {
                    float fv[8], gv[8];
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(sO_stage + r * DV + q * 8u), fv);
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(sW + r * DV + q * 8u), gv);
                    float sq = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) sq = __fmaf_rn(fv[c], fv[c], sq);
                    sq += __shfl_xor_sync(hmask, sq, 8);
                    sq += __shfl_xor_sync(hmask, sq, 4);
                    sq += __shfl_xor_sync(hmask, sq, 2);
                    sq += __shfl_xor_sync(hmask, sq, 1);
                    const float rms = rsqrtf(sq * (1.0f / 128.0f) + norm_eps);
                    float vs[8];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float s = 1.0f / (1.0f + expf(-gv[c]));
                        vs[c] = __bfloat162float(__float2bfloat16_rn(fv[c] * rms * sNormW[q * 8u + c] * s));
                    }
                    uint2 q_packed;
                    const unsigned char sc = mx_quant8_quad_mask(vs, q_packed, hmask);
                    const unsigned int abs_row = t0 + (unsigned int)r;
                    store_u2_hint(
                        mx_q + (size_t)abs_row * out_stride + (size_t)vh * DV + (size_t)q * 8u,
                        q_packed, pol_ef);
                    if ((q & 3u) == 0u) {
                        mx_sf[mx_sf_offset(abs_row, blk, sf_inner_pad)] = sc;
                        if (blk + 1u == total_blks) {
                            mx_sf_zero_pad(mx_sf, abs_row, total_blks, sf_inner_pad);
                        }
                    }
                }
            } else {
                const int l_col = wid * 8 + 2 * tig;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r0 = m * 16 + gid, r1 = r0 + 8;
                    if (r0 < n_tok) {
                        *reinterpret_cast<uint32_t*>(og + (unsigned long long)(t0 + r0) * out_stride + l_col) =
                            pack_bf16x2(o_acc[m][0], o_acc[m][1]);
                    }
                    if (r1 < n_tok) {
                        *reinterpret_cast<uint32_t*>(og + (unsigned long long)(t0 + r1) * out_stride + l_col) =
                            pack_bf16x2(o_acc[m][2], o_acc[m][3]);
                    }
                }
            }
        }

        // Scale sK by exp(G_{n_tok-1} - G[r]) and decay S before the Step 7->8 barrier.
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * THREADS;
            const int r = idx >> 4;
            const int c8 = idx & 15;
            __nv_bfloat16* p = sK + swz128(r, c8 * 8);
            const float sc = sExpLastMinus[r];
            uint4 raw = *reinterpret_cast<const uint4*>(p);
            raw.x = scale_bf16x2(raw.x, sc);
            raw.y = scale_bf16x2(raw.y, sc);
            raw.z = scale_bf16x2(raw.z, sc);
            raw.w = scale_bf16x2(raw.w, sc);
            *reinterpret_cast<uint4*>(p) = raw;
        }
        const float g_decay = sExpG[n_tok - 1];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            S[ks][0] *= g_decay; S[ks][1] *= g_decay;
            S[ks][2] *= g_decay; S[ks][3] *= g_decay;
        }
        __syncthreads();

        // ── 8. Prefetch next chunk (if FUSE_CONV) and update S_w ──
        if constexpr (FUSE_CONV) {
            if (t0 + C < num_tokens) {
                load_raw_head_nocommit(sRawQ, kh * DK, t0 + C);
                load_raw_head_nocommit(sRawK, k_base_off + kh * DK, t0 + C);
                load_raw_v_split_nocommit(v_base_off + vh * DV, t0 + C);
                prefetch_gate_beta(t0 + C);
                cp_async_commit();
            }
        }
        {
            const int kt_t_off = ((lane >> 4) & 1) * 8 + (lane & 7);
            const int kt_d_off = ((lane >> 3) & 1) * 8;
            const int u_r_off = lane & 15;
            #pragma unroll
            for (int k0 = 0; k0 < C; k0 += 16) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, smem_u32(sV + swz128(k0 + u_r_off, wid * 8)));
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_trans(
                        a0, a1, a2, a3,
                        smem_u32(sK + swz128(k0 + kt_t_off, ks * 16 + kt_d_off))
                    );
                    mma_bf16(S[ks], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (!FUSE_CONV) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int r0 = ks * 16 + gid;
        const int r1 = r0 + 8;
        const int c0 = wid * 8 + 2 * tig;
        H_head[r0 * DV + c0] = S[ks][0];
        H_head[r0 * DV + c0 + 1] = S[ks][1];
        H_head[r1 * DV + c0] = S[ks][2];
        H_head[r1 * DV + c0 + 1] = S[ks][3];
    }
}

}  // namespace gdn_tc_fast

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_prefill(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size, unsigned int seq_len, unsigned int num_k_heads,
    unsigned int num_v_heads, unsigned int qk_stride, unsigned int v_stride,
    unsigned int gb_stride, unsigned int h_state_is_table,
    const int* __restrict__ cu_seqlens, unsigned int is_varlen,
    const float* const* __restrict__ h_init
) {
    gdn_tc_fast::body<false, false, false>(
        h_state, query, key, value, nullptr, nullptr, gate, beta, output,
        batch_size, seq_len, num_k_heads, num_v_heads, qk_stride, v_stride,
        gb_stride, h_state_is_table, cu_seqlens, is_varlen, h_init, nullptr);
}

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_prefill_capn(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int batch_size, unsigned int seq_len, unsigned int num_k_heads,
    unsigned int num_v_heads, unsigned int qk_stride, unsigned int v_stride,
    unsigned int gb_stride, unsigned int h_state_is_table,
    const int* __restrict__ cu_seqlens, unsigned int is_varlen,
    const float* const* __restrict__ h_init,
    const __grid_constant__ gdn_tc_fast::Caps caps
) {
    gdn_tc_fast::body<false, true, false>(
        h_state, query, key, value, nullptr, nullptr, gate, beta, output,
        batch_size, seq_len, num_k_heads, num_v_heads, qk_stride, v_stride,
        gb_stride, h_state_is_table, cu_seqlens, is_varlen, h_init, &caps);
}

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_conv_prefill(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ raw_qkvz,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int seq_len, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int qkvz_stride, unsigned int gb_stride
) {
    gdn_tc_fast::body<true, false, false>(
        h_state, raw_qkvz, nullptr, nullptr, conv_state, conv_weight, gate, beta, output,
        1u, seq_len, num_k_heads, num_v_heads, qkvz_stride, qkvz_stride,
        gb_stride, 0u, nullptr, 0u, nullptr, nullptr);
}

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_conv_prefill_capn(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ raw_qkvz,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ output,
    unsigned int seq_len, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int qkvz_stride, unsigned int gb_stride,
    const __grid_constant__ gdn_tc_fast::Caps caps
) {
    gdn_tc_fast::body<true, true, false>(
        h_state, raw_qkvz, nullptr, nullptr, conv_state, conv_weight, gate, beta, output,
        1u, seq_len, num_k_heads, num_v_heads, qkvz_stride, qkvz_stride,
        gb_stride, 0u, nullptr, 0u, nullptr, &caps);
}

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_conv_mx(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ raw_qkvz,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ norm_weight,
    unsigned char* __restrict__ mx_q,
    unsigned char* __restrict__ mx_sf,
    unsigned int seq_len, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int qkvz_stride, unsigned int gb_stride,
    float norm_eps, unsigned int sf_inner_pad
) {
    gdn_tc_fast::body<true, false, true>(
        h_state, raw_qkvz, nullptr, nullptr, conv_state, conv_weight, gate, beta, nullptr,
        1u, seq_len, num_k_heads, num_v_heads, qkvz_stride, qkvz_stride,
        gb_stride, 0u, nullptr, 0u, nullptr, nullptr,
        norm_weight, mx_q, mx_sf, norm_eps, sf_inner_pad);
}

extern "C" __global__ __launch_bounds__(gdn_tc_fast::THREADS, 1) void gdn_chunk_tc_f16_conv_mx_capn(
    float* __restrict__ h_state,
    const __nv_bfloat16* __restrict__ raw_qkvz,
    const float* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_weight,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ norm_weight,
    unsigned char* __restrict__ mx_q,
    unsigned char* __restrict__ mx_sf,
    unsigned int seq_len, unsigned int num_k_heads, unsigned int num_v_heads,
    unsigned int qkvz_stride, unsigned int gb_stride,
    float norm_eps, unsigned int sf_inner_pad,
    const __grid_constant__ gdn_tc_fast::Caps caps
) {
    gdn_tc_fast::body<true, true, true>(
        h_state, raw_qkvz, nullptr, nullptr, conv_state, conv_weight, gate, beta, nullptr,
        1u, seq_len, num_k_heads, num_v_heads, qkvz_stride, qkvz_stride,
        gb_stride, 0u, nullptr, 0u, nullptr, &caps,
        norm_weight, mx_q, mx_sf, norm_eps, sf_inner_pad);
}

// 1-us trailing/midchunk conv_state window snapshotter (d_conv == 4).
// Reads old conv_state and raw_qkvz[0..target_len), writes the 4-token window
// ending at `target_len` into `dst_state` (safe when `dst_state == src_state`).
extern "C" __global__ __launch_bounds__(256) void gdn_conv_state_snap4(
    float* __restrict__ dst_state,
    const float* __restrict__ src_state,
    const __nv_bfloat16* __restrict__ raw_qkvz,
    unsigned int conv_dim,
    unsigned int target_len,
    unsigned int qkvz_stride
) {
    const unsigned int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float out[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long long t = (long long)target_len - 4ll + (long long)k;
        if (t >= 0) {
            out[k] = __bfloat162float(raw_qkvz[(unsigned long long)t * qkvz_stride + ch]);
        } else {
            out[k] = src_state[(unsigned long long)ch * 4ull + (unsigned long long)(4ll + t)];
        }
    }
    float* dst = dst_state + (unsigned long long)ch * 4ull;
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = out[k];
}
