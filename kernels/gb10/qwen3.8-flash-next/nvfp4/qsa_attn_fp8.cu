// SPDX-License-Identifier: AGPL-3.0-only
//
// Prefill-only FP8 E4M3 QSA attention shadow for Qwen3.8-Flash-Next (TP2:
// nkv=1, nq<=16, hd=256, ratio=4). Keeps the paged decode KV cache 100% BF16.
//
// 1. `qsa_kv_to_fp8_contig`:
//    Reads paged BF16 K/V once per QSA layer per prefill chunk [0..total) and
//    writes:
//      - K_fp8[n_blocks*4, 256] (E4M3) + k_scale[n_blocks*4] (per-token amax/448)
//      - V_fp8[n_blocks, 256] (uint32_t packing 4 consecutive QSA-block tokens
//        into bytes 0..3) + v_scale[n_blocks*4] (per-token amax/448)
//    At 32K context, K_fp8 + V_fp8 is 16.8 MB (< 24 MB GB10 L2 -> L2 resident).
//
// 2. `qsa_prefill_attn_fp8_tp2`:
//    One 4-warp CTA (128 threads) per query row, BR=16 (nq=12), BC=32 (8 QSA
//    blocks), using `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`:
//      - Caches the row's 513 block IDs once in SMEM (`smem_list`).
//      - Double-buffers K in SMEM (`smem_K[2][32][272]`, 17.4 KB) and pipelines
//        V in SMEM (`smem_V[8][260]`, 8.3 KB, sharing union with `smem_Q` used
//        only at init) via 16B coalesced `cp.async.ca.shared.global`:
//          * V[i] loads during QK^T[i] + Softmax[i]
//          * K[i+1] loads during Softmax[i] + PV[i]
//        Zero global/L2 stalls inside QK^T or PV; 0-way SMEM bank conflicts.

#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ unsigned int fp8_pack4(float f0, float f1, float f2, float f3) {
    unsigned short h0, h1;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(f1), "f"(f0));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(f3), "f"(f2));
    return ((unsigned int)h1 << 16) | (unsigned int)h0;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Grid: (n_blocks, nkv, 1) where n_blocks = ceil(total / 4). Block: (128, 1, 1).
// Requires hd == 256. Paged KV pool layout: [page, block_size, nkv, 256].
static __device__ __forceinline__ void qsa_kv_to_fp8_contig_body(
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    unsigned char* __restrict__ k_fp8,       // [n_blocks * 4, 256] (for this kv head)
    unsigned int* __restrict__ v_fp8,        // [n_blocks, 256] (4 tok packed/u32)
    float* __restrict__ k_scale,             // [n_blocks * 4]
    float* __restrict__ v_scale,             // [n_blocks * 4]
    const unsigned int total,
    const unsigned int block_size,
    const unsigned int nkv,
    const unsigned int kvh
) {
    __shared__ unsigned char sV[4][256];

    const unsigned int blk = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int t = blk * 4u + warp_id;

    if (t < total) {
        const unsigned int pg = t / block_size;
        const unsigned int inb = t - pg * block_size;
        const size_t phys_off =
            (((size_t)(unsigned int)block_table[pg] * (size_t)block_size + (size_t)inb) * (size_t)nkv + (size_t)kvh) * 256u;

        // K: 8 BF16 elements per lane -> 256 dims across warp.
        const uint4 kw = *reinterpret_cast<const uint4*>(k_pool + phys_off + lane_id * 8u);
        float kf[8];
        kf[0] = __uint_as_float(kw.x << 16);
        kf[1] = __uint_as_float(kw.x & 0xFFFF0000u);
        kf[2] = __uint_as_float(kw.y << 16);
        kf[3] = __uint_as_float(kw.y & 0xFFFF0000u);
        kf[4] = __uint_as_float(kw.z << 16);
        kf[5] = __uint_as_float(kw.z & 0xFFFF0000u);
        kf[6] = __uint_as_float(kw.w << 16);
        kf[7] = __uint_as_float(kw.w & 0xFFFF0000u);

        float amax_k = fmaxf(
            fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3]))),
            fmaxf(fmaxf(fabsf(kf[4]), fabsf(kf[5])), fmaxf(fabsf(kf[6]), fabsf(kf[7])))
        );
        amax_k = warp_max_f32(amax_k);
        const float ks = amax_k * (1.0f / 448.0f);
        const float inv_ks = (amax_k > 0.0f) ? (448.0f / amax_k) : 0.0f;

        const unsigned int pk0 = fp8_pack4(kf[0] * inv_ks, kf[1] * inv_ks, kf[2] * inv_ks, kf[3] * inv_ks);
        const unsigned int pk1 = fp8_pack4(kf[4] * inv_ks, kf[5] * inv_ks, kf[6] * inv_ks, kf[7] * inv_ks);
        *reinterpret_cast<uint2*>(k_fp8 + (size_t)t * 256u + lane_id * 8u) = make_uint2(pk0, pk1);
        if (lane_id == 0u) k_scale[t] = ks;

        // V: 8 BF16 elements per lane -> stage in sV for 4-token transpose.
        const uint4 vw = *reinterpret_cast<const uint4*>(v_pool + phys_off + lane_id * 8u);
        float vf[8];
        vf[0] = __uint_as_float(vw.x << 16);
        vf[1] = __uint_as_float(vw.x & 0xFFFF0000u);
        vf[2] = __uint_as_float(vw.y << 16);
        vf[3] = __uint_as_float(vw.y & 0xFFFF0000u);
        vf[4] = __uint_as_float(vw.z << 16);
        vf[5] = __uint_as_float(vw.z & 0xFFFF0000u);
        vf[6] = __uint_as_float(vw.w << 16);
        vf[7] = __uint_as_float(vw.w & 0xFFFF0000u);

        float amax_v = fmaxf(
            fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))),
            fmaxf(fmaxf(fabsf(vf[4]), fabsf(vf[5])), fmaxf(fabsf(vf[6]), fabsf(vf[7])))
        );
        amax_v = warp_max_f32(amax_v);
        const float vs = amax_v * (1.0f / 448.0f);
        const float inv_vs = (amax_v > 0.0f) ? (448.0f / amax_v) : 0.0f;

        const unsigned int pv0 = fp8_pack4(vf[0] * inv_vs, vf[1] * inv_vs, vf[2] * inv_vs, vf[3] * inv_vs);
        const unsigned int pv1 = fp8_pack4(vf[4] * inv_vs, vf[5] * inv_vs, vf[6] * inv_vs, vf[7] * inv_vs);
        *reinterpret_cast<uint2*>(&sV[warp_id][lane_id * 8u]) = make_uint2(pv0, pv1);
        if (lane_id == 0u) v_scale[t] = vs;
    } else {
        *reinterpret_cast<uint2*>(k_fp8 + (size_t)t * 256u + lane_id * 8u) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sV[warp_id][lane_id * 8u]) = make_uint2(0u, 0u);
        if (lane_id == 0u) {
            k_scale[t] = 0.0f;
            v_scale[t] = 0.0f;
        }
    }
    __syncthreads();

    // Transpose 4x256 bytes into 256 packed uint32_t words for direct PV MMA B-loads.
    #pragma unroll
    for (unsigned int d = tid; d < 256u; d += 128u) {
        const unsigned int packed = (unsigned int)sV[0][d]
            | ((unsigned int)sV[1][d] << 8)
            | ((unsigned int)sV[2][d] << 16)
            | ((unsigned int)sV[3][d] << 24);
        v_fp8[(size_t)blk * 256u + d] = packed;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
qsa_kv_to_fp8_contig(
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    unsigned char* __restrict__ k_fp8,
    unsigned int* __restrict__ v_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const unsigned int total,
    const unsigned int block_size
) {
    qsa_kv_to_fp8_contig_body(k_pool, v_pool, block_table, k_fp8, v_fp8, k_scale, v_scale, total, block_size, 1u, 0u);
}

extern "C" __global__ void __launch_bounds__(128, 4)
qsa_kv_to_fp8_contig_nkv(
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    unsigned char* __restrict__ k_fp8,
    unsigned int* __restrict__ v_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const unsigned int total,
    const unsigned int block_size,
    const unsigned int nkv,
    const unsigned int n_blocks
) {
    const unsigned int kvh = blockIdx.y;
    const size_t total_pad = (size_t)n_blocks * 4u;
    qsa_kv_to_fp8_contig_body(
        k_pool,
        v_pool,
        block_table,
        k_fp8 + (size_t)kvh * total_pad * 256u,
        v_fp8 + (size_t)kvh * (size_t)n_blocks * 256u,
        k_scale + (size_t)kvh * total_pad,
        v_scale + (size_t)kvh * total_pad,
        total,
        block_size,
        nkv,
        kvh
    );
}

#define QFP8_HD 256u
#define QFP8_K_STRIDE 272u  // 256 + 16B pad -> 68 u32s/row, 0-way bank conflicts
#define QFP8_V_STRIDE 260u  // 256 + 4 u32s (16B) pad -> 0-way bank conflicts
#define QFP8_BC 32u         // 8 QSA blocks per iteration
#define QFP8_MAX_LIST 520u  // up to 512 topk + 1 tail + 7 padding for 8-block tiles

static __device__ __forceinline__ void qsa_prefill_attn_fp8_body(
    const __nv_bfloat16* __restrict__ q_row_ptr, // [gqa, 256]
    const unsigned char* __restrict__ k_fp8,     // [n_blocks * 4, 256]
    const unsigned int* __restrict__ v_fp8,      // [n_blocks, 256]
    const float* __restrict__ k_scale,           // [n_blocks * 4]
    const float* __restrict__ v_scale,           // [n_blocks * 4]
    const int* __restrict__ my_list,             // [topk]
    __nv_bfloat16* __restrict__ o_row_ptr,       // [gqa, 256]
    const unsigned int pos,
    const unsigned int topk,
    const unsigned int nq,
    const float inv_sqrt_d
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid_in_group = lane_id & 3u;

    const unsigned int complete = (pos + 1u) >> 2;
    const unsigned int tail = (pos + 1u) & 3u;
    const unsigned int seq_len = topk * 4u + tail;
    if (seq_len == 0u) return;
    const unsigned int num_kv_blocks = (seq_len + QFP8_BC - 1u) / QFP8_BC;

    __shared__ __align__(16) unsigned char smem_K[2][QFP8_BC][QFP8_K_STRIDE];
    // smem_Q (4 KB) is only live during init; alias with smem_V (8.3 KB) for the main loop.
    __shared__ __align__(16) union {
        unsigned char q[16][QFP8_HD];
        unsigned int v[8][QFP8_V_STRIDE];
    } smem_qv;
    __shared__ unsigned int smem_list[QFP8_MAX_LIST];
    __shared__ float smem_Qscale[16];
    __shared__ float smem_S[16][36];
    __shared__ __align__(16) unsigned char smem_P[16][36];
    __shared__ float smem_Ks[2][QFP8_BC];
    __shared__ float smem_Vs[2][QFP8_BC];
    __shared__ float smem_Pscale[16];
    __shared__ float smem_exp_old[16];
    __shared__ float smem_l[16];

    // ── 0. Cache row's block list once in SMEM ──
    for (unsigned int i = tid; i < QFP8_MAX_LIST; i += 128u) {
        unsigned int b = 0u;
        if (i < topk) {
            const int v = my_list[i];
            b = (v >= 0) ? (unsigned int)v : 0u;
        } else if (i == topk && tail > 0u) {
            b = complete;
        }
        smem_list[i] = b;
    }

    // ── 1. Quantize Q[r, 0..nq-1, 0..255] -> smem_qv.q + smem_Qscale (with inv_sqrt_d) ──
    #pragma unroll
    for (unsigned int hi = 0u; hi < 4u; ++hi) {
        const unsigned int h = warp_id * 4u + hi;
        if (h < nq) {
            const uint4 qw = *reinterpret_cast<const uint4*>(q_row_ptr + (size_t)h * QFP8_HD + lane_id * 8u);
            float qf_val[8];
            qf_val[0] = __uint_as_float(qw.x << 16);
            qf_val[1] = __uint_as_float(qw.x & 0xFFFF0000u);
            qf_val[2] = __uint_as_float(qw.y << 16);
            qf_val[3] = __uint_as_float(qw.y & 0xFFFF0000u);
            qf_val[4] = __uint_as_float(qw.z << 16);
            qf_val[5] = __uint_as_float(qw.z & 0xFFFF0000u);
            qf_val[6] = __uint_as_float(qw.w << 16);
            qf_val[7] = __uint_as_float(qw.w & 0xFFFF0000u);

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(qf_val[0]), fabsf(qf_val[1])), fmaxf(fabsf(qf_val[2]), fabsf(qf_val[3]))),
                fmaxf(fmaxf(fabsf(qf_val[4]), fabsf(qf_val[5])), fmaxf(fabsf(qf_val[6]), fabsf(qf_val[7])))
            );
            amax = warp_max_f32(amax);
            const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            const unsigned int pq0 = fp8_pack4(
                qf_val[0] * inv_qs, qf_val[1] * inv_qs, qf_val[2] * inv_qs, qf_val[3] * inv_qs);
            const unsigned int pq1 = fp8_pack4(
                qf_val[4] * inv_qs, qf_val[5] * inv_qs, qf_val[6] * inv_qs, qf_val[7] * inv_qs);
            *reinterpret_cast<uint2*>(&smem_qv.q[h][lane_id * 8u]) = make_uint2(pq0, pq1);
            if (lane_id == 0u) {
                smem_Qscale[h] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
            }
        } else {
            *reinterpret_cast<uint2*>(&smem_qv.q[h][lane_id * 8u]) = make_uint2(0u, 0u);
            if (lane_id == 0u) smem_Qscale[h] = 0.0f;
        }
    }
    __syncthreads();

    // Load Q fragments into registers once for all warps (32 regs/thread),
    // freeing smem_qv for smem_qv.v during the main loop.
    unsigned int qf[8][4];
    #pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + tid_in_group * 4u;
        const unsigned int k1 = k0 + 16u;
        qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id][k0]);
        qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id + 8u][k0]);
        qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id][k1]);
        qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id + 8u][k1]);
    }
    const float qs0 = smem_Qscale[group_id];
    const float qs1 = smem_Qscale[group_id + 8u];

    // ── 2. Preload K tile 0 into buf 0 ──
    {
        #pragma unroll
        for (unsigned int c = 0u; c < 4u; ++c) {
            const unsigned int idx = c * 128u + tid;
            const unsigned int row = idx >> 4;
            const unsigned int col16 = (idx & 15u) << 4;
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_K[0][row][col16]);
            if (row < seq_len) {
                const size_t tok = (size_t)smem_list[row >> 2] * 4u + (row & 3u);
                const void* gmem = (const void*)(k_fp8 + tok * QFP8_HD + col16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
            } else {
                *reinterpret_cast<uint4*>(&smem_K[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 32u) {
            if (tid < seq_len) {
                const size_t tok = (size_t)smem_list[tid >> 2] * 4u + (tid & 3u);
                smem_Ks[0][tid] = k_scale[tok];
                smem_Vs[0][tid] = v_scale[tok];
            } else {
                smem_Ks[0][tid] = 0.0f;
                smem_Vs[0][tid] = 0.0f;
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // Per-warp online softmax state for its 4 owned heads (h = warp_id*4 + hi).
    float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Per-warp PV accumulators: 8 N-tiles (64 dims/warp).
    float acc_o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc_o[nt][0] = 0.0f; acc_o[nt][1] = 0.0f;
        acc_o[nt][2] = 0.0f; acc_o[nt][3] = 0.0f;
    }

    const unsigned int pv_n_start = warp_id * 8u;
    const unsigned int qk_n_col = warp_id * 8u + group_id;
    const unsigned int qk_c0 = warp_id * 8u + tid_in_group * 2u;
    const unsigned int qk_c1 = qk_c0 + 1u;

    // ── 3. Main KV loop over 32-token (8-QSA-block) tiles ──
    for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
        const unsigned int buf = kv_block & 1u;
        const unsigned int next_buf = buf ^ 1u;
        const unsigned int kv_start = kv_block * QFP8_BC;
        const unsigned int kv_b0 = kv_start >> 2;
        const unsigned int kv_len = min(QFP8_BC, seq_len - kv_start);
        const bool has_next = (kv_block + 1u < num_kv_blocks);

        // ── 3a. Issue async V[kv_block] load into smem_qv.v (overlaps QK^T + Softmax) ──
        #pragma unroll
        for (unsigned int c = 0u; c < 4u; ++c) {
            const unsigned int idx = c * 128u + tid;  // 0..511: 8 blocks x 64 chunks of 16B (4 u32)
            const unsigned int lb = idx >> 6;
            const unsigned int d4 = (idx & 63u) << 2;
            const unsigned int blk = smem_list[kv_b0 + lb];
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_qv.v[lb][d4]);
            const void* gmem = (const void*)(v_fp8 + (size_t)blk * QFP8_HD + d4);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
        }
        asm volatile("cp.async.commit_group;");  // group: V[kv_block]

        // ── 3b. QK^T (all 4 warps: warp w owns N-tile w) ──
        float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned char* k_row = &smem_K[buf][qk_n_col][0];
        #pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            const unsigned int k0 = ks * 32u + tid_in_group * 4u;
            const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
            const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
#if __CUDA_ARCH__ >= 1200
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3]),
                  "r"(0x7fu)
            );
#else
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3])
            );
#endif
        }

        const float ks0 = smem_Ks[buf][qk_c0];
        const float ks1 = smem_Ks[buf][qk_c1];
        const bool live_h0 = group_id < nq;
        const bool live_h1 = (group_id + 8u) < nq;
        smem_S[group_id][qk_c0]      = (live_h0 && qk_c0 < kv_len) ? (acc_s[0] * qs0 * ks0) : -1e30f;
        smem_S[group_id][qk_c1]      = (live_h0 && qk_c1 < kv_len) ? (acc_s[1] * qs0 * ks1) : -1e30f;
        smem_S[group_id + 8u][qk_c0] = (live_h1 && qk_c0 < kv_len) ? (acc_s[2] * qs1 * ks0) : -1e30f;
        smem_S[group_id + 8u][qk_c1] = (live_h1 && qk_c1 < kv_len) ? (acc_s[3] * qs1 * ks1) : -1e30f;

        __syncthreads();

        // ── 3c. Issue async K[kv_block + 1] load into next_buf (overlaps Softmax + PV) ──
        if (has_next) {
            const unsigned int next_start = (kv_block + 1u) * QFP8_BC;
            const unsigned int next_b0 = next_start >> 2;
            #pragma unroll
            for (unsigned int c = 0u; c < 4u; ++c) {
                const unsigned int idx = c * 128u + tid;
                const unsigned int row = idx >> 4;
                const unsigned int col16 = (idx & 15u) << 4;
                const unsigned int smem_addr = __cvta_generic_to_shared(&smem_K[next_buf][row][col16]);
                if (next_start + row < seq_len) {
                    const size_t tok = (size_t)smem_list[next_b0 + (row >> 2)] * 4u + (row & 3u);
                    const void* gmem = (const void*)(k_fp8 + tok * QFP8_HD + col16);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
                } else {
                    *reinterpret_cast<uint4*>(&smem_K[next_buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32u) {
                if (next_start + tid < seq_len) {
                    const size_t tok = (size_t)smem_list[next_b0 + (tid >> 2)] * 4u + (tid & 3u);
                    smem_Ks[next_buf][tid] = k_scale[tok];
                    smem_Vs[next_buf][tid] = v_scale[tok];
                } else {
                    smem_Ks[next_buf][tid] = 0.0f;
                    smem_Vs[next_buf][tid] = 0.0f;
                }
            }
            asm volatile("cp.async.commit_group;");  // group: K[kv_block + 1]
        }

        // ── 3d. Online softmax + V-scale fold + E4M3 P quant (all 4 warps, 4 heads/warp) ──
        const float vs_lane = smem_Vs[buf][lane_id];
        #pragma unroll
        for (unsigned int hi = 0u; hi < 4u; ++hi) {
            const unsigned int h = warp_id * 4u + hi;
            if (h < nq) {
                const float s = smem_S[h][lane_id];
                const float rmax = warp_max_f32(s);
                const float m_new = fmaxf(m_h[hi], rmax);
                const float exp_old = (m_h[hi] > -1e29f) ? __expf(m_h[hi] - m_new) : 0.0f;
                const float p = (lane_id < kv_len) ? __expf(s - m_new) : 0.0f;
                const float psum = warp_sum_f32(p);
                m_h[hi] = m_new;
                l_h[hi] = l_h[hi] * exp_old + psum;

                const float pv = p * vs_lane;
                const float pv_max = warp_max_f32(pv);
                const float ps = pv_max * (1.0f / 448.0f);
                const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;
                unsigned short h0;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                    : "=h"(h0) : "f"(0.0f), "f"(pv * inv_ps));
                smem_P[h][lane_id] = (unsigned char)(h0 & 0xFFu);
                if (lane_id == 0u) {
                    smem_Pscale[h] = ps;
                    smem_exp_old[h] = exp_old;
                    smem_l[h] = l_h[hi];
                }
            } else {
                smem_P[h][lane_id] = 0u;
                if (lane_id == 0u) {
                    smem_Pscale[h] = 0.0f;
                    smem_exp_old[h] = 0.0f;
                    smem_l[h] = 0.0f;
                }
            }
        }

        // Wait ONLY for V[kv_block] (leaving K[kv_block + 1] in flight during PV!).
        if (has_next) {
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        // ── 3e. PV MMA (all 4 warps, 8 N-tiles/warp, 0-conflict SMEM V loads) ──
        const float eo0 = smem_exp_old[group_id];
        const float eo1 = smem_exp_old[group_id + 8u];
        const float ps0 = smem_Pscale[group_id];
        const float ps1 = smem_Pscale[group_id + 8u];
        const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id][tid_in_group * 4u]);
        const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id + 8u][tid_in_group * 4u]);
        const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id][tid_in_group * 4u + 16u]);
        const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id + 8u][tid_in_group * 4u + 16u]);

        const unsigned int* v0_row = &smem_qv.v[tid_in_group][0];
        const unsigned int* v1_row = &smem_qv.v[tid_in_group + 4u][0];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc_o[nt][0] *= eo0;
            acc_o[nt][1] *= eo0;
            acc_o[nt][2] *= eo1;
            acc_o[nt][3] *= eo1;

            const unsigned int d = (pv_n_start + (unsigned int)nt) * 8u + group_id;
            const unsigned int b0 = v0_row[d];
            const unsigned int b1 = v1_row[d];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(t0), "f"(t1), "f"(t2), "f"(t3),
                  "r"(0x7fu)
            );
#else
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(t0), "f"(t1), "f"(t2), "f"(t3)
            );
#endif
            acc_o[nt][0] = fmaf(t0, ps0, acc_o[nt][0]);
            acc_o[nt][1] = fmaf(t1, ps0, acc_o[nt][1]);
            acc_o[nt][2] = fmaf(t2, ps1, acc_o[nt][2]);
            acc_o[nt][3] = fmaf(t3, ps1, acc_o[nt][3]);
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
    }

    // ── 4. Normalize and store O[r, 0..nq-1, 0..255] ──
    const float l0 = smem_l[group_id];
    const float l1 = smem_l[group_id + 8u];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const unsigned int col0 = (pv_n_start + (unsigned int)nt) * 8u + tid_in_group * 2u;
        if (group_id < nq) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][0] * inv_l0));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][1] * inv_l0));
            *reinterpret_cast<unsigned int*>(o_row_ptr + (size_t)group_id * QFP8_HD + col0) = lo | (hi << 16);
        }
        if (group_id + 8u < nq) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][2] * inv_l1));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][3] * inv_l1));
            *reinterpret_cast<unsigned int*>(o_row_ptr + (size_t)(group_id + 8u) * QFP8_HD + col0) = lo | (hi << 16);
        }
    }
}

// Grid: (rows, 1, 1), Block: (128, 1, 1). Requires nkv == 1, nq <= 16, hd == 256, ratio == 4.
extern "C" __global__ void __launch_bounds__(128, 3)
qsa_prefill_attn_fp8_tp2(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int* __restrict__ lists,
    __nv_bfloat16* __restrict__ O,
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int nq,
    const float inv_sqrt_d
) {
    const unsigned int r = blockIdx.x;
    qsa_prefill_attn_fp8_body(
        Q + (size_t)r * nq * QFP8_HD,
        k_fp8,
        v_fp8,
        k_scale,
        v_scale,
        lists + (size_t)r * topk,
        O + (size_t)r * nq * QFP8_HD,
        first_pos + r,
        topk,
        nq,
        inv_sqrt_d
    );
}

// Grid: (rows, nkv, 1), Block: (128, 1, 1). Requires gqa = nq/nkv <= 16, hd == 256, ratio == 4.
extern "C" __global__ void __launch_bounds__(128, 3)
qsa_prefill_attn_fp8_nkv(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ k_fp8,
    const unsigned int* __restrict__ v_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int* __restrict__ lists,
    __nv_bfloat16* __restrict__ O,
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int nq,
    const float inv_sqrt_d,
    const unsigned int nkv,
    const unsigned int n_blocks
) {
    const unsigned int r = blockIdx.x;
    const unsigned int kvh = blockIdx.y;
    const unsigned int gqa = nq / nkv;
    const size_t total_pad = (size_t)n_blocks * 4u;
    qsa_prefill_attn_fp8_body(
        Q + ((size_t)r * nq + (size_t)kvh * gqa) * QFP8_HD,
        k_fp8 + (size_t)kvh * total_pad * QFP8_HD,
        v_fp8 + (size_t)kvh * (size_t)n_blocks * QFP8_HD,
        k_scale + (size_t)kvh * total_pad,
        v_scale + (size_t)kvh * total_pad,
        lists + (size_t)r * topk,
        O + ((size_t)r * nq + (size_t)kvh * gqa) * QFP8_HD,
        first_pos + r,
        topk,
        gqa,
        inv_sqrt_d
    );
}

// ── 2-query packed FP8 QSA prefill for gqa <= 8 (e.g. Qwen4-35B-A3B: 16Q/2KV -> gqa=8) ──
// Packs 2 consecutive queries (r0, r1) into all 16/16 m16n8k32 rows and deduplicates
// their overlapping top-512 block lists via a 2048-slot SMEM hash table aliased with smem_K.
// Grid: (ceil(rows / 2), nkv, 1), Block: (128, 1, 1).
#define QFP8_Q2_HT_SIZE 2048u
#define QFP8_Q2_HT_MASK 2047u
#define QFP8_Q2_HT_EMPTY 0xFFFFFFFFu
#define QFP8_Q2_MAX_LIST 1036u

__device__ __forceinline__ void qfp8_ht_insert(
    unsigned int* ht,
    unsigned int blk,
    unsigned int flag_bit
) {
    unsigned int slot = (blk * 2654435761u) >> 21;
    for (unsigned int probe = 0u; probe < QFP8_Q2_HT_SIZE; ++probe) {
        const unsigned int desired = blk | flag_bit;
        const unsigned int prev = atomicCAS(&ht[slot], QFP8_Q2_HT_EMPTY, desired);
        if (prev == QFP8_Q2_HT_EMPTY) return;
        if ((prev & 0x3FFFFFFFu) == blk) {
            atomicOr(&ht[slot], flag_bit);
            return;
        }
        slot = (slot + 1u) & QFP8_Q2_HT_MASK;
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
qsa_prefill_attn_fp8_nkv_q2(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ k_fp8_all,
    const unsigned int* __restrict__ v_fp8_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int* __restrict__ lists,
    __nv_bfloat16* __restrict__ O,
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int nq,
    const float inv_sqrt_d,
    const unsigned int nkv,
    const unsigned int n_blocks,
    const unsigned int rows
) {
    const unsigned int r0 = blockIdx.x * 2u;
    if (r0 >= rows) return;
    const unsigned int r1 = r0 + 1u;
    const bool has_r1 = (r1 < rows);
    const unsigned int kvh = blockIdx.y;
    const unsigned int gqa = nq / nkv;
    const size_t total_pad = (size_t)n_blocks * 4u;

    const unsigned char* k_fp8 = k_fp8_all + (size_t)kvh * total_pad * QFP8_HD;
    const unsigned int* v_fp8 = v_fp8_all + (size_t)kvh * (size_t)n_blocks * QFP8_HD;
    const float* k_scale = k_scale_all + (size_t)kvh * total_pad;
    const float* v_scale = v_scale_all + (size_t)kvh * total_pad;

    const __nv_bfloat16* q_row0 = Q + ((size_t)r0 * nq + (size_t)kvh * gqa) * QFP8_HD;
    const __nv_bfloat16* q_row1 = Q + ((size_t)r1 * nq + (size_t)kvh * gqa) * QFP8_HD;
    __nv_bfloat16* o_row0 = O + ((size_t)r0 * nq + (size_t)kvh * gqa) * QFP8_HD;
    __nv_bfloat16* o_row1 = O + ((size_t)r1 * nq + (size_t)kvh * gqa) * QFP8_HD;
    const int* my_list0 = lists + (size_t)r0 * topk;
    const int* my_list1 = lists + (size_t)r1 * topk;

    const unsigned int pos0 = first_pos + r0;
    const unsigned int pos1 = first_pos + r1;
    const unsigned int complete0 = (pos0 + 1u) >> 2;
    const unsigned int tail0 = (pos0 + 1u) & 3u;
    const unsigned int complete1 = (pos1 + 1u) >> 2;
    const unsigned int tail1 = (pos1 + 1u) & 3u;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid_in_group = lane_id & 3u;

    __shared__ __align__(16) union {
        unsigned char k[2][QFP8_BC][QFP8_K_STRIDE];
        unsigned int ht[QFP8_Q2_HT_SIZE];
    } smem_kh;
    __shared__ __align__(16) union {
        unsigned char q[16][QFP8_HD];
        unsigned int v[8][QFP8_V_STRIDE];
    } smem_qv;
    __shared__ unsigned int smem_list[QFP8_Q2_MAX_LIST];
    __shared__ unsigned int smem_warp_cnt[4];
    __shared__ float smem_Qscale[16];
    __shared__ float smem_S[16][36];
    __shared__ __align__(16) unsigned char smem_P[16][36];
    __shared__ float smem_Ks[2][QFP8_BC];
    __shared__ float smem_Vs[2][QFP8_BC];
    __shared__ unsigned char smem_mask[2][QFP8_BC];
    __shared__ float smem_Pscale[16];
    __shared__ float smem_exp_old[16];
    __shared__ float smem_l[16];

    // ── 0. Build deduplicated union of r0 and r1 block lists inside smem_kh.ht ──
    for (unsigned int i = tid; i < QFP8_Q2_HT_SIZE; i += 128u) {
        smem_kh.ht[i] = QFP8_Q2_HT_EMPTY;
    }
    __syncthreads();

    for (unsigned int i = tid; i <= topk; i += 128u) {
        int raw = -1;
        if (i < topk) {
            raw = my_list0[i];
        } else if (tail0 > 0u) {
            raw = (int)complete0;
        }
        if (raw >= 0) {
            qfp8_ht_insert(smem_kh.ht, (unsigned int)raw, 1u << 30);
        }
    }
    __syncthreads();

    if (has_r1) {
        for (unsigned int i = tid; i <= topk; i += 128u) {
            int raw = -1;
            if (i < topk) {
                raw = my_list1[i];
            } else if (tail1 > 0u) {
                raw = (int)complete1;
            }
            if (raw >= 0) {
                qfp8_ht_insert(smem_kh.ht, (unsigned int)raw, 1u << 31);
            }
        }
        __syncthreads();
    }

    // Compact hash table -> smem_list (4 warps x 512 slots).
    const unsigned int slot_base = warp_id * 512u;
    unsigned int my_cnt = 0u;
    for (unsigned int off = 0u; off < 512u; off += 32u) {
        const unsigned int v = smem_kh.ht[slot_base + off + lane_id];
        my_cnt += __popc(__ballot_sync(0xFFFFFFFFu, v != QFP8_Q2_HT_EMPTY));
    }
    if (lane_id == 0u) smem_warp_cnt[warp_id] = my_cnt;
    __syncthreads();

    unsigned int out_idx = 0u;
    for (unsigned int w = 0u; w < warp_id; ++w) out_idx += smem_warp_cnt[w];
    const unsigned int n_union =
        smem_warp_cnt[0] + smem_warp_cnt[1] + smem_warp_cnt[2] + smem_warp_cnt[3];
    if (n_union == 0u) return;

    const unsigned int lane_lt_mask = (1u << lane_id) - 1u;
    for (unsigned int off = 0u; off < 512u; off += 32u) {
        const unsigned int v = smem_kh.ht[slot_base + off + lane_id];
        const bool valid = (v != QFP8_Q2_HT_EMPTY);
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const unsigned int dst_i = out_idx + __popc(mask & lane_lt_mask);
            if (dst_i < QFP8_Q2_MAX_LIST) smem_list[dst_i] = v;
        }
        out_idx += __popc(mask);
    }
    if (tid < 8u && n_union + tid < QFP8_Q2_MAX_LIST) {
        smem_list[n_union + tid] = 0u;
    }

    // ── 1. Quantize Q for r0 (rows 0..gqa-1) and r1 (rows 8..8+gqa-1) ──
    #pragma unroll
    for (unsigned int hi = 0u; hi < 4u; ++hi) {
        const unsigned int h = warp_id * 4u + hi;
        const bool is_r1 = (h >= 8u);
        const unsigned int local_h = is_r1 ? (h - 8u) : h;
        const bool live = (local_h < gqa) && (!is_r1 || has_r1);
        if (live) {
            const __nv_bfloat16* qp = is_r1 ? q_row1 : q_row0;
            const uint4 qw = *reinterpret_cast<const uint4*>(qp + (size_t)local_h * QFP8_HD + lane_id * 8u);
            float qf_val[8];
            qf_val[0] = __uint_as_float(qw.x << 16);
            qf_val[1] = __uint_as_float(qw.x & 0xFFFF0000u);
            qf_val[2] = __uint_as_float(qw.y << 16);
            qf_val[3] = __uint_as_float(qw.y & 0xFFFF0000u);
            qf_val[4] = __uint_as_float(qw.z << 16);
            qf_val[5] = __uint_as_float(qw.z & 0xFFFF0000u);
            qf_val[6] = __uint_as_float(qw.w << 16);
            qf_val[7] = __uint_as_float(qw.w & 0xFFFF0000u);

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(qf_val[0]), fabsf(qf_val[1])), fmaxf(fabsf(qf_val[2]), fabsf(qf_val[3]))),
                fmaxf(fmaxf(fabsf(qf_val[4]), fabsf(qf_val[5])), fmaxf(fabsf(qf_val[6]), fabsf(qf_val[7])))
            );
            amax = warp_max_f32(amax);
            const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            const unsigned int pq0 = fp8_pack4(
                qf_val[0] * inv_qs, qf_val[1] * inv_qs, qf_val[2] * inv_qs, qf_val[3] * inv_qs);
            const unsigned int pq1 = fp8_pack4(
                qf_val[4] * inv_qs, qf_val[5] * inv_qs, qf_val[6] * inv_qs, qf_val[7] * inv_qs);
            *reinterpret_cast<uint2*>(&smem_qv.q[h][lane_id * 8u]) = make_uint2(pq0, pq1);
            if (lane_id == 0u) {
                smem_Qscale[h] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
            }
        } else {
            *reinterpret_cast<uint2*>(&smem_qv.q[h][lane_id * 8u]) = make_uint2(0u, 0u);
            if (lane_id == 0u) smem_Qscale[h] = 0.0f;
        }
    }
    __syncthreads();

    unsigned int qf[8][4];
    #pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + tid_in_group * 4u;
        const unsigned int k1 = k0 + 16u;
        qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id][k0]);
        qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id + 8u][k0]);
        qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id][k1]);
        qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_qv.q[group_id + 8u][k1]);
    }
    const float qs0 = smem_Qscale[group_id];
    const float qs1 = smem_Qscale[group_id + 8u];

    const unsigned int seq_len = n_union * 4u;
    const unsigned int num_kv_blocks = (seq_len + QFP8_BC - 1u) / QFP8_BC;

    // ── 2. Preload K tile 0 into buf 0 ──
    {
        #pragma unroll
        for (unsigned int c = 0u; c < 4u; ++c) {
            const unsigned int idx = c * 128u + tid;
            const unsigned int row = idx >> 4;
            const unsigned int col16 = (idx & 15u) << 4;
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_kh.k[0][row][col16]);
            if (row < seq_len) {
                const unsigned int blk = smem_list[row >> 2] & 0x3FFFFFFFu;
                const size_t tok = (size_t)blk * 4u + (row & 3u);
                const void* gmem = (const void*)(k_fp8 + tok * QFP8_HD + col16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
            } else {
                *reinterpret_cast<uint4*>(&smem_kh.k[0][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 32u) {
            if (tid < seq_len) {
                const unsigned int entry = smem_list[tid >> 2];
                const unsigned int blk = entry & 0x3FFFFFFFu;
                const unsigned int tok = blk * 4u + (tid & 3u);
                smem_Ks[0][tid] = k_scale[tok];
                smem_Vs[0][tid] = v_scale[tok];
                unsigned char m = 0u;
                if (((entry >> 30) & 1u) && tok <= pos0) m |= 1u;
                if (has_r1 && ((entry >> 31) & 1u) && tok <= pos1) m |= 2u;
                smem_mask[0][tid] = m;
            } else {
                smem_Ks[0][tid] = 0.0f;
                smem_Vs[0][tid] = 0.0f;
                smem_mask[0][tid] = 0u;
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    float m_h[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc_o[nt][0] = 0.0f; acc_o[nt][1] = 0.0f;
        acc_o[nt][2] = 0.0f; acc_o[nt][3] = 0.0f;
    }

    const unsigned int pv_n_start = warp_id * 8u;
    const unsigned int qk_n_col = warp_id * 8u + group_id;
    const unsigned int qk_c0 = warp_id * 8u + tid_in_group * 2u;
    const unsigned int qk_c1 = qk_c0 + 1u;
    const bool live_h0 = (group_id < gqa);
    const bool live_h1 = has_r1 && (group_id < gqa);

    // ── 3. Main KV loop over 32-token (8-block) tiles ──
    for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
        const unsigned int buf = kv_block & 1u;
        const unsigned int next_buf = buf ^ 1u;
        const unsigned int kv_start = kv_block * QFP8_BC;
        const unsigned int kv_b0 = kv_start >> 2;
        const bool has_next = (kv_block + 1u < num_kv_blocks);

        // 3a. Async V[kv_block] load
        #pragma unroll
        for (unsigned int c = 0u; c < 4u; ++c) {
            const unsigned int idx = c * 128u + tid;
            const unsigned int lb = idx >> 6;
            const unsigned int d4 = (idx & 63u) << 2;
            const unsigned int blk = smem_list[kv_b0 + lb] & 0x3FFFFFFFu;
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_qv.v[lb][d4]);
            const void* gmem = (const void*)(v_fp8 + (size_t)blk * QFP8_HD + d4);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
        }
        asm volatile("cp.async.commit_group;");

        // 3b. QK^T (16/16 MMA rows live!)
        float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned char* k_row = &smem_kh.k[buf][qk_n_col][0];
        #pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            const unsigned int k0 = ks * 32u + tid_in_group * 4u;
            const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
            const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
#if __CUDA_ARCH__ >= 1200
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3]),
                  "r"(0x7fu)
            );
#else
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                  "r"(b0), "r"(b1),
                  "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3])
            );
#endif
        }

        const float ks0 = smem_Ks[buf][qk_c0];
        const float ks1 = smem_Ks[buf][qk_c1];
        const unsigned char mk0 = smem_mask[buf][qk_c0];
        const unsigned char mk1 = smem_mask[buf][qk_c1];
        smem_S[group_id][qk_c0]      = (live_h0 && (mk0 & 1u)) ? (acc_s[0] * qs0 * ks0) : -1e30f;
        smem_S[group_id][qk_c1]      = (live_h0 && (mk1 & 1u)) ? (acc_s[1] * qs0 * ks1) : -1e30f;
        smem_S[group_id + 8u][qk_c0] = (live_h1 && (mk0 & 2u)) ? (acc_s[2] * qs1 * ks0) : -1e30f;
        smem_S[group_id + 8u][qk_c1] = (live_h1 && (mk1 & 2u)) ? (acc_s[3] * qs1 * ks1) : -1e30f;
        __syncthreads();

        // 3c. Async K[kv_block + 1] load
        if (has_next) {
            const unsigned int next_start = (kv_block + 1u) * QFP8_BC;
            const unsigned int next_b0 = next_start >> 2;
            #pragma unroll
            for (unsigned int c = 0u; c < 4u; ++c) {
                const unsigned int idx = c * 128u + tid;
                const unsigned int row = idx >> 4;
                const unsigned int col16 = (idx & 15u) << 4;
                const unsigned int smem_addr = __cvta_generic_to_shared(&smem_kh.k[next_buf][row][col16]);
                if (next_start + row < seq_len) {
                    const unsigned int blk = smem_list[next_b0 + (row >> 2)] & 0x3FFFFFFFu;
                    const size_t tok = (size_t)blk * 4u + (row & 3u);
                    const void* gmem = (const void*)(k_fp8 + tok * QFP8_HD + col16);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
                } else {
                    *reinterpret_cast<uint4*>(&smem_kh.k[next_buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32u) {
                if (next_start + tid < seq_len) {
                    const unsigned int entry = smem_list[next_b0 + (tid >> 2)];
                    const unsigned int blk = entry & 0x3FFFFFFFu;
                    const unsigned int tok = blk * 4u + (tid & 3u);
                    smem_Ks[next_buf][tid] = k_scale[tok];
                    smem_Vs[next_buf][tid] = v_scale[tok];
                    unsigned char m = 0u;
                    if (((entry >> 30) & 1u) && tok <= pos0) m |= 1u;
                    if (has_r1 && ((entry >> 31) & 1u) && tok <= pos1) m |= 2u;
                    smem_mask[next_buf][tid] = m;
                } else {
                    smem_Ks[next_buf][tid] = 0.0f;
                    smem_Vs[next_buf][tid] = 0.0f;
                    smem_mask[next_buf][tid] = 0u;
                }
            }
            asm volatile("cp.async.commit_group;");
        }

        // 3d. Online softmax + V-scale fold + E4M3 P quant
        const float vs_lane = smem_Vs[buf][lane_id];
        #pragma unroll
        for (unsigned int hi = 0u; hi < 4u; ++hi) {
            const unsigned int h = warp_id * 4u + hi;
            const bool is_r1 = (h >= 8u);
            const unsigned int local_h = is_r1 ? (h - 8u) : h;
            const bool h_live = (local_h < gqa) && (!is_r1 || has_r1);
            if (h_live) {
                const float s = smem_S[h][lane_id];
                const float rmax = warp_max_f32(s);
                const float m_new = fmaxf(m_h[hi], rmax);
                const float exp_old = (m_h[hi] > -1e29f && m_new > -1e29f) ? __expf(m_h[hi] - m_new) : 0.0f;
                const float p = (s > -1e29f) ? __expf(s - m_new) : 0.0f;
                const float psum = warp_sum_f32(p);
                m_h[hi] = m_new;
                l_h[hi] = l_h[hi] * exp_old + psum;

                const float pv = p * vs_lane;
                const float pv_max = warp_max_f32(pv);
                const float ps = pv_max * (1.0f / 448.0f);
                const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;
                unsigned short h0;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                    : "=h"(h0) : "f"(0.0f), "f"(pv * inv_ps));
                smem_P[h][lane_id] = (unsigned char)(h0 & 0xFFu);
                if (lane_id == 0u) {
                    smem_Pscale[h] = ps;
                    smem_exp_old[h] = exp_old;
                    smem_l[h] = l_h[hi];
                }
            } else {
                smem_P[h][lane_id] = 0u;
                if (lane_id == 0u) {
                    smem_Pscale[h] = 0.0f;
                    smem_exp_old[h] = 0.0f;
                    smem_l[h] = 0.0f;
                }
            }
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        // 3e. PV MMA
        const float eo0 = smem_exp_old[group_id];
        const float eo1 = smem_exp_old[group_id + 8u];
        const float ps0 = smem_Pscale[group_id];
        const float ps1 = smem_Pscale[group_id + 8u];
        const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id][tid_in_group * 4u]);
        const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id + 8u][tid_in_group * 4u]);
        const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id][tid_in_group * 4u + 16u]);
        const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[group_id + 8u][tid_in_group * 4u + 16u]);

        const unsigned int* v0_row = &smem_qv.v[tid_in_group][0];
        const unsigned int* v1_row = &smem_qv.v[tid_in_group + 4u][0];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc_o[nt][0] *= eo0;
            acc_o[nt][1] *= eo0;
            acc_o[nt][2] *= eo1;
            acc_o[nt][3] *= eo1;

            const unsigned int d = (pv_n_start + (unsigned int)nt) * 8u + group_id;
            const unsigned int b0 = v0_row[d];
            const unsigned int b1 = v1_row[d];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(t0), "f"(t1), "f"(t2), "f"(t3),
                  "r"(0x7fu)
            );
#else
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "f"(t0), "f"(t1), "f"(t2), "f"(t3)
            );
#endif
            acc_o[nt][0] = fmaf(t0, ps0, acc_o[nt][0]);
            acc_o[nt][1] = fmaf(t1, ps0, acc_o[nt][1]);
            acc_o[nt][2] = fmaf(t2, ps1, acc_o[nt][2]);
            acc_o[nt][3] = fmaf(t3, ps1, acc_o[nt][3]);
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
    }

    // ── 4. Normalize and store O for r0 and r1 ──
    const float l0 = smem_l[group_id];
    const float l1 = smem_l[group_id + 8u];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const unsigned int col0 = (pv_n_start + (unsigned int)nt) * 8u + tid_in_group * 2u;
        if (live_h0) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][0] * inv_l0));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][1] * inv_l0));
            *reinterpret_cast<unsigned int*>(o_row0 + (size_t)group_id * QFP8_HD + col0) = lo | (hi << 16);
        }
        if (live_h1) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][2] * inv_l1));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][3] * inv_l1));
            *reinterpret_cast<unsigned int*>(o_row1 + (size_t)group_id * QFP8_HD + col0) = lo | (hi << 16);
        }
    }
}

// =========================================================================
// 6-query union FP8 QSA prefill attention for gqa <= 8, hd=256, ratio=4,
// topk <= 512 (`qsa_prefill_attn_fp8_nkv_q6`).
//
// Groups 6 adjacent query rows (3 pairs x 2 warps/pair = 6 warps = 192 threads)
// per CTA, deduplicating their block lists via an 8192-slot SMEM hash table
// overlaid with K/V/S (~2.5x less K/V bandwidth than q2, 3x fewer CTAs/waits,
// per-pair tile skipping, static SMEM <= 48 KB for 2 CTAs/SM on GB10).
// Grid: (ceil(rows/6), nkv, 1), Block: (192, 1, 1).
// =========================================================================

#define QFP8_Q6_HT_SIZE 8192u
#define QFP8_Q6_HT_MASK (QFP8_Q6_HT_SIZE - 1u)
#define QFP8_Q6_HT_EMPTY 0x03FFFFFFu
#define QFP8_Q6_BLK_MASK 0x03FFFFFFu
#define QFP8_Q6_MAX_LIST 3088u

__device__ __forceinline__ void qfp8_q6_ht_insert(
    unsigned int* ht, unsigned int blk, unsigned int flag_bit
) {
    unsigned int slot = (blk * 2654435761u) & QFP8_Q6_HT_MASK;
    #pragma unroll 1
    for (unsigned int probe = 0u; probe < QFP8_Q6_HT_SIZE; ++probe) {
        const unsigned int old = atomicCAS(&ht[slot], QFP8_Q6_HT_EMPTY, blk | flag_bit);
        if (old == QFP8_Q6_HT_EMPTY) return;
        if ((old & QFP8_Q6_BLK_MASK) == blk) {
            atomicOr(&ht[slot], flag_bit);
            return;
        }
        slot = (slot + 1u) & QFP8_Q6_HT_MASK;
    }
}

extern "C" __global__ void __launch_bounds__(192, 2)
qsa_prefill_attn_fp8_nkv_q6(
    const __nv_bfloat16* __restrict__ Q,
    const unsigned char* __restrict__ k_fp8_all,
    const unsigned int* __restrict__ v_fp8_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int* __restrict__ lists,
    __nv_bfloat16* __restrict__ O,
    const unsigned int first_pos,
    const unsigned int topk,
    const unsigned int nq,
    const float inv_sqrt_d,
    const unsigned int nkv,
    const unsigned int n_blocks,
    const unsigned int rows
) {
    const unsigned int r_base = blockIdx.x * 6u;
    if (r_base >= rows || topk > 512u) return;
    const unsigned int kvh = blockIdx.y;
    const unsigned int gqa = nq / nkv;
    const size_t total_pad = (size_t)n_blocks * 4u;

    const unsigned char* k_fp8 = k_fp8_all + (size_t)kvh * total_pad * QFP8_HD;
    const unsigned int* v_fp8 = v_fp8_all + (size_t)kvh * (size_t)n_blocks * QFP8_HD;
    const float* k_scale = k_scale_all + (size_t)kvh * total_pad;
    const float* v_scale = v_scale_all + (size_t)kvh * total_pad;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;       // 0..5
    const unsigned int lane_id = tid & 31u;
    const unsigned int group_id = lane_id >> 2;  // 0..7
    const unsigned int tid_in_group = lane_id & 3u;
    const unsigned int pair = warp_id >> 1;      // 0..2
    const unsigned int half = warp_id & 1u;      // 0..1

    const unsigned int my_qrow = r_base + warp_id;
    const bool my_qrow_live = (my_qrow < rows);
    const unsigned int p_r0 = r_base + pair * 2u;
    const unsigned int p_r1 = p_r0 + 1u;
    const bool p_has_r0 = (p_r0 < rows);
    const bool p_has_r1 = (p_r1 < rows);

    __shared__ __align__(16) union {
        unsigned int ht[QFP8_Q6_HT_SIZE];        // 32,768 B (phase 0)
        unsigned char q[48][QFP8_HD];            // 12,288 B (phase 1)
        struct {
            unsigned char k[2][QFP8_BC][QFP8_K_STRIDE]; // 17,408 B
            unsigned int v[8][QFP8_V_STRIDE];           //  8,320 B
            float S[48][36];                            //  6,912 B -> total 32,640 B
        } run;
    } smem_main;
    __shared__ unsigned int smem_list[QFP8_Q6_MAX_LIST];
    __shared__ unsigned int smem_warp_cnt[6];
    __shared__ unsigned int smem_pos[6];
    __shared__ float smem_Qscale[48];
    __shared__ __align__(16) unsigned char smem_P[48][36];
    __shared__ float smem_Ks[2][QFP8_BC];
    __shared__ float smem_Vs[2][QFP8_BC];
    __shared__ unsigned char smem_mask[2][QFP8_BC];
    __shared__ unsigned char smem_tile_mask[2];
    __shared__ float smem_Pscale[48];
    __shared__ float smem_exp_old[48];
    __shared__ float smem_l[48];

    if (tid < 6u) {
        const unsigned int r = r_base + tid;
        smem_pos[tid] = (r < rows) ? (first_pos + r) : 0u;
    }

    // ── 0. Build deduplicated union of 6 query rows' block lists in smem_main.ht ──
    for (unsigned int i = tid; i < QFP8_Q6_HT_SIZE; i += 192u) {
        smem_main.ht[i] = QFP8_Q6_HT_EMPTY;
    }
    __syncthreads();

    if (my_qrow_live) {
        const int* my_list = lists + (size_t)my_qrow * topk;
        const unsigned int pos = first_pos + my_qrow;
        const unsigned int complete = (pos + 1u) >> 2;
        const unsigned int tail = (pos + 1u) & 3u;
        const unsigned int flag = 1u << (26u + warp_id);
        for (unsigned int i = lane_id; i <= topk; i += 32u) {
            int raw = -1;
            if (i < topk) {
                raw = my_list[i];
            } else if (tail > 0u) {
                raw = (int)complete;
            }
            if (raw >= 0) {
                qfp8_q6_ht_insert(smem_main.ht, (unsigned int)raw, flag);
            }
        }
    }
    __syncthreads();

    // Compact ht[8192] -> smem_list across 6 warps (warp 0..4: 1376 slots, warp 5: 1312 slots).
    const unsigned int slot_start = warp_id * 1376u;
    const unsigned int slot_end = min(slot_start + 1376u, QFP8_Q6_HT_SIZE);
    unsigned int my_cnt = 0u;
    for (unsigned int off = slot_start; off < slot_end; off += 32u) {
        const unsigned int v = smem_main.ht[off + lane_id];
        my_cnt += __popc(__ballot_sync(0xFFFFFFFFu, v != QFP8_Q6_HT_EMPTY));
    }
    if (lane_id == 0u) smem_warp_cnt[warp_id] = my_cnt;
    __syncthreads();

    unsigned int out_idx = 0u;
    for (unsigned int w = 0u; w < warp_id; ++w) out_idx += smem_warp_cnt[w];
    const unsigned int n_union =
        smem_warp_cnt[0] + smem_warp_cnt[1] + smem_warp_cnt[2]
        + smem_warp_cnt[3] + smem_warp_cnt[4] + smem_warp_cnt[5];
    if (n_union == 0u) return;

    const unsigned int lane_lt_mask = (1u << lane_id) - 1u;
    for (unsigned int off = slot_start; off < slot_end; off += 32u) {
        const unsigned int v = smem_main.ht[off + lane_id];
        const bool valid = (v != QFP8_Q6_HT_EMPTY);
        const unsigned int bmask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const unsigned int dst_i = out_idx + __popc(bmask & lane_lt_mask);
            if (dst_i < QFP8_Q6_MAX_LIST) smem_list[dst_i] = v;
        }
        out_idx += __popc(bmask);
    }
    if (tid < 8u && n_union + tid < QFP8_Q6_MAX_LIST) {
        smem_list[n_union + tid] = 0u;
    }
    __syncthreads();

    // ── 1. Quantize Q: warp w quantizes query row r_base + w (8 heads -> rows w*8..w*8+7) ──
    {
        const __nv_bfloat16* qp = Q + ((size_t)my_qrow * nq + (size_t)kvh * gqa) * QFP8_HD;
        #pragma unroll
        for (unsigned int local_h = 0u; local_h < 8u; ++local_h) {
            const unsigned int h = warp_id * 8u + local_h;
            if (my_qrow_live && local_h < gqa) {
                const uint4 qw = *reinterpret_cast<const uint4*>(qp + (size_t)local_h * QFP8_HD + lane_id * 8u);
                float qf_val[8];
                qf_val[0] = __uint_as_float(qw.x << 16);
                qf_val[1] = __uint_as_float(qw.x & 0xFFFF0000u);
                qf_val[2] = __uint_as_float(qw.y << 16);
                qf_val[3] = __uint_as_float(qw.y & 0xFFFF0000u);
                qf_val[4] = __uint_as_float(qw.z << 16);
                qf_val[5] = __uint_as_float(qw.z & 0xFFFF0000u);
                qf_val[6] = __uint_as_float(qw.w << 16);
                qf_val[7] = __uint_as_float(qw.w & 0xFFFF0000u);

                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(qf_val[0]), fabsf(qf_val[1])), fmaxf(fabsf(qf_val[2]), fabsf(qf_val[3]))),
                    fmaxf(fmaxf(fabsf(qf_val[4]), fabsf(qf_val[5])), fmaxf(fabsf(qf_val[6]), fabsf(qf_val[7])))
                );
                amax = warp_max_f32(amax);
                const float inv_qs = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                const unsigned int pq0 = fp8_pack4(
                    qf_val[0] * inv_qs, qf_val[1] * inv_qs, qf_val[2] * inv_qs, qf_val[3] * inv_qs);
                const unsigned int pq1 = fp8_pack4(
                    qf_val[4] * inv_qs, qf_val[5] * inv_qs, qf_val[6] * inv_qs, qf_val[7] * inv_qs);
                *reinterpret_cast<uint2*>(&smem_main.q[h][lane_id * 8u]) = make_uint2(pq0, pq1);
                if (lane_id == 0u) {
                    smem_Qscale[h] = (amax * (1.0f / 448.0f)) * inv_sqrt_d;
                }
            } else {
                *reinterpret_cast<uint2*>(&smem_main.q[h][lane_id * 8u]) = make_uint2(0u, 0u);
                if (lane_id == 0u) smem_Qscale[h] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Load pair's 16 Q-rows (pair*16 .. pair*16+15) into registers (both halves hold same pair Q).
    const unsigned int q_base = pair * 16u;
    unsigned int qf[8][4];
    #pragma unroll
    for (unsigned int ks = 0u; ks < 8u; ++ks) {
        const unsigned int k0 = ks * 32u + tid_in_group * 4u;
        const unsigned int k1 = k0 + 16u;
        qf[ks][0] = *reinterpret_cast<const unsigned int*>(&smem_main.q[q_base + group_id][k0]);
        qf[ks][1] = *reinterpret_cast<const unsigned int*>(&smem_main.q[q_base + group_id + 8u][k0]);
        qf[ks][2] = *reinterpret_cast<const unsigned int*>(&smem_main.q[q_base + group_id][k1]);
        qf[ks][3] = *reinterpret_cast<const unsigned int*>(&smem_main.q[q_base + group_id + 8u][k1]);
    }
    const float qs0 = smem_Qscale[q_base + group_id];
    const float qs1 = smem_Qscale[q_base + group_id + 8u];
    __syncthreads();

    const unsigned int seq_len = n_union * 4u;
    const unsigned int num_kv_blocks = (seq_len + QFP8_BC - 1u) / QFP8_BC;

    auto load_k_tile = [&](unsigned int buf, unsigned int tile_start) {
        const unsigned int b0 = tile_start >> 2;
        for (unsigned int idx = tid; idx < 512u; idx += 192u) {
            const unsigned int row = idx >> 4;
            const unsigned int col16 = (idx & 15u) << 4;
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_main.run.k[buf][row][col16]);
            if (tile_start + row < seq_len) {
                const unsigned int blk = smem_list[b0 + (row >> 2)] & QFP8_Q6_BLK_MASK;
                const size_t tok = (size_t)blk * 4u + (row & 3u);
                const void* gmem = (const void*)(k_fp8 + tok * QFP8_HD + col16);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
            } else {
                *reinterpret_cast<uint4*>(&smem_main.run.k[buf][row][col16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (warp_id == 0u) {
            unsigned int m = 0u;
            if (tile_start + lane_id < seq_len) {
                const unsigned int entry = smem_list[b0 + (lane_id >> 2)];
                const unsigned int blk = entry & QFP8_Q6_BLK_MASK;
                const unsigned int tok = blk * 4u + (lane_id & 3u);
                smem_Ks[buf][lane_id] = k_scale[tok];
                smem_Vs[buf][lane_id] = v_scale[tok];
                m = entry >> 26;
                if (tok > smem_pos[0]) m &= ~1u;
                if (tok > smem_pos[1]) m &= ~2u;
                if (tok > smem_pos[2]) m &= ~4u;
                if (tok > smem_pos[3]) m &= ~8u;
                if (tok > smem_pos[4]) m &= ~16u;
                if (tok > smem_pos[5]) m &= ~32u;
                smem_mask[buf][lane_id] = (unsigned char)m;
            } else {
                smem_Ks[buf][lane_id] = 0.0f;
                smem_Vs[buf][lane_id] = 0.0f;
                smem_mask[buf][lane_id] = 0u;
            }
            unsigned int tm = m;
            tm |= __shfl_xor_sync(0xFFFFFFFFu, tm, 16);
            tm |= __shfl_xor_sync(0xFFFFFFFFu, tm, 8);
            tm |= __shfl_xor_sync(0xFFFFFFFFu, tm, 4);
            tm |= __shfl_xor_sync(0xFFFFFFFFu, tm, 2);
            tm |= __shfl_xor_sync(0xFFFFFFFFu, tm, 1);
            if (lane_id == 0u) smem_tile_mask[buf] = (unsigned char)tm;
        }
        asm volatile("cp.async.commit_group;");
    };

    // ── 2. Preload K tile 0 into buf 0 ──
    load_k_tile(0u, 0u);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    float m_h[8];
    float l_h[8];
    #pragma unroll
    for (int hi = 0; hi < 8; ++hi) {
        m_h[hi] = -1e30f;
        l_h[hi] = 0.0f;
    }
    if (lane_id < 8u) smem_l[warp_id * 8u + lane_id] = 0.0f;
    float acc_o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc_o[nt][0] = 0.0f; acc_o[nt][1] = 0.0f;
        acc_o[nt][2] = 0.0f; acc_o[nt][3] = 0.0f;
    }

    const unsigned int pv_n_start = half * 16u;
    const unsigned char bit_r0 = (unsigned char)(1u << (pair * 2u));
    const unsigned char bit_r1 = (unsigned char)(1u << (pair * 2u + 1u));
    const unsigned char pair_bits = bit_r0 | bit_r1;
    const unsigned char my_sm_bit = (unsigned char)(1u << warp_id);
    const bool live_h0 = p_has_r0 && (group_id < gqa);
    const bool live_h1 = p_has_r1 && (group_id < gqa);

    // ── 3. Main KV loop over 32-token (8-block) tiles ──
    for (unsigned int kv_block = 0u; kv_block < num_kv_blocks; ++kv_block) {
        const unsigned int buf = kv_block & 1u;
        const unsigned int next_buf = buf ^ 1u;
        const unsigned int kv_start = kv_block * QFP8_BC;
        const unsigned int kv_b0 = kv_start >> 2;
        const bool has_next = (kv_block + 1u < num_kv_blocks);
        const unsigned char tmask = smem_tile_mask[buf];
        const bool pair_active = (tmask & pair_bits) != 0u;

        // 3a. Async V[kv_block] load (192 threads -> 2-3 cp.async/thread).
        for (unsigned int idx = tid; idx < 512u; idx += 192u) {
            const unsigned int lb = idx >> 6;
            const unsigned int d4 = (idx & 63u) << 2;
            const unsigned int blk = smem_list[kv_b0 + lb] & QFP8_Q6_BLK_MASK;
            const unsigned int smem_addr = __cvta_generic_to_shared(&smem_main.run.v[lb][d4]);
            const void* gmem = (const void*)(v_fp8 + (size_t)blk * QFP8_HD + d4);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem));
        }
        asm volatile("cp.async.commit_group;");

        // 3b. QK^T: each half owns 16 K-cols (2 N-tiles of 8). Skip if pair inactive!
        if (pair_active) {
            #pragma unroll
            for (unsigned int nt = 0u; nt < 2u; ++nt) {
                const unsigned int col_base = (half * 2u + nt) * 8u;
                const unsigned int qk_n_col = col_base + group_id;
                const unsigned int qk_c0 = col_base + tid_in_group * 2u;
                const unsigned int qk_c1 = qk_c0 + 1u;
                float acc_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const unsigned char* k_row = &smem_main.run.k[buf][qk_n_col][0];
                #pragma unroll
                for (unsigned int ks = 0u; ks < 8u; ++ks) {
                    const unsigned int k0 = ks * 32u + tid_in_group * 4u;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(k_row + k0);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(k_row + k0 + 16u);
#if __CUDA_ARCH__ >= 1200
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                        : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                        : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                          "r"(b0), "r"(b1),
                          "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3]),
                          "r"(0x7fu)
                    );
#else
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                        : "=f"(acc_s[0]), "=f"(acc_s[1]), "=f"(acc_s[2]), "=f"(acc_s[3])
                        : "r"(qf[ks][0]), "r"(qf[ks][1]), "r"(qf[ks][2]), "r"(qf[ks][3]),
                          "r"(b0), "r"(b1),
                          "f"(acc_s[0]), "f"(acc_s[1]), "f"(acc_s[2]), "f"(acc_s[3])
                    );
#endif
                }
                const float ks0 = smem_Ks[buf][qk_c0];
                const float ks1 = smem_Ks[buf][qk_c1];
                const unsigned char mk0 = smem_mask[buf][qk_c0];
                const unsigned char mk1 = smem_mask[buf][qk_c1];
                smem_main.run.S[q_base + group_id][qk_c0]      = (live_h0 && (mk0 & bit_r0)) ? (acc_s[0] * qs0 * ks0) : -1e30f;
                smem_main.run.S[q_base + group_id][qk_c1]      = (live_h0 && (mk1 & bit_r0)) ? (acc_s[1] * qs0 * ks1) : -1e30f;
                smem_main.run.S[q_base + group_id + 8u][qk_c0] = (live_h1 && (mk0 & bit_r1)) ? (acc_s[2] * qs1 * ks0) : -1e30f;
                smem_main.run.S[q_base + group_id + 8u][qk_c1] = (live_h1 && (mk1 & bit_r1)) ? (acc_s[3] * qs1 * ks1) : -1e30f;
            }
        }
        __syncthreads();

        // 3c. Async K[kv_block + 1] load
        if (has_next) {
            load_k_tile(next_buf, (kv_block + 1u) * QFP8_BC);
        }

        // 3d. Online softmax + V-scale fold + E4M3 P quant: warp w owns query row w (8 heads).
        if (my_qrow_live && ((tmask & my_sm_bit) != 0u)) {
            const float vs_lane = smem_Vs[buf][lane_id];
            #pragma unroll
            for (unsigned int hi = 0u; hi < 8u; ++hi) {
                const unsigned int h = warp_id * 8u + hi;
                if (hi < gqa) {
                    const float s = smem_main.run.S[h][lane_id];
                    const float rmax = warp_max_f32(s);
                    const float m_new = fmaxf(m_h[hi], rmax);
                    const float exp_old = (m_h[hi] > -1e29f && m_new > -1e29f) ? __expf(m_h[hi] - m_new) : 0.0f;
                    const float p = (s > -1e29f) ? __expf(s - m_new) : 0.0f;
                    const float psum = warp_sum_f32(p);
                    m_h[hi] = m_new;
                    l_h[hi] = l_h[hi] * exp_old + psum;

                    const float pv = p * vs_lane;
                    const float pv_max = warp_max_f32(pv);
                    const float ps = pv_max * (1.0f / 448.0f);
                    const float inv_ps = (pv_max > 0.0f) ? (448.0f / pv_max) : 0.0f;
                    unsigned short h0;
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                        : "=h"(h0) : "f"(0.0f), "f"(pv * inv_ps));
                    smem_P[h][lane_id] = (unsigned char)(h0 & 0xFFu);
                    if (lane_id == 0u) {
                        smem_Pscale[h] = ps;
                        smem_exp_old[h] = exp_old;
                        smem_l[h] = l_h[hi];
                    }
                } else {
                    smem_P[h][lane_id] = 0u;
                    if (lane_id == 0u) {
                        smem_Pscale[h] = 0.0f;
                        smem_exp_old[h] = 1.0f;
                        smem_l[h] = 0.0f;
                    }
                }
            }
        } else {
            #pragma unroll
            for (unsigned int hi = 0u; hi < 8u; ++hi) {
                const unsigned int h = warp_id * 8u + hi;
                smem_P[h][lane_id] = 0u;
                if (lane_id == 0u) {
                    smem_Pscale[h] = 0.0f;
                    smem_exp_old[h] = 1.0f;
                }
            }
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        // 3e. PV MMA (16 N-tiles per half = 128 dims). Skip if pair inactive!
        if (pair_active) {
            const float eo0 = smem_exp_old[q_base + group_id];
            const float eo1 = smem_exp_old[q_base + group_id + 8u];
            const float ps0 = smem_Pscale[q_base + group_id];
            const float ps1 = smem_Pscale[q_base + group_id + 8u];
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_P[q_base + group_id][tid_in_group * 4u]);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_P[q_base + group_id + 8u][tid_in_group * 4u]);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_P[q_base + group_id][tid_in_group * 4u + 16u]);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_P[q_base + group_id + 8u][tid_in_group * 4u + 16u]);

            const unsigned int* v0_row = &smem_main.run.v[tid_in_group][0];
            const unsigned int* v1_row = &smem_main.run.v[tid_in_group + 4u][0];

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                acc_o[nt][0] *= eo0;
                acc_o[nt][1] *= eo0;
                acc_o[nt][2] *= eo1;
                acc_o[nt][3] *= eo1;

                const unsigned int d = (pv_n_start + (unsigned int)nt) * 8u + group_id;
                const unsigned int b0 = v0_row[d];
                const unsigned int b1 = v1_row[d];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {0, 0}, {%14}, {0, 0};"
                    : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(t0), "f"(t1), "f"(t2), "f"(t3),
                      "r"(0x7fu)
                );
#else
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                    : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "f"(t0), "f"(t1), "f"(t2), "f"(t3)
                );
#endif
                acc_o[nt][0] = fmaf(t0, ps0, acc_o[nt][0]);
                acc_o[nt][1] = fmaf(t1, ps0, acc_o[nt][1]);
                acc_o[nt][2] = fmaf(t2, ps1, acc_o[nt][2]);
                acc_o[nt][3] = fmaf(t3, ps1, acc_o[nt][3]);
            }
        }

        if (has_next) {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
    }

    // ── 4. Normalize and store O for pair's r0 and r1 ──
    const float l0 = smem_l[q_base + group_id];
    const float l1 = smem_l[q_base + group_id + 8u];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* o_row0 = O + ((size_t)p_r0 * nq + (size_t)kvh * gqa) * QFP8_HD;
    __nv_bfloat16* o_row1 = O + ((size_t)p_r1 * nq + (size_t)kvh * gqa) * QFP8_HD;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const unsigned int col0 = (pv_n_start + (unsigned int)nt) * 8u + tid_in_group * 2u;
        if (live_h0) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][0] * inv_l0));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][1] * inv_l0));
            *reinterpret_cast<unsigned int*>(o_row0 + (size_t)group_id * QFP8_HD + col0) = lo | (hi << 16);
        }
        if (live_h1) {
            const unsigned int lo = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][2] * inv_l1));
            const unsigned int hi = (unsigned int)__bfloat16_as_ushort(__float2bfloat16(acc_o[nt][3] * inv_l1));
            *reinterpret_cast<unsigned int*>(o_row1 + (size_t)group_id * QFP8_HD + col0) = lo | (hi << 16);
        }
    }
}
