// SPDX-License-Identifier: AGPL-3.0-only
//
// Fast long-context QSA prefill kernels for Qwen4-35B-A3B on GB10:
//
// 1. `qsa_score_rows_tc_fast`:
//    Bit-identical to `qsa_score_rows_tc` on every valid (r, b < complete)
//    entry, while eliminating the 128K/262K Q-reload and causal-waste cliff:
//    - Loads the [4, 16, hd] Q tile ONCE per 256 K-blocks (8x fewer Q reads
//      and 8x fewer CTAs than QSC_BN=32) using vectorized float4 loads.
//    - Streams K blocks with vectorized uint4 loads (8 BF16 elements/load).
//    - Early-exits completely when the CTA's K-block chunk is past the last
//      row's causal bound `max_complete = (first_pos + r_end) / ratio`.
//
// 2. `qsa_topk_rows_radix`:
//    Bit-identical to `qsa_topk_rows` (exact same 64-bit `(score desc, idx asc)`
//    rank key and exact sorted output order), replacing the O(N) 512-element
//    bitonic-sort loop (64 sorts / 3,520 barriers per row at 128K!) with a
//    2-pass 11-bit MSB histogram selection + 1 single 512-element bitonic sort
//    (falls back cleanly to bitonic if the threshold bucket holds > 512 ties).

#include <cuda_bf16.h>
#include <stdint.h>

#define QSF_BM 16u
#define QSF_BN 32u
#define QSF_B_ITERS 8u
#define QSF_B_CHUNK (QSF_BN * QSF_B_ITERS)  // 256 K-blocks per CTA
#define QSF_PAD 8u

// Grid: (ceil(rows / 16), ceil(n_blocks_max / 256), 1), Block: (128, 1, 1).
// Dynamic smem: (4 * 16 * (hd + 8) + 32 * (hd + 8)) * 2 + 4 * 16 * 32 * 4 bytes.
extern "C" __global__ void __launch_bounds__(128, 2)
qsa_score_rows_tc_fast(
    const float* __restrict__ q,                  // [rows, 4, hd] FP32
    const __nv_bfloat16* __restrict__ block_keys, // [n_blocks_max, hd] BF16
    float* __restrict__ scores,                   // [rows, score_stride] FP32
    const unsigned int first_pos,
    const unsigned int score_stride,
    const unsigned int ratio,
    const unsigned int n_heads,
    const unsigned int hd,
    const unsigned int rows,
    const unsigned int n_blocks_max
) {
    const unsigned int r0 = blockIdx.x * QSF_BM;
    const unsigned int b_chunk0 = blockIdx.y * QSF_B_CHUNK;
    if (r0 >= rows || b_chunk0 >= n_blocks_max) return;

    const unsigned int r_last = min(r0 + QSF_BM, rows) - 1u;
    const unsigned int max_complete = (first_pos + r_last + 1u) / ratio;
    // Causal skip: qsa_topk_rows never reads b >= complete.
    if (b_chunk0 >= max_complete) return;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp_id = tid >> 5;
    const unsigned int lane_id = tid & 31u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid_in_group = lane_id & 3u;
    const unsigned int ldq = hd + QSF_PAD;

    extern __shared__ __nv_bfloat16 qsf_smem[];
    __nv_bfloat16* sQ = qsf_smem;                             // [4][16][ldq]
    __nv_bfloat16* sK = sQ + (size_t)n_heads * QSF_BM * ldq;  // [32][ldq]
    float* sAcc = reinterpret_cast<float*>(sK + (size_t)QSF_BN * ldq); // [4][16][32]

    // Vectorized Q -> BF16 staging (loaded ONCE for up to 256 K-blocks).
    // hd is multiple of 16 (128 on Qwen4): 4 floats -> 2 BF16x2 words.
    const unsigned int hd4 = hd >> 2;
    const unsigned int total_q4 = n_heads * QSF_BM * hd4;
    for (unsigned int i = tid; i < total_q4; i += 128u) {
        const unsigned int d4 = i & (hd4 - 1u);
        const unsigned int row_h = i / hd4;
        const unsigned int rr = row_h & (QSF_BM - 1u);
        const unsigned int h = row_h >> 4;
        const unsigned int r = r0 + rr;
        uint2 packed = make_uint2(0u, 0u);
        if (r < rows) {
            const float4 f = *reinterpret_cast<const float4*>(
                q + ((size_t)r * n_heads + h) * hd + (d4 << 2));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
            packed.x = *reinterpret_cast<const unsigned int*>(&b0);
            packed.y = *reinterpret_cast<const unsigned int*>(&b1);
        }
        *reinterpret_cast<uint2*>(sQ + ((size_t)h * QSF_BM + rr) * ldq + (d4 << 2)) = packed;
    }

    const unsigned int hd8 = hd >> 3;
    const unsigned int total_k8 = QSF_BN * hd8;
    const unsigned int b_end = min(min(b_chunk0 + QSF_B_CHUNK, n_blocks_max), max_complete);
    const float inv = rsqrtf((float)hd);
    const unsigned short* sQh =
        reinterpret_cast<const unsigned short*>(sQ + (size_t)warp_id * QSF_BM * ldq);
    const unsigned short* sKu = reinterpret_cast<const unsigned short*>(sK);

    for (unsigned int b0 = b_chunk0; b0 < b_end; b0 += QSF_BN) {
        // Vectorized K tile staging: 8 BF16 elements (16 bytes) per load.
        for (unsigned int i = tid; i < total_k8; i += 128u) {
            const unsigned int d8 = i & (hd8 - 1u);
            const unsigned int bb = i / hd8;
            const unsigned int b = b0 + bb;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (b < b_end) {
                kv = *reinterpret_cast<const uint4*>(block_keys + (size_t)b * hd + (d8 << 3));
            }
            *reinterpret_cast<uint4*>(sK + (size_t)bb * ldq + (d8 << 3)) = kv;
        }
        __syncthreads();

        float acc[QSF_BN / 8u][4];
        #pragma unroll
        for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        if (warp_id < n_heads) {
            const unsigned int ar0 = group_id;
            const unsigned int ar1 = group_id + 8u;
            for (unsigned int ks = 0; ks < hd / 16u; ++ks) {
                const unsigned int ac0 = ks * 16u + tid_in_group * 2u;
                const unsigned int ac1 = ac0 + 8u;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sQh[ar0 * ldq + ac0]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sQh[ar1 * ldq + ac0]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sQh[ar0 * ldq + ac1]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sQh[ar1 * ldq + ac1]);
                #pragma unroll
                for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
                    const unsigned int n_col = nt * 8u + group_id;
                    const unsigned int b0k = *reinterpret_cast<const unsigned int*>(&sKu[n_col * ldq + ac0]);
                    const unsigned int b1k = *reinterpret_cast<const unsigned int*>(&sKu[n_col * ldq + ac1]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                        "{%10, %11, %12, %13};"
                        : "=f"(acc[nt][0]), "=f"(acc[nt][1]), "=f"(acc[nt][2]), "=f"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0k), "r"(b1k),
                          "f"(acc[nt][0]), "f"(acc[nt][1]), "f"(acc[nt][2]), "f"(acc[nt][3])
                    );
                }
            }
            float* sA = sAcc + (size_t)warp_id * QSF_BM * QSF_BN;
            #pragma unroll
            for (int nt = 0; nt < (int)(QSF_BN / 8u); ++nt) {
                const unsigned int c0 = nt * 8u + tid_in_group * 2u;
                sA[(size_t)group_id * QSF_BN + c0]            = fmaxf(acc[nt][0], 0.0f);
                sA[(size_t)group_id * QSF_BN + c0 + 1u]       = fmaxf(acc[nt][1], 0.0f);
                sA[(size_t)(group_id + 8u) * QSF_BN + c0]     = fmaxf(acc[nt][2], 0.0f);
                sA[(size_t)(group_id + 8u) * QSF_BN + c0 + 1u] = fmaxf(acc[nt][3], 0.0f);
            }
        }
        __syncthreads();

        // Sum heads in exact 0..n_heads-1 order and write valid scores.
        for (unsigned int i = tid; i < QSF_BM * QSF_BN; i += 128u) {
            const unsigned int rr = i >> 5;
            const unsigned int bb = i & 31u;
            const unsigned int r = r0 + rr;
            const unsigned int b = b0 + bb;
            if (r >= rows || b >= b_end) continue;
            const unsigned int complete = (first_pos + r + 1u) / ratio;
            if (b >= complete) continue;
            float s = 0.0f;
            #pragma unroll
            for (unsigned int h = 0; h < 4u; ++h) {
                if (h < n_heads) s = __fadd_rn(s, sAcc[((size_t)h * QSF_BM + rr) * QSF_BN + bb]);
            }
            scores[(size_t)r * score_stride + b] = s * inv;
        }
        __syncthreads();
    }
}

// ── 2-pass 11-bit MSB histogram top-k (bit-identical to qsa_topk_rows) ────
#define QSR_K 512u
#define QSR_BINS 2048u

__device__ __forceinline__ unsigned int qsr_desc_u32(float s) {
    const unsigned int b = (s == 0.0f) ? 0u : __float_as_uint(s);
    const unsigned int mono = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ~mono;
}

__device__ __forceinline__ unsigned long long qsr_rank_key(float s, unsigned int idx) {
    return ((unsigned long long)qsr_desc_u32(s) << 32) | (unsigned long long)idx;
}

__device__ __forceinline__ unsigned long long qsr_shfl_xor_u64(unsigned long long v, unsigned int mask_lane) {
    const unsigned int lo = __shfl_xor_sync(0xffffffffu, (unsigned int)v, mask_lane);
    const unsigned int hi = __shfl_xor_sync(0xffffffffu, (unsigned int)(v >> 32), mask_lane);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

__device__ __forceinline__ void qsr_warp_bitonic_stage(
    unsigned long long& v, unsigned int t, unsigned int k, unsigned int j_start
) {
    const bool up = ((t & k) == 0u);
    #pragma unroll
    for (unsigned int j = j_start; j > 0u; j >>= 1) {
        const unsigned long long partner = qsr_shfl_xor_u64(v, j);
        const bool is_hi = ((t & j) != 0u);
        const bool want_max = (up == is_hi);
        v = want_max ? ((v > partner) ? v : partner) : ((v < partner) ? v : partner);
    }
}

__device__ __forceinline__ void qsr_bitonic_sort_512(unsigned long long* arr, unsigned int t) {
    // Stages k = 2, 4, 8, 16, 32 are purely intra-warp (0 __syncthreads).
    unsigned long long v = arr[t];
    qsr_warp_bitonic_stage(v, t, 2u, 1u);
    qsr_warp_bitonic_stage(v, t, 4u, 2u);
    qsr_warp_bitonic_stage(v, t, 8u, 4u);
    qsr_warp_bitonic_stage(v, t, 16u, 8u);
    qsr_warp_bitonic_stage(v, t, 32u, 16u);
    arr[t] = v;
    __syncthreads();

    // Stages k = 64, 128, 256, 512: cross-warp in SMEM (j >= 32), then intra-warp in registers.
    for (unsigned int k = 64u; k <= QSR_K; k <<= 1) {
        const bool up = ((t & k) == 0u);
        for (unsigned int j = k >> 1; j >= 32u; j >>= 1) {
            const unsigned int ixj = t ^ j;
            if (ixj > t) {
                const unsigned long long a = arr[t];
                const unsigned long long b = arr[ixj];
                if ((a > b) == up) {
                    arr[t] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
        unsigned long long w = arr[t];
        qsr_warp_bitonic_stage(w, t, k, 16u);
        arr[t] = w;
        __syncthreads();
    }
}

__device__ __forceinline__ void qsr_bitonic_merge_512_asc(unsigned long long* arr, unsigned int t) {
    for (unsigned int j = QSR_K >> 1; j >= 32u; j >>= 1) {
        const unsigned int ixj = t ^ j;
        if (ixj > t) {
            const unsigned long long x = arr[t];
            const unsigned long long y = arr[ixj];
            if (x > y) { arr[t] = y; arr[ixj] = x; }
        }
        __syncthreads();
    }
    unsigned long long w = arr[t];
    qsr_warp_bitonic_stage(w, t, QSR_K, 16u);
    arr[t] = w;
    __syncthreads();
}

// Grid: (rows, 1, 1), Block: (512, 1, 1). topk <= 512.
extern "C" __global__ void __launch_bounds__(512, 2)
qsa_topk_rows_radix(
    const float* __restrict__ scores,   // [rows, score_stride]
    int* __restrict__ lists,            // [rows, topk]
    const unsigned int first_pos,
    const unsigned int score_stride,
    const unsigned int ratio,
    const unsigned int topk
) {
    __shared__ unsigned int hist[QSR_BINS];
    __shared__ unsigned long long pool[2u * QSR_K];
    __shared__ unsigned int warp_sums[16];
    __shared__ unsigned int s_tbin;
    __shared__ unsigned int s_tcount;
    __shared__ unsigned int s_l1_strict;
    __shared__ unsigned int s_sub_bin;
    __shared__ unsigned int s_sub_count;
    __shared__ unsigned int s_n_strict;
    __shared__ unsigned int s_n_tie;

    const unsigned int r = blockIdx.x;
    const unsigned int t = threadIdx.x;
    const unsigned int complete = (first_pos + r + 1u) / ratio;
    const float* row = scores + (size_t)r * score_stride;

    // Small contexts (<= 2 chunks): single/double bitonic pass directly.
    if (complete <= 2u * QSR_K) {
        pool[t] = (t < complete) ? qsr_rank_key(row[t], t) : 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();
        qsr_bitonic_sort_512(pool, t);
        if (complete > QSR_K) {
            const unsigned int j = QSR_K + t;
            pool[QSR_K + t] = (j < complete) ? qsr_rank_key(row[j], j) : 0xFFFFFFFFFFFFFFFFull;
            __syncthreads();
            qsr_bitonic_sort_512(pool + QSR_K, t);
            const unsigned long long a = pool[t];
            const unsigned long long b = pool[2u * QSR_K - 1u - t];
            __syncthreads();
            pool[t] = (a < b) ? a : b;
            __syncthreads();
            qsr_bitonic_merge_512_asc(pool, t);
        }
        if (t < topk) lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
        return;
    }

    // Pass 1: 11-bit MSB histogram of descending rank key (bin 0 = largest score),
    // using warp-aggregated SMEM atomics (__match_any_sync) to eliminate bank contention.
    #pragma unroll
    for (unsigned int i = 0; i < QSR_BINS / 512u; ++i) hist[t + i * 512u] = 0u;
    if (t == 0u) {
        s_tbin = QSR_BINS;
        s_tcount = 0u;
        s_l1_strict = 0u;
        s_sub_bin = 256u;
        s_sub_count = 0u;
        s_n_strict = 0u;
        s_n_tie = 0u;
    }
    __syncthreads();

    const unsigned int lane = t & 31u;
    const unsigned int warp = t >> 5;
    const unsigned int lt_mask = (1u << lane) - 1u;
    auto add_bin = [&](unsigned int bin) {
        const unsigned int active = __activemask();
        const unsigned int mask = __match_any_sync(active, bin);
        if (lane == (unsigned int)(__ffs(mask) - 1)) {
            atomicAdd(&hist[bin], (unsigned int)__popc(mask));
        }
    };

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const unsigned int n4 = aligned4 ? (complete >> 2) : 0u;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (unsigned int q = t; q < n4; q += 512u) {
        const float4 f = row4[q];
        add_bin(qsr_desc_u32(f.x) >> 21);
        add_bin(qsr_desc_u32(f.y) >> 21);
        add_bin(qsr_desc_u32(f.z) >> 21);
        add_bin(qsr_desc_u32(f.w) >> 21);
    }
    for (unsigned int j = (n4 << 2) + t; j < complete; j += 512u) {
        add_bin(qsr_desc_u32(row[j]) >> 21);
    }
    __syncthreads();

    // Parallel exclusive prefix sum over 2048 bins (4 consecutive bins/thread).
    const unsigned int b0 = t << 2;
    const unsigned int c0 = hist[b0], c1 = hist[b0 + 1u], c2 = hist[b0 + 2u], c3 = hist[b0 + 3u];
    const unsigned int sum4 = c0 + c1 + c2 + c3;
    unsigned int wscan = sum4;
    #pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1) {
        const unsigned int up = __shfl_up_sync(0xffffffffu, wscan, off);
        if (lane >= off) wscan += up;
    }
    if (lane == 31u) warp_sums[warp] = wscan;
    __syncthreads();
    if (warp == 0u) {
        unsigned int ws = (lane < 16u) ? warp_sums[lane] : 0u;
        #pragma unroll
        for (unsigned int off = 1u; off < 16u; off <<= 1) {
            const unsigned int up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < 16u) warp_sums[lane] = ws;
    }
    __syncthreads();
    const unsigned int block_base = (warp > 0u ? warp_sums[warp - 1u] : 0u) + (wscan - sum4);

    // Exactly one bin satisfies prefix < topk <= prefix + count.
    unsigned int p = block_base;
    if (p < topk && p + c0 >= topk) { s_tbin = b0; s_tcount = c0; s_l1_strict = p; }
    p += c0;
    if (p < topk && p + c1 >= topk) { s_tbin = b0 + 1u; s_tcount = c1; s_l1_strict = p; }
    p += c1;
    if (p < topk && p + c2 >= topk) { s_tbin = b0 + 2u; s_tcount = c2; s_l1_strict = p; }
    p += c2;
    if (p < topk && p + c3 >= topk) { s_tbin = b0 + 3u; s_tcount = c3; s_l1_strict = p; }
    __syncthreads();

    const unsigned int tbin = s_tbin;
    unsigned int tcount = s_tcount;
    unsigned int shift = 21u;
    unsigned int thresh = tbin;

    // Level-2 refinement: if the 11-bit MSB bin (only 2 mantissa bits!) holds
    // > 512 entries (common in dense score tails at 32K-262K), histogram the
    // next 8 mantissa bits `(d >> 13) & 255` (19-bit precision = 1024 bins/octave)
    // to shrink the tie bucket to ~2-10 entries without bitonic fallback.
    if (tbin < QSR_BINS && tcount > QSR_K) {
        const unsigned int rem = topk - s_l1_strict;
        if (t < 256u) hist[t] = 0u;
        __syncthreads();

        auto add_sub = [&](float s) {
            const unsigned int d = qsr_desc_u32(s);
            if ((d >> 21) == tbin) {
                add_bin((d >> 13) & 255u);
            }
        };
        for (unsigned int q = t; q < n4; q += 512u) {
            const float4 f = row4[q];
            add_sub(f.x); add_sub(f.y); add_sub(f.z); add_sub(f.w);
        }
        for (unsigned int j = (n4 << 2) + t; j < complete; j += 512u) {
            add_sub(row[j]);
        }
        __syncthreads();

        unsigned int c = 0u;
        unsigned int ws = 0u;
        if (t < 256u) {
            c = hist[t];
            ws = c;
            #pragma unroll
            for (unsigned int off = 1u; off < 32u; off <<= 1) {
                const unsigned int up = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += up;
            }
            if (lane == 31u) warp_sums[warp] = ws;
        }
        __syncthreads();
        if (warp == 0u) {
            unsigned int w0 = (lane < 8u) ? warp_sums[lane] : 0u;
            #pragma unroll
            for (unsigned int off = 1u; off < 8u; off <<= 1) {
                const unsigned int up = __shfl_up_sync(0xffffffffu, w0, off);
                if (lane >= off) w0 += up;
            }
            if (lane < 8u) warp_sums[lane] = w0;
        }
        __syncthreads();
        if (t < 256u) {
            const unsigned int p2 = (warp > 0u ? warp_sums[warp - 1u] : 0u) + (ws - c);
            if (p2 < rem && p2 + c >= rem) {
                s_sub_bin = t;
                s_sub_count = c;
            }
        }
        __syncthreads();
        if (s_sub_bin < 256u) {
            shift = 13u;
            thresh = (tbin << 8) | s_sub_bin;
            tcount = s_sub_count;
        }
    }

    // Fallback to exact bitonic loop only if even 19-bit bin overflows 512 ties.
    if (tbin >= QSR_BINS || tcount > QSR_K) {
        pool[t] = 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();
        for (unsigned int base = 0u; base < complete; base += QSR_K) {
            const unsigned int j = base + t;
            pool[QSR_K + t] = (j < complete) ? qsr_rank_key(row[j], j) : 0xFFFFFFFFFFFFFFFFull;
            __syncthreads();
            qsr_bitonic_sort_512(pool + QSR_K, t);
            const unsigned long long a = pool[t];
            const unsigned long long b = pool[2u * QSR_K - 1u - t];
            __syncthreads();
            pool[t] = (a < b) ? a : b;
            __syncthreads();
            qsr_bitonic_merge_512_asc(pool, t);
        }
        if (t < topk) lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
        return;
    }

    // Pass 2: collect all elements with (d >> shift) < thresh into pool[0..n_strict)
    // and (d >> shift) == thresh into pool[512..512+n_tie) via warp-ballot compaction.
    if (t == 0u) { s_n_strict = 0u; s_n_tie = 0u; }
    pool[t] = 0xFFFFFFFFFFFFFFFFull;
    pool[QSR_K + t] = 0xFFFFFFFFFFFFFFFFull;
    __syncthreads();

    auto collect_warp = [&](float s, unsigned int idx, bool valid) {
        const unsigned int d = valid ? qsr_desc_u32(s) : 0xFFFFFFFFu;
        const unsigned int bin = d >> shift;
        const bool is_strict = valid && (bin < thresh);
        const bool is_tie = valid && (bin == thresh);
        const unsigned int smask = __ballot_sync(0xffffffffu, is_strict);
        if (smask) {
            const unsigned int leader = (unsigned int)(__ffs(smask) - 1);
            unsigned int base = 0u;
            if (lane == leader) base = atomicAdd(&s_n_strict, (unsigned int)__popc(smask));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (is_strict) {
                const unsigned int pos = base + (unsigned int)__popc(smask & lt_mask);
                if (pos < QSR_K) pool[pos] = ((unsigned long long)d << 32) | (unsigned long long)idx;
            }
        }
        const unsigned int tmask = __ballot_sync(0xffffffffu, is_tie);
        if (tmask) {
            const unsigned int leader = (unsigned int)(__ffs(tmask) - 1);
            unsigned int base = 0u;
            if (lane == leader) base = atomicAdd(&s_n_tie, (unsigned int)__popc(tmask));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (is_tie) {
                const unsigned int pos = base + (unsigned int)__popc(tmask & lt_mask);
                if (pos < QSR_K) pool[QSR_K + pos] = ((unsigned long long)d << 32) | (unsigned long long)idx;
            }
        }
    };
    const unsigned int n4_pad = (n4 + 511u) & ~511u;
    for (unsigned int q = t; q < n4_pad; q += 512u) {
        const bool ok = (q < n4);
        const float4 f = ok ? row4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const unsigned int j0 = q << 2;
        collect_warp(f.x, j0, ok);
        collect_warp(f.y, j0 + 1u, ok);
        collect_warp(f.z, j0 + 2u, ok);
        collect_warp(f.w, j0 + 3u, ok);
    }
    const unsigned int tail_base = n4 << 2;
    const unsigned int tail_n = complete - tail_base;
    const unsigned int tail_pad = (tail_n + 511u) & ~511u;
    for (unsigned int off = t; off < tail_pad; off += 512u) {
        const bool ok = (off < tail_n);
        const unsigned int j = tail_base + off;
        collect_warp(ok ? row[j] : 0.0f, j, ok);
    }
    __syncthreads();

    const unsigned int n_strict = s_n_strict;
    const unsigned int need_ties = (topk > n_strict) ? (topk - n_strict) : 0u;
    if (need_ties > 0u) {
        qsr_bitonic_sort_512(pool + QSR_K, t);
        if (t < need_ties) {
            pool[n_strict + t] = pool[QSR_K + t];
        }
        __syncthreads();
    }
    qsr_bitonic_sort_512(pool, t);
    if (t < topk) {
        lists[(size_t)r * topk + t] = (int)(unsigned int)(pool[t] & 0xFFFFFFFFull);
    }
}

// 3. `qsa_qprep_rows_fast`: FP32 RoPE + 1-barrier warp reduction for Spark prefill
// (eliminates 1/64-rate FP64 exp/log/sincos in `qsa_qprep_rows`, -41 ms at 32K).
// Grid: (rows, n_heads, 1), Block: (hd, 1, 1), Shared: (hd + 32) * 4 bytes.
extern "C" __global__ void qsa_qprep_rows_fast(
    const __nv_bfloat16* __restrict__ qk,       // [rows, qkw]
    const __nv_bfloat16* __restrict__ q_norm_w, // [hd]
    float* __restrict__ q_out,                  // [rows, n_heads, hd]
    const unsigned int first_pos,
    const unsigned int qkw,
    const unsigned int n_heads,
    const unsigned int hd,
    const unsigned int rot,
    const float theta,
    const float eps
) {
    const unsigned int r = blockIdx.x;
    const unsigned int hh = blockIdx.y;
    const unsigned int d = threadIdx.x;
    const unsigned int pos = first_pos + r;

    extern __shared__ float smem[];
    float* stage = smem;
    float* red = smem + hd;

    const float x = __bfloat162float(qk[(size_t)r * qkw + (size_t)hh * hd + d]);
    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    const unsigned int lane = d & 31u;
    const unsigned int warp = d >> 5;
    if (lane == 0u) red[warp] = sq;
    __syncthreads();
    const unsigned int nwarps = (blockDim.x + 31u) >> 5;
    float tot = 0.0f;
    for (unsigned int w = 0u; w < nwarps; ++w) tot += red[w];
    const float rms = rsqrtf(tot / (float)hd + eps);
    stage[d] = x * rms * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();

    float* out = q_out + ((size_t)r * n_heads + hh) * hd;
    const unsigned int half = rot >> 1;
    if (d < half) {
        const float inv_freq = __expf(-2.0f * (float)d / (float)rot * __logf(theta));
        float sf, cf;
        __sincosf((float)pos * inv_freq, &sf, &cf);
        const float x1 = stage[d];
        const float x2 = stage[d + half];
        out[d] = x1 * cf - x2 * sf;
        out[d + half] = x2 * cf + x1 * sf;
    } else if (d >= rot) {
        out[d] = stage[d];
    }
}
