// SPDX-License-Identifier: AGPL-3.0-only

// Inkling 2 prefill attention, one sequence's rows over its paged BF16 KV cache: a CTA
// takes one query head and 64 query tokens, its 4 warps 16 rows each, two CTAs an SM.
// Key tiles of 64, newest first; K and V tiles alternate in single buffers (V(t) loads
// while S = QK^T runs on K(t), K(t - 1) while PV runs on V(t)), rows XOR-swizzled for
// ldmatrix. Heads run fastest in the grid, so a KV head's query heads read its tiles from
// L2. The layout and the bias's sheared two-at-a-time reads follow the inkling_attn kernel
// of knapcio/Inkling-2-Mini-1x-DGX-Spark (MIT).
// Math of inkling2_prefill_attn (common/prefill_paged_compute.cuh with
// INKLING2_PREFILL_BIAS / INKLING2_ROW_SINKS): score = q.k / sqrt(d) + bias for
// q - k < rel_extent, causal and sliding-window masks, online softmax in fp32 with P
// rounded to BF16 for the PV MMA, one sink logit per (row, head) in the normaliser. Key
// tiles wholly outside a warp's window or causal range are skipped; only tiles on the
// diagonal or the window's edge, or with rows past the chunk, test keys. The bias is
// BF16(sum_j rel[row, head, j] * rel_proj[j, q - k]); its inputs are BF16 values, so the
// tensor cores take them as they are: per key tile a warp's 16 rows x the 79 distances the
// tile spans (10 m16n8k16 MMAs, fp32 accumulate), rounded to BF16 into the warp's shared
// memory (0 past rel_extent) and read back along the diagonals two at a time.
// Rounding differs from the 3-head, 12-warp, 32-key-tile kernel this replaces in the tile
// order and size, one rounding fewer in scale-plus-bias (an fma) and exp2 flushing
// denormal results. Measured 2026-11-26 against it on one GB10, 8,192 rows: sliding-window
// visits 3.09 -> 2.28 ms, a global visit after 24,576 keys 53.5 -> 41.3 ms, with output
// error against an FP64 reference no larger; 1K- and 8K-token prompts' teacher-forced NLL
// unchanged per document (median), the categories' means within build-to-build swings.
// With 32-key tiles, oldest first and the old arithmetic this code reproduces the old
// kernel bit for bit.
// The output leaves gated: BF16(BF16(o) * sigmoid(gate)), inkling2_gate_mul's arithmetic.
//
// grid (num_q_heads * ceil(q_len / 64)), block 128, dynamic shared memory FP_SMEM bytes.
// HDIM 128, d_rel 16, num_q_heads a multiple of num_kv_heads, block_size a power of two.

#if defined(__SCALE__) || defined(__HIP_PLATFORM_AMD__)
// AMD (strix-hip): mma.sync / cp.async / ldmatrix PTX. Never launched under
// cfg!(atlas_scale): inkling2/attn_ops.rs takes inkling2_prefill_attn instead.
#include "../../common/atlas_pdl.cuh"
extern "C" __global__ void inkling2_flash_prefill() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_flash_prefix() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_flash_decode() { atlas_pdl_enter(); __builtin_trap(); }
extern "C" __global__ void inkling2_flash_decode_m32() { atlas_pdl_enter(); __builtin_trap(); }
#else
#include "../../common/atlas_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define FP_BQ 64        // query tokens a CTA
#define FP_BC 64        // keys a tile
#define FP_HD 128
#define FP_WARPS (FP_BQ / 16)
#define FP_THREADS (FP_WARPS * 32)
#define FP_D_REL 16
#define FP_BD 80                // distances a warp's bias tile spans (16 + FP_BC - 1, plus the odd-row shift)
#define FP_BP 88                // its BF16 row pitch (conflict-free staging)
#define FP_SMEM (FP_WARPS * 16 * FP_BP * 2)   // dynamic; inkling2/attn_ops.rs FLASH_SMEM

__device__ __forceinline__ void fp_cp16(unsigned int s, const void* gmem, bool pred) {
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void fp_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int fp_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const unsigned int*)&v;
}

// 2^x, flushing denormal results: __expf without fast-math takes a denormal-safe path, a
// compare, a select and a multiply more a score
__device__ __forceinline__ float fp_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
#define FP_LOG2E 1.4426950408889634f

// a K or V row's 16-byte chunk c sits at chunk c ^ (row & 7): ldmatrix rows conflict-free
__device__ __forceinline__ unsigned int fp_at(unsigned int base, unsigned int row, unsigned int chunk) {
    return base + (row * FP_HD + ((chunk ^ (row & 7)) * 8)) * 2;
}

extern "C" __global__ void __launch_bounds__(FP_THREADS, 2) inkling2_flash_prefill(
    const __nv_bfloat16* __restrict__ Q,         // [q_len, num_q_heads * 128]
    const __nv_bfloat16* __restrict__ K_cache,   // [blocks, block_size, num_kv_heads, 128]
    const __nv_bfloat16* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,               // [q_len, num_q_heads * 128], gated
    const __nv_bfloat16* __restrict__ gate,      // [q_len, num_q_heads * 128]
    const int* __restrict__ block_table,         // the sequence's table
    const __nv_bfloat16* __restrict__ rel,       // [q_len, num_q_heads, FP_D_REL]
    const uint2* __restrict__ rel_proj_lanes,    // [rel_extent + 1, 4] (weights.rs bias_lanes): row d,
                                                 // lane quad q: BF16 proj (2q, d), (2q+1, d), (2q+8, d),
                                                 // (2q+9, d); row rel_extent zero
    const __nv_bfloat16* __restrict__ sinks,     // [q_len, num_q_heads]
    const unsigned int q_len,
    const unsigned int q_offset,                 // absolute position of query row 0
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int block_size,
    const unsigned int sliding_window,           // 0 = full attention
    const unsigned int rel_extent,
    const float inv_sqrt_d,
    unsigned char* __restrict__ q_out,           // optional [q_len, heads * 64] NVFP4 for wo (NULL = BF16 O)
    unsigned char* __restrict__ s_swz,           // optional [q_len, heads * 8] 128x4 swizzled UE4M3 scales
    const float inv_g_a                          // fixed 1 / g_a when q_out != NULL
) {
    atlas_pdl_enter();
    __shared__ __align__(128) __nv_bfloat16 Ks[FP_BC * FP_HD];
    __shared__ __align__(128) __nv_bfloat16 Vs[FP_BC * FP_HD];
    extern __shared__ __align__(16) __nv_bfloat16 fp_bias[];   // [FP_WARPS][16][FP_BP]
    // heads fastest (a KV head's query heads read its tiles from L2), the last query
    // tiles (the most keys) first
    const unsigned int lin = gridDim.x - 1 - blockIdx.x;
    const unsigned int head = lin % num_q_heads, q0 = (lin / num_q_heads) * FP_BQ;
    const unsigned int kvh = head / (num_q_heads / num_kv_heads);
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (q0 >= q_len) {
        if (q_out != nullptr) {
            const unsigned int lr = tid >> 1, grp = tid & 1u;
            const unsigned int gr = q0 + lr;
            const unsigned int kb0 = head * 8u + grp * 4u;
            const unsigned int k_pad = num_q_heads * 8u;
            const size_t off = ((size_t)(gr >> 7) * (k_pad >> 2) + (kb0 >> 2)) * 512u
                             + (gr & 31u) * 16u + ((gr >> 5) & 3u) * 4u;
            *(unsigned int*)(s_swz + off) = 0u;
        }
        return;
    }
    const unsigned int g8 = lane / 4, t2 = (lane % 4) * 2;
    const unsigned int r_base = q0 + warp * 16;                    // this warp's first row
    const unsigned int r0 = r_base + g8, r1 = r0 + 8;              // this thread's two rows
    const unsigned int qa0 = q_offset + r0, qa1 = q_offset + r1;    // their absolute positions
    const unsigned int kv_len = q_offset + q_len;
    const unsigned int wq = q_offset + r_base;                     // the warp's first absolute row
    const bool warp_rows = r_base < q_len;

    // the CTA's key range: causal end, window start, in whole tiles
    const unsigned int k_end = q_offset + min(q0 + FP_BQ, q_len);
    unsigned int k_begin = 0;
    if (sliding_window > 0 && q_offset + q0 + 1 > sliding_window) k_begin = q_offset + q0 + 1 - sliding_window;
    const int t_lo = (int)(k_begin / FP_BC), t_hi = (int)((k_end + FP_BC - 1) / FP_BC);   // [t_lo, t_hi)

    // Q fragments of this warp's 16 rows, 8 k16 steps of 4 registers
    unsigned int qf[FP_HD / 16][4];
    {
        const unsigned long long qs = (unsigned long long)num_q_heads * FP_HD;
        const __nv_bfloat16* p0 = Q + (unsigned long long)min(r0, q_len - 1) * qs + head * FP_HD;
        const __nv_bfloat16* p1 = Q + (unsigned long long)min(r1, q_len - 1) * qs + head * FP_HD;
#pragma unroll
        for (int k = 0; k < FP_HD / 16; k++) {
            qf[k][0] = *(const unsigned int*)(p0 + k * 16 + t2);
            qf[k][1] = *(const unsigned int*)(p1 + k * 16 + t2);
            qf[k][2] = *(const unsigned int*)(p0 + k * 16 + t2 + 8);
            qf[k][3] = *(const unsigned int*)(p1 + k * 16 + t2 + 8);
        }
    }
    // this warp's rows' relative-position features: the bias MMA's A fragment
    unsigned int ra[4];
    {
        const __nv_bfloat16* p0 = rel + ((unsigned long long)min(r0, q_len - 1) * num_q_heads + head) * FP_D_REL;
        const __nv_bfloat16* p1 = rel + ((unsigned long long)min(r1, q_len - 1) * num_q_heads + head) * FP_D_REL;
        ra[0] = *(const unsigned int*)(p0 + t2);
        ra[1] = *(const unsigned int*)(p1 + t2);
        ra[2] = *(const unsigned int*)(p0 + t2 + 8);
        ra[3] = *(const unsigned int*)(p1 + t2 + 8);
    }

    const unsigned long long page = (unsigned long long)block_size * num_kv_heads * FP_HD;
    const unsigned long long rowp = (unsigned long long)num_kv_heads * FP_HD;
    const unsigned int ks = (unsigned int)__cvta_generic_to_shared(Ks), vs = (unsigned int)__cvta_generic_to_shared(Vs);
    // 64 keys x 128 dims of K or V: 1024 chunks of 16 bytes, 8 a thread; keys outside
    // [k_begin, kv_len) are zero-filled. The block size is a power of two (attn_ops.rs), so
    // keys are located by shifts: a division took an eighth of the kernel's time.
    const unsigned int bs_shift = __ffs(block_size) - 1, bs_mask = block_size - 1;
    auto issue = [&](unsigned int dst, const __nv_bfloat16* src, int t) {
        const unsigned int chunk = tid % 16;
#pragma unroll
        for (int i = 0; i < FP_BC * 16 / FP_THREADS; i++) {
            const unsigned int row = tid / 16 + i * (FP_THREADS / 16);
            const unsigned int pos = (unsigned int)t * FP_BC + row;
            const bool ok = pos >= k_begin && pos < kv_len;
            const unsigned long long off = ok ? (unsigned long long)block_table[pos >> bs_shift] * page
                                                    + (unsigned long long)(pos & bs_mask) * rowp + kvh * FP_HD + chunk * 8
                                              : 0ull;
            fp_cp16(fp_at(dst, row, chunk), src + off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[FP_HD / 8][4];
#pragma unroll
    for (int i = 0; i < FP_HD / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    __nv_bfloat16* tb = fp_bias + warp * 16 * FP_BP;
    const unsigned int par = g8 & 1;   // odd rows staged one column right: their sheared pairs stay 4-byte aligned

    if (t_hi > t_lo) issue(ks, K_cache, t_hi - 1);
    for (int t = t_hi - 1; t >= t_lo; t--) {
        const unsigned int kt = (unsigned int)t * FP_BC;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();   // K(t) visible; every warp is done with V(t + 1)
        issue(vs, V_cache, t);

        // this warp's rows see keys [wq + 15 - (window - 1), wq + 15]
        const bool active = warp_rows && kt <= wq + 15
                            && (sliding_window == 0 || kt + FP_BC + sliding_window > wq + 1);
        float s[FP_BC / 8][4];
        if (active) {
            // S = Q K^T over this tile: 8 n8 tiles of keys
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < FP_HD / 16; k++) {
#pragma unroll
                for (int np = 0; np < FP_BC / 16; np++) {
                    const unsigned int key = 8 * (2 * np + (lane >> 4)) + (lane & 7);
                    const unsigned int chunk = 2 * k + ((lane >> 3) & 1);
                    unsigned int b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(fp_at(ks, key, chunk)));
                    fp_mma(s[2 * np], qf[k], b0, b1);
                    fp_mma(s[2 * np + 1], qf[k], b2, b3);
                }
            }
            // bias[row a][key b] at distance d = wq + a - (kt + b) = d_lo + (a + FP_BC - 1 - b):
            // B column i is rel_proj row d_lo + i (the zero row outside 0 .. rel_extent), one
            // 8-byte load a lane
            const int d_lo = (int)wq - (int)kt - (FP_BC - 1);
            const bool biased = d_lo < (int)rel_extent;
            if (biased) {
#pragma unroll
                for (int nb = 0; nb < FP_BD / 8; nb++) {
                    const int d = d_lo + nb * 8 + (int)g8;
                    const unsigned int row = d >= 0 && d < (int)rel_extent ? (unsigned int)d : rel_extent;
                    const uint2 b = __ldg(rel_proj_lanes + row * 4 + t2 / 2);
                    const unsigned int b0 = b.x, b1 = b.y;
                    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    fp_mma(c, ra, b0, b1);
                    const unsigned int col = nb * 8 + t2 + par;   // <= 80 < FP_BP
                    tb[g8 * FP_BP + col] = __float2bfloat16(c[0]);
                    tb[g8 * FP_BP + col + 1] = __float2bfloat16(c[1]);
                    tb[(g8 + 8) * FP_BP + col] = __float2bfloat16(c[2]);
                    tb[(g8 + 8) * FP_BP + col + 1] = __float2bfloat16(c[3]);
                }
                __syncwarp();
            }
            // scale, then the bias (staged as exactly 0 past its reach), then the masks: only
            // tiles on the diagonal or the window's edge, or with rows past the chunk, test keys.
            // Uniform branches around whole loops: per-score branches had the compiler copy
            // the softmax for every path, doubling the kernel's code.
            if (biased) {
#pragma unroll
                for (int n = 0; n < FP_BC / 8; n++) {
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        // keys (c, c + 1) of row a sit at columns (a + 63 - c, a + 62 - c), shifted by par
                        const unsigned int a = g8 + 8 * h, c = n * 8 + t2;
                        const unsigned int w = *(const unsigned int*)(tb + a * FP_BP + a + (FP_BC - 2) - c + par);
                        s[n][2 * h] = fmaf(s[n][2 * h], inv_sqrt_d, __uint_as_float(w & 0xffff0000u));
                        s[n][2 * h + 1] = fmaf(s[n][2 * h + 1], inv_sqrt_d, __uint_as_float(w << 16));
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < FP_BC / 8; n++)
#pragma unroll
                    for (int j = 0; j < 4; j++) s[n][j] *= inv_sqrt_d;
            }
            const bool edge = kt + FP_BC - 1 > wq || (sliding_window > 0 && kt + sliding_window < wq + 16)
                              || r_base + 15 >= q_len;
            if (edge) {
#pragma unroll
                for (int n = 0; n < FP_BC / 8; n++) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const unsigned int qa = j < 2 ? qa0 : qa1, r = j < 2 ? r0 : r1;
                        const unsigned int key = kt + n * 8 + t2 + (j & 1);
                        const bool live = r < q_len && key <= qa && (sliding_window == 0 || qa - key < sliding_window);
                        if (!live) s[n][j] = -INFINITY;
                    }
                }
            }
            float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) {
                tmax0 = fmaxf(tmax0, fmaxf(s[n][0], s[n][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s[n][2], s[n][3]));
            }
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 2));
            // a row with no visible key yet keeps m = -inf: exponents relative to 0 there
            // (every term 0)
            const float nm0 = fmaxf(m0, tmax0), nm1 = fmaxf(m1, tmax1);
            const float u0 = nm0 == -INFINITY ? 0.0f : nm0, u1 = nm1 == -INFINITY ? 0.0f : nm1;
            const float e0 = fp_ex2((m0 - u0) * FP_LOG2E), e1 = fp_ex2((m1 - u1) * FP_LOG2E);
            m0 = nm0;
            m1 = nm1;
            float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) {
                s[n][0] = fp_ex2((s[n][0] - u0) * FP_LOG2E);
                s[n][1] = fp_ex2((s[n][1] - u0) * FP_LOG2E);
                s[n][2] = fp_ex2((s[n][2] - u1) * FP_LOG2E);
                s[n][3] = fp_ex2((s[n][3] - u1) * FP_LOG2E);
                ps0 += s[n][0] + s[n][1];
                ps1 += s[n][2] + s[n][3];
            }
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * e0 + ps0;
            l1 = l1 * e1 + ps1;
#pragma unroll
            for (int i = 0; i < FP_HD / 8; i++) {
                acc[i][0] *= e0;
                acc[i][1] *= e0;
                acc[i][2] *= e1;
                acc[i][3] *= e1;
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();   // V(t) visible; every warp is done with K(t)
        if (t - 1 >= t_lo) issue(ks, K_cache, t - 1);

        if (active) {
            // O += P V: P (BF16) from the score fragments, V^T fragments by ldmatrix.trans
#pragma unroll
            for (int kk = 0; kk < FP_BC / 16; kk++) {
                const unsigned int pa[4] = {fp_pack(s[2 * kk][0], s[2 * kk][1]), fp_pack(s[2 * kk][2], s[2 * kk][3]),
                                            fp_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                            fp_pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
                for (int dp = 0; dp < FP_HD / 16; dp++) {
                    const unsigned int i4 = lane >> 3;
                    const unsigned int key = 16 * kk + 8 * (i4 & 1) + (lane & 7);
                    const unsigned int chunk = 2 * dp + (i4 >> 1);
                    unsigned int v0, v1, v2, v3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(fp_at(vs, key, chunk)));
                    fp_mma(acc[2 * dp], pa, v0, v1);
                    fp_mma(acc[2 * dp + 1], pa, v2, v3);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    // the sink: one extra logit with a zero value joins the normaliser
    float inv0 = 0.0f, inv1 = 0.0f;
    if (warp_rows) {
        const float sg0 = __bfloat162float(sinks[(unsigned long long)min(r0, q_len - 1) * num_q_heads + head]);
        const float sg1 = __bfloat162float(sinks[(unsigned long long)min(r1, q_len - 1) * num_q_heads + head]);
        const float n0 = fmaxf(m0, sg0), n1 = fmaxf(m1, sg1);
        const float e0 = __expf(m0 - n0), e1 = __expf(m1 - n1);
        l0 = l0 * e0 + __expf(sg0 - n0);
        l1 = l1 * e1 + __expf(sg1 - n1);
#pragma unroll
        for (int i = 0; i < FP_HD / 8; i++) {
            acc[i][0] *= e0;
            acc[i][1] *= e0;
            acc[i][2] *= e1;
            acc[i][3] *= e1;
        }
        inv0 = 1.0f / l0;
        inv1 = 1.0f / l1;
    }
    const unsigned long long os = (unsigned long long)num_q_heads * FP_HD;
    if (q_out == nullptr) {
        if (!warp_rows) return;
        // the attention output BF16(acc / l), then the output gate as inkling2_gate_mul applies
        // it: BF16(o * sigmoid(g))
        auto gated = [&](float a, float b, float inv, unsigned long long at) {
            const __nv_bfloat162 o = __floats2bfloat162_rn(a * inv, b * inv);
            const __nv_bfloat162 g = *(const __nv_bfloat162*)&gate[at];
            *(__nv_bfloat162*)&O[at] = __floats2bfloat162_rn(__low2float(o) / (1.0f + __expf(-__low2float(g))),
                                                              __high2float(o) / (1.0f + __expf(-__high2float(g))));
        };
#pragma unroll
        for (int d = 0; d < FP_HD / 8; d++) {
            const unsigned int col = head * FP_HD + d * 8 + t2;
            if (r0 < q_len) gated(acc[d][0], acc[d][1], inv0, (unsigned long long)r0 * os + col);
            if (r1 < q_len) gated(acc[d][2], acc[d][3], inv1, (unsigned long long)r1 * os + col);
        }
        return;
    }

    // Fused direct NVFP4 epilogue for cuBLASLt wo: skips the 50 MB BF16 s.gated write and
    // separate inkling2_quant_fp4_swizzled launch. Stages 64x64 B codes + 64x8 B scales in
    // idle SMEM Ks for coalesced uint4 / uint32 stores (caller guarantees q_len % 128 == 0).
    __syncthreads();
    unsigned char (*sq)[64] = (unsigned char (*)[64])Ks;
    unsigned char (*ss)[8] = (unsigned char (*)[8])((unsigned char*)Ks + 4096u);
    if (warp_rows) {
        const unsigned int c = lane & 3u;
        const float inv_sf = inv_g_a * (1.0f / 6.0f);
        const float g_a = __frcp_rn(inv_g_a);
        auto gate2 = [&](float a, float b, float inv, unsigned long long at, float& v0, float& v1) {
            const __nv_bfloat162 o = __floats2bfloat162_rn(a * inv, b * inv);
            const __nv_bfloat162 g = *(const __nv_bfloat162*)&gate[at];
            const __nv_bfloat162 y = __floats2bfloat162_rn(
                __low2float(o) * __frcp_rn(1.0f + __expf(-__low2float(g))),
                __high2float(o) * __frcp_rn(1.0f + __expf(-__high2float(g))));
            v0 = __low2float(y);
            v1 = __high2float(y);
        };
#pragma unroll
        for (unsigned int dp = 0; dp < 8u; ++dp) {
            const unsigned int col0 = head * FP_HD + dp * 16u + t2;
            const unsigned int col1 = col0 + 8u;
#pragma unroll
            for (int jr = 0; jr < 2; ++jr) {
                const unsigned int r = jr ? r1 : r0;
                const float inv = jr ? inv1 : inv0;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (r < q_len) {
                    const unsigned long long rbase = (unsigned long long)r * os;
                    gate2(acc[2 * dp][2 * jr], acc[2 * dp][2 * jr + 1], inv, rbase + col0, v0, v1);
                    gate2(acc[2 * dp + 1][2 * jr], acc[2 * dp + 1][2 * jr + 1], inv, rbase + col1, v2, v3);
                }
                float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                __nv_fp8_e4m3 f8(mx * inv_sf);
                const float dec = __fmul_rn((float)f8, g_a);
                const float iq = dec > 0.0f ? __frcp_rn(dec) : 0.0f;
                unsigned int b0, b1;
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b0) : "f"(__fmul_rn(v0, iq)), "f"(__fmul_rn(v1, iq)));
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
                    : "=r"(b1) : "f"(__fmul_rn(v2, iq)), "f"(__fmul_rn(v3, iq)));
                const unsigned int lr = warp * 16u + g8 + 8u * (unsigned int)jr;
                sq[lr][dp * 8u + c] = (unsigned char)b0;
                sq[lr][dp * 8u + 4u + c] = (unsigned char)b1;
                if (c == 0u) ss[lr][dp] = f8.__x;
            }
        }
    }
    __syncthreads();
    const size_t q_row_bytes = (size_t)num_q_heads * (FP_HD / 2);
#pragma unroll
    for (unsigned int step = 0; step < 2u; ++step) {
        const unsigned int idx = step * 128u + tid;
        const unsigned int lr = idx >> 2, seg = idx & 3u;
        const unsigned int gr = q0 + lr;
        if (gr < q_len) {
            *(uint4*)(q_out + (size_t)gr * q_row_bytes + head * 64u + seg * 16u) =
                *(const uint4*)&sq[lr][seg * 16u];
        }
    }
    {
        const unsigned int lr = tid >> 1, grp = tid & 1u;
        const unsigned int gr = q0 + lr;
        const unsigned int kb0 = head * 8u + grp * 4u;
        const unsigned int k_pad = num_q_heads * 8u;
        const size_t off = ((size_t)(gr >> 7) * (k_pad >> 2) + (kb0 >> 2)) * 512u
                         + (gr & 31u) * 16u + ((gr >> 5) & 3u) * 4u;
        *(unsigned int*)(s_swz + off) = (gr < q_len) ? *(const unsigned int*)&ss[lr][grp * 4u] : 0u;
    }
}

// Cascade Pass 1: shared-prefix FlashAttention across all active sequences at once.
// Every query row `0..total_rows` attends shared keys `[k_start, k_end)` (both multiples of
// FP_BC=64) using sequence 0's block table (identical across every sequence in this range).
// Zero causal mask, zero sliding-window mask, zero relative bias (`k_end <= min_q - rel_extent + 1`
// and `k_start >= max_q + 1 - sliding_window`). Writes unnormalized FP32 O[128], m, l into
// `partials[(row * num_q_heads + head) * (FP_HD + 2)]` for Cascade Pass 2 (`inkling2_flash_decode`).
// Grid: (ceil(total_rows * group / 64), num_kv_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(FP_THREADS, 2) inkling2_flash_prefix(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    float* __restrict__ partials,
    const int* __restrict__ block_table,
    const unsigned int total_rows,
    const unsigned int k_start,
    const unsigned int k_end,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int block_size,
    const unsigned int q_stride,
    const float inv_sqrt_d,
    const unsigned int* __restrict__ k_bounds
) {
    atlas_pdl_enter();
    const unsigned int k_lo = k_bounds ? k_bounds[0] : k_start;
    const unsigned int k_hi = k_bounds ? k_bounds[1] : k_end;
    if (k_lo >= k_hi) return;
    __shared__ __align__(128) __nv_bfloat16 Ks[FP_BC * FP_HD];
    __shared__ __align__(128) __nv_bfloat16 Vs[FP_BC * FP_HD];

    const unsigned int kvh = blockIdx.y;
    const unsigned int group = num_q_heads / num_kv_heads;
    const unsigned int m_q = total_rows * group;
    const unsigned int q0 = blockIdx.x * FP_BQ;
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int g8 = lane / 4, t2 = (lane % 4) * 2;
    const unsigned int q_base = q0 + warp * 16;
    const bool warp_active = q_base < m_q;
    const unsigned int qi0 = q_base + g8, qi1 = qi0 + 8;
    const bool v0 = qi0 < m_q, v1 = qi1 < m_q;
    const unsigned int c0 = v0 ? qi0 : (m_q - 1), c1 = v1 ? qi1 : (m_q - 1);
    const unsigned int row0 = c0 / group, h0 = kvh * group + (c0 % group);
    const unsigned int row1 = c1 / group, h1 = kvh * group + (c1 % group);

    unsigned int qf[FP_HD / 16][4];
    if (warp_active) {
        const __nv_bfloat16* p0 = Q + (unsigned long long)row0 * q_stride + h0 * FP_HD;
        const __nv_bfloat16* p1 = Q + (unsigned long long)row1 * q_stride + h1 * FP_HD;
#pragma unroll
        for (int k = 0; k < FP_HD / 16; k++) {
            qf[k][0] = *(const unsigned int*)(p0 + k * 16 + t2);
            qf[k][1] = *(const unsigned int*)(p1 + k * 16 + t2);
            qf[k][2] = *(const unsigned int*)(p0 + k * 16 + t2 + 8);
            qf[k][3] = *(const unsigned int*)(p1 + k * 16 + t2 + 8);
        }
    }

    const unsigned long long rowp = (unsigned long long)num_kv_heads * FP_HD;
    const unsigned long long page = (unsigned long long)block_size * rowp;
    const unsigned int bs_shift = __ffs(block_size) - 1, bs_mask = block_size - 1;
    const unsigned int ks = (unsigned int)__cvta_generic_to_shared(Ks);
    const unsigned int vs = (unsigned int)__cvta_generic_to_shared(Vs);
    const int t_lo = (int)(k_lo / FP_BC), t_hi = (int)(k_hi / FP_BC);

    auto issue = [&](unsigned int dst, const __nv_bfloat16* src, int t) {
        const unsigned int chunk = tid % 16;
#pragma unroll
        for (int i = 0; i < (FP_BC * 16) / FP_THREADS; i++) {
            const unsigned int row = tid / 16 + i * (FP_THREADS / 16);
            const unsigned int pos = (unsigned int)t * FP_BC + row;
            const unsigned long long off = (unsigned long long)(unsigned int)block_table[pos >> bs_shift] * page
                + (unsigned long long)(pos & bs_mask) * rowp
                + (unsigned long long)kvh * FP_HD + chunk * 8;
            fp_cp16(fp_at(dst, row, chunk), src + off, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[FP_HD / 8][4];
#pragma unroll
    for (int i = 0; i < FP_HD / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    if (t_hi > t_lo) issue(ks, K_cache, t_hi - 1);
    for (int t = t_hi - 1; t >= t_lo; t--) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        issue(vs, V_cache, t);

        float s[FP_BC / 8][4];
        if (warp_active) {
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < FP_HD / 16; k++) {
#pragma unroll
                for (int np = 0; np < FP_BC / 16; np++) {
                    const unsigned int key = 8 * (2 * np + (lane >> 4)) + (lane & 7);
                    const unsigned int chunk = 2 * k + ((lane >> 3) & 1);
                    unsigned int b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(fp_at(ks, key, chunk)));
                    fp_mma(s[2 * np], qf[k], b0, b1);
                    fp_mma(s[2 * np + 1], qf[k], b2, b3);
                }
            }
            float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) {
#pragma unroll
                for (int j = 0; j < 4; j++) s[n][j] *= inv_sqrt_d;
                tmax0 = fmaxf(tmax0, fmaxf(s[n][0], s[n][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s[n][2], s[n][3]));
            }
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 2));
            const float nm0 = fmaxf(m0, tmax0), nm1 = fmaxf(m1, tmax1);
            const float u0 = nm0 == -INFINITY ? 0.0f : nm0, u1 = nm1 == -INFINITY ? 0.0f : nm1;
            const float e0 = fp_ex2((m0 - u0) * FP_LOG2E), e1 = fp_ex2((m1 - u1) * FP_LOG2E);
            m0 = nm0;
            m1 = nm1;
            float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
            for (int n = 0; n < FP_BC / 8; n++) {
                s[n][0] = fp_ex2((s[n][0] - u0) * FP_LOG2E);
                s[n][1] = fp_ex2((s[n][1] - u0) * FP_LOG2E);
                s[n][2] = fp_ex2((s[n][2] - u1) * FP_LOG2E);
                s[n][3] = fp_ex2((s[n][3] - u1) * FP_LOG2E);
                ps0 += s[n][0] + s[n][1];
                ps1 += s[n][2] + s[n][3];
            }
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
            l0 = l0 * e0 + ps0;
            l1 = l1 * e1 + ps1;
#pragma unroll
            for (int i = 0; i < FP_HD / 8; i++) {
                acc[i][0] *= e0;
                acc[i][1] *= e0;
                acc[i][2] *= e1;
                acc[i][3] *= e1;
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (t - 1 >= t_lo) issue(ks, K_cache, t - 1);

        if (warp_active) {
#pragma unroll
            for (int kk = 0; kk < FP_BC / 16; kk++) {
                const unsigned int pa[4] = {
                    fp_pack(s[2 * kk][0], s[2 * kk][1]),
                    fp_pack(s[2 * kk][2], s[2 * kk][3]),
                    fp_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    fp_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < FP_HD / 16; dp++) {
                    const unsigned int i4 = lane >> 3;
                    const unsigned int key = 16 * kk + 8 * (i4 & 1) + (lane & 7);
                    const unsigned int chunk = 2 * dp + (i4 >> 1);
                    unsigned int v0, v1, v2, v3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(fp_at(vs, key, chunk)));
                    fp_mma(acc[2 * dp], pa, v0, v1);
                    fp_mma(acc[2 * dp + 1], pa, v2, v3);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    if (!warp_active) return;

    const unsigned long long s0 = ((unsigned long long)row0 * num_q_heads + h0) * (FP_HD + 2);
    const unsigned long long s1 = ((unsigned long long)row1 * num_q_heads + h1) * (FP_HD + 2);
#pragma unroll
    for (int d = 0; d < FP_HD / 8; d++) {
        const unsigned int off = d * 8 + t2;
        if (v0) *(float2*)&partials[s0 + off] = make_float2(acc[d][0], acc[d][1]);
        if (v1) *(float2*)&partials[s1 + off] = make_float2(acc[d][2], acc[d][3]);
    }
    if ((lane & 3u) == 0u) {
        if (v0) *(float2*)&partials[s0 + FP_HD] = make_float2(m0, l0);
        if (v1) *(float2*)&partials[s1 + FP_HD] = make_float2(m1, l1);
    }
}

#define FD_WARPS 4
#define FD_THREADS (FD_WARPS * 32)
#define FD_BC 16
#define FD_BP 24

// Batched multi-sequence / multi-row tensor-core decode & verify attention with
// dynamic shared-prefix KV block deduplication, double-buffered K/V cp.async
// prefetch, relative-position bias, per-token sink, and fused output gate.
// One CTA serves (kv_head, 4 sequences); each warp holds one sequence's
// `rows_per_seq * group <= MT * 16` queries in MT m16n8k16 tiles (MT=1 -> K<=4,
// MT=2 -> K<=9). Whenever sequences in the CTA share a physical KV block ID at
// tile `t`, all 128 threads load that K/V block ONCE into shared memory.
// grid (num_kv_heads, ceil(num_seqs / 4), 1), block 128.
template <int MT>
__device__ __forceinline__ void inkling2_flash_decode_body(
    const __nv_bfloat16* __restrict__ Q,          // [num_seqs * rows_per_seq, q_stride]
    const __nv_bfloat16* __restrict__ K_cache,    // [blocks, block_size, num_kv_heads, 128]
    const __nv_bfloat16* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,                // [num_seqs * rows_per_seq, q_stride], gated
    const __nv_bfloat16* __restrict__ gate,       // [num_seqs * rows_per_seq, q_stride]
    const int* __restrict__ block_tables,         // [num_seqs * rows_per_seq, max_blocks_per_seq]
    const int* __restrict__ positions,            // [num_seqs * rows_per_seq]
    const __nv_bfloat16* __restrict__ rel,        // [num_seqs * rows_per_seq, num_q_heads, FP_D_REL]
    const uint2* __restrict__ rel_proj_lanes,     // [rel_extent + 1, 4]
    const __nv_bfloat16* __restrict__ sinks,      // [num_seqs * rows_per_seq, num_q_heads]
    const unsigned int max_blocks_per_seq,
    const unsigned int num_seqs,
    const unsigned int rows_per_seq,
    const unsigned int num_q_heads,
    const unsigned int num_kv_heads,
    const unsigned int block_size,
    const unsigned int q_stride,
    const unsigned int sliding_window,
    const unsigned int rel_extent,
    const float inv_sqrt_d,
    const float* __restrict__ pre_partials,
    const unsigned int skip_tlo,
    const unsigned int skip_thi,
    const unsigned int* __restrict__ k_bounds
) {
    __shared__ __align__(128) __nv_bfloat16 Ks[FD_WARPS][FD_BC * FP_HD];
    __shared__ __align__(128) __nv_bfloat16 Vs[FD_WARPS][FD_BC * FP_HD];
    __shared__ __align__(16) __nv_bfloat16 fb[FD_WARPS * 16 * FD_BP];
    __shared__ unsigned int sh_tlo[FD_WARPS], sh_thi[FD_WARPS], sh_kvend[FD_WARPS];
    __shared__ int sh_blk[FD_WARPS];

    const unsigned int seq_base = blockIdx.x * FD_WARPS;
    const unsigned int kvh = blockIdx.y;
    const unsigned int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned int g8 = lane / 4, t2 = (lane % 4) * 2;
    const unsigned int seq = seq_base + warp;
    const bool valid_seq = seq < num_seqs;
    const unsigned int group = num_q_heads / num_kv_heads;
    const unsigned int m_rows = rows_per_seq * group;
    const unsigned long long base_row = valid_seq ? ((unsigned long long)seq * rows_per_seq) : 0ull;

    unsigned int i0[MT], i1[MT], rr0[MT], rr1[MT], h0[MT], h1[MT];
    unsigned long long row0_idx[MT], row1_idx[MT];
    unsigned int qa0[MT], qa1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        i0[mt] = mt * 16 + g8;
        i1[mt] = mt * 16 + g8 + 8;
        const unsigned int c0 = min(i0[mt], m_rows - 1);
        const unsigned int c1 = min(i1[mt], m_rows - 1);
        rr0[mt] = c0 / group;
        rr1[mt] = c1 / group;
        h0[mt] = kvh * group + (c0 % group);
        h1[mt] = kvh * group + (c1 % group);
        row0_idx[mt] = valid_seq ? (base_row + rr0[mt]) : 0ull;
        row1_idx[mt] = valid_seq ? (base_row + rr1[mt]) : 0ull;
        qa0[mt] = 0u;
        qa1[mt] = 0u;
    }

    unsigned int q_pos0 = 0u, q_pos_last = 0u, kv_end = 0u, w_tlo = 0u, w_thi = 0u;
    if (valid_seq) {
        q_pos0 = (unsigned int)positions[base_row];
        q_pos_last = (unsigned int)positions[base_row + rows_per_seq - 1];
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            qa0[mt] = (unsigned int)positions[row0_idx[mt]];
            qa1[mt] = (unsigned int)positions[row1_idx[mt]];
        }
        kv_end = q_pos_last + 1;
        const unsigned int k_begin =
            (sliding_window > 0 && q_pos0 + 1 > sliding_window) ? (q_pos0 + 1 - sliding_window) : 0u;
        w_tlo = k_begin / FD_BC;
        w_thi = (kv_end + FD_BC - 1) / FD_BC;
    }
    if (lane == 0) {
        sh_tlo[warp] = w_tlo;
        sh_thi[warp] = w_thi;
        sh_kvend[warp] = kv_end;
    }
    __syncthreads();

    unsigned int cta_tlo = 0xFFFFFFFFu, cta_thi = 0u;
#pragma unroll
    for (int w = 0; w < FD_WARPS; w++) {
        if (sh_thi[w] > sh_tlo[w]) {
            cta_tlo = min(cta_tlo, sh_tlo[w]);
            cta_thi = max(cta_thi, sh_thi[w]);
        }
    }

    // MT=1 fits Q in registers with 0 spills; MT=2 streams Q from L1 cache
    // (24 KB/CTA <= 128 KB L1) to stay well below 255 regs with 0 local spills.
    const __nv_bfloat16* qp0[MT];
    const __nv_bfloat16* qp1[MT];
    unsigned int qf[MT == 1 ? FP_HD / 16 : 1][4];
    unsigned int ra[MT][4];
    if (valid_seq) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            qp0[mt] = Q + row0_idx[mt] * q_stride + h0[mt] * FP_HD;
            qp1[mt] = Q + row1_idx[mt] * q_stride + h1[mt] * FP_HD;
            if constexpr (MT == 1) {
#pragma unroll
                for (int k = 0; k < FP_HD / 16; k++) {
                    qf[k][0] = *(const unsigned int*)(qp0[0] + k * 16 + t2);
                    qf[k][1] = *(const unsigned int*)(qp1[0] + k * 16 + t2);
                    qf[k][2] = *(const unsigned int*)(qp0[0] + k * 16 + t2 + 8);
                    qf[k][3] = *(const unsigned int*)(qp1[0] + k * 16 + t2 + 8);
                }
            }
            const __nv_bfloat16* r0p = rel + (row0_idx[mt] * num_q_heads + h0[mt]) * FP_D_REL;
            const __nv_bfloat16* r1p = rel + (row1_idx[mt] * num_q_heads + h1[mt]) * FP_D_REL;
            ra[mt][0] = *(const unsigned int*)(r0p + t2);
            ra[mt][1] = *(const unsigned int*)(r1p + t2);
            ra[mt][2] = *(const unsigned int*)(r0p + t2 + 8);
            ra[mt][3] = *(const unsigned int*)(r1p + t2 + 8);
        }
    }

    const int* table0 = block_tables + base_row * max_blocks_per_seq;
    const int* table_last = block_tables + (base_row + rows_per_seq - 1) * max_blocks_per_seq;
    const unsigned long long rowp = (unsigned long long)num_kv_heads * FP_HD;
    const unsigned long long page = (unsigned long long)block_size * rowp;
    const unsigned int bs_shift = __ffs(block_size) - 1, bs_mask = block_size - 1;
    const unsigned int ks_base = (unsigned int)__cvta_generic_to_shared(Ks[0]);
    const unsigned int vs_base = (unsigned int)__cvta_generic_to_shared(Vs[0]);
    constexpr unsigned int FD_TILE_BYTES = FD_BC * FP_HD * 2u;
    __nv_bfloat16* tb = fb + warp * 16 * FD_BP;

    auto issue_all = [&](unsigned int dst_base, const __nv_bfloat16* src,
                         unsigned int kt, int n_uniq, const int (&blks)[FD_WARPS], const unsigned int (&ends)[FD_WARPS]) {
        const unsigned int blk_off_tok = kt & bs_mask;
        if (n_uniq == 1) {
            const int pb = blks[0];
            const unsigned int me = ends[0];
            const unsigned int chunk = tid & 15u;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const unsigned int row = (tid >> 4) + i * 8u;
                const bool ok = (kt + row) < me;
                const unsigned long long off = ok
                    ? (unsigned long long)(unsigned int)pb * page
                      + (unsigned long long)(blk_off_tok + row) * rowp
                      + (unsigned long long)kvh * FP_HD + chunk * 8u
                    : 0ull;
                fp_cp16(fp_at(dst_base, row, chunk), src + off, ok);
            }
        } else if (n_uniq == 2) {
            const unsigned int u = warp >> 1;
            const unsigned int lt = tid & 63u;
            const unsigned int dst = dst_base + u * FD_TILE_BYTES;
            const int pb = blks[u];
            const unsigned int me = ends[u];
            const unsigned int chunk = lt & 15u;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned int row = (lt >> 4) + i * 4u;
                const bool ok = (kt + row) < me;
                const unsigned long long off = ok
                    ? (unsigned long long)(unsigned int)pb * page
                      + (unsigned long long)(blk_off_tok + row) * rowp
                      + (unsigned long long)kvh * FP_HD + chunk * 8u
                    : 0ull;
                fp_cp16(fp_at(dst, row, chunk), src + off, ok);
            }
        } else if ((int)warp < n_uniq) {
            const unsigned int dst = dst_base + warp * FD_TILE_BYTES;
            const int pb = blks[warp];
            const unsigned int me = ends[warp];
            const unsigned int chunk = lane & 15u;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const unsigned int row = (lane >> 4) + i * 2u;
                const bool ok = (kt + row) < me;
                const unsigned long long off = ok
                    ? (unsigned long long)(unsigned int)pb * page
                      + (unsigned long long)(blk_off_tok + row) * rowp
                      + (unsigned long long)kvh * FP_HD + chunk * 8u
                    : 0ull;
                fp_cp16(fp_at(dst, row, chunk), src + off, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    auto publish_tile_blks = [&](int t) {
        if (lane == 0) {
            int b = -1;
            if (valid_seq && (unsigned int)t >= w_tlo && (unsigned int)t < w_thi) {
                const unsigned int kt = (unsigned int)t * FD_BC;
                const int* tbl = (kt <= q_pos0) ? table0 : table_last;
                b = tbl[kt >> bs_shift];
            }
            sh_blk[warp] = b;
        }
    };

    auto unpack_unique = [&](int (&ublk)[FD_WARPS], unsigned int (&uend)[FD_WARPS], int& my_u) -> int {
        int nu = 0;
        my_u = -1;
        const int my_b = sh_blk[warp];
#pragma unroll
        for (int u = 0; u < FD_WARPS; u++) {
            const int b = sh_blk[u];
            if (b < 0) continue;
            bool seen = false;
            for (int p = 0; p < u; p++) {
                if (sh_blk[p] == b) seen = true;
            }
            if (seen) continue;
            unsigned int me = 0u;
#pragma unroll
            for (int w = u; w < FD_WARPS; w++) {
                if (sh_blk[w] == b) me = max(me, sh_kvend[w]);
            }
            if (b == my_b) my_u = nu;
            ublk[nu] = b;
            uend[nu] = me;
            nu++;
        }
        return nu;
    };

    const unsigned int eff_skip_tlo = k_bounds ? (k_bounds[0] / FD_BC) : skip_tlo;
    const unsigned int eff_skip_thi = k_bounds ? (k_bounds[1] / FD_BC) : skip_thi;
    const bool use_pre = (pre_partials != nullptr) && (k_bounds == nullptr || eff_skip_thi > eff_skip_tlo);

    float acc[MT][FP_HD / 8][4];
    float m0[MT], m1[MT], l0[MT], l1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        if (use_pre && valid_seq) {
            const unsigned long long s0 = (row0_idx[mt] * num_q_heads + h0[mt]) * (FP_HD + 2);
            const unsigned long long s1 = (row1_idx[mt] * num_q_heads + h1[mt]) * (FP_HD + 2);
#pragma unroll
            for (int d = 0; d < FP_HD / 8; d++) {
                const unsigned int off = d * 8 + t2;
                const float2 p0 = *(const float2*)&pre_partials[s0 + off];
                const float2 p1 = *(const float2*)&pre_partials[s1 + off];
                acc[mt][d][0] = p0.x;
                acc[mt][d][1] = p0.y;
                acc[mt][d][2] = p1.x;
                acc[mt][d][3] = p1.y;
            }
            const float2 ml0 = *(const float2*)&pre_partials[s0 + FP_HD];
            const float2 ml1 = *(const float2*)&pre_partials[s1 + FP_HD];
            m0[mt] = ml0.x;
            l0[mt] = ml0.y;
            m1[mt] = ml1.x;
            l1[mt] = ml1.y;
        } else {
#pragma unroll
            for (int i = 0; i < FP_HD / 8; i++) acc[mt][i][0] = acc[mt][i][1] = acc[mt][i][2] = acc[mt][i][3] = 0.0f;
            m0[mt] = -INFINITY;
            m1[mt] = -INFINITY;
            l0[mt] = 0.0f;
            l1[mt] = 0.0f;
        }
    }

    auto step_down = [&](int t) -> int {
        int nt = t - 1;
        if (eff_skip_thi > eff_skip_tlo && nt >= (int)eff_skip_tlo && nt < (int)eff_skip_thi) {
            nt = (int)eff_skip_tlo - 1;
        }
        return nt;
    };

    int cur_t = (int)cta_thi - 1;
    if (eff_skip_thi > eff_skip_tlo && cur_t >= (int)eff_skip_tlo && cur_t < (int)eff_skip_thi) {
        cur_t = (int)eff_skip_tlo - 1;
    }
    int ublk[FD_WARPS];
    unsigned int uend[FD_WARPS];
    int nu = 0, my_u = -1;
    while (cur_t >= (int)cta_tlo) {
        publish_tile_blks(cur_t);
        __syncthreads();
        nu = unpack_unique(ublk, uend, my_u);
        if (nu > 0) break;
        cur_t = step_down(cur_t);
    }

    if (cur_t >= (int)cta_tlo && nu > 0) {
        issue_all(ks_base, K_cache, (unsigned int)cur_t * FD_BC, nu, ublk, uend);
    }

    while (cur_t >= (int)cta_tlo && nu > 0) {
        const unsigned int kt = (unsigned int)cur_t * FD_BC;
        const int cand_t = step_down(cur_t);
        int next_t = cand_t;
        if (cand_t >= (int)cta_tlo) {
            publish_tile_blks(next_t);
        }

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        issue_all(vs_base, V_cache, kt, nu, ublk, uend);

        int next_nu = 0, next_my_u = -1;
        int n_ublk[FD_WARPS];
        unsigned int n_uend[FD_WARPS];
        bool has_next = false;
        if (cand_t >= (int)cta_tlo) {
            next_nu = unpack_unique(n_ublk, n_uend, next_my_u);
            while (next_nu == 0 && step_down(next_t) >= (int)cta_tlo) {
                __syncthreads();
                next_t = step_down(next_t);
                publish_tile_blks(next_t);
                __syncthreads();
                next_nu = unpack_unique(n_ublk, n_uend, next_my_u);
            }
            has_next = (next_nu > 0);
        }

        const bool mine = (my_u >= 0);
        const unsigned int ks_cur = ks_base + (unsigned int)(mine ? my_u : 0) * FD_TILE_BYTES;
        const unsigned int vs_cur = vs_base + (unsigned int)(mine ? my_u : 0) * FD_TILE_BYTES;
        float s[MT][2][4];
        if (mine) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                s[mt][0][0] = s[mt][0][1] = s[mt][0][2] = s[mt][0][3] = 0.0f;
                s[mt][1][0] = s[mt][1][1] = s[mt][1][2] = s[mt][1][3] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < FP_HD / 16; k++) {
                const unsigned int key = 8 * (lane >> 4) + (lane & 7);
                const unsigned int chunk = 2 * k + ((lane >> 3) & 1);
                unsigned int b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(fp_at(ks_cur, key, chunk)));
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    if constexpr (MT == 1) {
                        fp_mma(s[0][0], qf[k], b0, b1);
                        fp_mma(s[0][1], qf[k], b2, b3);
                    } else {
                        const unsigned int qk[4] = {
                            __ldg((const unsigned int*)(qp0[mt] + k * 16 + t2)),
                            __ldg((const unsigned int*)(qp1[mt] + k * 16 + t2)),
                            __ldg((const unsigned int*)(qp0[mt] + k * 16 + t2 + 8)),
                            __ldg((const unsigned int*)(qp1[mt] + k * 16 + t2 + 8)),
                        };
                        fp_mma(s[mt][0], qk, b0, b1);
                        fp_mma(s[mt][1], qk, b2, b3);
                    }
                }
            }

            const int d_lo = (int)q_pos0 - (int)(kt + FD_BC - 1);
            const bool biased = d_lo < (int)rel_extent;
            const bool edge = kt + FD_BC - 1 > q_pos0
                              || (sliding_window > 0 && kt + sliding_window < q_pos_last + 1);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                if (biased) {
#pragma unroll
                    for (int nb = 0; nb < 3; nb++) {
                        const int d = d_lo + nb * 8 + (int)g8;
                        const unsigned int prow =
                            (d >= 0 && d < (int)rel_extent) ? (unsigned int)d : rel_extent;
                        const uint2 b = __ldg(rel_proj_lanes + prow * 4 + t2 / 2);
                        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        fp_mma(c, ra[mt], b.x, b.y);
                        const unsigned int col = nb * 8 + t2;
                        tb[g8 * FD_BP + col] = __float2bfloat16(c[0]);
                        tb[g8 * FD_BP + col + 1] = __float2bfloat16(c[1]);
                        tb[(g8 + 8) * FD_BP + col] = __float2bfloat16(c[2]);
                        tb[(g8 + 8) * FD_BP + col + 1] = __float2bfloat16(c[3]);
                    }
                    __syncwarp();
#pragma unroll
                    for (int n = 0; n < 2; n++) {
                        const unsigned int k0 = n * 8 + t2, k1 = k0 + 1;
                        const unsigned int c_lo0 = rr0[mt] + (FD_BC - 1) - k0;
                        const unsigned int c_lo1 = rr0[mt] + (FD_BC - 1) - k1;
                        const unsigned int c_hi0 = rr1[mt] + (FD_BC - 1) - k0;
                        const unsigned int c_hi1 = rr1[mt] + (FD_BC - 1) - k1;
                        s[mt][n][0] = fmaf(s[mt][n][0], inv_sqrt_d, __bfloat162float(tb[g8 * FD_BP + c_lo0]));
                        s[mt][n][1] = fmaf(s[mt][n][1], inv_sqrt_d, __bfloat162float(tb[g8 * FD_BP + c_lo1]));
                        s[mt][n][2] = fmaf(s[mt][n][2], inv_sqrt_d, __bfloat162float(tb[(g8 + 8) * FD_BP + c_hi0]));
                        s[mt][n][3] = fmaf(s[mt][n][3], inv_sqrt_d, __bfloat162float(tb[(g8 + 8) * FD_BP + c_hi1]));
                    }
                    if (MT > 1) __syncwarp();
                } else {
#pragma unroll
                    for (int n = 0; n < 2; n++)
#pragma unroll
                        for (int j = 0; j < 4; j++) s[mt][n][j] *= inv_sqrt_d;
                }

                if (edge) {
#pragma unroll
                    for (int n = 0; n < 2; n++) {
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const unsigned int qa = j < 2 ? qa0[mt] : qa1[mt];
                            const unsigned int key = kt + n * 8 + t2 + (j & 1);
                            const bool live = key <= qa && (sliding_window == 0 || qa - key < sliding_window);
                            if (!live) s[mt][n][j] = -INFINITY;
                        }
                    }
                }

                float tmax0 = fmaxf(fmaxf(s[mt][0][0], s[mt][0][1]), fmaxf(s[mt][1][0], s[mt][1][1]));
                float tmax1 = fmaxf(fmaxf(s[mt][0][2], s[mt][0][3]), fmaxf(s[mt][1][2], s[mt][1][3]));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, 2));
                const float nm0 = fmaxf(m0[mt], tmax0), nm1 = fmaxf(m1[mt], tmax1);
                const float u0 = nm0 == -INFINITY ? 0.0f : nm0, u1 = nm1 == -INFINITY ? 0.0f : nm1;
                const float e0 = fp_ex2((m0[mt] - u0) * FP_LOG2E), e1 = fp_ex2((m1[mt] - u1) * FP_LOG2E);
                m0[mt] = nm0;
                m1[mt] = nm1;
                float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    s[mt][n][0] = fp_ex2((s[mt][n][0] - u0) * FP_LOG2E);
                    s[mt][n][1] = fp_ex2((s[mt][n][1] - u0) * FP_LOG2E);
                    s[mt][n][2] = fp_ex2((s[mt][n][2] - u1) * FP_LOG2E);
                    s[mt][n][3] = fp_ex2((s[mt][n][3] - u1) * FP_LOG2E);
                    ps0 += s[mt][n][0] + s[mt][n][1];
                    ps1 += s[mt][n][2] + s[mt][n][3];
                }
                ps0 += __shfl_xor_sync(0xffffffff, ps0, 1);
                ps0 += __shfl_xor_sync(0xffffffff, ps0, 2);
                ps1 += __shfl_xor_sync(0xffffffff, ps1, 1);
                ps1 += __shfl_xor_sync(0xffffffff, ps1, 2);
                l0[mt] = l0[mt] * e0 + ps0;
                l1[mt] = l1[mt] * e1 + ps1;
#pragma unroll
                for (int i = 0; i < FP_HD / 8; i++) {
                    acc[mt][i][0] *= e0;
                    acc[mt][i][1] *= e0;
                    acc[mt][i][2] *= e1;
                    acc[mt][i][3] *= e1;
                }
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        // Overlap NEXT tile's K loads into Ks[0..next_nu-1] with P @ V on Vs[my_u]!
        if (has_next) {
            issue_all(ks_base, K_cache, (unsigned int)next_t * FD_BC, next_nu, n_ublk, n_uend);
        }

        if (mine) {
            unsigned int pa[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                pa[mt][0] = fp_pack(s[mt][0][0], s[mt][0][1]);
                pa[mt][1] = fp_pack(s[mt][0][2], s[mt][0][3]);
                pa[mt][2] = fp_pack(s[mt][1][0], s[mt][1][1]);
                pa[mt][3] = fp_pack(s[mt][1][2], s[mt][1][3]);
            }
#pragma unroll
            for (int dp = 0; dp < FP_HD / 16; dp++) {
                const unsigned int i4 = lane >> 3;
                const unsigned int key = 8 * (i4 & 1) + (lane & 7);
                const unsigned int chunk = 2 * dp + (i4 >> 1);
                unsigned int v0, v1, v2, v3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(fp_at(vs_cur, key, chunk)));
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    fp_mma(acc[mt][2 * dp], pa[mt], v0, v1);
                    fp_mma(acc[mt][2 * dp + 1], pa[mt], v2, v3);
                }
            }
        }

        if (!has_next) break;
        cur_t = next_t;
        nu = next_nu;
        my_u = next_my_u;
#pragma unroll
        for (int w = 0; w < FD_WARPS; w++) {
            ublk[w] = n_ublk[w];
            uend[w] = n_uend[w];
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    if (!valid_seq) return;
    const unsigned long long os = (unsigned long long)q_stride;
    auto gated = [&](float a, float b, float inv, unsigned long long at) {
        const __nv_bfloat162 o = __floats2bfloat162_rn(a * inv, b * inv);
        const __nv_bfloat162 g = *(const __nv_bfloat162*)&gate[at];
        *(__nv_bfloat162*)&O[at] = __floats2bfloat162_rn(
            __low2float(o) / (1.0f + __expf(-__low2float(g))),
            __high2float(o) / (1.0f + __expf(-__high2float(g))));
    };
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        const float sg0 = __bfloat162float(sinks[row0_idx[mt] * num_q_heads + h0[mt]]);
        const float sg1 = __bfloat162float(sinks[row1_idx[mt] * num_q_heads + h1[mt]]);
        const float n0 = fmaxf(m0[mt], sg0), n1 = fmaxf(m1[mt], sg1);
        const float e0 = __expf(m0[mt] - n0), e1 = __expf(m1[mt] - n1);
        const float ll0 = l0[mt] * e0 + __expf(sg0 - n0);
        const float ll1 = l1[mt] * e1 + __expf(sg1 - n1);
        const float inv0 = e0 / ll0, inv1 = e1 / ll1;
#pragma unroll
        for (int d = 0; d < FP_HD / 8; d++) {
            const unsigned int col0 = h0[mt] * FP_HD + d * 8 + t2;
            const unsigned int col1 = h1[mt] * FP_HD + d * 8 + t2;
            if (i0[mt] < m_rows) gated(acc[mt][d][0], acc[mt][d][1], inv0, row0_idx[mt] * os + col0);
            if (i1[mt] < m_rows) gated(acc[mt][d][2], acc[mt][d][3], inv1, row1_idx[mt] * os + col1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(FD_THREADS, 2) inkling2_flash_decode(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ gate, const int* __restrict__ block_tables,
    const int* __restrict__ positions, const __nv_bfloat16* __restrict__ rel,
    const uint2* __restrict__ rel_proj_lanes, const __nv_bfloat16* __restrict__ sinks,
    const unsigned int max_blocks_per_seq, const unsigned int num_seqs,
    const unsigned int rows_per_seq, const unsigned int num_q_heads,
    const unsigned int num_kv_heads, const unsigned int block_size,
    const unsigned int q_stride, const unsigned int sliding_window,
    const unsigned int rel_extent, const float inv_sqrt_d,
    const float* __restrict__ pre_partials, const unsigned int skip_tlo,
    const unsigned int skip_thi, const unsigned int* __restrict__ k_bounds
) {
    atlas_pdl_enter();
    inkling2_flash_decode_body<1>(
        Q, K_cache, V_cache, O, gate, block_tables, positions, rel, rel_proj_lanes, sinks,
        max_blocks_per_seq, num_seqs, rows_per_seq, num_q_heads, num_kv_heads, block_size,
        q_stride, sliding_window, rel_extent, inv_sqrt_d, pre_partials, skip_tlo, skip_thi, k_bounds);
}

extern "C" __global__ void __launch_bounds__(FD_THREADS, 2) inkling2_flash_decode_m32(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache, __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ gate, const int* __restrict__ block_tables,
    const int* __restrict__ positions, const __nv_bfloat16* __restrict__ rel,
    const uint2* __restrict__ rel_proj_lanes, const __nv_bfloat16* __restrict__ sinks,
    const unsigned int max_blocks_per_seq, const unsigned int num_seqs,
    const unsigned int rows_per_seq, const unsigned int num_q_heads,
    const unsigned int num_kv_heads, const unsigned int block_size,
    const unsigned int q_stride, const unsigned int sliding_window,
    const unsigned int rel_extent, const float inv_sqrt_d,
    const float* __restrict__ pre_partials, const unsigned int skip_tlo,
    const unsigned int skip_thi, const unsigned int* __restrict__ k_bounds
) {
    atlas_pdl_enter();
    inkling2_flash_decode_body<2>(
        Q, K_cache, V_cache, O, gate, block_tables, positions, rel, rel_proj_lanes, sinks,
        max_blocks_per_seq, num_seqs, rows_per_seq, num_q_heads, num_kv_heads, block_size,
        q_stride, sliding_window, rel_extent, inv_sqrt_d, pre_partials, skip_tlo, skip_thi, k_bounds);
}
#endif  // AMD
