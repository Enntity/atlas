// SPDX-License-Identifier: AGPL-3.0-only

// qwen4_exp GDN prefill: `dense_gemm_ba_gates_prefill` (common/ssm_preprocess.cu)
// with several tokens and every BA output in one CTA.
// Opt-in: ATLAS_QWEN4EXP_PREFILL_BA_ROWS=1.
//
// WHY. The default launches one 256-thread CTA per (token, group of 4 BA
// outputs): at the TP2 rank shape (48 outputs, K = 2560) a 16016-token chunk is
// 192192 CTAs of ~1100 cycles each, re-reading each token's 5 KB activation row
// 12 times -- 2.09 ms a layer on the pair (75 ms of a cold 16K prefill) for a
// GEMM whose bytes take ~0.3 ms.
//
// WHAT CHANGES. One CTA takes QBA_TOK tokens and every group of 4 outputs at
// once: each thread accumulates its slot of every (token, group), so one
// weight load feeds QBA_TOK tokens (the weight was re-read from L2 for every
// token: ~4 GB a 16K chunk) and one activation load every group. The
// transforms run after one barrier, from shared memory holding every
// output's two warp partials.
//
// EXACTNESS. Every output is computed by the same lanes in the same order:
// output n = 4 g + j belongs to threads [64 j, 64 j + 64) exactly as in the
// default's CTA for group g; each lane's partial runs over kv = lane,
// lane + 64, ... with the same products and adds; the same `__shfl_down_sync`
// tree folds each warp; the two warp partials are added in the same order and
// the same sigmoid / softplus / exp expressions follow. Built with
// `--fmad=false` like the rest of this target; the BF16 -> FP32 widening is
// exact wherever it is hoisted to. `scripts/dev/qwen4exp_ba_gates_bench.cu`
// compares every gate byte against the default kernel: GB10, 16016 tokens at
// the TP2 shape, 2.25 -> 0.97 ms.
//
// Grid: (ceil(M / QBA_TOK), 1, 1), Block: (256, 1, 1); N <= 4 * QBA_MAX_GROUPS
// (48: the TP2 rank shape), K % 8 == 0.

#include <cuda_bf16.h>

#ifndef QBA_TOK
#define QBA_TOK 2      // tokens a CTA (4: 1.04 ms, 1: 1.52 at the TP2 16K shape)
#endif
#ifndef QBA_MINB
#define QBA_MINB 4     // CTAs per SM the register budget targets (62 regs, no spills)
#endif
#ifndef QBA_MAX_GROUPS
#define QBA_MAX_GROUPS 12
#endif

extern "C" __global__ void __launch_bounds__(256, QBA_MINB) qwen4exp_ba_gates_prefill_rows(
    const __nv_bfloat16* __restrict__ A,  // [M, K_stride] activations
    const __nv_bfloat16* __restrict__ B,  // [N, K] BA weight (row-major)
    const float* __restrict__ A_log,      // [nv]
    const float* __restrict__ dt_bias,    // [nv]
    float* __restrict__ gate_out,         // [M, gate_stride] FP32
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int K_stride,
    unsigned int gate_stride,
    unsigned int nv,
    unsigned int vheads_per_group
) {
    const unsigned int threads_per_out = 256 / 4;
    const unsigned int local_out = threadIdx.x / threads_per_out;
    const unsigned int lane = threadIdx.x % threads_per_out;
    const unsigned int warp_lane = threadIdx.x % 32;
    const unsigned int groups = (N + 3) / 4;
    __shared__ float smem[QBA_TOK][QBA_MAX_GROUPS * 4 * 2];
    if (groups > QBA_MAX_GROUPS) return;
    const unsigned int tok0 = blockIdx.x * QBA_TOK;
    const unsigned int K_VEC = K / 8;

    // This thread's slot j = local_out of every group of 4 outputs, for each
    // of the CTA's tokens: one weight load feeds QBA_TOK tokens and one
    // activation load every group, each (token, output) keeping its own
    // accumulator in the default's order.
    float acc[QBA_TOK][QBA_MAX_GROUPS];
    #pragma unroll
    for (unsigned int t = 0; t < QBA_TOK; ++t) {
        #pragma unroll
        for (unsigned int g = 0; g < QBA_MAX_GROUPS; ++g) acc[t][g] = 0.0f;
    }
    for (unsigned int kv = lane; kv < K_VEC; kv += threads_per_out) {
        // Widened once (BF16 -> FP32 is exact), used by every group.
        float af[QBA_TOK][8];
        #pragma unroll
        for (unsigned int t = 0; t < QBA_TOK; ++t) {
            const unsigned int token = tok0 + t < M ? tok0 + t : M - 1;
            const uint4 a_data = ((const uint4*)(A + (unsigned long long)token * K_stride))[kv];
            const __nv_bfloat16* ap = reinterpret_cast<const __nv_bfloat16*>(&a_data);
            #pragma unroll
            for (int e = 0; e < 8; ++e) af[t][e] = __bfloat162float(ap[e]);
        }
        #pragma unroll
        for (unsigned int g = 0; g < QBA_MAX_GROUPS; ++g) {
            const unsigned int n = g * 4 + local_out;
            if (g >= groups || n >= N) continue;
            const uint4 b_data = ((const uint4*)(B + (unsigned long long)n * K))[kv];
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&b_data);
            float bf[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) bf[e] = __bfloat162float(bp[e]);
            #pragma unroll
            for (unsigned int t = 0; t < QBA_TOK; ++t) {
                // The default's order: (lo, hi) of each 32-bit word, words 0..3.
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[t][g] += af[t][e] * bf[e];
            }
        }
    }
    #pragma unroll
    for (unsigned int t = 0; t < QBA_TOK; ++t) {
        #pragma unroll
        for (unsigned int g = 0; g < QBA_MAX_GROUPS; ++g) {
            const unsigned int n = g * 4 + local_out;
            if (g >= groups || n >= N) continue;   // uniform over the warp
            float v = acc[t][g];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFF, v, offset);
            }
            if (warp_lane == 0) {
                smem[t][n * 2 + (lane / 32)] = v;
            }
        }
    }
    __syncthreads();
    for (unsigned int idx = threadIdx.x; idx < QBA_TOK * N; idx += blockDim.x) {
        const unsigned int t = idx / N, n = idx % N;
        const unsigned int token = tok0 + t;
        if (token >= M) continue;
        float* gate_tok = gate_out + (unsigned long long)token * gate_stride;
        float result = smem[t][n * 2] + smem[t][n * 2 + 1];
        unsigned int group_dim_ba = 2 * vheads_per_group;
        unsigned int within_group = n % group_dim_ba;
        unsigned int group = n / group_dim_ba;
        if (within_group < vheads_per_group) {
            unsigned int vh = group * vheads_per_group + within_group;
            gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
        } else {
            unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
            float a_log_val = A_log[vh];
            float dt_b = dt_bias[vh];
            float A_val = __expf(fminf(a_log_val, 20.0f));
            float dt = __logf(1.0f + __expf(fminf(result + dt_b, 20.0f)));
            gate_tok[vh] = __expf(-A_val * dt);
        }
    }
}

// ── BF16 Tensor-Core BA GEMM + GDN gates (ATLAS_QWEN4EXP_PREFILL_BA_TC=1) ──
// Grid: (ceil(M / 64), 1, 1), Block: (128, 1, 1); N <= 64, K % 32 == 0, K_stride % 8 == 0.
// 4 warps/CTA (16 rows x 64 cols per warp), 2-stage cp.async pipeline (20.5 KiB SMEM, 4 CTAs/SM).
// Keeps B[N, K] (256 KiB) pinned in L2 (evict_last) and streams A (evict_first) at ~250 GB/s.
extern "C" __global__ void __launch_bounds__(128, 4) qwen4exp_ba_gates_prefill_tc(
    const __nv_bfloat16* __restrict__ A,  // [M, K_stride]
    const __nv_bfloat16* __restrict__ B,  // [N, K]
    const float* __restrict__ A_log,      // [nv]
    const float* __restrict__ dt_bias,    // [nv]
    float* __restrict__ gate_out,         // [M, gate_stride]
    unsigned int M,
    unsigned int N,
    unsigned int K,
    unsigned int K_stride,
    unsigned int gate_stride,
    unsigned int nv,
    unsigned int vheads_per_group
) {
    if (N > 64u || (K & 31u) != 0u) return;
    __shared__ __align__(16) __nv_bfloat16 sA[2][64][40];
    __shared__ __align__(16) __nv_bfloat16 sB[2][64][40];

    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int gid = lane >> 2;
    const unsigned int tig = lane & 3u;
    const unsigned int tok0 = blockIdx.x * 64u;
    if (tok0 >= M) return;

    unsigned long long pol_ef, pol_el;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));

    auto cp16 = [](void* dst, const void* src, bool ok, unsigned long long pol) {
        unsigned int s = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
        asm volatile("{ .reg .u32 t; mov.u32 t, %%tid.x; shr.u32 t, t, 20; add.u32 %0, %0, t; }\n"
                     : "+r"(s));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                     :: "r"(s), "l"(src), "r"(ok ? 16 : 0), "l"(pol));
    };

    const unsigned int steps = K >> 5;
    auto issue = [&](unsigned int st, unsigned int buf) {
        const unsigned int k0 = st << 5;
        #pragma unroll
        for (unsigned int it = 0; it < 2u; ++it) {
            const unsigned int idx = tid + it * 128u;
            const unsigned int r = idx >> 2;
            const unsigned int c8 = (idx & 3u) << 3;
            const bool ok_a = (tok0 + r) < M;
            const __nv_bfloat16* src_a = A + (ok_a ? (unsigned long long)(tok0 + r) * K_stride : 0ull) + k0 + c8;
            cp16(&sA[buf][r][c8], src_a, ok_a, pol_ef);
            const bool ok_b = r < N;
            const __nv_bfloat16* src_b = B + (ok_b ? (unsigned long long)r * K : 0ull) + k0 + c8;
            cp16(&sB[buf][r][c8], src_b, ok_b, pol_el);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    if (steps > 0u) issue(0u, 0u);
    const unsigned int a_r = wid * 16u + (lane & 15u);
    const unsigned int a_c_half = (lane >> 4) * 8u;
    const unsigned int b_r_off = (lane >> 4) * 8u + (lane & 7u);
    const unsigned int b_c_half = ((lane >> 3) & 1u) * 8u;

    for (unsigned int st = 0u; st < steps; ++st) {
        const unsigned int buf = st & 1u;
        if (st + 1u < steps) {
            issue(st + 1u, buf ^ 1u);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0u; kk < 2u; ++kk) {
            const unsigned int ko = kk * 16u;
            unsigned int a0, a1, a2, a3;
            const unsigned int sa = static_cast<unsigned int>(__cvta_generic_to_shared(&sA[buf][a_r][ko + a_c_half]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa));
            #pragma unroll
            for (unsigned int p = 0u; p < 4u; ++p) {
                unsigned int b0, b1, b2, b3;
                const unsigned int sb = static_cast<unsigned int>(
                    __cvta_generic_to_shared(&sB[buf][p * 16u + b_r_off][ko + b_c_half]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sb));
                const unsigned int nt0 = p * 2u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[nt0][0]), "+f"(acc[nt0][1]), "+f"(acc[nt0][2]), "+f"(acc[nt0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[nt0 + 1u][0]), "+f"(acc[nt0 + 1u][1]), "+f"(acc[nt0 + 1u][2]), "+f"(acc[nt0 + 1u][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        __syncthreads();
    }

    auto emit = [&](unsigned int row, unsigned int n, float result) {
        if (row >= M || n >= N) return;
        float* gate_tok = gate_out + (unsigned long long)row * gate_stride;
        const unsigned int group_dim_ba = 2u * vheads_per_group;
        const unsigned int within_group = n % group_dim_ba;
        const unsigned int group = n / group_dim_ba;
        if (within_group < vheads_per_group) {
            const unsigned int vh = group * vheads_per_group + within_group;
            gate_tok[nv + vh] = 1.0f / (1.0f + __expf(-result));
        } else {
            const unsigned int vh = group * vheads_per_group + (within_group - vheads_per_group);
            const float A_val = __expf(fminf(A_log[vh], 20.0f));
            const float dt = __logf(1.0f + __expf(fminf(result + dt_bias[vh], 20.0f)));
            gate_tok[vh] = __expf(-A_val * dt);
        }
    };

    const unsigned int r0 = tok0 + wid * 16u + gid;
    const unsigned int r1 = r0 + 8u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
        const unsigned int c0 = nt * 8u + 2u * tig;
        emit(r0, c0,      acc[nt][0]);
        emit(r0, c0 + 1u, acc[nt][1]);
        emit(r1, c0,      acc[nt][2]);
        emit(r1, c0 + 1u, acc[nt][3]);
    }
}
