// SPDX-License-Identifier: AGPL-3.0-only
//
// Target-local SM120/SM121 native FP8 W8A8 grouped GEMM for official
// block-128 FP8 MoE prefill (`qwen4-35b-a3b`).
//
// Same worklist contract as `moe_w8a8_grouped_gemm_pm4` (M_TILE=128,
// N_TILE=64, 1D compacted worklist built by `moe_build_tile_worklist`),
// but runs hardware `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
// directly on FP8 operands in shared memory (zero BF16 dequant, K_STEP=64,
// 2x tensor-core throughput, bank-conflict-free 80-byte smem stride,
// exact block-128 FP32 scale fold).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define SM120_M_TILE 128u
#define SM120_N_TILE 64u
#define SM120_K_STEP 64u
#define SM120_STRIDE 80u  // 64 + 16 pad: 16B aligned + zero smem bank conflicts
#define SM120_THREADS 256u
#define SM120_NT_PER_WARP 8u  // 64 / 8
#define SM120_FP8_BLOCK 128u

__device__ __forceinline__ void sm120_cp_async_cg_16_pred(
    void* dst_smem, const void* src_gmem, bool pred
) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(src_gmem), "r"(src_bytes)
    );
}

__device__ __forceinline__ void sm120_mma_e4m3(
    float (&acc)[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
#if __CUDA_ARCH__ >= 1200
    // Issued as block-scaled kind::mxf8f6f4 with unit ue8m0 scale 0x7f (1.0):
    // runs at 2.0x full SM120/SM121 tensor-core rate with bit-identical FP32 outputs.
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0, 0}, {%10}, {0, 0};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0x7fu)
    );
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

extern "C" __global__ void __launch_bounds__(SM120_THREADS, 2) qwen4_moe_w8a8_grouped_sm120(
    const unsigned char* __restrict__ A_fp8,                // [total_tokens, K] FP8 E4M3
    const float* __restrict__ a_scale,                      // [total_tokens, K/128] FP32
    const unsigned long long* __restrict__ B_weight_ptrs,   // [num_experts] -> [N, K] FP8
    const unsigned long long* __restrict__ B_scale_ptrs,    // [num_experts] -> [N/128, K/128] FP32
    __nv_bfloat16* __restrict__ C,                          // [total_expanded, N] BF16
    const int* __restrict__ expert_offsets,                 // [num_experts + 1]
    const int* __restrict__ sorted_token_ids,               // [total_expanded] or NULL
    unsigned int num_experts,
    unsigned int N,
    unsigned int K,
    const unsigned int* __restrict__ worklist,              // [*total_tiles * 2]
    const int* __restrict__ total_tiles                     // [1]
) {
    __shared__ __align__(16) unsigned char smem_A[2][SM120_M_TILE][SM120_STRIDE];
    __shared__ __align__(16) unsigned char smem_B[2][SM120_N_TILE][SM120_STRIDE];

    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    const unsigned int warp_m_offset = warp_id * 16u;
    const unsigned int group_id = lane_id >> 2;
    const unsigned int tid = lane_id & 3u;

    const int total = *total_tiles;
    const unsigned int k_blocks = (K + SM120_FP8_BLOCK - 1u) / SM120_FP8_BLOCK;
    const unsigned int n_steps = (K + SM120_K_STEP - 1u) / SM120_K_STEP;

    for (int wid = static_cast<int>(blockIdx.x); wid < total; wid += static_cast<int>(gridDim.x)) {
        __syncthreads();

        const unsigned int expert_id = worklist[wid * 2 + 0];
        const unsigned int packed = worklist[wid * 2 + 1];
        const unsigned int mt = packed >> 6;
        const unsigned int nt = packed & 0x3Fu;

        const int m_start = expert_offsets[expert_id];
        const int M_expert = expert_offsets[expert_id + 1] - m_start;
        if (M_expert <= 0) continue;

        const unsigned char* B_exp = reinterpret_cast<const unsigned char*>(B_weight_ptrs[expert_id]);
        const float* S_exp = reinterpret_cast<const float*>(B_scale_ptrs[expert_id]);
        if (B_exp == nullptr) continue;

        const unsigned int cta_m_local = mt * SM120_M_TILE;
        const unsigned int cta_n = nt * SM120_N_TILE;
        const unsigned int n_block = cta_n / SM120_FP8_BLOCK;

        float inner_acc[SM120_NT_PER_WARP][4];
        float outer_acc[SM120_NT_PER_WARP][4];
#pragma unroll
        for (unsigned int i = 0; i < SM120_NT_PER_WARP; i++) {
            inner_acc[i][0] = 0.0f; inner_acc[i][1] = 0.0f;
            inner_acc[i][2] = 0.0f; inner_acc[i][3] = 0.0f;
            outer_acc[i][0] = 0.0f; outer_acc[i][1] = 0.0f;
            outer_acc[i][2] = 0.0f; outer_acc[i][3] = 0.0f;
        }

        const unsigned int r0 = cta_m_local + warp_m_offset + group_id;
        const unsigned int r1 = r0 + 8u;
        const int t0 = (r0 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r0)] : m_start + static_cast<int>(r0))
            : -1;
        const int t1 = (r1 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r1)] : m_start + static_cast<int>(r1))
            : -1;

        auto prefetch = [&](unsigned int step, unsigned int stage) {
            const unsigned int k_base = step * SM120_K_STEP;
            // A: 128 rows x 64 B = 512 chunks of 16 B (2 per thread)
#pragma unroll
            for (unsigned int iter = 0; iter < 2u; iter++) {
                const unsigned int c = threadIdx.x + iter * SM120_THREADS;
                const unsigned int row = c >> 2;
                const unsigned int kcol = (c & 3u) << 4;
                const unsigned int m_global = cta_m_local + row;
                const unsigned int gk = k_base + kcol;
                const bool valid = (m_global < static_cast<unsigned int>(M_expert)) && (gk + 16u <= K);
                const unsigned char* src = A_fp8;
                if (valid) {
                    const int sidx = m_start + static_cast<int>(m_global);
                    const int tok = sorted_token_ids ? sorted_token_ids[sidx] : sidx;
                    src = A_fp8 + static_cast<size_t>(tok) * K + gk;
                }
                sm120_cp_async_cg_16_pred(&smem_A[stage][row][kcol], src, valid);
            }
            // B: 64 rows x 64 B = 256 chunks of 16 B (1 per thread)
            {
                const unsigned int nrow = threadIdx.x >> 2;
                const unsigned int kcol = (threadIdx.x & 3u) << 4;
                const unsigned int gn = cta_n + nrow;
                const unsigned int gk = k_base + kcol;
                const bool valid = (gn < N) && (gk + 16u <= K);
                const unsigned char* src = valid ? (B_exp + static_cast<size_t>(gn) * K + gk) : B_exp;
                sm120_cp_async_cg_16_pred(&smem_B[stage][nrow][kcol], src, valid);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        if (n_steps > 0u) {
            prefetch(0u, 0u);
        }

        const unsigned int fr0 = warp_m_offset + group_id;
        const unsigned int fr1 = fr0 + 8u;

        for (unsigned int step = 0u; step < n_steps; step++) {
            const unsigned int cur = step & 1u;
            if (step + 1u < n_steps) {
                prefetch(step + 1u, cur ^ 1u);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

#pragma unroll
            for (unsigned int sub = 0u; sub < 2u; sub++) {
                const unsigned int k_off = sub * 32u;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr0][k_off + 4u * tid]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr1][k_off + 4u * tid]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr0][k_off + 16u + 4u * tid]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_A[cur][fr1][k_off + 16u + 4u * tid]);
#pragma unroll
                for (unsigned int n_tile = 0u; n_tile < SM120_NT_PER_WARP; n_tile++) {
                    const unsigned int nc = n_tile * 8u + group_id;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_B[cur][nc][k_off + 4u * tid]);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_B[cur][nc][k_off + 16u + 4u * tid]);
                    sm120_mma_e4m3(inner_acc[n_tile], a0, a1, a2, a3, b0, b1);
                }
            }

            if (step + 1u < n_steps) {
                __syncthreads();
            }

            // Fold exact block-128 FP32 scales every 2 steps (2 * 64 = 128).
            if ((step & 1u) == 1u || step + 1u == n_steps) {
                const unsigned int k_block = (step * SM120_K_STEP) / SM120_FP8_BLOCK;
                const float bs = S_exp[n_block * k_blocks + k_block];
                const float as0 = (t0 >= 0) ? a_scale[static_cast<size_t>(t0) * k_blocks + k_block] : 0.0f;
                const float as1 = (t1 >= 0) ? a_scale[static_cast<size_t>(t1) * k_blocks + k_block] : 0.0f;
                const float s0 = as0 * bs;
                const float s1 = as1 * bs;
#pragma unroll
                for (unsigned int i = 0u; i < SM120_NT_PER_WARP; i++) {
                    outer_acc[i][0] += inner_acc[i][0] * s0;
                    outer_acc[i][1] += inner_acc[i][1] * s0;
                    outer_acc[i][2] += inner_acc[i][2] * s1;
                    outer_acc[i][3] += inner_acc[i][3] * s1;
                    inner_acc[i][0] = 0.0f; inner_acc[i][1] = 0.0f;
                    inner_acc[i][2] = 0.0f; inner_acc[i][3] = 0.0f;
                }
            }
        }

#pragma unroll
        for (unsigned int n_tile = 0u; n_tile < SM120_NT_PER_WARP; n_tile++) {
            const unsigned int col0 = cta_n + n_tile * 8u + tid * 2u;
            const unsigned int col1 = col0 + 1u;
            if (r0 < static_cast<unsigned int>(M_expert)) {
                const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r0));
                if (col0 < N) C[out_row * N + col0] = __float2bfloat16(outer_acc[n_tile][0]);
                if (col1 < N) C[out_row * N + col1] = __float2bfloat16(outer_acc[n_tile][1]);
            }
            if (r1 < static_cast<unsigned int>(M_expert)) {
                const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r1));
                if (col0 < N) C[out_row * N + col0] = __float2bfloat16(outer_acc[n_tile][2]);
                if (col1 < N) C[out_row * N + col1] = __float2bfloat16(outer_acc[n_tile][3]);
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Fused W8A8 Gate + Up + SiLU*mul + per-128-group FP8-E4M3 quantization.
//
// Each CTA computes M_TILE=64 rows x N_TILE=128 columns (= one exact FP8
// quantization group of `down_in_fp8` + `down_in_scale`), reading `A_fp8`
// ONCE per 128-K block for both gate and up projections and never writing
// intermediate BF16 `expert_gate_out` / `expert_up_out` to DRAM.
//
// Numerics: bit-identical BF16 round-trips for gate, up, and silu(g)*u plus
// exact 128-column group amax / 448.0f (floor 1e-12f) matching
// `qwen4_moe_w8a8_grouped_sm120` + `silu_mul_quant_fp8`.
//
// Worklist contract: built by `moe_build_tile_worklist(..., n_tiles = N/128, m_tile = 64)`.
// Requires N % 128 == 0 and K % 128 == 0.
#define FGU_M_TILE 64u
#define FGU_N_TILE 128u
#define FGU_K_STEP 64u
#define FGU_STRIDE 80u
#define FGU_THREADS 256u
#define FGU_NT_PER_WARP 8u

extern "C" __global__ void __launch_bounds__(FGU_THREADS, 2) qwen4_moe_w8a8_gate_up_silu_fp8_sm120(
    const unsigned char* __restrict__ A_fp8,                 // [total_tokens, K] FP8 E4M3
    const float* __restrict__ a_scale,                       // [total_tokens, K/128] FP32
    const unsigned long long* __restrict__ Bg_weight_ptrs,   // [num_experts] -> [N, K] FP8
    const unsigned long long* __restrict__ Bg_scale_ptrs,    // [num_experts] -> [N/128, K/128] FP32
    const unsigned long long* __restrict__ Bu_weight_ptrs,   // [num_experts] -> [N, K] FP8
    const unsigned long long* __restrict__ Bu_scale_ptrs,    // [num_experts] -> [N/128, K/128] FP32
    unsigned char* __restrict__ out_fp8,                     // [total_expanded, N] FP8 E4M3
    float* __restrict__ out_scale,                           // [total_expanded, N/128] FP32
    const int* __restrict__ expert_offsets,                  // [num_experts + 1]
    const int* __restrict__ sorted_token_ids,                // [total_expanded] or NULL
    unsigned int num_experts,
    unsigned int N,
    unsigned int K,
    const unsigned int* __restrict__ worklist,               // [*total_tiles * 2]
    const int* __restrict__ total_tiles                      // [1]
) {
    __shared__ __align__(16) unsigned char smem_A[2][FGU_M_TILE][FGU_STRIDE];
    __shared__ __align__(16) unsigned char smem_B[2][FGU_N_TILE][FGU_STRIDE];
    __shared__ float smem_row_max[4][2][16];

    const unsigned int warp_id = threadIdx.x >> 5;
    const unsigned int lane_id = threadIdx.x & 31u;
    const unsigned int warp_m = warp_id >> 1;    // 0..3 (16 rows each)
    const unsigned int warp_n = warp_id & 1u;    // 0..1 (64 cols each)
    const unsigned int group_id = lane_id >> 2;  // 0..7
    const unsigned int tid = lane_id & 3u;       // 0..3

    const int total = *total_tiles;
    const unsigned int k_blocks = K / SM120_FP8_BLOCK;
    const unsigned int n_groups = N / SM120_FP8_BLOCK;

    const unsigned int fr0 = warp_m * 16u + group_id;
    const unsigned int fr1 = fr0 + 8u;

    for (int wid = static_cast<int>(blockIdx.x); wid < total; wid += static_cast<int>(gridDim.x)) {
        __syncthreads();

        const unsigned int expert_id = worklist[wid * 2 + 0];
        const unsigned int packed = worklist[wid * 2 + 1];
        const unsigned int mt = packed >> 6;
        const unsigned int nt = packed & 0x3Fu;

        const int m_start = expert_offsets[expert_id];
        const int M_expert = expert_offsets[expert_id + 1] - m_start;
        if (M_expert <= 0) continue;

        const unsigned char* Bg_exp = reinterpret_cast<const unsigned char*>(Bg_weight_ptrs[expert_id]);
        const float* Sg_exp = reinterpret_cast<const float*>(Bg_scale_ptrs[expert_id]);
        const unsigned char* Bu_exp = reinterpret_cast<const unsigned char*>(Bu_weight_ptrs[expert_id]);
        const float* Su_exp = reinterpret_cast<const float*>(Bu_scale_ptrs[expert_id]);
        if (Bg_exp == nullptr || Bu_exp == nullptr) continue;

        const unsigned int cta_m_local = mt * FGU_M_TILE;
        const unsigned int cta_n = nt * FGU_N_TILE;
        const unsigned int n_block = nt;

        float outer_g[FGU_NT_PER_WARP][4];
        float outer_u[FGU_NT_PER_WARP][4];
        float inner[FGU_NT_PER_WARP][4];
#pragma unroll
        for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
            outer_g[i][0] = 0.0f; outer_g[i][1] = 0.0f; outer_g[i][2] = 0.0f; outer_g[i][3] = 0.0f;
            outer_u[i][0] = 0.0f; outer_u[i][1] = 0.0f; outer_u[i][2] = 0.0f; outer_u[i][3] = 0.0f;
            inner[i][0] = 0.0f;   inner[i][1] = 0.0f;   inner[i][2] = 0.0f;   inner[i][3] = 0.0f;
        }

        const unsigned int r0 = cta_m_local + fr0;
        const unsigned int r1 = cta_m_local + fr1;
        const int t0 = (r0 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r0)] : m_start + static_cast<int>(r0))
            : -1;
        const int t1 = (r1 < static_cast<unsigned int>(M_expert))
            ? (sorted_token_ids ? sorted_token_ids[m_start + static_cast<int>(r1)] : m_start + static_cast<int>(r1))
            : -1;

        auto prefetch_A_128 = [&](unsigned int k_base) {
            // 64 rows x 128 B = 512 chunks of 16 B (2 per thread)
#pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int c = threadIdx.x + iter * FGU_THREADS;
                const unsigned int row = c >> 3;
                const unsigned int k_in_128 = (c & 7u) << 4;
                const unsigned int half = k_in_128 >> 6;
                const unsigned int kcol = k_in_128 & 63u;
                const unsigned int m_global = cta_m_local + row;
                const unsigned int gk = k_base + k_in_128;
                const bool valid = (m_global < static_cast<unsigned int>(M_expert)) && (gk + 16u <= K);
                const unsigned char* src = A_fp8;
                if (valid) {
                    const int sidx = m_start + static_cast<int>(m_global);
                    const int tok = sorted_token_ids ? sorted_token_ids[sidx] : sidx;
                    src = A_fp8 + static_cast<size_t>(tok) * K + gk;
                }
                sm120_cp_async_cg_16_pred(&smem_A[half][row][kcol], src, valid);
            }
        };

        auto prefetch_B_64 = [&](const unsigned char* B_exp, unsigned int k_base, unsigned int stage) {
            // 128 rows x 64 B = 512 chunks of 16 B (2 per thread)
#pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int c = threadIdx.x + iter * FGU_THREADS;
                const unsigned int nrow = c >> 2;
                const unsigned int kcol = (c & 3u) << 4;
                const unsigned int gn = cta_n + nrow;
                const unsigned int gk = k_base + kcol;
                const bool valid = (gn < N) && (gk + 16u <= K);
                const unsigned char* src = valid ? (B_exp + static_cast<size_t>(gn) * K + gk) : B_exp;
                sm120_cp_async_cg_16_pred(&smem_B[stage][nrow][kcol], src, valid);
            }
        };

        auto run_mma = [&](unsigned int a_half, unsigned int b_stage) {
#pragma unroll
            for (unsigned int sub = 0u; sub < 2u; ++sub) {
                const unsigned int k_off = sub * 32u;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_A[a_half][fr0][k_off + 4u * tid]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_A[a_half][fr1][k_off + 4u * tid]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_A[a_half][fr0][k_off + 16u + 4u * tid]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_A[a_half][fr1][k_off + 16u + 4u * tid]);
#pragma unroll
                for (unsigned int n_tile = 0u; n_tile < FGU_NT_PER_WARP; ++n_tile) {
                    const unsigned int nc = warp_n * 64u + n_tile * 8u + group_id;
                    const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_B[b_stage][nc][k_off + 4u * tid]);
                    const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_B[b_stage][nc][k_off + 16u + 4u * tid]);
                    sm120_mma_e4m3(inner[n_tile], a0, a1, a2, a3, b0, b1);
                }
            }
        };

        for (unsigned int kb = 0u; kb < k_blocks; ++kb) {
            const unsigned int k_base = kb * SM120_FP8_BLOCK;
            prefetch_A_128(k_base);
            prefetch_B_64(Bg_exp, k_base, 0u);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();

            prefetch_B_64(Bg_exp, k_base + FGU_K_STEP, 1u);
            asm volatile("cp.async.commit_group;\n" ::);
            run_mma(0u, 0u);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();

            prefetch_B_64(Bu_exp, k_base, 0u);
            asm volatile("cp.async.commit_group;\n" ::);
            run_mma(1u, 1u);
            {
                const float bs_g = Sg_exp[n_block * k_blocks + kb];
                const float as0 = (t0 >= 0) ? a_scale[static_cast<size_t>(t0) * k_blocks + kb] : 0.0f;
                const float as1 = (t1 >= 0) ? a_scale[static_cast<size_t>(t1) * k_blocks + kb] : 0.0f;
                const float s0 = as0 * bs_g;
                const float s1 = as1 * bs_g;
#pragma unroll
                for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
                    outer_g[i][0] += inner[i][0] * s0;
                    outer_g[i][1] += inner[i][1] * s0;
                    outer_g[i][2] += inner[i][2] * s1;
                    outer_g[i][3] += inner[i][3] * s1;
                    inner[i][0] = 0.0f; inner[i][1] = 0.0f;
                    inner[i][2] = 0.0f; inner[i][3] = 0.0f;
                }
            }
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();

            prefetch_B_64(Bu_exp, k_base + FGU_K_STEP, 1u);
            asm volatile("cp.async.commit_group;\n" ::);
            run_mma(0u, 0u);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();

            run_mma(1u, 1u);
            {
                const float bs_u = Su_exp[n_block * k_blocks + kb];
                const float as0 = (t0 >= 0) ? a_scale[static_cast<size_t>(t0) * k_blocks + kb] : 0.0f;
                const float as1 = (t1 >= 0) ? a_scale[static_cast<size_t>(t1) * k_blocks + kb] : 0.0f;
                const float s0 = as0 * bs_u;
                const float s1 = as1 * bs_u;
#pragma unroll
                for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
                    outer_u[i][0] += inner[i][0] * s0;
                    outer_u[i][1] += inner[i][1] * s0;
                    outer_u[i][2] += inner[i][2] * s1;
                    outer_u[i][3] += inner[i][3] * s1;
                    inner[i][0] = 0.0f; inner[i][1] = 0.0f;
                    inner[i][2] = 0.0f; inner[i][3] = 0.0f;
                }
            }
            if (kb + 1u < k_blocks) __syncthreads();
        }

        // Epilogue: exact BF16-rounded silu(g)*u + 128-col FP8 E4M3 quantization.
        float rv0[FGU_NT_PER_WARP][2];
        float rv1[FGU_NT_PER_WARP][2];
        float max0 = 0.0f;
        float max1 = 0.0f;
#pragma unroll
        for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
            const float g0 = __bfloat162float(__float2bfloat16(outer_g[i][0]));
            const float u0 = __bfloat162float(__float2bfloat16(outer_u[i][0]));
            const float r0a = __bfloat162float(__float2bfloat16(g0 * (1.0f / (1.0f + __expf(-g0))) * u0));
            rv0[i][0] = r0a;
            max0 = fmaxf(max0, fabsf(r0a));

            const float g1 = __bfloat162float(__float2bfloat16(outer_g[i][1]));
            const float u1 = __bfloat162float(__float2bfloat16(outer_u[i][1]));
            const float r0b = __bfloat162float(__float2bfloat16(g1 * (1.0f / (1.0f + __expf(-g1))) * u1));
            rv0[i][1] = r0b;
            max0 = fmaxf(max0, fabsf(r0b));

            const float g2 = __bfloat162float(__float2bfloat16(outer_g[i][2]));
            const float u2 = __bfloat162float(__float2bfloat16(outer_u[i][2]));
            const float r1a = __bfloat162float(__float2bfloat16(g2 * (1.0f / (1.0f + __expf(-g2))) * u2));
            rv1[i][0] = r1a;
            max1 = fmaxf(max1, fabsf(r1a));

            const float g3 = __bfloat162float(__float2bfloat16(outer_g[i][3]));
            const float u3 = __bfloat162float(__float2bfloat16(outer_u[i][3]));
            const float r1b = __bfloat162float(__float2bfloat16(g3 * (1.0f / (1.0f + __expf(-g3))) * u3));
            rv1[i][1] = r1b;
            max1 = fmaxf(max1, fabsf(r1b));
        }

        // Reduce across tid = 0..3 (the 4 lanes sharing group_id = same row, 64 cols).
        max0 = fmaxf(max0, __shfl_xor_sync(0xFFFFFFFFu, max0, 1));
        max0 = fmaxf(max0, __shfl_xor_sync(0xFFFFFFFFu, max0, 2));
        max1 = fmaxf(max1, __shfl_xor_sync(0xFFFFFFFFu, max1, 1));
        max1 = fmaxf(max1, __shfl_xor_sync(0xFFFFFFFFu, max1, 2));

        if (tid == 0u) {
            smem_row_max[warp_m][warp_n][group_id] = max0;
            smem_row_max[warp_m][warp_n][group_id + 8u] = max1;
        }
        __syncthreads();

        const float amax0 = fmaxf(smem_row_max[warp_m][0][group_id], smem_row_max[warp_m][1][group_id]);
        const float amax1 = fmaxf(smem_row_max[warp_m][0][group_id + 8u], smem_row_max[warp_m][1][group_id + 8u]);
        float sc0 = amax0 / 448.0f;
        if (sc0 < 1e-12f) sc0 = 1e-12f;
        float sc1 = amax1 / 448.0f;
        if (sc1 < 1e-12f) sc1 = 1e-12f;

        if (r0 < static_cast<unsigned int>(M_expert)) {
            const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r0));
            if (warp_n == 0u && tid == 0u) {
                out_scale[out_row * n_groups + n_block] = sc0;
            }
#pragma unroll
            for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
                const unsigned int col0 = cta_n + warp_n * 64u + i * 8u + tid * 2u;
                const float v0 = fmaxf(fminf(rv0[i][0] / sc0, 448.0f), -448.0f);
                const float v1 = fmaxf(fminf(rv0[i][1] / sc0, 448.0f), -448.0f);
                out_fp8[out_row * N + col0] =
                    static_cast<unsigned char>(__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3));
                out_fp8[out_row * N + col0 + 1u] =
                    static_cast<unsigned char>(__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3));
            }
        }
        if (r1 < static_cast<unsigned int>(M_expert)) {
            const size_t out_row = static_cast<size_t>(m_start + static_cast<int>(r1));
            if (warp_n == 0u && tid == 0u) {
                out_scale[out_row * n_groups + n_block] = sc1;
            }
#pragma unroll
            for (unsigned int i = 0u; i < FGU_NT_PER_WARP; ++i) {
                const unsigned int col0 = cta_n + warp_n * 64u + i * 8u + tid * 2u;
                const float v0 = fmaxf(fminf(rv1[i][0] / sc1, 448.0f), -448.0f);
                const float v1 = fmaxf(fminf(rv1[i][1] / sc1, 448.0f), -448.0f);
                out_fp8[out_row * N + col0] =
                    static_cast<unsigned char>(__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3));
                out_fp8[out_row * N + col0 + 1u] =
                    static_cast<unsigned char>(__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3));
            }
        }
    }
}
