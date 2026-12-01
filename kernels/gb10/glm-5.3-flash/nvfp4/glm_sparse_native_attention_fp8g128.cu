// SPDX-License-Identifier: AGPL-3.0-only
// Atlas-owned direct fp8_g128 GLM specialization (TP2, 32 local heads) of
// NVIDIA's BSD-3-Clause SM120 sparse MLA prefill kernel.
// NVIDIA source provenance and notices: third_party/nvidia_sparse_mla_sm120/.
//
// Reads Atlas's paged fp8_g128 latent layout directly (16-token blocks of
// 8448 B: [16][512] FP8 E4M3 values + [16][4] FP32 scale footer) using
// physical slot IDs produced by glm_sparse_native_split_paged. Eliminates
// bf16_view dequantization, prep_kv re-quantization, RoPE zero-loads (GLM-5.3
// has qk_rope_head_dim == 0), and the 32K packed_kv context cap (scales to 1M+).
#include <cuda_runtime.h>
#include "../../../../third_party/nvidia_sparse_mla_sm120/common/kv_cache_io.cuh"
#include "../../../../third_party/nvidia_sparse_mla_sm120/common/q_rope.cuh"

namespace {

template <ModelType MT, int PAGE_BLOCK_SIZE, bool USE_L2_HINT = false>
__device__ __forceinline__ void atlas_fp8g128_bulk_gather_tile(
    uint8_t* dst, const int32_t* indices, const uint8_t* __restrict__ kv_ptr,
    uint64_t* mbar, int io_tid, size_t /*stride_kv_block*/, uint64_t /*cache_policy*/ = 0) {
    constexpr int SMEM_STRIDE = 528;
    static_assert(BI <= IO_THREADS, "expected BI <= IO_THREADS");
    const uint8_t* blk_base = nullptr;
    size_t loc = 0;
    if (io_tid < BI) {
        int idx = indices[io_tid];
        idx = (idx >= 0) ? idx : 0;
        const size_t blk = static_cast<size_t>(idx) >> 4;
        loc = static_cast<size_t>(idx) & 15u;
        blk_base = kv_ptr + blk * 8448u;
        *reinterpret_cast<uint4*>(dst + io_tid * SMEM_STRIDE + 512) =
            __ldg(reinterpret_cast<const uint4*>(blk_base + 8192u + loc * 16u));
    }
    bar_sync_t<4, IO_THREADS>();
    __threadfence_block();
    if (io_tid == 0) mbarrier_arrive_expect_tx(mbar, BI * 512);
    if (io_tid < BI) {
        const uint8_t* src = blk_base + loc * 512u;
        // Normal L2 caching (no L2::evict_first): adjacent query rows select
        // heavily overlapping top-2048 pools and reuse KV blocks in L2.
        cp_async_bulk_g2s(dst + io_tid * SMEM_STRIDE, src, 512, mbar);
    }
}

__device__ __forceinline__ QRopeRegs atlas_zero_preload_q_rope_regs(const bf16*, int) {
    QRopeRegs r{};
    return r;
}

__device__ __forceinline__ KVRopePrefetch atlas_zero_prefetch_kv_rope(const bf16*, int) {
    KVRopePrefetch pf{};
    return pf;
}

__device__ __forceinline__ void atlas_noop_compute_qk_rope(
    float[4], const QRopeRegs&, const KVRopePrefetch&) {}

}  // namespace

#define io_bulk_gather_tile atlas_fp8g128_bulk_gather_tile
#define preload_q_rope_regs atlas_zero_preload_q_rope_regs
#define prefetch_kv_rope atlas_zero_prefetch_kv_rope
#define compute_qk_rope atlas_noop_compute_qk_rope
#pragma nv_diagnostic push
#pragma nv_diag_suppress 177
#include "../../../../third_party/nvidia_sparse_mla_sm120/prefill_kernel.cuh"
#pragma nv_diagnostic pop
#undef compute_qk_rope
#undef prefetch_kv_rope
#undef preload_q_rope_regs
#undef io_bulk_gather_tile

static_assert(BLOCK_THREADS == 384);
static_assert(SmemLayoutMG<ModelType::GLM_NSA, ComputeMode::FP8>::TOTAL == 91920);

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
glm_sparse_native_attention_fp8g128(const bf16* __restrict__ q,
                                    const uint8_t* __restrict__ kv,
                                    const int32_t* __restrict__ selected,
                                    bf16* __restrict__ output,
                                    float* __restrict__ lse,
                                    const int* __restrict__ lengths,
                                    unsigned rows) {
    const PrefillColdParams cold{0.0625f, static_cast<int>(rows), 8448u,
                                0, 0, nullptr, lengths, nullptr};
    prefill_mg_impl<ModelType::GLM_NSA, ComputeMode::FP8, 32, 2112, 16,
                    false, 16, 2>(q, kv, selected, nullptr, nullptr,
                                  output, lse, nullptr, cold);
}
