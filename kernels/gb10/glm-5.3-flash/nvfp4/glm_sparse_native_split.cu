// SPDX-License-Identifier: AGPL-3.0-only
// Origin: Atlas 630d8856:scripts/dev/glm_sparse_native/split-ds.cuh.
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

extern "C" __global__ void glm_sparse_native_split(const int32_t* __restrict__ src,
                          int32_t* __restrict__ main_ids,
                          int32_t* __restrict__ tail_ids,
                          int32_t* __restrict__ main_lengths,
                          int32_t* __restrict__ native_tail_lengths,
                          int32_t* __restrict__ true_tail_counts,
                          unsigned rows, unsigned seq_start) {
    const unsigned r = blockIdx.x;
    if (r >= rows) return;
    const unsigned tid = threadIdx.x;

    const size_t src_row = (size_t)r * 2051u;
    const size_t dst_row = (size_t)r * 2048u;

    for (unsigned i = tid; i < 2048u; i += 256u)
        main_ids[dst_row + i] = src[src_row + i];

    const int32_t true_count = (int32_t)(((size_t)seq_start + r + 1u) & 3u);
    const int32_t native_tail = true_count > 1 ? true_count : 1;

    for (unsigned i = tid; i < 2048u; i += 256u)
        tail_ids[dst_row + i] = -1;

    if (true_count == 0) {
        if (tid == 0) tail_ids[dst_row] = 0;
    } else if (tid < (unsigned)true_count) {
        tail_ids[dst_row + tid] = src[src_row + 2048u + tid];
    }

    if (tid == 0) {
        main_lengths[r] = 2048;
        native_tail_lengths[r] = native_tail;
        true_tail_counts[r] = true_count;
    }
}

__device__ __forceinline__ int32_t remap_paged_token(
    int32_t logical_id, const int32_t* __restrict__ block_table) {
    if (logical_id < 0) return -1;
    const uint32_t u = static_cast<uint32_t>(logical_id);
    return (block_table[u >> 4] << 4) | static_cast<int32_t>(u & 15u);
}

// Single-pass paged index remapper for direct fp8_g128 native sparse attention:
// maps every valid logical token ID in [0, 2048 + true_tail_count) through the
// 16-token block table to its physical slot (`block_table[t >> 4] * 16 + (t & 15)`),
// pads to 2112 (33 * BI=64 tiles) with -1, and records `lengths[r] = 2048 + tail`.
// Eliminates the second tail attention launch and 402 MB merge pass entirely.
extern "C" __global__ void glm_sparse_native_split_paged(
    const int32_t* __restrict__ src,
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ lengths,
    unsigned rows, unsigned seq_start) {
    const unsigned r = blockIdx.x;
    if (r >= rows) return;
    const unsigned tid = threadIdx.x;

    const size_t src_row = (size_t)r * 2051u;
    const size_t dst_row = (size_t)r * 2112u;
    const unsigned true_count = (unsigned)(((size_t)seq_start + r + 1u) & 3u);
    const unsigned valid_len = 2048u + true_count;

    for (unsigned i = tid; i < 2112u; i += 256u) {
        out_ids[dst_row + i] =
            i < valid_len ? remap_paged_token(src[src_row + i], block_table) : -1;
    }
    if (tid == 0) {
        lengths[r] = static_cast<int32_t>(valid_len);
    }
}
