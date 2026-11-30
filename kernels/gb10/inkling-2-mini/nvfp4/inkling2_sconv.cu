// SPDX-License-Identifier: AGPL-3.0-only

// Inkling 2 short causal convolutions (kernel size k <= 4), for any mix of decode,
// verify and prefill rows. Reference: transformers PR #51050
// `Inkling2ShortConvolution` and `Inkling2DynamicShortConvolution` (Apache-2.0).
//
//   static:  y[t,c] = (sum_lag w[c, k-1-lag] x[t-lag, c] + x[t,c]) / sqrt(k + 1)
//            (w is the checkpoint's [C, 1, k] depthwise weight, current token last)
//   dynamic: y[t,c] = (sum_lag (s[lag, c] + d[t, c / hd, lag]) x[t-lag, c] + x[t,c]) / sqrt(2k + 1)
//            (s [k, C] static taps, current token first; d [rows, heads * k] per-token
//            taps projected from the layer input, shared within a head of hd channels)
//
// No activation (Atlas's causal_conv1d kernels fuse SiLU). Math in fp32; a
// sequence's state is fp32 [C, k-1], oldest input first, as transformers caches it,
// at states[s] + state_off (floats): each sequence keeps its own allocation.
//
// Rows are flat [rows, C] (row stride x_stride / out_stride elements). Sequence s
// owns rows s * rows_per_seq .. (s + 1) * rows_per_seq and the state at states[s]. A row reads
// earlier inputs of its own sequence from x, and the ones before the sequence's
// first row from the state. `inkling2_sconv` writes y only; `inkling2_sconv_state`
// then rolls each sequence's state forward over its rows (stream order keeps the
// two apart, so no row reads a state another thread is replacing). With one row a
// sequence (decode), `roll` has `inkling2_sconv` roll the state itself: the thread of
// (sequence, channel) is that state's only reader, and it has read it.
//
// The post-attention and post-MLP convs feed the residual stream directly: with
// `res_f32` the output y (BF16-rounded) is added as r = (restart ? 0 : res_x) + y into
// fp32 `res_f32`, with `res_bf16` as BF16(res_r + y); `out` is then not written.

#include "../../common/atlas_pdl.cuh"
#include <cuda_bf16.h>

#define INK_MAX_K 4

extern "C" __global__ void inkling2_sconv(
    const __nv_bfloat16* __restrict__ x,        // [rows, x_stride]
    __nv_bfloat16* __restrict__ out,            // [rows, out_stride]
    float* const* __restrict__ states,          // [num_seqs] state bases
    const unsigned int state_off,               // floats from a base to this conv's [C, k-1]
    const unsigned int rows_per_seq,
    const __nv_bfloat16* __restrict__ w,        // static: [C, k]; dynamic: [k, C]
    const __nv_bfloat16* __restrict__ dyn,      // dynamic: [rows, dyn_stride]; NULL = static
    const unsigned int rows,
    const unsigned int channels,
    const unsigned int k,
    const unsigned int x_stride,
    const unsigned int out_stride,
    const unsigned int dyn_stride,
    const unsigned int head_dim,                // channels per dynamic-tap head
    const unsigned int roll,                    // 1: roll the state too (rows_per_seq == 1)
    const __nv_bfloat16* __restrict__ res_x,    // residual add (res_f32): the stream's BF16 rows
    const float* __restrict__ res_r,            // layer output (res_bf16): the fp32 residual
    float* __restrict__ res_f32,                // NULL, or r = (restart ? 0 : res_x) + y
    __nv_bfloat16* __restrict__ res_bf16,       // NULL, or BF16(res_r + y)
    const unsigned int restart
) {
    atlas_pdl_enter();
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int r = blockIdx.y;
    if (c >= channels || r >= rows) return;
    const int s = r / rows_per_seq;
    const int first = s * rows_per_seq;
    float* st = states[s] + state_off + (unsigned long long)c * (k - 1);
    const float xc = __bfloat162float(x[(unsigned long long)r * x_stride + c]);

    float acc = 0.0f;
    for (unsigned int lag = 0; lag < k; lag++) {
        const int src = (int)r - (int)lag;
        // inputs before the sequence's first row come from the state (newest last)
        const float xv = src >= first ? __bfloat162float(x[(unsigned long long)src * x_stride + c])
                                      : st[(int)(k - 1) - (first - src)];
        float tap;
        if (dyn == nullptr) {
            tap = __bfloat162float(w[(unsigned long long)c * k + (k - 1 - lag)]);
        } else {
            tap = __bfloat162float(w[(unsigned long long)lag * channels + c])
                + __bfloat162float(dyn[(unsigned long long)r * dyn_stride + (c / head_dim) * k + lag]);
        }
        acc += tap * xv;
    }
    const float denom = dyn == nullptr ? (float)(k + 1) : (float)(2 * k + 1);
    const __nv_bfloat16 y = __float2bfloat16((acc + xc) * rsqrtf(denom));
    const unsigned long long o = (unsigned long long)r * out_stride + c;
    if (res_f32 != nullptr) res_f32[o] = (restart ? 0.0f : __bfloat162float(res_x[o])) + __bfloat162float(y);
    else if (res_bf16 != nullptr) res_bf16[o] = __float2bfloat16(res_r[o] + __bfloat162float(y));
    else out[o] = y;
    if (roll) {
        // as inkling2_sconv_state with one row: shift, the new input last
        for (unsigned int j = 0; j + 2 < k; j++) st[j] = st[j + 1];
        st[k - 2] = xc;
    }
}

// state <- the last k-1 inputs of each sequence (its rows, then older state)
extern "C" __global__ void inkling2_sconv_state(
    const __nv_bfloat16* __restrict__ x,
    float* const* __restrict__ states,
    const unsigned int state_off,
    const unsigned int rows_per_seq,
    const unsigned int num_seqs,
    const unsigned int channels,
    const unsigned int k,
    const unsigned int x_stride
) {
    atlas_pdl_enter();
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int s = blockIdx.y;
    if (c >= channels || s >= num_seqs) return;
    const int first = s * rows_per_seq, end = first + rows_per_seq;
    float* st = states[s] + state_off + (unsigned long long)c * (k - 1);
    float old[INK_MAX_K - 1];
    for (unsigned int j = 0; j + 1 < k; j++) old[j] = st[j];
    const int n = end - first;
    for (unsigned int j = 0; j + 1 < k; j++) {
        // new position j holds the input (k-1-j) steps before the end
        const int back = (int)(k - 1 - j);
        st[j] = back <= n ? __bfloat162float(x[(unsigned long long)(end - back) * x_stride + c])
                          : old[j + n];
    }
}

// Verify rollback: one sequence's state (fp32 [C, k-1] at `state`, already restored to its
// pre-verify value) rolled forward over the first `rows` of its journaled conv inputs
// (BF16 [rows, C]), as inkling2_sconv_state would have. grid (ceil(C / 256)), block 256.
extern "C" __global__ void inkling2_sconv_rewind(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    const unsigned int channels,
    const unsigned int k,
    const unsigned int rows
) {
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || rows == 0) return;
    float* st = state + (unsigned long long)c * (k - 1);
    float old[INK_MAX_K - 1];
    for (unsigned int j = 0; j + 1 < k; j++) old[j] = st[j];
    const int n = (int)rows;
    for (unsigned int j = 0; j + 1 < k; j++) {
        const int back = (int)(k - 1 - j);
        st[j] = back <= n ? __bfloat162float(x[(unsigned long long)(n - back) * channels + c]) : old[j + n];
    }
}

// Batched verify journal save: copies pre-verify conv states[s] -> journals[s]
// for all `num_seqs` sequences in one launch (vectorized float4 when aligned).
// grid (ceil(conv_f32s / 1024), num_seqs, 1), block 256.
extern "C" __global__ void inkling2_journal_save_batch(
    float* const* __restrict__ states,
    float* const* __restrict__ journals,
    const unsigned int conv_f32s,
    const unsigned int num_seqs
) {
    atlas_pdl_enter();
    const unsigned int s = blockIdx.y;
    if (s >= num_seqs) return;
    const unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (base >= conv_f32s) return;
    float* dst = journals[s];
    const float* src = states[s];
    if (base + 4u <= conv_f32s && ((((unsigned long long)src | (unsigned long long)dst) & 15ull) == 0ull)) {
        *(float4*)(dst + base) = *(const float4*)(src + base);
    } else {
        for (unsigned int i = base; i < min(base + 4u, conv_f32s); i++) dst[i] = src[i];
    }
}

// Batched verify journal inputs: copies rows_per_seq * channels BF16 inputs per
// sequence from contiguous `x` into `journals[s] + dst_byte_off` in one launch
// (vectorized uint4 = 8 BF16/thread when 16-byte aligned).
// grid (ceil(elems / 2048), num_seqs, 1), block 256.
extern "C" __global__ void inkling2_journal_inputs_batch(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* const* __restrict__ journals,
    const unsigned int dst_byte_off,
    const unsigned int elems_per_seq,
    const unsigned int num_seqs
) {
    atlas_pdl_enter();
    const unsigned int s = blockIdx.y;
    if (s >= num_seqs) return;
    const unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (base >= elems_per_seq) return;
    const __nv_bfloat16* src = x + (unsigned long long)s * elems_per_seq + base;
    __nv_bfloat16* dst = (__nv_bfloat16*)(journals[s] + dst_byte_off) + base;
    if (base + 8u <= elems_per_seq && ((((unsigned long long)src | (unsigned long long)dst) & 15ull) == 0ull)) {
        *(uint4*)dst = *(const uint4*)src;
    } else {
        for (unsigned int i = 0; i < min(8u, elems_per_seq - base); i++) dst[i] = src[i];
    }
}

// Batched verify rollback for all `num_seqs` sequences x all 4 convs in ONE launch:
// for each sequence s with accepted[s] < k_verify, restores pre-verify conv state
// from journals[s] and rolls forward accepted[s] rows from journals[s] + conv_state_bytes.
// grid (ceil(max_c / 256), num_seqs, 4), block 256.
extern "C" __global__ void inkling2_rollback_batch(
    float* const* __restrict__ states,
    const unsigned char* const* __restrict__ journals,
    const unsigned int* __restrict__ accepted_arr,
    const unsigned int k_verify,
    const unsigned int conv_state_bytes,
    const unsigned int kv_dim,
    const unsigned int hidden,
    const unsigned int conv_k,
    const unsigned int max_verify_rows,
    const unsigned int num_seqs
) {
    atlas_pdl_enter();
    const unsigned int s = blockIdx.y;
    const unsigned int conv_idx = blockIdx.z;
    if (s >= num_seqs || conv_idx >= 4) return;
    const unsigned int accepted = accepted_arr[s];
    if (accepted >= k_verify) return;

    const unsigned int channels = (conv_idx < 2) ? kv_dim : hidden;
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const unsigned int kvs = kv_dim * (conv_k - 1);
    const unsigned int hs = hidden * (conv_k - 1);
    const unsigned int state_off =
        (conv_idx == 0) ? 0u : (conv_idx == 1) ? kvs : (conv_idx == 2) ? (2u * kvs) : (2u * kvs + hs);
    const unsigned int kv_j = max_verify_rows * kv_dim * 2u;
    const unsigned int h_j = max_verify_rows * hidden * 2u;
    const unsigned int journal_off =
        (conv_idx == 0) ? 0u : (conv_idx == 1) ? kv_j : (conv_idx == 2) ? (2u * kv_j) : (2u * kv_j + h_j);

    const unsigned char* jbase = journals[s];
    const float* saved = (const float*)jbase + state_off + (unsigned long long)c * (conv_k - 1);
    float* st = states[s] + state_off + (unsigned long long)c * (conv_k - 1);
    const __nv_bfloat16* x = (const __nv_bfloat16*)(jbase + conv_state_bytes + journal_off);

    float old[INK_MAX_K - 1];
    for (unsigned int j = 0; j + 1 < conv_k; j++) old[j] = saved[j];
    const int n = (int)accepted;
    for (unsigned int j = 0; j + 1 < conv_k; j++) {
        const int back = (int)(conv_k - 1 - j);
        st[j] = (n > 0 && back <= n)
            ? __bfloat162float(x[(unsigned long long)(n - back) * channels + c])
            : old[j + n];
    }
}

__device__ __forceinline__ void ink_sc_bf16x8(const uint4 u, float* f) {
    const unsigned int w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 ink_sc_pack8(const float* f) {
    unsigned int pk[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
        pk[i] = *(const unsigned int*)&b;
    }
    return make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

#define INK_SC_STRIP 32u

// Fused K+V short conv (k=4, static or dynamic) + K L2-clip + V RMSNorm + paged BF16 KV cache
// write (and state roll when rows_per_seq <= INK_SC_STRIP).
// 128 threads = 8 KV heads x 16 threads/head x 8 BF16 channels/thread (exact 128-dim head).
// Grid: (ceil(rows_per_seq / 32), num_seqs, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) inkling2_kv_conv_norm_cache(
    const __nv_bfloat16* __restrict__ k_lin,    // [rows, 1024]
    const __nv_bfloat16* __restrict__ v_lin,    // [rows, 1024]
    float* const* __restrict__ states,          // [num_seqs] state bases
    const unsigned int k_state_off,
    const unsigned int v_state_off,
    const __nv_bfloat16* __restrict__ kw,       // static [1024, 4] or dynamic [4, 1024]
    const __nv_bfloat16* __restrict__ vw,       // static [1024, 4] or dynamic [4, 1024]
    const __nv_bfloat16* __restrict__ dyn_k,    // [rows, dyn_stride] or NULL
    const __nv_bfloat16* __restrict__ dyn_v,    // [rows, dyn_stride] or NULL
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const long long* __restrict__ slots,        // [rows]
    const unsigned int rows_per_seq,
    const unsigned int num_seqs,
    const unsigned int dyn_stride,
    const unsigned int block_size,
    const unsigned int kv_write_start,
    const unsigned int roll,                    // 1 when rows_per_seq <= INK_SC_STRIP
    const float qk_clip,
    const float eps
) {
    atlas_pdl_enter();
    constexpr unsigned int KV_HEADS = 8u;
    constexpr unsigned int HD = 128u;
    constexpr unsigned int KV_DIM = KV_HEADS * HD;
    const unsigned int s = blockIdx.y;
    const unsigned int r0 = blockIdx.x * INK_SC_STRIP;
    if (s >= num_seqs || r0 >= rows_per_seq) return;
    const unsigned int r1 = min(r0 + INK_SC_STRIP, rows_per_seq);
    const unsigned int h = threadIdx.x >> 4;    // 0..7 KV head
    const unsigned int l = threadIdx.x & 15u;   // 0..15 within head
    const unsigned int c = h * HD + l * 8u;
    const unsigned int base_row = s * rows_per_seq;
    float* kst = states[s] + k_state_off + (unsigned long long)c * 3u;
    float* vst = states[s] + v_state_off + (unsigned long long)c * 3u;

    const bool is_dyn_k = (dyn_k != nullptr);
    const bool is_dyn_v = (dyn_v != nullptr);
    const float inv_dk = is_dyn_k ? rsqrtf(9.0f) : rsqrtf(5.0f);
    const float inv_dv = is_dyn_v ? rsqrtf(9.0f) : rsqrtf(5.0f);

    float w_k[4][8], w_v[4][8];
    if (is_dyn_k) {
#pragma unroll
        for (int lag = 0; lag < 4; lag++)
            ink_sc_bf16x8(*(const uint4*)(kw + (unsigned long long)lag * KV_DIM + c), w_k[lag]);
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint2 wu = *(const uint2*)(kw + (unsigned long long)(c + i) * 4u);
            w_k[3][i] = __uint_as_float(wu.x << 16);
            w_k[2][i] = __uint_as_float(wu.x & 0xffff0000u);
            w_k[1][i] = __uint_as_float(wu.y << 16);
            w_k[0][i] = __uint_as_float(wu.y & 0xffff0000u);
        }
    }
    if (is_dyn_v) {
#pragma unroll
        for (int lag = 0; lag < 4; lag++)
            ink_sc_bf16x8(*(const uint4*)(vw + (unsigned long long)lag * KV_DIM + c), w_v[lag]);
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint2 wu = *(const uint2*)(vw + (unsigned long long)(c + i) * 4u);
            w_v[3][i] = __uint_as_float(wu.x << 16);
            w_v[2][i] = __uint_as_float(wu.x & 0xffff0000u);
            w_v[1][i] = __uint_as_float(wu.y << 16);
            w_v[0][i] = __uint_as_float(wu.y & 0xffff0000u);
        }
    }

    // History lags 1, 2, 3 before r0: hist[0] = r0-1, hist[1] = r0-2, hist[2] = r0-3.
    float kh[3][8], vh[3][8];
#pragma unroll
    for (int lag = 1; lag <= 3; lag++) {
        if ((int)r0 >= lag) {
            const unsigned long long prow = (unsigned long long)(base_row + r0 - lag) * KV_DIM + c;
            ink_sc_bf16x8(*(const uint4*)(k_lin + prow), kh[lag - 1]);
            ink_sc_bf16x8(*(const uint4*)(v_lin + prow), vh[lag - 1]);
        } else {
            const int st_idx = 3 - (lag - (int)r0);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                kh[lag - 1][i] = kst[(unsigned long long)i * 3u + st_idx];
                vh[lag - 1][i] = vst[(unsigned long long)i * 3u + st_idx];
            }
        }
    }

    const unsigned long long cache_stride = (unsigned long long)block_size * KV_DIM;
    for (unsigned int r = r0; r < r1; r++) {
        const unsigned int row = base_row + r;
        float kc[8], vc[8];
        ink_sc_bf16x8(*(const uint4*)(k_lin + (unsigned long long)row * KV_DIM + c), kc);
        ink_sc_bf16x8(*(const uint4*)(v_lin + (unsigned long long)row * KV_DIM + c), vc);

        float dk[4] = {}, dv[4] = {};
        if (is_dyn_k) {
            const uint2 du = *(const uint2*)(dyn_k + (unsigned long long)row * dyn_stride + h * 4u);
            dk[0] = __uint_as_float(du.x << 16);
            dk[1] = __uint_as_float(du.x & 0xffff0000u);
            dk[2] = __uint_as_float(du.y << 16);
            dk[3] = __uint_as_float(du.y & 0xffff0000u);
        }
        if (is_dyn_v) {
            const uint2 du = *(const uint2*)(dyn_v + (unsigned long long)row * dyn_stride + h * 4u);
            dv[0] = __uint_as_float(du.x << 16);
            dv[1] = __uint_as_float(du.x & 0xffff0000u);
            dv[2] = __uint_as_float(du.y << 16);
            dv[3] = __uint_as_float(du.y & 0xffff0000u);
        }

        float ky[8], vy[8];
        float k_ss = 0.0f, v_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float ak = (w_k[0][i] + dk[0]) * kc[i]
                     + (w_k[1][i] + dk[1]) * kh[0][i]
                     + (w_k[2][i] + dk[2]) * kh[1][i]
                     + (w_k[3][i] + dk[3]) * kh[2][i];
            float av = (w_v[0][i] + dv[0]) * vc[i]
                     + (w_v[1][i] + dv[1]) * vh[0][i]
                     + (w_v[2][i] + dv[2]) * vh[1][i]
                     + (w_v[3][i] + dv[3]) * vh[2][i];
            // Match inkling2_sconv BF16 rounding before head norm.
            ky[i] = __bfloat162float(__float2bfloat16((ak + kc[i]) * inv_dk));
            vy[i] = __bfloat162float(__float2bfloat16((av + vc[i]) * inv_dv));
            k_ss += ky[i] * ky[i];
            v_ss += vy[i] * vy[i];
            kh[2][i] = kh[1][i]; kh[1][i] = kh[0][i]; kh[0][i] = kc[i];
            vh[2][i] = vh[1][i]; vh[1][i] = vh[0][i]; vh[0][i] = vc[i];
        }

        if (r >= kv_write_start) {
            const long long slot = slots[row];
            if (slot >= 0) {
                k_ss += __shfl_xor_sync(0xffffffff, k_ss, 8);
                k_ss += __shfl_xor_sync(0xffffffff, k_ss, 4);
                k_ss += __shfl_xor_sync(0xffffffff, k_ss, 2);
                k_ss += __shfl_xor_sync(0xffffffff, k_ss, 1);
                v_ss += __shfl_xor_sync(0xffffffff, v_ss, 8);
                v_ss += __shfl_xor_sync(0xffffffff, v_ss, 4);
                v_ss += __shfl_xor_sync(0xffffffff, v_ss, 2);
                v_ss += __shfl_xor_sync(0xffffffff, v_ss, 1);
                const float k_sc = fminf(qk_clip / (sqrtf(k_ss) + 1e-6f), 1.0f);
                const float v_sc = rsqrtf(v_ss * (1.0f / 128.0f) + eps);
                float ko[8], vo[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    ko[i] = ky[i] * k_sc;
                    vo[i] = vy[i] * v_sc;
                }
                const unsigned int b_idx = (unsigned int)(slot / block_size);
                const unsigned int b_off = (unsigned int)(slot % block_size);
                const unsigned long long dst = (unsigned long long)b_idx * cache_stride
                                             + (unsigned long long)b_off * KV_DIM + c;
                *(uint4*)(k_pool + dst) = ink_sc_pack8(ko);
                *(uint4*)(v_pool + dst) = ink_sc_pack8(vo);
            }
        }
    }

    if (roll) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            kst[(unsigned long long)i * 3u + 0u] = kh[2][i];
            kst[(unsigned long long)i * 3u + 1u] = kh[1][i];
            kst[(unsigned long long)i * 3u + 2u] = kh[0][i];
            vst[(unsigned long long)i * 3u + 0u] = vh[2][i];
            vst[(unsigned long long)i * 3u + 1u] = vh[1][i];
            vst[(unsigned long long)i * 3u + 2u] = vh[0][i];
        }
    }
}

// Vectorized static short conv (k=4, channels % 8 == 0, 8 channels/thread via uint4)
// processing 32-row strips with a 3-row register shift buffer.
// Grid: (ceil(rows_per_seq / 32), num_seqs, 1), Block: (channels / 8, 1, 1).
extern "C" __global__ void __launch_bounds__(512) inkling2_sconv_strip(
    const __nv_bfloat16* __restrict__ x,        // [rows, channels]
    __nv_bfloat16* __restrict__ out,            // [rows, channels] or NULL
    float* const* __restrict__ states,          // [num_seqs]
    const unsigned int state_off,
    const unsigned int rows_per_seq,
    const __nv_bfloat16* __restrict__ w,        // [channels, 4]
    const unsigned int num_seqs,
    const unsigned int channels,
    const unsigned int roll,                    // 1 when rows_per_seq <= INK_SC_STRIP
    const __nv_bfloat16* __restrict__ res_x,
    const float* __restrict__ res_r,
    float* __restrict__ res_f32,
    __nv_bfloat16* __restrict__ res_bf16,
    const unsigned int restart
) {
    atlas_pdl_enter();
    const unsigned int s = blockIdx.y;
    const unsigned int r0 = blockIdx.x * INK_SC_STRIP;
    const unsigned int c = threadIdx.x * 8u;
    if (s >= num_seqs || r0 >= rows_per_seq || c >= channels) return;
    const unsigned int r1 = min(r0 + INK_SC_STRIP, rows_per_seq);
    const unsigned int base_row = s * rows_per_seq;
    float* st = states[s] + state_off + (unsigned long long)c * 3u;
    const float inv_d = rsqrtf(5.0f);

    float wt[4][8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint2 wu = *(const uint2*)(w + (unsigned long long)(c + i) * 4u);
        wt[3][i] = __uint_as_float(wu.x << 16);
        wt[2][i] = __uint_as_float(wu.x & 0xffff0000u);
        wt[1][i] = __uint_as_float(wu.y << 16);
        wt[0][i] = __uint_as_float(wu.y & 0xffff0000u);
    }

    float hist[3][8];
#pragma unroll
    for (int lag = 1; lag <= 3; lag++) {
        if ((int)r0 >= lag) {
            ink_sc_bf16x8(*(const uint4*)(x + (unsigned long long)(base_row + r0 - lag) * channels + c), hist[lag - 1]);
        } else {
            const int st_idx = 3 - (lag - (int)r0);
#pragma unroll
            for (int i = 0; i < 8; i++) hist[lag - 1][i] = st[(unsigned long long)i * 3u + st_idx];
        }
    }

    for (unsigned int r = r0; r < r1; r++) {
        const unsigned long long o = (unsigned long long)(base_row + r) * channels + c;
        float xc[8], y[8];
        ink_sc_bf16x8(*(const uint4*)(x + o), xc);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float acc = wt[0][i] * xc[i] + wt[1][i] * hist[0][i] + wt[2][i] * hist[1][i] + wt[3][i] * hist[2][i];
            y[i] = __bfloat162float(__float2bfloat16((acc + xc[i]) * inv_d));
            hist[2][i] = hist[1][i]; hist[1][i] = hist[0][i]; hist[0][i] = xc[i];
        }
        if (res_f32 != nullptr) {
            if (restart) {
                *(float4*)(res_f32 + o) = make_float4(y[0], y[1], y[2], y[3]);
                *(float4*)(res_f32 + o + 4) = make_float4(y[4], y[5], y[6], y[7]);
            } else {
                float rx[8];
                ink_sc_bf16x8(*(const uint4*)(res_x + o), rx);
                *(float4*)(res_f32 + o) = make_float4(rx[0] + y[0], rx[1] + y[1], rx[2] + y[2], rx[3] + y[3]);
                *(float4*)(res_f32 + o + 4) = make_float4(rx[4] + y[4], rx[5] + y[5], rx[6] + y[6], rx[7] + y[7]);
            }
        } else if (res_bf16 != nullptr) {
            const float4 ra = *(const float4*)(res_r + o), rb = *(const float4*)(res_r + o + 4);
            float out_f[8] = {ra.x + y[0], ra.y + y[1], ra.z + y[2], ra.w + y[3],
                              rb.x + y[4], rb.y + y[5], rb.z + y[6], rb.w + y[7]};
            *(uint4*)(res_bf16 + o) = ink_sc_pack8(out_f);
        } else {
            *(uint4*)(out + o) = ink_sc_pack8(y);
        }
    }

    if (roll) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            st[(unsigned long long)i * 3u + 0u] = hist[2][i];
            st[(unsigned long long)i * 3u + 1u] = hist[1][i];
            st[(unsigned long long)i * 3u + 2u] = hist[0][i];
        }
    }
}

// Fused MoE weighted unpermute-reduce + post-MLP static short conv (k=4) + Finish residual add.
// Uses 128-row strips (only 2.3% boundary recompute vs 9.4% at 32), hoists all (128+3) rows'
// perm/weight metadata into SMEM ONCE (zero __syncthreads() in the row loop!), and streams
// expert_out past L1 so residual/weights stay cache-resident.
// Grid: (ceil(rows_per_seq / 128), num_seqs, 1), Block: (H / 8, 1, 1).
#define INK_MOE_STRIP 128u
__device__ __forceinline__ uint4 ink_sc_ld_stream(const void* p) {
#if defined(__SCALE__) || defined(__HIP_PLATFORM_AMD__)
    return *(const uint4*)p;
#else
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

extern "C" __global__ void __launch_bounds__(512) inkling2_moe_reduce_sconv(
    const __nv_bfloat16* __restrict__ expert_out,  // [total_expanded, H]
    const int* __restrict__ token_to_perm,         // [rows, topk] (already offset to seg row0)
    const float* __restrict__ topk_weights,        // [rows, topk] (already offset to seg row0)
    float* const* __restrict__ states,             // [num_seqs]
    const unsigned int state_off,
    const __nv_bfloat16* __restrict__ w,           // [H, 4]
    const float* __restrict__ res_r,               // [rows, H] fp32 residual (offset to row0)
    __nv_bfloat16* __restrict__ out_bf16,          // [rows, H] layer output (offset to row0)
    __nv_bfloat16* __restrict__ moe_out_tail,      // [rows, H] tail write for sconv_state when !roll
    const unsigned int rows_per_seq,
    const unsigned int num_seqs,
    const unsigned int H,
    const unsigned int topk,
    const unsigned int roll,                       // 1 when rows_per_seq <= INK_MOE_STRIP
    const unsigned int cap_local                   // >0: also save rows [cap_local-3..cap_local) to moe_out_tail
) {
    atlas_pdl_enter();
    __shared__ int s_perm[INK_MOE_STRIP + 3u][16];
    __shared__ float s_wt[INK_MOE_STRIP + 3u][16];
    const unsigned int s = blockIdx.y;
    const unsigned int r0 = blockIdx.x * INK_MOE_STRIP;
    const unsigned int c = threadIdx.x * 8u;
    if (s >= num_seqs || r0 >= rows_per_seq) return;
    const unsigned int r1 = min(r0 + INK_MOE_STRIP, rows_per_seq);
    const unsigned int base_row = s * rows_per_seq;
    const unsigned int pre = min(r0, 3u);
    const unsigned int first_load = r0 - pre;
    const unsigned int n_load = r1 - first_load; // <= 131
    // Hoist all metadata for [first_load .. r1) in ONE parallel pass -> zero __syncthreads() in loop!
    const unsigned int total_meta = n_load * topk;
    for (unsigned int idx = threadIdx.x; idx < total_meta; idx += blockDim.x) {
        const unsigned int lr = idx / topk, kk = idx % topk;
        const unsigned int grow = base_row + first_load + lr;
        s_perm[lr][kk] = token_to_perm[(unsigned long long)grow * topk + kk];
        s_wt[lr][kk] = topk_weights[(unsigned long long)grow * topk + kk];
    }
    __syncthreads();

    float* st = states[s] + state_off + (unsigned long long)c * 3u;
    const float inv_d = rsqrtf(5.0f);
    float wt[4][8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint2 wu = *(const uint2*)(w + (unsigned long long)(c + i) * 4u);
        wt[3][i] = __uint_as_float(wu.x << 16);
        wt[2][i] = __uint_as_float(wu.x & 0xffff0000u);
        wt[1][i] = __uint_as_float(wu.y << 16);
        wt[0][i] = __uint_as_float(wu.y & 0xffff0000u);
    }

    auto load_moe_row = [&](unsigned int lr, float (&dst)[8]) {
        float acc[8] = {};
        if (topk == 8u) {
#pragma unroll
            for (unsigned int kk = 0; kk < 8u; kk++) {
                const int pr = s_perm[lr][kk];
                const float mw = s_wt[lr][kk];
                float v[8];
                ink_sc_bf16x8(ink_sc_ld_stream(expert_out + (unsigned long long)pr * H + c), v);
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] += mw * v[i];
            }
        } else {
            for (unsigned int kk = 0; kk < topk; kk++) {
                const int pr = s_perm[lr][kk];
                const float mw = s_wt[lr][kk];
                float v[8];
                ink_sc_bf16x8(ink_sc_ld_stream(expert_out + (unsigned long long)pr * H + c), v);
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] += mw * v[i];
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) dst[i] = __bfloat162float(__float2bfloat16(acc[i]));
    };

    float hist[3][8];
#pragma unroll
    for (int lag = 1; lag <= 3; lag++) {
        if ((int)r0 >= lag) {
            load_moe_row((unsigned int)((int)pre - lag), hist[lag - 1]);
        } else {
            const int st_idx = 3 - (lag - (int)r0);
#pragma unroll
            for (int i = 0; i < 8; i++) hist[lag - 1][i] = st[(unsigned long long)i * 3u + st_idx];
        }
    }

    for (unsigned int r = r0; r < r1; r++) {
        const unsigned int row = base_row + r;
        float xc[8], y[8];
        load_moe_row(pre + (r - r0), xc);
        const unsigned long long o = (unsigned long long)row * H + c;
        if ((!roll && r + 3u >= rows_per_seq)
            || (cap_local > 0u && r < cap_local && r + 3u >= cap_local)) {
            *(uint4*)(moe_out_tail + o) = ink_sc_pack8(xc);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float acc = wt[0][i] * xc[i] + wt[1][i] * hist[0][i] + wt[2][i] * hist[1][i] + wt[3][i] * hist[2][i];
            y[i] = __bfloat162float(__float2bfloat16((acc + xc[i]) * inv_d));
            hist[2][i] = hist[1][i]; hist[1][i] = hist[0][i]; hist[0][i] = xc[i];
        }
        const float4 ra = *(const float4*)(res_r + o), rb = *(const float4*)(res_r + o + 4);
        float out_f[8] = {ra.x + y[0], ra.y + y[1], ra.z + y[2], ra.w + y[3],
                          rb.x + y[4], rb.y + y[5], rb.z + y[6], rb.w + y[7]};
        *(uint4*)(out_bf16 + o) = ink_sc_pack8(out_f);
    }

    if (roll) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            st[(unsigned long long)i * 3u + 0u] = hist[2][i];
            st[(unsigned long long)i * 3u + 1u] = hist[1][i];
            st[(unsigned long long)i * 3u + 2u] = hist[0][i];
        }
    }
}
