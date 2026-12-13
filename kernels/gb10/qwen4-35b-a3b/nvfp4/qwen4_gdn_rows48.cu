// SPDX-License-Identifier: AGPL-3.0-only

// Target-local Qwen4-35B-A3B overlay of `qwen4exp_decode_fuse.cu`: inherits
// every single-sequence and 8-row kernel verbatim and adds 48-sequence wide
// decode (`qwen4exp_gdn_decode_fused_rows48`) and deferred verify
// (`qwen4exp_gdn_verify_defer_rows48`) entry points so C=48 runs in 1 launch
// per GDN layer (32.0 exact SM waves on 48 SMs, 0 tail waves) instead of 6.

#include "../../qwen3.8-flash-next/nvfp4/qwen4exp_decode_fuse.cu"

#define QDF_ROWS_WIDE 48

struct QdfRowStates48 {
    float* h[QDF_ROWS_WIDE];
    float* conv[QDF_ROWS_WIDE];
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused_rows48(
    const __grid_constant__ QdfRowStates48 states,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf_gdn_block<false>(states.h[r], states.conv[r], qkv, conv_w, ba_in + (unsigned long long)r * ba_k,
                  ba_w, a_log, dt_bias, g, g + num_v_heads, qkv + conv_dim, norm_w,
                  out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads, num_v_heads,
                  ba_k, head_dim, l2_eps, eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_decode_fused_rows48_bf16(
    const __grid_constant__ QdfRowStates48 states,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ ba_in,
    const __nv_bfloat16* __restrict__ ba_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int ba_k,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    const unsigned int r = blockIdx.y;
    const unsigned long long conv_dim = (2ull * num_k_heads + num_v_heads) * QDF_D;
    const __nv_bfloat16* qkv = qkvz + (unsigned long long)r * qkvz_stride;
    float* g = gates + 2ull * r * num_v_heads;
    qdf_gdn_block<true>(states.h[r], states.conv[r], qkv, conv_w, ba_in + (unsigned long long)r * ba_k,
                  ba_w, a_log, dt_bias, g, g + num_v_heads, qkv + conv_dim, norm_w,
                  out + (unsigned long long)r * num_v_heads * QDF_D, num_k_heads, num_v_heads,
                  ba_k, head_dim, l2_eps, eps);
}

struct QdfDeferRows48 {
    QdfDeferSeq seq[QDF_ROWS_WIDE];
};

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_defer_rows48(
    const __grid_constant__ QdfDeferRows48 rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    qdf_defer_seq_body<false>(rows.seq[blockIdx.y], qkvz, conv_w, gates, norm_w, out,
                              num_k_heads, num_v_heads, head_dim, qkvz_stride, l2_eps, eps);
}

extern "C" __global__ void __cluster_dims__(QDF_REPEAT, 1, 1) __launch_bounds__(QDF_D, 1)
qwen4exp_gdn_verify_defer_rows48_bf16(
    const __grid_constant__ QdfDeferRows48 rows,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ gates,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    const unsigned int num_k_heads,
    const unsigned int num_v_heads,
    const unsigned int head_dim,
    const unsigned int qkvz_stride,
    const float l2_eps,
    const float eps
) {
    qdf_defer_seq_body<true>(rows.seq[blockIdx.y], qkvz, conv_w, gates, norm_w, out,
                             num_k_heads, num_v_heads, head_dim, qkvz_stride, l2_eps, eps);
}
