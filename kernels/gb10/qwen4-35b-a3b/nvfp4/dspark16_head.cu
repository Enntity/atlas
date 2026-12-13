// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from ALDRISE Q4-DSpark-16 (Apache-2.0) and Flux Engine `dspark16_head.cu` (Apache-2.0 / AGPL-3.0-only).
//
// Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Rank-256 Markov Head Kernels.
// Implements the `Qwen4-35B-A3B-DSpark16` drafter checkpoint specification
// (block_size=16, gamma=15, draft_vocab_size=32768, selector_rank=256,
// 8-table 512K WideEngram-56, gate_dim=64; adapted from the Apache-2.0
// ALDRISE Q4-DSpark-16 reference implementation).
//
// All kernels are pure device-side with zero host syncs and 100% CUDA-graph
// capture-safe for both C=1 and batched C>=2 cohorts.

#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float dspark16_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dspark16_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint64_t dspark16_pack_max_val_id(float val, uint32_t id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(id);
}

__device__ __forceinline__ uint64_t dspark16_eng_mix62(
    uint64_t x,
    uint64_t p1,
    uint64_t p2,
    uint64_t slot_mask
) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x * p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & slot_mask;
}

__device__ __forceinline__ uint64_t dspark16_eng_chain62(
    uint64_t prev_key,
    uint64_t tok18,
    uint64_t seed,
    uint64_t mul
) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    uint64_t x = ((prev_key ^ seed) * mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

__device__ __forceinline__ uint64_t dspark16_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// In-place BF16 elementwise add: dst[i] = bf16(dst[i] + add[i]).
// Used for tap5_hc4 conditioning: fc(tap_feats) + fc_hc4(hn_buf) before hidden_norm.
// Grid: ceil((n_elems / 8) / 256), Block: 256.
extern "C" __global__ void dspark16_add_bf16_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ add,
    uint64_t n_elems
) {
    const uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ULL;
    if (idx + 7ULL < n_elems) {
        uint4 dv = *reinterpret_cast<const uint4*>(dst + idx);
        uint4 av = *reinterpret_cast<const uint4*>(add + idx);
        __nv_bfloat162* db = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 df = __bfloat1622float2(db[i]);
            const float2 af = __bfloat1622float2(ab[i]);
            db[i] = __floats2bfloat162_rn(df.x + af.x, df.y + af.y);
        }
        *reinterpret_cast<uint4*>(dst + idx) = dv;
    } else {
        for (uint64_t i = idx; i < n_elems; ++i) {
            const float d = __bfloat162float(dst[i]);
            const float a = __bfloat162float(add[i]);
            dst[i] = __float2bfloat16_rn(d + a);
        }
    }
}

// Load-time per-row symmetric INT8 quantization of `sel_succ_cb.weight` [vocab_sub, 256] BF16.
// Bit-exact to `q4_dspark16_markov_int8.bin`:
//   sc[r]    = max(max_c |w[r,c]| / 127.0f, 1e-8f)
//   q8[r, c] = clamp(rint(w[r,c] / sc[r]), -127, 127)
// Grid: (vocab_sub, 1, 1), Block: 256.
extern "C" __global__ void dspark16_quantize_succ_cb_i8(
    const __nv_bfloat16* __restrict__ src_bf16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc,
    int vocab_sub
) {
    const int row = blockIdx.x;
    const int r = threadIdx.x; // 0..255
    if (row >= vocab_sub) return;

    const int wid = r >> 5;
    const int lane = r & 31;
    const float v = __bfloat162float(src_bf16[static_cast<int64_t>(row) * 256 + r]);
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    const float sc = sw[0];
    if (r == 0) dst_sc[row] = sc;
    const int q = __float2int_rn(v / sc);
    dst_i8[static_cast<int64_t>(row) * 256 + r] =
        static_cast<int8_t>(max(-127, min(127, q)));
}

// Precompute ONCE across all M = B * K draft rows:
//   row   0..255: d_hp[m, r]   = bf16_round(dot(sel_hidden_proj[r], pred_h[m]))
//   row 256..319: d_q34[m, g]  = dot(eng_q_proj[g], pred_h[m])
//   row 320..383: d_q56[m, g]  = dot(eng_q_proj_56[g], pred_h[m])
// Loads each 2048-element weight row ONCE into registers and loops over m in [0..M)
// reading L2-resident pred_h[m], reducing weight DRAM traffic by M× (15× at C=1, 56× at C=8).
// Grid: dim3(has_engram ? 384 : 256, 1, 1), Block: 128 (16 elems/thread = 2048).
extern "C" __global__ void dspark16_prep_slot_projs(
    const __nv_bfloat16* __restrict__ pred_h,
    const __nv_bfloat16* __restrict__ sel_hidden_proj,
    const __nv_bfloat16* __restrict__ eng_q_proj,
    const __nv_bfloat16* __restrict__ eng_q_proj_56,
    float* __restrict__ d_hp,
    float* __restrict__ d_q34,
    float* __restrict__ d_q56,
    int M
) {
    const int row = blockIdx.x; // 0..383
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (M <= 0) return;

    const __nv_bfloat16* w_row = nullptr;
    if (row < 256) {
        w_row = sel_hidden_proj + static_cast<int64_t>(row) * 2048;
    } else if (row < 320) {
        if (!eng_q_proj || !d_q34) return;
        w_row = eng_q_proj + static_cast<int64_t>(row - 256) * 2048;
    } else {
        if (!eng_q_proj_56 || !d_q56) return;
        w_row = eng_q_proj_56 + static_cast<int64_t>(row - 320) * 2048;
    }

    const uint4* wp4 = reinterpret_cast<const uint4*>(w_row);
    const uint4 wv0 = wp4[tid];
    const uint4 wv1 = wp4[128 + tid];
    const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    float2 wf0[4];
    float2 wf1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf0[i] = __bfloat1622float2(wb0[i]);
        wf1[i] = __bfloat1622float2(wb1[i]);
    }

    __shared__ float sw[4];
    for (int m = 0; m < M; ++m) {
        const uint4* hp4 = reinterpret_cast<const uint4*>(pred_h + static_cast<int64_t>(m) * 2048);
        const uint4 hv0 = hp4[tid];
        const uint4 hv1 = hp4[128 + tid];
        const __nv_bfloat162* hb0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
        const __nv_bfloat162* hb1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb0[i]);
            acc = fmaf(hf.x, wf0[i].x, fmaf(hf.y, wf0[i].y, acc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb1[i]);
            acc = fmaf(hf.x, wf1[i].x, fmaf(hf.y, wf1[i].y, acc));
        }
        acc = dspark16_warp_sum(acc);
        if (lane == 0) sw[wid] = acc;
        __syncthreads();
        if (tid == 0) {
            const float tot = (sw[0] + sw[1]) + (sw[2] + sw[3]);
            if (row < 256) {
                d_hp[static_cast<int64_t>(m) * 256 + row] =
                    __bfloat162float(__float2bfloat16_rn(tot));
            } else if (row < 320) {
                d_q34[static_cast<int64_t>(m) * 64 + (row - 256)] = tot;
            } else {
                d_q56[static_cast<int64_t>(m) * 64 + (row - 320)] = tot;
            }
        }
        __syncthreads();
    }
}

// Exact 62-bit Dual-Gated 8-Table WideEngram-56 + Context-Modulated Markov Vector
// for batch sequences b in [0..B) at draft position j in [0..K_b).
// Grid: (B, 1, 1), Block: 256 (exact selector_rank=256).
extern "C" __global__ void dspark16_engram56_markov_vec_batched(
    const float* __restrict__ d_hp,
    const float* __restrict__ d_q34,
    const float* __restrict__ d_q56,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale,
    float gate_bias,
    float gate_scale_56,
    float gate_bias_56,
    int slots_34,
    int slots_56,
    int vocab_full,
    const int32_t* __restrict__ d_hist_init,
    int32_t* __restrict__ d_hist_cur,
    int8_t* __restrict__ d_ei8,
    float* __restrict__ d_esc,
    int j,
    int K_b
) {
    const int b = blockIdx.x;
    const int r = threadIdx.x; // 0..255
    const int wid = r >> 5;
    const int lane = r & 31;

    const int32_t* h_init = d_hist_init + static_cast<int64_t>(b) * 5;
    int32_t* h_cur = d_hist_cur + static_cast<int64_t>(b) * 5;
    if (j == 0 && r < 5) {
        h_cur[r] = h_init[r];
    }
    __syncthreads();

    const int32_t t5 = h_cur[0];
    const int32_t t4 = h_cur[1];
    const int32_t t3 = h_cur[2];
    const int32_t t2 = h_cur[3];
    const int32_t t1 = h_cur[4];

    const int slot_m = b * K_b + j;
    const int32_t t1_cl = max(0, min(vocab_full - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + r]);
    const float hp = d_hp[static_cast<int64_t>(slot_m) * 256 + r];
    float e_r = __bfloat162float(__float2bfloat16_rn(p1 * hp));

    __shared__ float s_e34[256];
    __shared__ float s_e56[256];
    __shared__ float s_k34[64];
    __shared__ float s_k56[64];
    __shared__ float s_sw[10];

    if (e3_0 && eng_k_proj && d_q34 && eng_k_proj_56 && d_q56) {
        const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
        const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
        const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
        const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
        const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
        const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
        const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

        const uint64_t key2 = (a2 << 18) | a1;
        const uint64_t key3 = (a3 << 36) | key2;
        const uint64_t key4 = dspark16_eng_chain62(
            key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const uint64_t key5 = dspark16_eng_chain62(
            key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

        const uint64_t h3a = dspark16_eng_mix62(
            key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const uint64_t h3b = dspark16_eng_mix62(
            key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const uint64_t h4a = dspark16_eng_mix62(
            key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const uint64_t h4b = dspark16_eng_mix62(
            key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const uint64_t h5a = dspark16_eng_mix62(
            key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const uint64_t h5b = dspark16_eng_mix62(
            key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const uint64_t h6a = dspark16_eng_mix62(
            key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const uint64_t h6b = dspark16_eng_mix62(
            key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

        const float v34 = 0.5f * (
            (__bfloat162float(e3_0[h3a * 256 + r]) + __bfloat162float(e3_1[h3b * 256 + r])) +
            (__bfloat162float(e4_0[h4a * 256 + r]) + __bfloat162float(e4_1[h4b * 256 + r])));
        const float v56 = 0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + r]) + __bfloat162float(e5_1[h5b * 256 + r])) +
            (__bfloat162float(e6_0[h6a * 256 + r]) + __bfloat162float(e6_1[h6b * 256 + r])));
        s_e34[r] = v34;
        s_e56[r] = v56;
        __syncthreads();

        if (r < 64) {
            const __nv_bfloat16* kr = eng_k_proj + static_cast<int64_t>(r) * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[r] = sum;
        } else if (r < 128) {
            const int g = r - 64;
            const __nv_bfloat16* kr = eng_k_proj_56 + static_cast<int64_t>(g) * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
            }
            s_k56[g] = sum;
        }
        __syncthreads();

        if (wid == 0) {
            const float q0 = d_q34[static_cast<int64_t>(slot_m) * 64 + lane];
            const float q1 = d_q34[static_cast<int64_t>(slot_m) * 64 + lane + 32];
            const float k0 = s_k34[lane];
            const float k1 = s_k34[lane + 32];
            const float qsq = dspark16_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = dspark16_warp_sum(k0 * k0 + k1 * k1);
            const float qr = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = dspark16_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) {
                s_sw[8] = dspark16_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
            }
        } else if (wid == 1) {
            const float q0 = d_q56[static_cast<int64_t>(slot_m) * 64 + lane];
            const float q1 = d_q56[static_cast<int64_t>(slot_m) * 64 + lane + 32];
            const float k0 = s_k56[lane];
            const float k1 = s_k56[lane + 32];
            const float qsq = dspark16_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = dspark16_warp_sum(k0 * k0 + k1 * k1);
            const float qr = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = dspark16_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) {
                s_sw[9] = dspark16_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
            }
        }
        __syncthreads();
        const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
        e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
    }

    float am = fabsf(e_r);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    if (lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    const float esc = s_sw[0];
    if (r == 0) d_esc[b] = esc;
    d_ei8[static_cast<int64_t>(b) * 256 + r] =
        static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / esc)))));
}

// Fast INT8 DP4A Markov + Base Unary Logit Scoring + Exact Per-CTA Top-8 & LogSumExp (Stage 1 of 2).
// Grid: dim3(n_blks, B, 1) where n_blks = (V_sub + 255) / 256 (= 128 for V_sub=32768), Block: 256.
// 8 warps x 32 rows = 256 rows/CTA.
extern "C" __global__ void __launch_bounds__(256, 3)
dspark16_dp4a_score_topk_batched(
    const __nv_bfloat16* __restrict__ base_bf16,
    const int8_t* __restrict__ sel_succ_i8,
    const float* __restrict__ sel_succ_sc,
    const int8_t* __restrict__ d_ei8,
    const float* __restrict__ d_esc,
    const float* __restrict__ d_temps,
    int32_t* __restrict__ d_blk_ids,
    float* __restrict__ d_blk_vals,
    float* __restrict__ d_blk_max,
    float* __restrict__ d_blk_sum,
    int j,
    int K_b,
    int V_sub
) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int n_blks = gridDim.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const float temp = (d_temps != nullptr) ? d_temps[b] : 0.0f;
    const float inv_temp = (temp > 0.0f && isfinite(temp)) ? (1.0f / temp) : 1.0f;

    const int slot_m = b * K_b + j;
    const __nv_bfloat16* brow = base_bf16 + static_cast<int64_t>(slot_m) * V_sub;
    constexpr int rows_per_blk = 256;
    const int v_blk0 = blk * rows_per_blk;
    const int v_blk1 = min(V_sub, v_blk0 + rows_per_blk);
    const int n_loc = max(0, v_blk1 - v_blk0);

    __shared__ float s_lg[256];
    constexpr int rpw = 32;
    const int v0 = v_blk0 + wid * rpw;
    const int v1 = min(v_blk1, v0 + rpw);

    const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
    const float e_sc = d_esc[b];
    const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8 + static_cast<int64_t>(b) * 256)[lane];
    const int e_p0 = static_cast<int>(e2.x);
    const int e_p1 = static_cast<int>(e2.y);

    #pragma unroll 4
    for (int v = v0; v < v1; ++v) {
        const uint2 w2 = s8_base[static_cast<int64_t>(v) * 32 + lane];
        int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
        acc = __dp4a(static_cast<int>(w2.y), e_p1, acc);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) {
            const float raw =
                __bfloat162float(brow[v]) + static_cast<float>(acc) * sel_succ_sc[v] * e_sc;
            s_lg[v - v_blk0] = raw * inv_temp;
        }
    }
    if (tid >= n_loc) {
        s_lg[tid] = -1e30f;
    }
    __syncthreads();

    float my_v = s_lg[tid];
    float lmax = my_v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];
    __syncthreads();

    float lsum = (tid < n_loc) ? __expf(my_v - cmax) : 0.0f;
    lsum = dspark16_warp_sum(lsum);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    const int64_t b_blk = static_cast<int64_t>(b) * n_blks + blk;
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, o);
        }
        if (lane == 0) {
            d_blk_max[b_blk] = cmax;
            d_blk_sum[b_blk] = s;
        }
    }

    __shared__ uint64_t sw_pk[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = dspark16_pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sw_pk[w] > best) best = sw_pk[w];
        }
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFULL);
        if (tid == best_loc) {
            d_blk_ids[b_blk * 8 + k] = v_blk0 + best_loc;
            d_blk_vals[b_blk * 8 + k] = my_v;
            my_v = -1e30f;
        }
        __syncthreads();
    }
}

// Multi-sequence weight-sharing variant of `dspark16_dp4a_score_topk_batched` for 2 <= B <= 8.
// Loads each 256-byte row of `sel_succ_i8` ONCE across all B sequences in the cohort, cutting
// LPDDR5X bandwidth by B× (4× at C=4, 8× at C=8) with bit-identical results.
// Grid: dim3(n_blks, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2)
dspark16_dp4a_score_topk_multi_b(
    const __nv_bfloat16* __restrict__ base_bf16,
    const int8_t* __restrict__ sel_succ_i8,
    const float* __restrict__ sel_succ_sc,
    const int8_t* __restrict__ d_ei8,
    const float* __restrict__ d_esc,
    const float* __restrict__ d_temps,
    int32_t* __restrict__ d_blk_ids,
    float* __restrict__ d_blk_vals,
    float* __restrict__ d_blk_max,
    float* __restrict__ d_blk_sum,
    int j,
    int K_b,
    int V_sub,
    int B
) {
    const int blk = blockIdx.x;
    const int n_blks = gridDim.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;

    constexpr int MAX_B = 8;
    const int b_cnt = min(B, MAX_B);
    float e_sc[MAX_B];
    float inv_temp[MAX_B];
    int e_p0[MAX_B];
    int e_p1[MAX_B];
    for (int b = 0; b < b_cnt; ++b) {
        const float temp = (d_temps != nullptr) ? d_temps[b] : 0.0f;
        inv_temp[b] = (temp > 0.0f && isfinite(temp)) ? (1.0f / temp) : 1.0f;
        e_sc[b] = d_esc[b];
        const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8 + static_cast<int64_t>(b) * 256)[lane];
        e_p0[b] = static_cast<int>(e2.x);
        e_p1[b] = static_cast<int>(e2.y);
    }

    constexpr int rows_per_blk = 256;
    const int v_blk0 = blk * rows_per_blk;
    const int v_blk1 = min(V_sub, v_blk0 + rows_per_blk);
    const int n_loc = max(0, v_blk1 - v_blk0);

    __shared__ float s_lg[MAX_B][256];
    constexpr int rpw = 32;
    const int v0 = v_blk0 + wid * rpw;
    const int v1 = min(v_blk1, v0 + rpw);

    const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
    for (int v = v0; v < v1; ++v) {
        const uint2 w2 = s8_base[static_cast<int64_t>(v) * 32 + lane];
        const float sc_v = (lane == 0) ? sel_succ_sc[v] : 0.0f;
        for (int b = 0; b < b_cnt; ++b) {
            int acc = __dp4a(static_cast<int>(w2.x), e_p0[b], 0);
            acc = __dp4a(static_cast<int>(w2.y), e_p1[b], acc);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, o);
            }
            if (lane == 0) {
                const int64_t slot_m = static_cast<int64_t>(b * K_b + j);
                const float raw = __bfloat162float(base_bf16[slot_m * V_sub + v])
                    + static_cast<float>(acc) * sc_v * e_sc[b];
                s_lg[b][v - v_blk0] = raw * inv_temp[b];
            }
        }
    }
    if (tid >= n_loc) {
        for (int b = 0; b < b_cnt; ++b) {
            s_lg[b][tid] = -1e30f;
        }
    }
    __syncthreads();

    __shared__ float sw[8];
    __shared__ uint64_t sw_pk[8];
    for (int b = 0; b < b_cnt; ++b) {
        float my_v = s_lg[b][tid];
        float lmax = my_v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        }
        if (lane == 0) sw[wid] = lmax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : -1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            if (lane == 0) sw[0] = mx;
        }
        __syncthreads();
        const float cmax = sw[0];
        __syncthreads();

        float lsum = (tid < n_loc) ? __expf(my_v - cmax) : 0.0f;
        lsum = dspark16_warp_sum(lsum);
        if (lane == 0) sw[wid] = lsum;
        __syncthreads();
        const int64_t b_blk = static_cast<int64_t>(b) * n_blks + blk;
        if (wid == 0) {
            float s = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, o);
            }
            if (lane == 0) {
                d_blk_max[b_blk] = cmax;
                d_blk_sum[b_blk] = s;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint64_t pk = dspark16_pack_max_val_id(my_v, static_cast<uint32_t>(tid));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
            if (lane == 0) sw_pk[wid] = pk;
            __syncthreads();
            uint64_t best = sw_pk[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sw_pk[w] > best) best = sw_pk[w];
            }
            const int best_loc = static_cast<int>(best & 0xFFFFFFFFULL);
            if (tid == best_loc) {
                d_blk_ids[b_blk * 8 + k] = v_blk0 + best_loc;
                d_blk_vals[b_blk * 8 + k] = my_v;
                my_v = -1e30f;
            }
            __syncthreads();
        }
    }
}

// Stage 2 of 2: Global Top-K_cand (16) + Exact Full-V_sub Log-Softmax + Greedy / Stochastic Pick
// + Sub-vocab -> Full-vocab ID Remap + In-Place Rolling 5-Token History Update for slot j+1.
// Grid: (B, 1, 1), Block: 128 (supports n_blks <= 128, i.e. V_sub <= 32768).
extern "C" __global__ void dspark16_topk_reduce_batched(
    const int32_t* __restrict__ d_blk_ids,
    const float* __restrict__ d_blk_vals,
    const float* __restrict__ d_blk_max,
    const float* __restrict__ d_blk_sum,
    const int32_t* __restrict__ d_sub_ids,
    int32_t* __restrict__ d_hist_cur,
    uint32_t* __restrict__ out_tokens,
    float* __restrict__ out_probs,
    const uint64_t* __restrict__ d_seeds,
    const uint64_t* __restrict__ d_step0_pos,
    const float* __restrict__ d_temps,
    const uint32_t* __restrict__ d_top_ks,
    const float* __restrict__ d_top_ps,
    const float* __restrict__ d_min_ps,
    int j,
    int K_b,
    int n_blks
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = (n_blks + 31) >> 5;

    const int64_t blk_base = static_cast<int64_t>(b) * n_blks;
    const int32_t* b_ids = d_blk_ids + blk_base * 8;
    const float* b_vals = d_blk_vals + blk_base * 8;
    const float* b_max_arr = d_blk_max + blk_base;
    const float* b_sum_arr = d_blk_sum + blk_base;

    const float bmax = (tid < n_blks) ? b_max_arr[tid] : -1e30f;
    const float bsum = (tid < n_blks) ? b_sum_arr[tid] : 0.0f;

    float gmax = bmax;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
    }
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];
    __syncthreads();

    float gsum = (tid < n_blks) ? (bsum * __expf(bmax - global_max)) : 0.0f;
    gsum = dspark16_warp_sum(gsum);
    if (lane == 0) sw[wid] = gsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < n_warps) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, o);
        }
        if (lane == 0) sw[0] = global_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float log_Z = sw[0];

    constexpr int K_CAND = 16;
    __shared__ uint64_t sw_pk[8];
    __shared__ int32_t s_top_sub[K_CAND];
    __shared__ int32_t s_top_id[K_CAND];
    __shared__ float s_top_lp[K_CAND];
    int ptr = 0;
    float head_v = (tid < n_blks) ? b_vals[tid * 8] : -1e30f;

    for (int k = 0; k < K_CAND; ++k) {
        uint64_t pk = dspark16_pack_max_val_id(head_v, static_cast<uint32_t>(tid * 8 + ptr));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        for (int w = 1; w < n_warps; ++w) {
            if (sw_pk[w] > best) best = sw_pk[w];
        }
        const int best_idx = static_cast<int>(best & 0xFFFFFFFFULL);
        const int win_blk = best_idx >> 3;
        if (tid == win_blk && tid < n_blks) {
            s_top_sub[k] = best_idx;
            s_top_lp[k] = head_v - log_Z;
            ++ptr;
            head_v = (ptr < 8) ? b_vals[tid * 8 + ptr] : -1e30f;
        }
        __syncthreads();
    }
    __syncthreads();

    if (tid < K_CAND) {
        const int sub_v = b_ids[s_top_sub[tid]];
        s_top_id[tid] = d_sub_ids[sub_v];
    }
    __syncthreads();

    if (tid == 0) {
        const float temperature = (d_temps != nullptr) ? d_temps[b] : 0.0f;
        int32_t chosen_tok = s_top_id[0];
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));

        if (temperature > 0.0f && isfinite(temperature) && d_seeds != nullptr && d_step0_pos != nullptr) {
            int keep = K_CAND;
            if (d_top_ks != nullptr) {
                const uint32_t tk = d_top_ks[b];
                if (tk > 0 && static_cast<int>(tk) < keep) {
                    keep = static_cast<int>(tk);
                }
            }
            float qf[K_CAND];
            float zf = 0.0f;
            const float max_p = __expf(s_top_lp[0]);
            const float min_p_val = (d_min_ps != nullptr) ? d_min_ps[b] : 0.0f;
            const float min_p_thresh = (min_p_val > 0.0f) ? (min_p_val * max_p) : 0.0f;
            int eff_keep = 0;
            for (int k = 0; k < keep; ++k) {
                const float pk = __expf(s_top_lp[k]);
                if (k > 0 && pk < min_p_thresh) break;
                qf[k] = pk;
                zf += pk;
                eff_keep = k + 1;
            }
            const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(eff_keep));
            for (int k = 0; k < eff_keep; ++k) qf[k] *= inv_zf;

            const float top_p_val = (d_top_ps != nullptr) ? d_top_ps[b] : 1.0f;
            if (top_p_val > 0.0f && top_p_val < 1.0f && eff_keep > 1) {
                float cum = 0.0f;
                int keep_p = eff_keep;
                for (int k = 0; k < eff_keep; ++k) {
                    cum += qf[k];
                    if (cum >= top_p_val) {
                        keep_p = k + 1;
                        break;
                    }
                }
                eff_keep = keep_p;
                float zp = 0.0f;
                for (int k = 0; k < eff_keep; ++k) zp += qf[k];
                const float inv_zp = (zp > 0.0f) ? (1.0f / zp) : 1.0f;
                for (int k = 0; k < eff_keep; ++k) qf[k] *= inv_zp;
            }

            const uint64_t h = dspark16_splitmix64(
                d_seeds[b] ^ ((d_step0_pos[b] + static_cast<uint64_t>(j)) * 0x9E3779B97F4A7C15ULL));
            const float u = static_cast<float>((h >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            float cum = 0.0f;
            int pick_q = eff_keep - 1;
            for (int k = 0; k < eff_keep; ++k) {
                cum += qf[k];
                if (u <= cum) {
                    pick_q = k;
                    break;
                }
            }
            chosen_tok = s_top_id[pick_q];
            top1_p = fminf(1.0f, fmaxf(1e-4f, qf[pick_q]));
        }

        out_tokens[static_cast<int64_t>(b) * K_b + j] = static_cast<uint32_t>(chosen_tok);
        if (out_probs != nullptr) {
            out_probs[static_cast<int64_t>(b) * K_b + j] = top1_p;
        }

        // Shift rolling 5-token history in-place for slot j + 1.
        int32_t* h_cur = d_hist_cur + static_cast<int64_t>(b) * 5;
        h_cur[0] = h_cur[1];
        h_cur[1] = h_cur[2];
        h_cur[2] = h_cur[3];
        h_cur[3] = h_cur[4];
        h_cur[4] = chosen_tok;
    }
}

// 2-Pass Iterative Diffusion Denoising Prep Kernel (ZERO host sync, 100% CUDA-graphable).
// Populates `d_pass2_tok_ids[0..bs] = [last_token, draft[0..u_unmask-1], mask_id...]`
// and shifts `d_hist_cur` from `d_hist_init` by `u_unmask` tokens so Pass 2 resumes at `j = u_unmask`.
extern "C" __global__ void dspark16_prep_pass2(
    uint32_t* __restrict__ d_pass2_tok_ids,
    const uint32_t* __restrict__ d_last_token,
    const uint32_t* __restrict__ d_draft_toks,
    const uint32_t* __restrict__ d_mask_dev,
    const int32_t* __restrict__ d_hist_init,
    int32_t* __restrict__ d_hist_cur,
    int bs,
    int u_unmask
) {
    if (threadIdx.x != 0) return;
    if (bs > 0) {
        d_pass2_tok_ids[0] = d_last_token[0];
    }
    const uint32_t mask_id = d_mask_dev[0];
    for (int i = 0; i < u_unmask && (1 + i) < bs; ++i) {
        d_pass2_tok_ids[1 + i] = d_draft_toks[i];
    }
    for (int i = 1 + u_unmask; i < bs; ++i) {
        d_pass2_tok_ids[i] = mask_id;
    }
    int32_t h[5];
    #pragma unroll
    for (int k = 0; k < 5; ++k) h[k] = d_hist_init[k];
    for (int i = 0; i < u_unmask; ++i) {
        h[0] = h[1];
        h[1] = h[2];
        h[2] = h[3];
        h[3] = h[4];
        h[4] = static_cast<int32_t>(d_draft_toks[i]);
    }
    #pragma unroll
    for (int k = 0; k < 5; ++k) d_hist_cur[k] = h[k];
}
