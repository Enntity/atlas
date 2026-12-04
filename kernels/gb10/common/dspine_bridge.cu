// SPDX-License-Identifier: AGPL-3.0-only
#include <cuda_bf16.h>

// DSpine drafter kernels (Tencent DSpine, arXiv 2609.36173; checkpoint and
// reference code Apache-2.0, github.com/Tencent/DSpine). Written for Atlas from
// the paper and the reference's arithmetic; no reference code is copied.
//
// A DSpine drafter is a causal DFlash block drafter whose every layer ends in a
// code bridge. Rows are blocks of `gamma` (row 0 of a block = the anchor):
//   read    rms = sqrt(max(mean(x^2), FLT_MIN)); n = bf16(x / (rms + eps))
//   [gemv]  p = n @ read_l^T                                   [rows, C]
//   codes   c = bf16(sqrt(C) * p / (|p| + eps)); anchor rows take
//           bf16(sqrt(C) * codebook[anchor])
//   [gemv]  k = c @ [gate; predecessor_gate; prev]^T           [rows, 3R]
//   message m_t = bf16(sigmoid(q_t + s_{t-1} + b) * v_{t-1}), 0 on anchor rows
//   [gemv]  d = m @ write_l^T                                  [rows, H]
//   write   x = bf16(x + rms * d) past the anchor
// The final rows' proposals come from a serial table over each row's top-16
// head candidates (`dspine_serial_table`, `dspine_serial_walk`): candidate k of
// row t scores base_k + rms_t * <sigmoid(q_t + TSV_g[s] + b) * TSV_v[s], TG[k]>
// for every candidate s of row t-1 (the anchor for the first row), and the
// chain walks from the anchor. Proposals only steer the drafts; the target's
// exact verify decides every emitted token.
//
// Every kernel works on `rows = blocks * gamma`; the anchor of block b is
// `anchors[b * anchor_stride]`. Built with --fmad=false (common/), so each
// rounding point is the one written.

#define DSP_THREADS 256
#define DSP_K 16
#define DSP_MAX_RANK 512
#define DSP_TAIL_THREADS 512

__device__ __forceinline__ bool dsp_aligned16(const void* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ull) == 0ull;
}

__device__ __forceinline__ float dsp_block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (blockDim.x >> 5) ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float s = red[0];
    __syncthreads();
    return s;
}

// Grid (rows), block DSP_THREADS. Vectorized when `hidden % 8 == 0`.
extern "C" __global__ void dspine_bridge_read(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ normalized,
    float* __restrict__ rms_out,
    unsigned int hidden,
    float eps
) {
    __shared__ float red[32];
    const unsigned long long row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * hidden;
    float ss = 0.0f;
    if ((hidden & 7u) == 0u && dsp_aligned16(xr)) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const unsigned int nvec = hidden >> 3;
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            const uint4 w = xv[v];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) {
                const float f = __bfloat162float(xb[u]);
                ss += f * f;
            }
        }
    } else {
        for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float f = __bfloat162float(xr[i]);
            ss += f * f;
        }
    }
    const float mean = dsp_block_sum(ss, red) / (float)hidden;
    const float rms = sqrtf(fmaxf(mean, 1.1754943508222875e-38f));
    if (threadIdx.x == 0) rms_out[row] = rms;
    if (!normalized) return;
    const float denom = rms + eps;
    for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) {
        normalized[row * hidden + i] = __float2bfloat16(__bfloat162float(xr[i]) / denom);
    }
}

// Grid (rows), block DSP_THREADS. Fused `x += acc` followed by `rms_out[row] = RMS(x)`
// for `raw_read` DSpine2 checkpoints (eliminates a full hidden-state pass + launch per layer).
extern "C" __global__ void dspine_residual_read(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ acc,
    float* __restrict__ rms_out,
    unsigned int hidden
) {
    __shared__ float red[32];
    const unsigned long long row = blockIdx.x;
    __nv_bfloat16* xr = x + row * hidden;
    const __nv_bfloat16* ar = acc + row * hidden;
    float ss = 0.0f;
    if ((hidden & 7u) == 0u && dsp_aligned16(xr) && dsp_aligned16(ar)) {
        uint4* xv = reinterpret_cast<uint4*>(xr);
        const uint4* av = reinterpret_cast<const uint4*>(ar);
        const unsigned int nvec = hidden >> 3;
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            uint4 xw = xv[v];
            const uint4 aw = av[v];
            __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xw);
            const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&aw);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) {
                const __nv_bfloat16 sum_bf = __float2bfloat16(__bfloat162float(xb[u]) + __bfloat162float(ab[u]));
                xb[u] = sum_bf;
                const float f = __bfloat162float(sum_bf);
                ss += f * f;
            }
            xv[v] = xw;
        }
    } else {
        for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const __nv_bfloat16 sum_bf = __float2bfloat16(__bfloat162float(xr[i]) + __bfloat162float(ar[i]));
            xr[i] = sum_bf;
            const float f = __bfloat162float(sum_bf);
            ss += f * f;
        }
    }
    const float mean = dsp_block_sum(ss, red) / (float)hidden;
    const float rms = sqrtf(fmaxf(mean, 1.1754943508222875e-38f));
    if (threadIdx.x == 0) rms_out[row] = rms;
}

// Grid (rows), block DSP_THREADS. Vectorized when `code_size % 8 == 0`.
extern "C" __global__ void dspine_bridge_codes(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ codebook,
    const unsigned int* __restrict__ anchors,
    unsigned int anchor_stride,
    __nv_bfloat16* __restrict__ codes,
    unsigned int gamma,
    unsigned int code_size,
    unsigned int vocab,
    float eps
) {
    __shared__ float red[32];
    const unsigned long long row = blockIdx.x;
    const float sqrt_c = sqrtf((float)code_size);
    __nv_bfloat16* out = codes + row * code_size;
    const unsigned int nvec = code_size >> 3;
    if (row % gamma == 0) {
        unsigned int a = anchors[(row / gamma) * anchor_stride];
        if (a >= vocab) a = 0;
        const __nv_bfloat16* cb = codebook + (unsigned long long)a * code_size;
        if ((code_size & 7u) == 0u && dsp_aligned16(cb) && dsp_aligned16(out)) {
            const uint4* cv = reinterpret_cast<const uint4*>(cb);
            uint4* ov = reinterpret_cast<uint4*>(out);
            for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
                uint4 w = cv[v];
                __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&w);
#pragma unroll
                for (unsigned int u = 0; u < 8u; u++) b[u] = __float2bfloat16(sqrt_c * __bfloat162float(b[u]));
                ov[v] = w;
            }
        } else {
            for (unsigned int i = threadIdx.x; i < code_size; i += blockDim.x) {
                out[i] = __float2bfloat16(sqrt_c * __bfloat162float(cb[i]));
            }
        }
        return;
    }
    const __nv_bfloat16* p = projected + row * code_size;
    const bool vec8 = (code_size & 7u) == 0u && dsp_aligned16(p) && dsp_aligned16(out);
    float ss = 0.0f;
    if (vec8) {
        const uint4* pv = reinterpret_cast<const uint4*>(p);
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            const uint4 w = pv[v];
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) {
                const float f = __bfloat162float(pb[u]);
                ss += f * f;
            }
        }
    } else {
        for (unsigned int i = threadIdx.x; i < code_size; i += blockDim.x) {
            const float f = __bfloat162float(p[i]);
            ss += f * f;
        }
    }
    const float norm = sqrtf(dsp_block_sum(ss, red));
    const float denom = eps < 1e-9f ? fmaxf(norm, eps) : (norm + eps);
    const float scale = sqrt_c / denom;
    if (vec8) {
        const uint4* pv = reinterpret_cast<const uint4*>(p);
        uint4* ov = reinterpret_cast<uint4*>(out);
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            uint4 w = pv[v];
            __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&w);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) b[u] = __float2bfloat16(__bfloat162float(b[u]) * scale);
            ov[v] = w;
        }
    } else {
        for (unsigned int i = threadIdx.x; i < code_size; i += blockDim.x) {
            out[i] = __float2bfloat16(sqrt_c * __bfloat162float(p[i]) / denom);
        }
    }
}

// Grid (rows), block DSP_THREADS. `packed` rows are [q | s | v], R each.
// Index directly from `packed` in 64-bit elements (avoiding `pred + rank` pointer
// re-derivation, which triggers a CUDA 13.0.1 sm_121a ptxas ULEA high-32 drop).
extern "C" __global__ void dspine_bridge_message(
    const __nv_bfloat16* __restrict__ packed,
    const __nv_bfloat16* __restrict__ gate_bias,
    __nv_bfloat16* __restrict__ message,
    unsigned int gamma,
    unsigned int rank
) {
    const unsigned long long row = blockIdx.x;
    const unsigned long long r64 = rank;
    __nv_bfloat16* out = message + row * r64;
    const unsigned int nvec = rank >> 3;
    if (row % gamma == 0) {
        if ((rank & 7u) == 0u && dsp_aligned16(out)) {
            uint4* ov = reinterpret_cast<uint4*>(out);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) ov[v] = z;
        } else {
            for (unsigned int i = threadIdx.x; i < rank; i += blockDim.x) out[i] = __float2bfloat16(0.0f);
        }
        return;
    }
    const unsigned long long q_base = row * 3ull * r64;
    const unsigned long long s_base = (row - 1ull) * 3ull * r64 + r64;
    const unsigned long long v_base = (row - 1ull) * 3ull * r64 + 2ull * r64;
    if ((rank & 7u) == 0u && dsp_aligned16(packed) && dsp_aligned16(gate_bias) && dsp_aligned16(out)) {
        const uint4* pv = reinterpret_cast<const uint4*>(packed);
        const uint4* bv = reinterpret_cast<const uint4*>(gate_bias);
        uint4* ov = reinterpret_cast<uint4*>(out);
        const unsigned long long qv_off = q_base >> 3;
        const unsigned long long sv_off = s_base >> 3;
        const unsigned long long vv_off = v_base >> 3;
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            const uint4 qw = pv[qv_off + v];
            const uint4 sw = pv[sv_off + v];
            const uint4 vw = pv[vv_off + v];
            const uint4 bw = bv[v];
            uint4 ow;
            const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qw);
            const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sw);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
            const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&bw);
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) {
                const float z = __bfloat162float(qb[u]) + __bfloat162float(sb[u]) + __bfloat162float(bb[u]);
                ob[u] = __float2bfloat16((1.0f / (1.0f + expf(-z))) * __bfloat162float(vb[u]));
            }
            ov[v] = ow;
        }
    } else {
        for (unsigned int i = threadIdx.x; i < rank; i += blockDim.x) {
            const float z = __bfloat162float(packed[q_base + i]) + __bfloat162float(packed[s_base + i])
                + __bfloat162float(gate_bias[i]);
            const float gate = 1.0f / (1.0f + expf(-z));
            out[i] = __float2bfloat16(gate * __bfloat162float(packed[v_base + i]));
        }
    }
}

// Grid (rows), block DSP_THREADS. In place on `x`; `stash` (nullable)
// receives the pre-write rows (the serial table's raw state).
extern "C" __global__ void dspine_bridge_write(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rms,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ stash,
    unsigned int gamma,
    unsigned int hidden
) {
    const unsigned long long row = blockIdx.x;
    __nv_bfloat16* xr = x + row * hidden;
    const __nv_bfloat16* dr = delta + row * hidden;
    __nv_bfloat16* str = stash ? (stash + row * hidden) : nullptr;
    const bool vec8 = (hidden & 7u) == 0u && dsp_aligned16(xr) && dsp_aligned16(dr)
        && (!str || dsp_aligned16(str));
    const unsigned int nvec = hidden >> 3;
    const bool anchor = (row % gamma == 0);
    if (vec8) {
        uint4* xv = reinterpret_cast<uint4*>(xr);
        uint4* stv = str ? reinterpret_cast<uint4*>(str) : nullptr;
        if (anchor) {
            if (stv) {
                for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) stv[v] = xv[v];
            }
            return;
        }
        const float r = rms[row];
        const uint4* dv = reinterpret_cast<const uint4*>(dr);
        for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
            uint4 xw = xv[v];
            if (stv) stv[v] = xw;
            const uint4 dw = dv[v];
            __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xw);
            const __nv_bfloat16* db = reinterpret_cast<const __nv_bfloat16*>(&dw);
#pragma unroll
            for (unsigned int u = 0; u < 8u; u++) {
                xb[u] = __float2bfloat16(__bfloat162float(xb[u]) + r * __bfloat162float(db[u]));
            }
            xv[v] = xw;
        }
    } else {
        if (str) {
            for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) str[i] = xr[i];
        }
        if (anchor) return;
        const float r = rms[row];
        for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float t = r * __bfloat162float(dr[i]);
            xr[i] = __float2bfloat16(__bfloat162float(xr[i]) + t);
        }
    }
}

// dst = bf16(src * (col ? col[i % cols] : scalar)) over `n` elements: the
// serial tables' load-time operands. Grid-stride, any launch shape.
extern "C" __global__ void dspine_scale(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    unsigned long long n,
    unsigned int cols,
    float scalar,
    const __nv_bfloat16* __restrict__ col
) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float s = col ? __bfloat162float(col[i % cols]) : scalar;
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * s);
    }
}

__device__ __constant__ float DSP_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float dsp_e4m3(unsigned char b) {
    const unsigned int sign = (b >> 7) & 1u, exp = (b >> 3) & 0xFu, man = b & 0x7u;
    float v;
    if (exp == 0u) v = (float)man * 0.001953125f;
    else if (exp == 15u && man == 7u) v = 0.0f;
    else v = (1.0f + (float)man * 0.125f) * exp2f((float)((int)exp - 7));
    return sign ? -v : v;
}

// Head row `id`, element `i`: BF16 when `head_bf16`, else NVFP4 (row-major
// packed E2M1, E4M3 scales per 16, per-row or per-tensor global multiplier).
struct DspHead {
    const __nv_bfloat16* bf16;
    const unsigned char* packed;
    const unsigned char* scales;
    const float* scale2_rows;
    float scale2;
    unsigned int hidden;
    __device__ __forceinline__ float at(unsigned int id, unsigned int i) const {
        if (bf16) return __bfloat162float(bf16[(unsigned long long)id * hidden + i]);
        const unsigned long long r = id;
        const unsigned char byte = packed[r * (hidden / 2) + (i >> 1)];
        const unsigned int nib = (i & 1u) ? (byte >> 4) : (byte & 0xFu);
        const float g = scale2_rows ? scale2_rows[id] : scale2;
        return DSP_E2M1[nib] * (dsp_e4m3(scales[r * (hidden / 16) + i / 16]) * g);
    }
};

// The 16 candidate ids of `lists` row `row` (`dflash2_selector_topk`
// layout: f32 values [rows, 16], then u32 ids [rows, 16]) sorted ascending —
// the reference orders a row's candidates by id, so a score tie goes to the
// lower id. Thread-0 insertion sort; caller syncs.
__device__ __forceinline__ void dsp_sorted_ids(
    const float* lists, unsigned int rows, unsigned int row, unsigned int* out
) {
    if (threadIdx.x != 0) return;
    const unsigned int* ids = reinterpret_cast<const unsigned int*>(lists + rows * DSP_K) + row * DSP_K;
    for (int k = 0; k < DSP_K; k++) {
        const unsigned int v = ids[k];
        int j = k;
        while (j > 0 && out[j - 1] > v) {
            out[j] = out[j - 1];
            j--;
        }
        out[j] = v;
    }
}

// Grid (rows), block DSP_TAIL_THREADS (16 warps). Row t > 0 of each block
// writes its 16 ascending candidates to `cand` and, for every sender slot j,
// the best candidate slot to `idx` ([rows, 16] u32 each). Rows 1..=ban of
// block b (`ban_depth[b * ban_stride]`) never pick end0..end3 (a null
// ban_depth bans nothing).
extern "C" __global__ void dspine_serial_table(
    const float* __restrict__ lists,
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ rms,
    const __nv_bfloat16* __restrict__ packed,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ tg,
    const __nv_bfloat16* __restrict__ tsv,
    const unsigned int* __restrict__ anchors,
    unsigned int anchor_stride,
    const unsigned int* __restrict__ ban_depth,
    unsigned int ban_stride,
    const __nv_bfloat16* __restrict__ head_bf16,
    const unsigned char* __restrict__ head_packed,
    const unsigned char* __restrict__ head_scales,
    const float* __restrict__ head_scale2_rows,
    float head_scale2,
    unsigned int hidden,
    unsigned int* __restrict__ cand,
    unsigned int* __restrict__ idx,
    unsigned int rows,
    unsigned int gamma,
    unsigned int rank,
    unsigned int vocab,
    unsigned int end0,
    unsigned int end1,
    unsigned int end2,
    unsigned int end3
) {
    __shared__ unsigned int s_cand[DSP_K];
    __shared__ unsigned int s_send[DSP_K];
    __shared__ float s_base[DSP_K];
    __shared__ float s_score[DSP_K][DSP_K];
    __shared__ __nv_bfloat16 s_tg[DSP_K * DSP_MAX_RANK];

    const unsigned int row = blockIdx.x;
    const unsigned int t = row % gamma;
    if (t == 0 || rank > DSP_MAX_RANK || blockDim.x != DSP_TAIL_THREADS) return;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const DspHead head{head_bf16, head_packed, head_scales, head_scale2_rows, head_scale2, hidden};

    dsp_sorted_ids(lists, rows, row, s_cand);
    if (t > 1) {
        dsp_sorted_ids(lists, rows, row - 1, s_send);
    } else if (threadIdx.x < DSP_K) {
        s_send[threadIdx.x] = anchors[(row / gamma) * anchor_stride];
    }
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < DSP_K * rank; i += blockDim.x) {
        unsigned int id = s_cand[i / rank];
        s_tg[i] = tg[(unsigned long long)(id < vocab ? id : 0) * rank + i % rank];
    }

    // base_k = <raw * norm_w, head[cand_k]>: warp k.
    {
        unsigned int id = s_cand[warp];
        if (id >= vocab) id = 0;
        const __nv_bfloat16* xr = raw + (unsigned long long)row * hidden;
        float acc = 0.0f;
        for (unsigned int i = lane; i < hidden; i += 32) {
            const float a = __bfloat162float(xr[i]) * __bfloat162float(norm_w[i]);
            acc += a * head.at(id, i);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) s_base[warp] = acc;
    }
    __syncthreads();

    // Sender slot j = warp: m = sigmoid(q + TSV_g[s] + b) * TSV_v[s] on the
    // lanes' rank slice, then s_jk = <m, TG[cand_k]>.
    {
        unsigned int s = s_send[warp];
        if (s >= vocab) s = 0;
        const __nv_bfloat16* q = packed + (unsigned long long)row * 3 * rank;
        const __nv_bfloat16* ts = tsv + (unsigned long long)s * 2 * rank;
        float m[DSP_MAX_RANK / 32];
#pragma unroll
        for (int u = 0; u < DSP_MAX_RANK / 32; u++) {
            const unsigned int r = lane + 32 * u;
            m[u] = 0.0f;
            if (r < rank) {
                const float z = __bfloat162float(q[r]) + __bfloat162float(ts[r]) + __bfloat162float(gate_bias[r]);
                m[u] = (1.0f / (1.0f + expf(-z))) * __bfloat162float(ts[rank + r]);
            }
        }
        const float rr = rms[row];
        const unsigned int banned_to = ban_depth ? ban_depth[(row / gamma) * ban_stride] : 0u;
        for (unsigned int k = 0; k < DSP_K; k++) {
            float dot = 0.0f;
#pragma unroll
            for (int u = 0; u < DSP_MAX_RANK / 32; u++) {
                const unsigned int r = lane + 32 * u;
                if (r < rank) dot += m[u] * __bfloat162float(s_tg[k * rank + r]);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) {
                const unsigned int c = s_cand[k];
                const bool banned = t <= banned_to && (c == end0 || c == end1 || c == end2 || c == end3);
                s_score[warp][k] = c < vocab && !banned ? s_base[k] + rr * dot : -INFINITY;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < DSP_K) {
        const unsigned int j = threadIdx.x;
        unsigned int best = 0;
        float bv = -INFINITY;
        for (unsigned int k = 0; k < DSP_K; k++) {
            const float v = s_score[j][k];
            if (v > bv) {
                bv = v;
                best = k;
            }
        }
        cand[row * DSP_K + j] = s_cand[j] < vocab ? s_cand[j] : 0u;
        idx[row * DSP_K + j] = best;
    }
}

// Grid (blocks), block 32. Block b's drafts: row 0 takes its top-1 (unused by
// the scheduler), then j = idx[1][0] and j = idx[t][j] down the rows.
extern "C" __global__ void dspine_serial_walk(
    const float* __restrict__ lists,
    const unsigned int* __restrict__ cand,
    const unsigned int* __restrict__ idx,
    unsigned int* __restrict__ out_tokens,
    unsigned int rows,
    unsigned int gamma
) {
    if (threadIdx.x != 0) return;
    const unsigned int r0 = blockIdx.x * gamma;
    const unsigned int* ids = reinterpret_cast<const unsigned int*>(lists + rows * DSP_K);
    out_tokens[r0] = ids[r0 * DSP_K];
    unsigned int j = 0;
    for (unsigned int t = 1; t < gamma; t++) {
        j = idx[(r0 + t) * DSP_K + j];
        out_tokens[r0 + t] = cand[(r0 + t) * DSP_K + j];
    }
}

#define DSP_MAX_HIDDEN 6144
#define DSP_MAX_MERGE_RANKS 8

// Grid (rows), block 32. Merge `ranks` per-rank top-16 candidate lists from
// `TopkSelect::lists` (each rank `rank_stride` bytes apart, containing `B`
// contiguous blocks of `[gamma, 16] f32 vals + [gamma, 16] u32 ids`) into a
// single `[rows, 16] f32 vals + [rows, 16] u32 ids` layout (`sc.lists`), in
// exact total order (val descending, id ascending).
extern "C" __global__ void dspine_merge_topk_lists(
    const unsigned char* __restrict__ rank_lists_base,
    unsigned long long rank_stride,
    unsigned int ranks,
    unsigned int rows,
    unsigned int gamma,
    float* __restrict__ out_lists
) {
    __shared__ float s_vals[DSP_MAX_MERGE_RANKS * DSP_K];
    __shared__ unsigned int s_ids[DSP_MAX_MERGE_RANKS * DSP_K];

    const unsigned int row = blockIdx.x;
    if (row >= rows || ranks == 0u || ranks > DSP_MAX_MERGE_RANKS) return;
    const unsigned int lane = threadIdx.x;
    const unsigned int seq = row / gamma;
    const unsigned int t = row % gamma;
    const unsigned long long seq_bytes = (unsigned long long)gamma * DSP_K * 8ull;
    const unsigned int n = ranks * DSP_K;

    for (unsigned int idx = lane; idx < n; idx += 32u) {
        const unsigned int rk = idx / DSP_K;
        const unsigned int k = idx % DSP_K;
        const float* blk = reinterpret_cast<const float*>(
            rank_lists_base + (unsigned long long)rk * rank_stride + (unsigned long long)seq * seq_bytes
        );
        const unsigned int* blk_ids = reinterpret_cast<const unsigned int*>(blk + gamma * DSP_K);
        s_vals[idx] = blk[t * DSP_K + k];
        s_ids[idx] = blk_ids[t * DSP_K + k];
    }
    __syncwarp();

    float* out_vals = out_lists + (unsigned long long)row * DSP_K;
    unsigned int* out_ids = reinterpret_cast<unsigned int*>(out_lists + (unsigned long long)rows * DSP_K)
        + (unsigned long long)row * DSP_K;

    for (unsigned int idx = lane; idx < n; idx += 32u) {
        const float v = s_vals[idx];
        const unsigned int id = s_ids[idx];
        unsigned int pos = 0u;
        for (unsigned int j = 0u; j < n; j++) {
            if (j == idx) continue;
            const float ov = s_vals[j];
            const unsigned int oid = s_ids[j];
            const bool better = (ov > v) || (ov == v && (oid < id || (oid == id && j < idx)));
            if (better) pos++;
        }
        if (pos < DSP_K) {
            out_vals[pos] = v;
            out_ids[pos] = id;
        }
    }
}

// Insertion-sort row `row`'s 16 (id, val) pairs by ascending id.
__device__ __forceinline__ void dsp_sorted_pairs(
    const float* lists, unsigned int rows, unsigned int row, unsigned int* out_id, float* out_val
) {
    if (threadIdx.x != 0) return;
    const float* vals = lists + (unsigned long long)row * DSP_K;
    const unsigned int* ids = reinterpret_cast<const unsigned int*>(lists + (unsigned long long)rows * DSP_K)
        + (unsigned long long)row * DSP_K;
    for (int k = 0; k < DSP_K; k++) {
        const unsigned int v = ids[k];
        const float lv = vals[k];
        int j = k;
        while (j > 0 && out_id[j - 1] > v) {
            out_id[j] = out_id[j - 1];
            out_val[j] = out_val[j - 1];
            j--;
        }
        out_id[j] = v;
        out_val[j] = lv;
    }
}

// Fast vectorized serial table (`uint4` head loads + cached `raw * norm_w`),
// honoring grammar-masked `-INF` logits and optionally writing per-(row, sender)
// log-max-softmax confidences into `conf_table` (`[rows, 16]` f32, nullable).
extern "C" __global__ void dspine_serial_table_conf(
    const float* __restrict__ lists,
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ rms,
    const __nv_bfloat16* __restrict__ packed,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ tg,
    const __nv_bfloat16* __restrict__ tsv,
    const unsigned int* __restrict__ anchors,
    unsigned int anchor_stride,
    const unsigned int* __restrict__ ban_depth,
    unsigned int ban_stride,
    const __nv_bfloat16* __restrict__ head_bf16,
    const unsigned char* __restrict__ head_packed,
    const unsigned char* __restrict__ head_scales,
    const float* __restrict__ head_scale2_rows,
    float head_scale2,
    unsigned int hidden,
    unsigned int* __restrict__ cand,
    unsigned int* __restrict__ idx,
    float* __restrict__ conf_table,
    unsigned int rows,
    unsigned int gamma,
    unsigned int rank,
    unsigned int vocab,
    unsigned int end0,
    unsigned int end1,
    unsigned int end2,
    unsigned int end3,
    float beta
) {
    __shared__ unsigned int s_cand[DSP_K];
    __shared__ float s_val[DSP_K];
    __shared__ unsigned int s_send[DSP_K];
    __shared__ float s_base[DSP_K];
    __shared__ float s_score[DSP_K][DSP_K];
    __shared__ __align__(16) __nv_bfloat16 s_tg[DSP_K * DSP_MAX_RANK];
    __shared__ __align__(16) float s_xnorm[DSP_MAX_HIDDEN];

    const unsigned int row = blockIdx.x;
    const unsigned int t = row % gamma;
    if (t == 0 || rank > DSP_MAX_RANK || blockDim.x != DSP_TAIL_THREADS) return;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const DspHead head{head_bf16, head_packed, head_scales, head_scale2_rows, head_scale2, hidden};

    dsp_sorted_pairs(lists, rows, row, s_cand, s_val);
    if (t > 1) {
        dsp_sorted_ids(lists, rows, row - 1, s_send);
    } else if (threadIdx.x == 0) {
        s_send[0] = anchors[(row / gamma) * anchor_stride];
    }
    const __nv_bfloat16* xr = raw + (unsigned long long)row * hidden;
    if (hidden <= DSP_MAX_HIDDEN) {
        if ((hidden & 7u) == 0u && dsp_aligned16(xr) && dsp_aligned16(norm_w)) {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            const uint4* nv = reinterpret_cast<const uint4*>(norm_w);
            const unsigned int nvec = hidden >> 3;
            for (unsigned int v = threadIdx.x; v < nvec; v += blockDim.x) {
                const uint4 xw = xv[v], nw = nv[v];
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
                const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(&nw);
                const unsigned int bi = v << 3;
#pragma unroll
                for (unsigned int u = 0; u < 8u; u++) {
                    s_xnorm[bi + u] = __bfloat162float(xb[u]) * __bfloat162float(nb[u]);
                }
            }
        } else {
            for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) {
                s_xnorm[i] = __bfloat162float(xr[i]) * __bfloat162float(norm_w[i]);
            }
        }
    }
    __syncthreads();
    if ((rank & 7u) == 0u && dsp_aligned16(tg)) {
        const unsigned int rvec = rank >> 3;
        const unsigned int tot_vec = DSP_K * rvec;
        uint4* stg_v = reinterpret_cast<uint4*>(s_tg);
        for (unsigned int v = threadIdx.x; v < tot_vec; v += blockDim.x) {
            const unsigned int k = v / rvec;
            const unsigned int rv = v % rvec;
            const unsigned int id = s_cand[k];
            const uint4* src = reinterpret_cast<const uint4*>(
                tg + (unsigned long long)(id < vocab ? id : 0u) * rank
            );
            stg_v[v] = src[rv];
        }
    } else {
        for (unsigned int i = threadIdx.x; i < DSP_K * rank; i += blockDim.x) {
            unsigned int id = s_cand[i / rank];
            s_tg[i] = tg[(unsigned long long)(id < vocab ? id : 0) * rank + i % rank];
        }
    }

    // base_k = <raw * norm_w, head[cand_k]>: warp k, vectorized when BF16.
    {
        unsigned int id = s_cand[warp];
        if (id >= vocab) id = 0;
        float acc = 0.0f;
        if (head_bf16 && hidden <= DSP_MAX_HIDDEN && (hidden & 7u) == 0u && dsp_aligned16(head_bf16)) {
            const uint4* hrow = reinterpret_cast<const uint4*>(
                head_bf16 + (unsigned long long)id * hidden
            );
            const unsigned int nvec = hidden >> 3;
            for (unsigned int v = lane; v < nvec; v += 32u) {
                const uint4 w = hrow[v];
                const __nv_bfloat16* hb = reinterpret_cast<const __nv_bfloat16*>(&w);
                const unsigned int base_i = v << 3;
#pragma unroll
                for (unsigned int u = 0; u < 8u; u++) {
                    acc += s_xnorm[base_i + u] * __bfloat162float(hb[u]);
                }
            }
        } else if (hidden <= DSP_MAX_HIDDEN) {
            for (unsigned int i = lane; i < hidden; i += 32u) {
                acc += s_xnorm[i] * head.at(id, i);
            }
        } else {
            for (unsigned int i = lane; i < hidden; i += 32u) {
                const float a = __bfloat162float(xr[i]) * __bfloat162float(norm_w[i]);
                acc += a * head.at(id, i);
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) s_base[warp] = acc;
    }
    __syncthreads();

    // Sender slot j = warp: m = sigmoid(q + TSV_g[s] + b) * TSV_v[s], score = base + (rms * beta) * <m, TG[k]>.
    // At t == 1 only sender slot 0 (the anchor) is walked.
    if (t > 1 || warp == 0) {
        unsigned int s = s_send[warp];
        if (s >= vocab) s = 0;
        const __nv_bfloat16* q = packed + (unsigned long long)row * 3 * rank;
        const __nv_bfloat16* ts = tsv + (unsigned long long)s * 2 * rank;
        float m[DSP_MAX_RANK / 32];
#pragma unroll
        for (int u = 0; u < DSP_MAX_RANK / 32; u++) {
            const unsigned int r = lane + 32 * u;
            m[u] = 0.0f;
            if (r < rank) {
                const float z = __bfloat162float(q[r]) + __bfloat162float(ts[r]) + __bfloat162float(gate_bias[r]);
                m[u] = (1.0f / (1.0f + expf(-z))) * __bfloat162float(ts[rank + r]);
            }
        }
        const float rr_beta = rms[row] * beta;
        const unsigned int banned_to = ban_depth ? ban_depth[(row / gamma) * ban_stride] : 0u;
        for (unsigned int k = 0; k < DSP_K; k++) {
            float dot = 0.0f;
#pragma unroll
            for (int u = 0; u < DSP_MAX_RANK / 32; u++) {
                const unsigned int r = lane + 32 * u;
                if (r < rank) dot += m[u] * __bfloat162float(s_tg[k * rank + r]);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) {
                const unsigned int c = s_cand[k];
                const bool banned = t <= banned_to && (c == end0 || c == end1 || c == end2 || c == end3);
                const bool masked = !isfinite(s_val[k]);
                s_score[warp][k] = (c < vocab && !banned && !masked) ? (s_base[k] + rr_beta * dot) : -INFINITY;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < DSP_K) {
        const unsigned int j = threadIdx.x;
        cand[row * DSP_K + j] = s_cand[j] < vocab ? s_cand[j] : 0u;
        if (t > 1 || j == 0) {
            unsigned int best = 0;
            float bv = -INFINITY;
            for (unsigned int k = 0; k < DSP_K; k++) {
                const float v = s_score[j][k];
                if (v > bv) {
                    bv = v;
                    best = k;
                }
            }
            idx[row * DSP_K + j] = best;
            if (conf_table) {
                if (!isfinite(bv)) {
                    conf_table[row * DSP_K + j] = NAN;
                } else {
                    const float rr = rms[row];
                    const float inv_r = rr > 0.0f ? (1.0f / rr) : 1.0f;
                    float sum_exp = 0.0f;
                    for (unsigned int k = 0; k < DSP_K; k++) {
                        const float v = s_score[j][k];
                        if (isfinite(v)) sum_exp += expf((v - bv) * inv_r);
                    }
                    conf_table[row * DSP_K + j] = sum_exp > 0.0f ? -logf(sum_exp) : NAN;
                }
            }
        }
    }
}

// Grid (blocks), block 32. Walks block b and writes `[gamma u32 tokens | gamma f32 confs]`
// to `out_tokens + b * 2 * gamma` (matching `draft_conf::record_bytes`).
extern "C" __global__ void dspine_serial_walk_conf(
    const float* __restrict__ lists,
    const unsigned int* __restrict__ cand,
    const unsigned int* __restrict__ idx,
    const float* __restrict__ conf_table,
    unsigned int* __restrict__ out_tokens,
    unsigned int rows,
    unsigned int gamma
) {
    if (threadIdx.x != 0) return;
    const unsigned int b = blockIdx.x;
    const unsigned int r0 = b * gamma;
    const unsigned int* ids = reinterpret_cast<const unsigned int*>(lists + (unsigned long long)rows * DSP_K);
    unsigned int* tok_out = out_tokens + (unsigned long long)b * (2u * gamma);
    float* conf_out = reinterpret_cast<float*>(tok_out + gamma);
    tok_out[0] = ids[r0 * DSP_K];
    conf_out[0] = 0.0f;
    unsigned int j = 0;
    for (unsigned int t = 1; t < gamma; t++) {
        const unsigned int next_j = idx[(r0 + t) * DSP_K + j];
        tok_out[t] = cand[(r0 + t) * DSP_K + next_j];
        conf_out[t] = conf_table[(r0 + t) * DSP_K + j];
        j = next_j;
    }
}
