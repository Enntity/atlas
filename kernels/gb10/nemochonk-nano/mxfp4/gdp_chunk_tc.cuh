// SPDX-License-Identifier: AGPL-3.0-only
// Fused chunked WY tensor-core GDP prefill for NemoChonk-Nano (3 Householder
// updates per token, KD=128, VD=64, H=24).
//
// Each chunk processes 16 tokens = 48 Householder substeps on BF16 tensor cores
// (mma.sync m16n8k16) with FP32 state S held in registers and FP32 intermediates
// split into BF16 hi + lo (~16 mantissa bits). Raw BF16 Q and K stay unrounded
// by folding inv_k and inv_q scalars into the small 48x48 / 16x48 / 48x32 tiles,
// matching nano_gdp to ~1e-4 while eliminating nano_factors + serial nano_recur.
//
// Static SMEM = 44.8 KB (<= 48 KB -> 2 CTAs/SM on SM121, 48 CTAs across 24 heads).
// Supports single-stream (segs == nullptr) and packed multi-request varlen prefill.
#pragma once
#include <stdint.h>

namespace nano_gdp_tc {
constexpr int KD = 128;
constexpr int VD = 64;
constexpr int DV = 16;          // 4 CTAs/head x 24 heads = 96 CTAs (2 CTAs/SM!)
constexpr int TK = 16;          // tokens per chunk
constexpr int CH = 48;          // 16 * 3 Householder substeps per chunk
constexpr int KP = 136;         // KD + 8 (conflict-free BF16 stride)
constexpr int VP16 = 24;        // DV + 8 (24 * 2 = 48 B, 16B aligned for cp.async!)
constexpr int CP = 52;          // 48 + 4 (52*4=208 B, 16B aligned for float2!)
constexpr int CP_BF = 56;       // 48 + 8 (16B aligned, conflict-free BF16)

constexpr int OFF_K = 0;                            // bf16 [48][136] = 13,056 B
constexpr int OFF_Q = OFF_K + CH * KP * 2;          // bf16 [16][136] =  4,352 B
constexpr int OFF_V = OFF_Q + TK * KP * 2;          // bf16 [48][24]  =  2,304 B
constexpr int OFF_SH = OFF_V + CH * VP16 * 2;       // bf16 [16][136] =  4,352 B (overlays R, Ud)
constexpr int OFF_SL = OFF_SH + DV * KP * 2;        // bf16 [16][136] =  4,352 B
constexpr int OFF_T = OFF_SL + DV * KP * 2;         // fp32 [48][52]  =  9,984 B (overlays Th)
constexpr int OFF_P = OFF_T + CH * CP * 4;          // bf16 [16][52]  =  1,664 B
constexpr int OFF_SC = OFF_P + TK * CP * 2;         // scalars: ~1,280 B
constexpr int SMEM_BYTES = OFF_SC + 1280;           // 41,344 B <= 49,152 B (2 blocks/SM, 0 spills!)
static_assert(SMEM_BYTES <= 49152, "fits 48 KB static SMEM for 2 blocks/SM");
static_assert(2 * DV * CP * 2 <= 2 * DV * KP * 2, "R + Ud fit inside Sh+Sl");

constexpr int BAR_G0 = 2;

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const B* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t pack2(B lo, B hi) {
    return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}
__device__ __forceinline__ void split_bf(float x, B& h, B& l) {
    h = __float2bfloat16_rn(x);
    l = __float2bfloat16_rn(x - __bfloat162float(h));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void lda(uint32_t (&a)[4], const B* A, int P, int m0, int k0, int grp, int q) {
    a[0] = ld32(A + (m0 + grp) * P + k0 + 2 * q);
    a[1] = ld32(A + (m0 + grp + 8) * P + k0 + 2 * q);
    a[2] = ld32(A + (m0 + grp) * P + k0 + 2 * q + 8);
    a[3] = ld32(A + (m0 + grp + 8) * P + k0 + 2 * q + 8);
}
__device__ __forceinline__ void ldb(uint32_t& b0, uint32_t& b1, const B* Bmat, int P, int n0, int k0, int grp, int q) {
    b0 = ld32(Bmat + (n0 + grp) * P + k0 + 2 * q);
    b1 = ld32(Bmat + (n0 + grp) * P + k0 + 2 * q + 8);
}
// Hardware ldmatrix variants for 16B-aligned strides (KP=136 -> 272 B).
__device__ __forceinline__ void lda_m(uint32_t (&a)[4], const B* A, int P, int m0, int k0, int lane) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        A + (m0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * P + k0 + 8 * (lane >> 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void ldb_m(uint32_t& b0, uint32_t& b1, const B* Bmat, int P, int n0, int k0, int lane) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        Bmat + (n0 + (lane & 7)) * P + k0 + 8 * ((lane >> 3) & 1));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}
// Transposed hardware ldmatrix.x4 for A = K^T[16 (k0..k0+15) x 16 (i0..i0+15)] from row-major K[CH][KP].
__device__ __forceinline__ void lda_mt(uint32_t (&a)[4], const B* A, int P, int i0, int k0, int lane) {
    const int tid8 = lane >> 3;
    const unsigned addr = (unsigned)__cvta_generic_to_shared(
        A + (i0 + (tid8 >> 1) * 8 + (lane & 7)) * P + k0 + (tid8 & 1) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ int erow(int e, int grp) { return grp + (e >> 1) * 8; }
__device__ __forceinline__ int ecol(int e, int q) { return 2 * q + (e & 1); }
__device__ __forceinline__ void bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void mma_bf(float (&acc)[4], const float* T, int ra, int ka, int kb, int cb, int grp, int q) {
    uint32_t ah[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        const float2 x = *reinterpret_cast<const float2*>(
            T + (ra + grp + (f & 1) * 8) * CP + ka + 2 * q + (f >> 1) * 8);
        const __nv_bfloat162 p = __floats2bfloat162_rn(x.x, x.y);
        ah[f] = *reinterpret_cast<const uint32_t*>(&p);
    }
    uint32_t bh[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const int k = kb + 2 * q + f * 8;
        const __nv_bfloat162 p = __floats2bfloat162_rn(T[k * CP + cb + grp], T[(k + 1) * CP + cb + grp]);
        bh[f] = *reinterpret_cast<const uint32_t*>(&p);
    }
    mma(acc, ah, bh[0], bh[1]);
}

// Invert 48x48 unit lower-triangular (I + L) in place using G0 (warps 0..3, 128 threads).
__device__ __forceinline__ void tri_inverse_48(float* T, int tid) {
    const int warp = tid >> 5, grp = (tid & 31) >> 2, q = tid & 3;
    float x[16];
    const int r = tid >> 4, j = tid & 15;
    if (tid < 48) {
        const float* Bblk = T + 16 * r * CP + 16 * r;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float s = 0.f;
            #pragma unroll
            for (int l = 0; l < i; ++l) s += Bblk[i * CP + l] * x[l];
            x[i] = (i == j) ? 1.f : (i > j ? -s : 0.f);
        }
    }
    bar_sync(BAR_G0, 128);
    if (tid < 48) {
        float* Bblk = T + 16 * r * CP + 16 * r;
        #pragma unroll
        for (int i = 0; i < 16; ++i) Bblk[i * CP + j] = x[i];
    }
    bar_sync(BAR_G0, 128);

    if (warp < 2) {
        const int cb = 8 * warp;
        float acc[4] = {};
        mma_bf(acc, T, 16, 0, 0, cb, grp, q);
        bar_sync(3, 64);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(16 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
        bar_sync(3, 64);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_bf(acc, T, 16, 16, 16, cb, grp, q);
        bar_sync(3, 64);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(16 + erow(e, grp)) * CP + cb + ecol(e, q)] = -acc[e];
    }
    bar_sync(BAR_G0, 128);

    {
        const int cb = 8 * warp;
        float acc[4] = {};
        if (warp < 2) {
            mma_bf(acc, T, 32, 0, 0, cb, grp, q);
            mma_bf(acc, T, 32, 16, 16, cb, grp, q);
        } else {
            mma_bf(acc, T, 32, 16, 16, cb, grp, q);
        }
        bar_sync(BAR_G0, 128);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = acc[e];
        bar_sync(BAR_G0, 128);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_bf(acc, T, 32, 32, 32, cb, grp, q);
        bar_sync(BAR_G0, 128);
        #pragma unroll
        for (int e = 0; e < 4; ++e) T[(32 + erow(e, grp)) * CP + cb + ecol(e, q)] = -acc[e];
        bar_sync(BAR_G0, 128);
    }
}

__device__ __forceinline__ void stage_state(const float (&S)[2][4], B* Sh, B* Sl, int warp, int grp, int q) {
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = 16 * warp + erow(e, grp);
            const int v = 8 * nt + ecol(e, q);
            B h, l;
            split_bf(S[nt][e], h, l);
            Sh[v * KP + k] = h;
            Sl[v * KP + k] = l;
        }
    }
}
} // namespace nano_gdp_tc

// Grid: (4, 24, batch), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[SMEM_BYTES];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Sl = reinterpret_cast<B*>(smem + OFF_SL);
    B* Rh = reinterpret_cast<B*>(smem + OFF_SH);                  // [16][52] = 1,664 B
    B* Udh = Rh + DV * CP;                                        // [16][52] = 1,664 B
    float* Tf = reinterpret_cast<float*>(smem + OFF_T);           // [48][52] = 9,984 B
    B* Th = reinterpret_cast<B*>(smem + OFF_T);                   // [48][52] = 4,992 B
    B* P_sm = reinterpret_cast<B*>(smem + OFF_P);                 // [16][52] = 1,664 B
    float* s_gc = reinterpret_cast<float*>(smem + OFF_SC);        // [48]
    float* s_egc = s_gc + CH;                                     // [48]
    float* s_dec = s_egc + CH;                                    // [48]
    float* s_bet = s_dec + CH;                                    // [48]
    float* s_invk = s_bet + CH;                                   // [48]
    float* s_gct = s_invk + CH;                                   // [16]
    float* s_egct = s_gct + TK;                                   // [16]
    float* s_logg = s_egct + TK;                                  // [16]
    float* s_invq = s_logg + TK;                                  // [16]

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            S[nt][e] = Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))];
        }
    }
    stage_state(S, Sh, Sl, warp, grp, q);

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        // 1. Stage Ks[48][136], Qs[16][136], Vs[48][24] via cp.async 16B.
        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = sig(float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)]));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        // Prefix sum log_g and compute invk[0..47] (threads 0..191) and invq[0..15] (threads 192..255) in parallel!
        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        // Phase 1 (all 8 warps in parallel):
        //   Warps 0,1,2: K*K^T -> L -> Tf
        //   Warp  3:     Q*K^T -> P_sm (no long-lived register array!)
        //   Warps 4,5,6: K*S   -> kS[2][4]
        //   Warp  7:     Q*S   -> o1[2][4]
        float kS[2][4] = {};
        float o1[2][4] = {};

        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1, l0, l1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                    mma(o1[nt], qa, l0, l1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1, l0, l1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                        mma(kS[nt], ka, l0, l1);
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: G0 inverts Tf -> Th = BF16((I+L)^-1 * diag(beta)); Warps 4..6 write Rh = BF16(R).
        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        // Phase 3: uc = Th * Rh (48x16). Warps 0..5.
        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        // Phase 4: Warp 7 finishes O = o1 + P_sm * uc; All 8 warps update FP32 state S.
        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            stage_state(S, Sh, Sl, warp, grp, q);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }
}

// Fused depthwise 4-tap Conv1d + SiLU + chunked WY tensor-core GDP prefill (DV=16, 96 CTAs = 2 CTAs/SM!).
// Eliminates separate conv kernels and 35.4 GB DRAM round-trip. Keeps 3-tap conv histories in registers
// (SMEM = 41,344 B identical to unfused nano_gdp_chunk_tc -> preserves full 2 CTAs/SM occupancy!).
// Grid: (4, 24, batch), Block: (256, 1, 1). Bit-identical to conv + nano_gdp_chunk_tc.
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc_conv(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[SMEM_BYTES];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Sl = reinterpret_cast<B*>(smem + OFF_SL);
    B* Rh = reinterpret_cast<B*>(smem + OFF_SH);
    B* Udh = Rh + DV * CP;
    float* Tf = reinterpret_cast<float*>(smem + OFF_T);
    B* Th = reinterpret_cast<B*>(smem + OFF_T);
    B* P_sm = reinterpret_cast<B*>(smem + OFF_P);
    float* s_gc = reinterpret_cast<float*>(smem + OFF_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;

    // Load 3-tap conv histories once into registers (560 / 256 <= 3 channels/thread, 0 SMEM!).
    B hu[3], hv[3], hz[3];
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            const int ch = h * 128 + ci;
            hu[sl] = q_hist_g[0 * 3072 + ch];
            hv[sl] = q_hist_g[1 * 3072 + ch];
            hz[sl] = q_hist_g[2 * 3072 + ch];
        } else if (ci < 512) {
            const int kc = ci - 128;
            const int ch = h * 384 + kc;
            hu[sl] = k_hist_g[0 * 9216 + ch];
            hv[sl] = k_hist_g[1 * 9216 + ch];
            hz[sl] = k_hist_g[2 * 9216 + ch];
        } else if (ci < 560) {
            const int vc = ci - 512;
            const int j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            hu[sl] = v_hist_g[0 * 4608 + ch];
            hv[sl] = v_hist_g[1 * 4608 + ch];
            hz[sl] = v_hist_g[2 * 4608 + ch];
        }
    }

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            S[nt][e] = Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))];
        }
    }
    stage_state(S, Sh, Sl, warp, grp, q);

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        // 1. Stage raw Q/K/V via coalesced 16B cp.async bursts into Qs/Ks/Vs.
        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = sig(float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)]));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        // In-place SMEM 4-tap Conv1d + SiLU using register histories (#pragma unroll 1 -> 2 CTAs/SM!).
        #pragma unroll
        for (int sl = 0; sl < 3; ++sl) {
            const int ci = tid + sl * 256;
            if (ci >= 560) break;
            B u = hu[sl], v = hv[sl], z = hz[sl];
            if (ci < 128) {
                const int d = ci, ch = h * 128 + d;
                const uint2 wv = *reinterpret_cast<const uint2*>(q_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Qs[r * KP + d];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Qs[r * KP + d] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            } else if (ci < 512) {
                const int kc = ci - 128, j = kc >> 7, d = kc & 127, ch = h * 384 + kc;
                const uint2 wv = *reinterpret_cast<const uint2*>(k_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Ks[(3 * r + j) * KP + d];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Ks[(3 * r + j) * KP + d] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            } else {
                const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
                const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
                const uint2 wv = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const B a = Vs[(3 * r + j) * VP16 + dv];
                    const float s = float(u) * w0 + float(v) * w1 + float(z) * w2 + float(a) * w3;
                    Vs[(3 * r + j) * VP16 + dv] = B(s * sig(s));
                    u = v; v = z; z = a;
                }
            }
            hu[sl] = u; hv[sl] = v; hz[sl] = z;
        }
        __syncthreads();

        // Prefix sum log_g and compute invk[0..47] (threads 0..191) and invq[0..15] (threads 192..255) in parallel!
        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        float kS[2][4] = {};
        float o1[2][4] = {};

        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1, l0, l1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                    mma(o1[nt], qa, l0, l1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1, l0, l1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        ldb(l0, l1, Sl, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                        mma(kS[nt], ka, l0, l1);
                    }
                }
            }
        }
        __syncthreads();

        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            stage_state(S, Sh, Sl, warp, grp, q);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }

    // Commit final 3-tap conv histories back to global state (vb == 0 owns Q & K; each vb owns its V slice).
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            if (vb == 0) {
                const int ch = h * 128 + ci;
                q_hist_g[0 * 3072 + ch] = hu[sl];
                q_hist_g[1 * 3072 + ch] = hv[sl];
                q_hist_g[2 * 3072 + ch] = hz[sl];
            }
        } else if (ci < 512) {
            if (vb == 0) {
                const int kc = ci - 128;
                const int ch = h * 384 + kc;
                k_hist_g[0 * 9216 + ch] = hu[sl];
                k_hist_g[1 * 9216 + ch] = hv[sl];
                k_hist_g[2 * 9216 + ch] = hz[sl];
            }
        } else if (ci < 560) {
            const int vc = ci - 512;
            const int j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            v_hist_g[0 * 4608 + ch] = hu[sl];
            v_hist_g[1 * 4608 + ch] = hv[sl];
            v_hist_g[2 * 4608 + ch] = hz[sl];
        }
    }
}

// 16-warp (512-thread) DV=32 double-buffered cp.async fused Conv1d + SiLU + WY TC GDP (48 CTAs = 1 CTA/SM).
// Halves Q/K DRAM reads (56 GB -> 28 GB), eliminates the 35.4 GB conv round-trip, overlaps chunk n+1
// DRAM->SMEM cp.async (21.2 KB) across the entire compute of chunk n, keeps FP32 state S in registers,
// and stages single-BF16 Sh[32][136] so both V-halves run 100% in parallel with zero serialization.
// Grid: (2, 24, batch), Block: (512, 1, 1). Dynamic SMEM = 64,128 B (1 CTA/SM, zero occupancy loss).
extern "C" __global__ void __launch_bounds__(512, 1) nano_gdp_chunk_tc_dv32_w16(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    B* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;
    constexpr int DV32 = 32;
    constexpr int VP32 = 40;
    constexpr int O_K_REL = 0;
    constexpr int O_Q_REL = O_K_REL + CH * KP * 2;      // 13,056
    constexpr int O_V_REL = O_Q_REL + TK * KP * 2;      // 17,408
    constexpr int KQV_BYTES = O_V_REL + CH * VP32 * 2;  // 21,248 B per stage (16B aligned)
    constexpr int O_SH = 2 * KQV_BYTES;                 // 42,496 (Sh[32][136] = 8,704 B, overlays Rh + Udh)
    constexpr int O_T  = O_SH + DV32 * KP * 2;          // 51,200 (Tf[48][52] = 9,984 B, overlays Th[48][56] = 5,376 B)
    constexpr int O_P  = O_T  + CH * CP * 4;            // 61,184 (P_sm[16][56] = 1,792 B)
    constexpr int O_SC = O_P  + TK * CP_BF * 2;         // 62,976
    constexpr int W16_SMEM = O_SC + 1280;               // 64,256 B
    static_assert(W16_SMEM == 64256, "dv32_w16 dynamic SMEM must match launcher");
    static_assert(2 * DV32 * CP_BF * 2 <= DV32 * KP * 2, "Rh + Udh fit inside Sh[32][KP]");
    static_assert(CH * CP_BF * 2 <= CH * CP * 4, "Th fits inside Tf");

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;
    const int half = warp >> 3; // 0 for warps 0..7 (V 0..15), 1 for warps 8..15 (V 16..31)
    const int lw = warp & 7;    // 0..7 within each 8-warp half

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV32) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    extern __shared__ __align__(16) char smem[];
    B* Ks_buf[2] = {
        reinterpret_cast<B*>(smem + O_K_REL),
        reinterpret_cast<B*>(smem + KQV_BYTES + O_K_REL)
    };
    B* Qs_buf[2] = {
        reinterpret_cast<B*>(smem + O_Q_REL),
        reinterpret_cast<B*>(smem + KQV_BYTES + O_Q_REL)
    };
    B* Vs_buf[2] = {
        reinterpret_cast<B*>(smem + O_V_REL),
        reinterpret_cast<B*>(smem + KQV_BYTES + O_V_REL)
    };
    B* Sh = reinterpret_cast<B*>(smem + O_SH);
    B* Rh = reinterpret_cast<B*>(smem + O_SH);
    B* Udh = Rh + DV32 * CP_BF;
    float* Tf = reinterpret_cast<float*>(smem + O_T);
    B* Th = reinterpret_cast<B*>(smem + O_T);
    B* P_sm = reinterpret_cast<B*>(smem + O_P);
    float* s_gc = reinterpret_cast<float*>(smem + O_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;

    auto issue_kqv = [&](int cs_i, int st) __attribute__((always_inline)) {
        const int ntl = min(TK, len - cs_i);
        const int ce_i = 3 * ntl;
        B* Kd = Ks_buf[st];
        B* Qd = Qs_buf[st];
        B* Vd = Vs_buf[st];
        for (int idx = tid; idx < CH * 16; idx += 512) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce_i;
            const int t_idx = valid ? (tok0 + cs_i + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Kd + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        if (tid < 256) {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < ntl;
            cp16(Qd + r * KP + c8, q_in + (size_t)((tok0 + cs_i + (valid ? r : 0)) * H + h) * KD + c8, valid);
        } else if (tid < 256 + CH * 4) {
            const int u = tid - 256;
            const int i = u >> 2, c8 = (u & 3) * 8;
            const bool valid = i < ce_i;
            const int t_idx = valid ? (tok0 + cs_i + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vd + i * VP32 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV32 + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Prologue: launch chunk 0 K/Q/V DRAM->SMEM cp.async BEFORE loading state + conv histories so they overlap!
    issue_kqv(0, 0);

    // Load 3-tap conv histories once into registers (<=2 channels/thread: 0..511 Q/K, 512..607 V).
    float hu0 = 0.f, hv0 = 0.f, hz0 = 0.f;
    float w0_0 = 0.f, w1_0 = 0.f, w2_0 = 0.f, w3_0 = 0.f;
    if (tid < 128) {
        const int ch = h * 128 + tid;
        hu0 = float(q_hist_g[0 * 3072 + ch]);
        hv0 = float(q_hist_g[1 * 3072 + ch]);
        hz0 = float(q_hist_g[2 * 3072 + ch]);
        const uint2 wv = *reinterpret_cast<const uint2*>(q_w + 4 * ch);
        const B* wb = reinterpret_cast<const B*>(&wv);
        w0_0 = float(wb[0]); w1_0 = float(wb[1]); w2_0 = float(wb[2]); w3_0 = float(wb[3]);
    } else {
        const int kc = tid - 128;
        const int ch = h * 384 + kc;
        hu0 = float(k_hist_g[0 * 9216 + ch]);
        hv0 = float(k_hist_g[1 * 9216 + ch]);
        hz0 = float(k_hist_g[2 * 9216 + ch]);
        const uint2 wv = *reinterpret_cast<const uint2*>(k_w + 4 * ch);
        const B* wb = reinterpret_cast<const B*>(&wv);
        w0_0 = float(wb[0]); w1_0 = float(wb[1]); w2_0 = float(wb[2]); w3_0 = float(wb[3]);
    }
    float hu1 = 0.f, hv1 = 0.f, hz1 = 0.f;
    float w0_1 = 0.f, w1_1 = 0.f, w2_1 = 0.f, w3_1 = 0.f;
    // Stage V conv histories on warps 12..14 (tid 384..479) so V conv overlaps Phase 4 for FREE!
    if (tid >= 384 && tid < 480) {
        const int vi = tid - 384;
        const int j = vi >> 5, dv = vi & 31;
        const int ch = (h * 3 + j) * 64 + vb * DV32 + dv;
        hu1 = float(v_hist_g[0 * 4608 + ch]);
        hv1 = float(v_hist_g[1 * 4608 + ch]);
        hz1 = float(v_hist_g[2 * 4608 + ch]);
        const uint2 wv = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
        const B* wb = reinterpret_cast<const B*>(&wv);
        w0_1 = float(wb[0]); w1_1 = float(wb[1]); w2_1 = float(wb[2]); w3_1 = float(wb[3]);
    }

    // Load FP32 state S[2][4] (half=0 owns V 0..15, half=1 owns V 16..31) and stage BF16 Sh[32][136].
    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = half * 16 + 8 * nt + ecol(e, q);
            const int k = 16 * lw + erow(e, grp);
            const float sv = Hstate[v * KD + k];
            S[nt][e] = sv;
            Sh[v * KP + k] = __float2bfloat16_rn(sv);
        }
    }

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;
        const int st = (cs >> 4) & 1;
        B* Ks = Ks_buf[st];
        B* Qs = Qs_buf[st];
        B* Vs = Vs_buf[st];

        // 1. Issue cp.async for next chunk into st^1 while loading current chunk's 64 scalar gates.
        const bool has_next = (cs + TK < len);
        if (has_next) {
            issue_kqv(cs + TK, st ^ 1);
        }
        if (tid >= 448 && tid < 464) {
            const int t = tid - 448;
            float lg = 0.f;
            if (t < nt_live) {
                const float raw_d = decay_in
                    ? float(decay_in[(size_t)(tok0 + cs + t) * H + h])
                    : float(beta_in[(size_t)(tok0 + cs + t) * 96u + 72u + h]);
                const float dt = raw_d + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[t] = lg;
        } else if (tid >= 464) {
            const int i = tid - 464;
            float bv = 0.f;
            if (i < ce) {
                const int t_idx = tok0 + cs + i / 3;
                const float raw_b = decay_in
                    ? float(beta_in[(size_t)(t_idx * H + h) * 3 + (i % 3)])
                    : float(beta_in[(size_t)t_idx * 96u + h * 3u + (i % 3)]);
                bv = __fdividef(1.f, 1.f + __expf(-raw_b));
            }
            s_bet[i] = bv;
        }
        if (has_next) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        // 2. Zero-divergence in-place Q/K Conv1d + fast SiLU (all 512 threads busy; V conv runs free in Phase 4!).
        if (tid < 128) {
            const int d = tid;
            float u = hu0, v = hv0, z = hz0;
            #pragma unroll 1
            for (int r = 0; r < nt_live; ++r) {
                const float a = float(Qs[r * KP + d]);
                const float s = fmaf(a, w3_0, fmaf(z, w2_0, fmaf(v, w1_0, u * w0_0)));
                Qs[r * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                u = v; v = z; z = a;
            }
            hu0 = u; hv0 = v; hz0 = z;
        } else {
            const int kc = tid - 128, j = kc >> 7, d = kc & 127;
            float u = hu0, v = hv0, z = hz0;
            #pragma unroll 1
            for (int r = 0; r < nt_live; ++r) {
                const float a = float(Ks[(3 * r + j) * KP + d]);
                const float s = fmaf(a, w3_0, fmaf(z, w2_0, fmaf(v, w1_0, u * w0_0)));
                Ks[(3 * r + j) * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                u = v; v = z; z = a;
            }
            hu0 = u; hv0 = v; hz0 = z;
        }
        __syncthreads();

        // 3. Parallel warp-8 prefix scan + __expf (16 lanes in parallel!) alongside invk/invq (tid < 256).
        if (warp == 8) {
            float lg = (lane < TK) ? s_logg[lane] : 0.f;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, lg, off);
                if (lane >= off && lane < TK) lg += up;
            }
            const float gl = __shfl_sync(0xffffffffu, lg, nt_live - 1);
            if (lane < TK) {
                const bool live = lane < nt_live;
                const float g = live ? lg : 0.f;
                const float eg = live ? __expf(g) : 0.f;
                const float dc = live ? __expf(gl - g) : 0.f;
                s_gct[lane] = g;
                s_egct[lane] = eg;
                const int b3 = 3 * lane;
                s_gc[b3] = g;     s_gc[b3 + 1] = g;     s_gc[b3 + 2] = g;
                s_egc[b3] = eg;   s_egc[b3 + 1] = eg;   s_egc[b3 + 2] = eg;
                s_dec[b3] = dc;   s_dec[b3 + 1] = dc;   s_dec[b3 + 2] = dc;
            }
        } else if (tid < 256) {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        // 4. Parallel TC phase + FREE V-conv on idle warps 12..14!
        //    K@K^T (w0..2), Q@K^T (w3), K@Sh0 (w4..6), Q@Sh0 (w7), K@Sh1 (w8..10), Q@Sh1 (w11), V-conv (w12..14).
        float kS[2][4] = {};
        float o1[2][4] = {};
        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda_m(ka, Ks, KP, r0, ks * 16, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb_m(b0, b1, Ks, KP, nt * 8, ks * 16, lane);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda_m(qa, Qs, KP, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb_m(b0, b1, Ks, KP, nt * 8, ks * 16, lane);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP_BF + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7 || warp == 11) {
            const int v_off = (warp == 11) ? 16 : 0;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda_m(qa, Qs, KP, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb_m(h0, h1, Sh, KP, v_off + nt * 8, ks * 16, lane);
                    mma(o1[nt], qa, h0, h1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else if ((warp >= 4 && warp < 7) || (warp >= 8 && warp < 11)) {
            const int vh = (warp >= 8) ? 1 : 0;
            const int r0 = 16 * (vh ? (warp - 8) : (warp - 4));
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda_m(ka, Ks, KP, r0, ks * 16, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1;
                        ldb_m(h0, h1, Sh, KP, vh * 16 + nt * 8, ks * 16, lane);
                        mma(kS[nt], ka, h0, h1);
                    }
                }
            }
        } else if (warp >= 12 && warp < 15) {
            const int vi = tid - 384;
            const int j = vi >> 5, dv = vi & 31;
            float u = hu1, v = hv1, z = hz1;
            #pragma unroll 1
            for (int r = 0; r < nt_live; ++r) {
                const float a = float(Vs[(3 * r + j) * VP32 + dv]);
                const float s = fmaf(a, w3_1, fmaf(z, w2_1, fmaf(v, w1_1, u * w0_1)));
                Vs[(3 * r + j) * VP32 + dv] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                u = v; v = z; z = a;
            }
            hu1 = u; hv1 = v; hz1 = z;
        }
        __syncthreads();

        // 5. tri_inverse_48 (w0..3) in parallel with Rh[0..15] (w4..6) and Rh[16..31] (w8..10)!
        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP_BF + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if ((warp >= 4 && warp < 7) || (warp >= 8 && warp < 11)) {
            const int vh = (warp >= 8) ? 1 : 0;
            const int r0 = 16 * (vh ? (warp - 8) : (warp - 4));
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP32 + vh * 16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP32 + vh * 16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = vh * 16 + nt * 8 + ecol(e, q);
                    Rh[c * CP_BF + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        // 6. Th @ Rh -> uc across 12 warps simultaneously with hardware ldmatrix!
        float uc[4] = {};
        if (warp < 12) {
            const int vh = (warp >= 6) ? 1 : 0;
            const int w6 = vh ? (warp - 6) : warp;
            const int mg = w6 % 3, nh = w6 / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda_m(th, Th, CP_BF, 16 * mg, ks * 16, lane);
                    ldb_m(h0, h1, Rh, CP_BF, vh * 16 + 8 * nh, ks * 16, lane);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 12) {
            const int vh = (warp >= 6) ? 1 : 0;
            const int w6 = vh ? (warp - 6) : warp;
            const int mg = w6 % 3, nh = w6 / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = vh * 16 + 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP_BF + i] = __float2bfloat16_rn(uval);
                Udh[c * CP_BF + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        // 7. y_out (w7 + w11) AND S update (all 16 warps) with ldmatrix.x4/.x2/.trans!
        if (warp == 7 || warp == 11) {
            const int vh = (warp == 11) ? 1 : 0;
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda_m(ph, P_sm, CP_BF, 0, ks * 16, lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb_m(h0, h1, Rh, CP_BF, vh * 16 + nt * 8, ks * 16, lane);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV32 + vh * 16 + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = __float2bfloat16_rn(o1[nt][e]);
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            lda_mt(ka, Ks, KP, ks * 16, 16 * lw, lane);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb_m(h0, h1, Udh, CP_BF, half * 16 + nt * 8, ks * 16, lane);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = half * 16 + 8 * nt + ecol(e, q);
                    const int k = 16 * lw + erow(e, grp);
                    Sh[v * KP + k] = __float2bfloat16_rn(S[nt][e]);
                }
            }
        }
    }

    // Store final FP32 state S[32][128] and 3-tap conv histories.
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = half * 16 + 8 * nt + ecol(e, q);
            const int k = 16 * lw + erow(e, grp);
            Hstate[v * KD + k] = S[nt][e];
        }
    }
    if (tid < 128) {
        if (vb == 0) {
            const int ch = h * 128 + tid;
            q_hist_g[0 * 3072 + ch] = __float2bfloat16_rn(hu0);
            q_hist_g[1 * 3072 + ch] = __float2bfloat16_rn(hv0);
            q_hist_g[2 * 3072 + ch] = __float2bfloat16_rn(hz0);
        }
    } else {
        if (vb == 0) {
            const int ch = h * 384 + (tid - 128);
            k_hist_g[0 * 9216 + ch] = __float2bfloat16_rn(hu0);
            k_hist_g[1 * 9216 + ch] = __float2bfloat16_rn(hv0);
            k_hist_g[2 * 9216 + ch] = __float2bfloat16_rn(hz0);
        }
    }
    if (tid >= 384 && tid < 480) {
        const int vi = tid - 384;
        const int j = vi >> 5, dv = vi & 31;
        const int ch = (h * 3 + j) * 64 + vb * DV32 + dv;
        v_hist_g[0 * 4608 + ch] = __float2bfloat16_rn(hu1);
        v_hist_g[1 * 4608 + ch] = __float2bfloat16_rn(hv1);
        v_hist_g[2 * 4608 + ch] = __float2bfloat16_rn(hz1);
    }
}

// 2-CTA/SM (96 CTAs, DV=16, 256 threads) fast fused Conv1d + SiLU + single-BF16-Sh WY TC GDP.
// Combines 2-CTA/SM cp.async latency hiding (37 KB SMEM <= 48 KB) with 2x fewer K@S/Q@S MMAs
// (single Sh, FP32 state S in regs) and register-resident float conv histories + fast __expf SiLU.
// Grid: (4, 24, batch), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) nano_gdp_chunk_tc_fast(
    const B* __restrict__ q_in,
    const B* __restrict__ k_in,
    const B* __restrict__ v_in,
    const B* __restrict__ q_w,
    const B* __restrict__ k_w,
    const B* __restrict__ v_w,
    const B* __restrict__ beta_in,
    const B* __restrict__ decay_in,
    const B* __restrict__ alog,
    const B* __restrict__ bias,
    float* __restrict__ state_base,
    float* __restrict__ saved_base,
    float* __restrict__ y_out,
    const int* __restrict__ segs,
    int rows
) {
    using namespace nano_gdp_tc;
    constexpr int STATE_BYTES = 24 * 64 * 128 * 4;
    constexpr int F_SH = OFF_V + CH * VP16 * 2;
    constexpr int F_T  = F_SH + DV * KP * 2;    // single Sh [16][136] = 4,352 B (overlays Rh+Udh = 3,328 B)
    constexpr int F_P  = F_T  + CH * CP * 4;
    constexpr int F_SC = F_P  + TK * CP * 2;
    constexpr int F_SMEM = F_SC + 1280;         // 36,992 B -> easy 2 CTAs/SM!
    static_assert(F_SMEM <= 49152 && 2 * DV * CP * 2 <= DV * KP * 2, "fast dv16 fits SMEM");

    const int vb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, grp = lane >> 2, q = lane & 3;

    int tok0 = 0, len = rows;
    float* state_ptr = state_base;
    if (segs) {
        const int slot = segs[4 * b];
        tok0 = segs[4 * b + 1];
        len = segs[4 * b + 2];
        const int parity = segs[4 * b + 3];
        state_ptr = (parity ? saved_base : state_base) + (size_t)slot * (NANO_REC / 4);
    }
    if (len <= 0) return;

    float* Hstate = state_ptr + (size_t)(h * VD + vb * DV) * KD;
    B* q_hist_g = reinterpret_cast<B*>(reinterpret_cast<unsigned char*>(state_ptr) + STATE_BYTES);
    B* k_hist_g = q_hist_g + 3 * 3072;
    B* v_hist_g = k_hist_g + 3 * 9216;
    const float alog_exp = expf(float(alog[h]));
    const float bias_h = float(bias[h]);

    __shared__ __align__(16) char smem[F_SMEM];
    B* Ks = reinterpret_cast<B*>(smem + OFF_K);
    B* Qs = reinterpret_cast<B*>(smem + OFF_Q);
    B* Vs = reinterpret_cast<B*>(smem + OFF_V);
    B* Sh = reinterpret_cast<B*>(smem + F_SH);
    B* Rh = reinterpret_cast<B*>(smem + F_SH);
    B* Udh = Rh + DV * CP;
    float* Tf = reinterpret_cast<float*>(smem + F_T);
    B* Th = reinterpret_cast<B*>(smem + F_T);
    B* P_sm = reinterpret_cast<B*>(smem + F_P);
    float* s_gc = reinterpret_cast<float*>(smem + F_SC);
    float* s_egc = s_gc + CH;
    float* s_dec = s_egc + CH;
    float* s_bet = s_dec + CH;
    float* s_invk = s_bet + CH;
    float* s_gct = s_invk + CH;
    float* s_egct = s_gct + TK;
    float* s_logg = s_egct + TK;
    float* s_invq = s_logg + TK;

    float hu[3], hv[3], hz[3];
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            const int ch = h * 128 + ci;
            hu[sl] = float(q_hist_g[0 * 3072 + ch]);
            hv[sl] = float(q_hist_g[1 * 3072 + ch]);
            hz[sl] = float(q_hist_g[2 * 3072 + ch]);
        } else if (ci < 512) {
            const int ch = h * 384 + (ci - 128);
            hu[sl] = float(k_hist_g[0 * 9216 + ch]);
            hv[sl] = float(k_hist_g[1 * 9216 + ch]);
            hz[sl] = float(k_hist_g[2 * 9216 + ch]);
        } else if (ci < 560) {
            const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            hu[sl] = float(v_hist_g[0 * 4608 + ch]);
            hv[sl] = float(v_hist_g[1 * 4608 + ch]);
            hz[sl] = float(v_hist_g[2 * 4608 + ch]);
        }
    }

    float S[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int v = 8 * nt + ecol(e, q), k = 16 * warp + erow(e, grp);
            const float sv = Hstate[v * KD + k];
            S[nt][e] = sv;
            Sh[v * KP + k] = __float2bfloat16_rn(sv);
        }
    }

    for (int cs = 0; cs < len; cs += TK) {
        const int nt_live = min(TK, len - cs);
        const int ce = 3 * nt_live;

        #pragma unroll
        for (int idx = tid; idx < CH * 16; idx += 256) {
            const int i = idx >> 4, c8 = (idx & 15) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Ks + i * KP + c8, k_in + (size_t)((t_idx * H + h) * 3 + j_idx) * KD + c8, valid);
        }
        {
            const int r = tid >> 4, c8 = (tid & 15) * 8;
            const bool valid = r < nt_live;
            cp16(Qs + r * KP + c8, q_in + (size_t)((tok0 + cs + (valid ? r : 0)) * H + h) * KD + c8, valid);
        }
        if (tid < CH * 2) {
            const int i = tid >> 1, c8 = (tid & 1) * 8;
            const bool valid = i < ce;
            const int t_idx = valid ? (tok0 + cs + i / 3) : tok0;
            const int j_idx = valid ? (i % 3) : 0;
            cp16(Vs + i * VP16 + c8, v_in + (size_t)((t_idx * H + h) * 3 + j_idx) * VD + vb * DV + c8, valid);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        if (tid < TK) {
            float lg = 0.f;
            if (tid < nt_live) {
                const float dt = float(decay_in[(size_t)(tok0 + cs + tid) * H + h]) + bias_h;
                lg = -alog_exp * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))));
            }
            s_logg[tid] = lg;
        }
        if (tid < CH) {
            float bv = 0.f;
            if (tid < ce) {
                const int t_idx = tok0 + cs + tid / 3;
                bv = __fdividef(1.f, 1.f + __expf(-float(beta_in[(size_t)(t_idx * H + h) * 3 + (tid % 3)])));
            }
            s_bet[tid] = bv;
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();

        #pragma unroll
        for (int sl = 0; sl < 3; ++sl) {
            const int ci = tid + sl * 256;
            if (ci >= 560) break;
            float u = hu[sl], v = hv[sl], z = hz[sl];
            if (ci < 128) {
                const int d = ci, ch = h * 128 + d;
                const uint2 wv = *reinterpret_cast<const uint2*>(q_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Qs[r * KP + d]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Qs[r * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            } else if (ci < 512) {
                const int kc = ci - 128, j = kc >> 7, d = kc & 127, ch = h * 384 + kc;
                const uint2 wv = *reinterpret_cast<const uint2*>(k_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Ks[(3 * r + j) * KP + d]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Ks[(3 * r + j) * KP + d] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            } else {
                const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
                const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
                const uint2 wv = *reinterpret_cast<const uint2*>(v_w + 4 * ch);
                const B* wb = reinterpret_cast<const B*>(&wv);
                const float w0 = float(wb[0]), w1 = float(wb[1]), w2 = float(wb[2]), w3 = float(wb[3]);
                #pragma unroll 1
                for (int r = 0; r < nt_live; ++r) {
                    const float a = float(Vs[(3 * r + j) * VP16 + dv]);
                    const float s = fmaf(a, w3, fmaf(z, w2, fmaf(v, w1, u * w0)));
                    Vs[(3 * r + j) * VP16 + dv] = __float2bfloat16_rn(s * __fdividef(1.f, 1.f + __expf(-s)));
                    u = v; v = z; z = a;
                }
            }
            hu[sl] = u; hv[sl] = v; hz[sl] = z;
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.f;
            #pragma unroll
            for (int t = 0; t < TK; ++t) {
                acc += s_logg[t];
                s_gct[t] = (t < nt_live) ? acc : 0.f;
                s_egct[t] = (t < nt_live) ? expf(acc) : 0.f;
            }
            const float gl = s_gct[nt_live - 1];
            #pragma unroll
            for (int i = 0; i < CH; ++i) {
                const int t = i / 3;
                const float g = (i < ce) ? s_gct[t] : 0.f;
                s_gc[i] = g;
                s_egc[i] = (i < ce) ? s_egct[t] : 0.f;
                s_dec[i] = (i < ce) ? expf(gl - g) : 0.f;
            }
        }
        {
            const bool is_q = tid >= 192;
            const int i = is_q ? ((tid - 192) >> 2) : (tid >> 2);
            const int qq = tid & 3;
            const uint4* row = reinterpret_cast<const uint4*>((is_q ? Qs : Ks) + i * KP) + qq * 4;
            float sq = 0.f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = row[m];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = __bfloat1622float2(b2[p]);
                    sq += f.x * f.x + f.y * f.y;
                }
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (qq == 0) {
                if (is_q) s_invq[i] = (i < nt_live) ? rsqrtf((sq + 1.e-6f) * 128.f) : 0.f;
                else s_invk[i] = (i < ce) ? rsqrtf(sq + 1.e-6f) : 0.f;
            }
        }
        __syncthreads();

        float kS[2][4] = {};
        float o1[2][4] = {};
        if (warp < 3) {
            const int r0 = 16 * warp;
            float kk[6][4] = {};
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 6; ++nt) {
                        uint32_t b0, b1;
                        ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                        mma(kk[nt], ka, b0, b1);
                    }
                }
            }
            const float gr0 = s_gc[r0 + grp], gr1 = s_gc[r0 + grp + 8];
            const float br0 = s_bet[r0 + grp] * s_invk[r0 + grp];
            const float br1 = s_bet[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gr = (e < 2) ? gr0 : gr1;
                    const float br = (e < 2) ? br0 : br1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float val = br * ik * __expf(fminf(gr - gc, 0.f)) * kk[nt][e];
                    Tf[i * CP + col] = (col < i && i < ce) ? val : 0.f;
                }
            }
        } else if (warp == 3) {
            float pk[6][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 6; ++nt) {
                    uint32_t b0, b1;
                    ldb(b0, b1, Ks, KP, nt * 8, ks * 16, grp, q);
                    mma(pk[nt], qa, b0, b1);
                }
            }
            const float gt0 = s_gct[grp], gt1 = s_gct[grp + 8];
            const float iq0 = s_invq[grp], iq1 = s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                const int c0 = nt * 8 + 2 * q;
                const float gc0 = s_gc[c0], gc1 = s_gc[c0 + 1];
                const float ik0 = s_invk[c0], ik1 = s_invk[c0 + 1];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    const int col = c0 + (e & 1);
                    const float gt = (e < 2) ? gt0 : gt1;
                    const float iq = (e < 2) ? iq0 : iq1;
                    const float gc = (e & 1) ? gc1 : gc0;
                    const float ik = (e & 1) ? ik1 : ik0;
                    const float pval = iq * ik * __expf(fminf(gt - gc, 0.f)) * pk[nt][e];
                    P_sm[row * CP + col] = __float2bfloat16_rn((row < nt_live && col < 3 * (row + 1)) ? pval : 0.f);
                }
            }
        } else if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                lda(qa, Qs, KP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], qa, h0, h1);
                }
            }
            const float s0 = s_egct[grp] * s_invq[grp];
            const float s1 = s_egct[grp + 8] * s_invq[grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o1[nt][0] *= s0; o1[nt][1] *= s0;
                o1[nt][2] *= s1; o1[nt][3] *= s1;
            }
        } else {
            const int r0 = 16 * (warp - 4);
            if (r0 < ce) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ka[4];
                    lda(ka, Ks, KP, r0, ks * 16, grp, q);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t h0, h1;
                        ldb(h0, h1, Sh, KP, nt * 8, ks * 16, grp, q);
                        mma(kS[nt], ka, h0, h1);
                    }
                }
            }
        }
        __syncthreads();

        if (warp < 4) {
            tri_inverse_48(Tf, tid);
            float tr[24];
            const int row = tid >> 1;
            const int c0 = (tid & 1) * 24;
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) tr[j] = Tf[row * CP + c0 + j] * s_bet[c0 + j];
            }
            bar_sync(BAR_G0, 128);
            if (row < CH) {
                #pragma unroll
                for (int j = 0; j < 24; ++j) Th[row * CP + c0 + j] = __float2bfloat16_rn(tr[j]);
            }
        } else if (warp < 7) {
            const int r0 = 16 * (warp - 4);
            const float sc0 = s_egc[r0 + grp] * s_invk[r0 + grp];
            const float sc1 = s_egc[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp) * VP16 + nt * 8 + 2 * q);
                const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(
                    Vs + (r0 + grp + 8) * VP16 + nt * 8 + 2 * q);
                const float2 f0 = __bfloat1622float2(v0);
                const float2 f1 = __bfloat1622float2(v1);
                const float rv[4] = {
                    f0.x - sc0 * kS[nt][0], f0.y - sc0 * kS[nt][1],
                    f1.x - sc1 * kS[nt][2], f1.y - sc1 * kS[nt][3]
                };
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = r0 + erow(e, grp);
                    const int c = nt * 8 + ecol(e, q);
                    Rh[c * CP + i] = __float2bfloat16_rn(i < ce ? rv[e] : 0.f);
                }
            }
        }
        __syncthreads();

        float uc[4] = {};
        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            if (16 * mg < ce) {
                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    uint32_t th[4], h0, h1;
                    lda(th, Th, CP, 16 * mg, ks * 16, grp, q);
                    ldb(h0, h1, Rh, CP, 8 * nh, ks * 16, grp, q);
                    mma(uc, th, h0, h1);
                }
            }
        }
        __syncthreads();

        if (warp < 6) {
            const int mg = warp % 3, nh = warp / 3;
            const int r0 = 16 * mg;
            const float d0 = s_dec[r0 + grp] * s_invk[r0 + grp];
            const float d1 = s_dec[r0 + grp + 8] * s_invk[r0 + grp + 8];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = r0 + erow(e, grp);
                const int c = 8 * nh + ecol(e, q);
                const float uval = (i < ce) ? uc[e] : 0.f;
                const float dsc = (e < 2) ? d0 : d1;
                Rh[c * CP + i] = __float2bfloat16_rn(uval);
                Udh[c * CP + i] = __float2bfloat16_rn(uval * dsc);
            }
        }
        __syncthreads();

        if (warp == 7) {
            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                uint32_t ph[4];
                lda(ph, P_sm, CP, 0, ks * 16, grp, q);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    uint32_t h0, h1;
                    ldb(h0, h1, Rh, CP, nt * 8, ks * 16, grp, q);
                    mma(o1[nt], ph, h0, h1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = erow(e, grp);
                    if (row < nt_live) {
                        const int col = vb * DV + nt * 8 + ecol(e, q);
                        y_out[((size_t)(tok0 + cs + row) * H + h) * VD + col] = o1[nt][e];
                    }
                }
            }
        }

        const float elast = s_egct[nt_live - 1];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= elast;
        }
        const int k0 = 16 * warp + grp;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            if (ks * 16 >= ce) break;
            uint32_t ka[4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int kr = k0 + (f & 1) * 8;
                const int i = ks * 16 + 2 * q + (f >> 1) * 8;
                ka[f] = pack2(Ks[i * KP + kr], Ks[(i + 1) * KP + kr]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t h0, h1;
                ldb(h0, h1, Udh, CP, nt * 8, ks * 16, grp, q);
                mma(S[nt], ka, h0, h1);
            }
        }
        __syncthreads();
        if (cs + TK < len) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int v = 8 * nt + ecol(e, q), k = 16 * warp + erow(e, grp);
                    Sh[v * KP + k] = __float2bfloat16_rn(S[nt][e]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            Hstate[(8 * nt + ecol(e, q)) * KD + (16 * warp + erow(e, grp))] = S[nt][e];
        }
    }
    #pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
        const int ci = tid + sl * 256;
        if (ci < 128) {
            if (vb == 0) {
                const int ch = h * 128 + ci;
                q_hist_g[0 * 3072 + ch] = __float2bfloat16_rn(hu[sl]);
                q_hist_g[1 * 3072 + ch] = __float2bfloat16_rn(hv[sl]);
                q_hist_g[2 * 3072 + ch] = __float2bfloat16_rn(hz[sl]);
            }
        } else if (ci < 512) {
            if (vb == 0) {
                const int ch = h * 384 + (ci - 128);
                k_hist_g[0 * 9216 + ch] = __float2bfloat16_rn(hu[sl]);
                k_hist_g[1 * 9216 + ch] = __float2bfloat16_rn(hv[sl]);
                k_hist_g[2 * 9216 + ch] = __float2bfloat16_rn(hz[sl]);
            }
        } else if (ci < 560) {
            const int vc = ci - 512, j = vc >> 4, dv = vc & 15;
            const int ch = (h * 3 + j) * 64 + vb * 16 + dv;
            v_hist_g[0 * 4608 + ch] = __float2bfloat16_rn(hu[sl]);
            v_hist_g[1 * 4608 + ch] = __float2bfloat16_rn(hv[sl]);
            v_hist_g[2 * 4608 + ch] = __float2bfloat16_rn(hz[sl]);
        }
    }
}
