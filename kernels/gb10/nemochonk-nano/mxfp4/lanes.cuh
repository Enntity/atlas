// SPDX-License-Identifier: AGPL-3.0-only
// Negative first word selects a group of independent requests (up to 32 lanes).
// Rows of each request remain contiguous. Compacting live rows changes their
// rank only, never the backing KV or recurrent state slot.
// [ -rows_per_request, KV stride (tokens), (slot, position, token, parity)* ]
// parity in {0, 1} selects which of {recurrent, saved} holds committed state,
// eliminating all rollback D2D copies on draft rejection.
#pragma once
constexpr int NANO_MAX_LANES = 32;
constexpr int NANO_DRAFT_OFF = 128;  // ids[128..256]: up to 4 draft proposals per lane
constexpr int NANO_OUT_OFF = 256;    // ids[256..512]: output records (K=1: 3/lane, K>1: 8/lane)

__device__ __forceinline__ int nano_pos(const int *p, int r) {
    if (p[0] >= 0) return p[0] + r;
    if (p[0] == -100) return p[3 + 2 * r];
    int step = -p[0];
    return p[3 + 4 * (r / step)] + r % step;
}
__device__ __forceinline__ size_t nano_bank(const int *p, int r) {
    if (p[0] >= 0) return 0;
    if (p[0] == -100) return size_t(p[2 + 2 * r]) * p[1] * 640;
    return size_t(p[2 + 4 * (r / (-p[0]))]) * p[1] * 640;
}
// State is laid out exactly as in forward.rs. One complete 32-layer
// register/conv image per lane, independent of live batch width.
constexpr int NANO_REC = 32 * (24 * 64 * 128 * 4 + 16896 * 3 * 2);

extern "C" __global__ void nano_lanes_input(B *x, const B *prev, int *ids, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    if (!t) ids[l] = p[4 + 4 * l];
    for (int j = t; j < D; j += 256) x[l * D + j] = prev[slot * D + j];
}
extern "C" __global__ void nano_lanes_pair(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    int token = l < lanes ? ids[l] : 0;
    __syncwarp();
    if (!l) p[0] = -2;
    if (l < lanes) {
        ++p[3 + 4 * l];
        ids[2 * l] = p[4 + 4 * l];
        ids[2 * l + 1] = unsigned(token) < 262144u ? token : 0;
        ids[NANO_DRAFT_OFF + l] = token;
    }
}
// One warp reads all target and draft choices before repacking the
// draft IDs. Publish triples independently of the prime scratch.
extern "C" __global__ void nano_lanes_pick(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    int a = 0, b = 0, d = 0;
    if (l < lanes) {
        a = ids[2 * l];
        b = ids[2 * l + 1];
        d = ids[NANO_DRAFT_OFF + l];
    }
    __syncwarp();
    if (!l) p[0] = -1;
    if (l < lanes) {
        ids[l] = unsigned(d) < 262144u ? d : 0;
        ids[NANO_OUT_OFF + 3 * l] = a;
        ids[NANO_OUT_OFF + 3 * l + 1] = b;
        ids[NANO_OUT_OFF + 3 * l + 2] = d;
    }
}
extern "C" __global__ void nano_lanes_hidden(const B *x, B *prev, B *prime, const int *ids, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    int take = (ids[NANO_OUT_OFF + 3 * l] == ids[NANO_OUT_OFF + 3 * l + 2]);
    for (int j = t; j < D; j += 256) {
        prev[slot * D + j] = x[(2 * l + take) * D + j];
        prime[l * D + j] = x[2 * l * D + j];
    }
}
// Direct (non-MTP) multi-lane step helpers: advance position after priming draft KV
// and retain the new target hidden state so later steps can re-enter MTP seamlessly.
extern "C" __global__ void nano_lanes_step1(int *ids, int *p, int lanes) {
    int l = threadIdx.x;
    if (l < lanes) {
        ++p[3 + 4 * l];
        ids[l] = p[4 + 4 * l];
    }
}
extern "C" __global__ void nano_lanes_save_hidden(const B *x, B *prev, const int *p) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    for (int j = t; j < D; j += 256) prev[slot * D + j] = x[l * D + j];
}
// Multi-depth MTP (K in 2..=7 for n=1, K in 2..=3 for n=2): save draft d[step_idx], advance draft position.
extern "C" __global__ void nano_lanes_draft_next(int *ids, int *p, int lanes, int step_idx) {
    int l = threadIdx.x;
    int tok = l < lanes ? ids[l] : 0;
    __syncwarp();
    if (l < lanes) {
        ids[NANO_DRAFT_OFF + 8 * l + step_idx] = tok;
        ids[l] = unsigned(tok) < 262144u ? tok : 0;
        ++p[3 + 4 * l];
    }
}
// Pack S = K + 1 verification tokens per lane: [t0, d0, ..., d_{K-1}], set p[0] = -S,
// and move p[3+4*l] from P - 1 + (K - 1) to P.
extern "C" __global__ void nano_lanes_pack_k(int *ids, int *p, int lanes, int K) {
    int l = threadIdx.x;
    int d_last = l < lanes ? ids[l] : 0;
    int d[7] = {0, 0, 0, 0, 0, 0, 0};
    int t0 = 0;
    if (l < lanes) {
        ids[NANO_DRAFT_OFF + 8 * l + (K - 1)] = d_last;
        t0 = p[4 + 4 * l];
        for (int j = 0; j < K - 1; ++j) d[j] = ids[NANO_DRAFT_OFF + 8 * l + j];
        d[K - 1] = d_last;
    }
    __syncwarp();
    if (!l) p[0] = -(K + 1);
    if (l < lanes) {
        p[3 + 4 * l] = p[3 + 4 * l] - (K - 1) + 1;
        int s = K + 1;
        ids[l * s] = t0;
        for (int j = 0; j < K; ++j) {
            ids[l * s + 1 + j] = unsigned(d[j]) < 262144u ? d[j] : 0;
        }
    }
}
// Compare K+1 target tokens against K drafts, compute longest accepted prefix a in 0..K,
// publish [a, y0..y7, d0..d6] at NANO_OUT_OFF + 16*l, and pack y0..y_{K-1} for prime(n*K).
extern "C" __global__ void nano_lanes_pick_k(int *ids, int *p, int lanes, int K) {
    int l = threadIdx.x;
    int y[8] = {0, 0, 0, 0, 0, 0, 0, 0}, d[7] = {0, 0, 0, 0, 0, 0, 0};
    int s = K + 1;
    if (l < lanes) {
        for (int j = 0; j < s; ++j) y[j] = ids[l * s + j];
        for (int j = 0; j < K; ++j) d[j] = ids[NANO_DRAFT_OFF + 8 * l + j];
    }
    __syncwarp();
    if (!l) p[0] = -K;
    if (l < lanes) {
        int a = 0;
        while (a < K && y[a] == d[a]) ++a;
        int *out = ids + NANO_OUT_OFF + 16 * l;
        out[0] = a;
        for (int j = 0; j < 8; ++j) out[1 + j] = y[j];
        for (int j = 0; j < 7; ++j) out[9 + j] = d[j];
        for (int j = 0; j < K; ++j) {
            ids[l * K + j] = unsigned(y[j]) < 262144u ? y[j] : 0;
        }
    }
}
// Save committed target hidden x[(l*S + a)*D] into prev[slot] and pack x[(l*S + 0..K-1)*D]
// into prime[l*K + 0..K-1] for MTP KV priming.
extern "C" __global__ void nano_lanes_hidden_k(
    const B *x, B *prev, B *prime, const int *ids, const int *p, int K
) {
    int l = blockIdx.x, slot = p[2 + 4 * l], t = threadIdx.x;
    int a = ids[NANO_OUT_OFF + 16 * l], s = K + 1;
    for (int j = t; j < D; j += 256) {
        prev[slot * D + j] = x[(l * s + a) * D + j];
        for (int r = 0; r < K; ++r) {
            prime[(l * K + r) * D + j] = x[(l * s + r) * D + j];
        }
    }
}
// Copy winning recurrent+conv snapshot k_snap[l*4 + a] -> active state bank for lane l.
// Works for both (n=1, K<=7 -> slots 0..7) and (n=2, K<=3 -> slots 0..3, 4..7).
// Grid: (256, lanes, 1), Block: (256, 1, 1). NANO_REC is a multiple of 16 bytes.
extern "C" __global__ void nano_lanes_commit_snap(
    unsigned char *recurrent, unsigned char *saved, const unsigned char *k_snap,
    const int *ids, const int *p
) {
    int l = blockIdx.y, slot = p[2 + 4 * l], parity = p[5 + 4 * l];
    int a = ids[NANO_OUT_OFF + 16 * l];
    uint4 *dst = reinterpret_cast<uint4 *>((parity ? saved : recurrent) + size_t(slot) * NANO_REC);
    const uint4 *src = reinterpret_cast<const uint4 *>(k_snap + size_t(l * 4 + a) * NANO_REC);
    constexpr size_t VECS = size_t(NANO_REC) / 16u;
    size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
    size_t stride = (size_t)gridDim.x * 256u;
    for (; idx < VECS; idx += stride) dst[idx] = src[idx];
}
