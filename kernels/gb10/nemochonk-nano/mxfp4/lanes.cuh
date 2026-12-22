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
// Tier-1 in-graph suffix extender: after MTP drafts draft_k tokens (2 or 3), scan this lane's
// recent 4096-token history in L1/L2 (256 threads/lane, ~3 us) for a 4-gram/3-gram match and
// append up to (total_k - draft_k) free continuation tokens into ids[NANO_DRAFT_OFF + 8*l + ..].
// Grid: (lanes, 1, 1), Block: (256, 1, 1).
constexpr int NANO_HIST_CAP = 4096;
extern "C" __global__ void nano_lanes_extend_suffix_k(
    int *ids, const int *p, const int *hist_toks, const int *hist_lens,
    int draft_k, int total_k
) {
    int l = blockIdx.x, tid = threadIdx.x;
    int slot = p[2 + 4 * l];
    if (tid == 0) {
        ids[NANO_DRAFT_OFF + 8 * l + (draft_k - 1)] = ids[l];
    }
    __syncthreads();

    int t0 = p[4 + 4 * l];
    int d0 = ids[NANO_DRAFT_OFF + 8 * l + 0];
    int d1 = draft_k >= 2 ? ids[NANO_DRAFT_OFF + 8 * l + 1] : 0;
    int d2 = draft_k >= 3 ? ids[NANO_DRAFT_OFF + 8 * l + 2] : 0;

    const int *h = hist_toks + size_t(slot) * NANO_HIST_CAP;
    int hlen = hist_lens[slot];
    if (hlen > NANO_HIST_CAP) hlen = NANO_HIST_CAP;

    int q0 = (draft_k >= 3) ? d2 : d1;
    int q1 = (draft_k >= 3) ? d1 : d0;
    int q2 = (draft_k >= 3) ? d0 : t0;
    int q3 = (draft_k >= 3) ? t0 : ((hlen >= 2) ? h[hlen - 2] : -1);

    unsigned int best = 0u;
    if (hlen >= 5 && draft_k >= 2) {
        for (int i = tid + 2; i < hlen - 1; i += 256) {
            if (h[i] == q0 && h[i - 1] == q1 && h[i - 2] == q2) {
                unsigned int bonus = (i >= 3 && h[i - 3] == q3) ? (1u << 20) : 0u;
                unsigned int sc = bonus | (unsigned int)i;
                if (sc > best) best = sc;
            }
        }
    }

    // Warp-level max reduction then block-level across 8 warps.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned int o = __shfl_down_sync(0xffffffffu, best, off);
        if (o > best) best = o;
    }
    __shared__ unsigned int sm_best[8];
    if ((tid & 31) == 0) sm_best[tid >> 5] = best;
    __syncthreads();
    if (tid == 0) {
        unsigned int win = 0u;
        for (int w = 0; w < 8; ++w) {
            if (sm_best[w] > win) win = sm_best[w];
        }
        int tail = total_k - draft_k;
        int bp = (int)(win & 0xFFFFFu);
        for (int j = 0; j < tail; ++j) {
            int tok = (win != 0u && bp + 1 + j < hlen) ? h[bp + 1 + j] : 0;
            ids[NANO_DRAFT_OFF + 8 * l + draft_k + j] = (unsigned(tok) < 262144u) ? tok : 0;
        }
    }
}
// Pack S = K + 1 verification tokens per lane from pre-populated ids[NANO_DRAFT_OFF + 8*l + 0..K-1]
// (used by both Tier-0 zero-draft suffix bypass with rewind=0 and Tier-1 hybrid MTP+suffix with
// rewind=draft_k-1). Moves p[3+4*l] to P and sets p[0] = -(K + 1).
extern "C" __global__ void nano_lanes_pack_suffix_k(
    int *ids, int *p, int lanes, int K, int rewind
) {
    int l = threadIdx.x;
    int d[7] = {0, 0, 0, 0, 0, 0, 0};
    int t0 = 0;
    if (l < lanes) {
        t0 = p[4 + 4 * l];
        for (int j = 0; j < K; ++j) d[j] = ids[NANO_DRAFT_OFF + 8 * l + j];
    }
    __syncwarp();
    if (!l) p[0] = -(K + 1);
    if (l < lanes) {
        p[3 + 4 * l] = p[3 + 4 * l] - rewind + 1;
        int s = K + 1;
        ids[l * s] = t0;
        for (int j = 0; j < K; ++j) {
            ids[l * s + 1 + j] = unsigned(d[j]) < 262144u ? d[j] : 0;
        }
    }
}
// Copy winning recurrent+conv snapshot k_snap[l*step + a] -> active state bank for lane l.
// Rows 0 and 1 are written directly into src (a=0) and alt (a=1, host flips parity), so
// a < 2 commits with ZERO bytes copied! Only a >= 2 copies k_snap[l*step + a] -> src.
// Grid: (256, lanes, 1), Block: (256, 1, 1). NANO_REC is a multiple of 16 bytes.
extern "C" __global__ void nano_lanes_commit_snap(
    unsigned char *recurrent, unsigned char *saved, const unsigned char *k_snap,
    const int *ids, const int *p
) {
    int l = blockIdx.y;
    int a = ids[NANO_OUT_OFF + 16 * l];
    if (a < 2) return;
    int slot = p[2 + 4 * l], parity = p[5 + 4 * l];
    int snap_stride = (-p[0]) + 1;
    uint4 *dst = reinterpret_cast<uint4 *>((parity ? saved : recurrent) + size_t(slot) * NANO_REC);
    const uint4 *src = reinterpret_cast<const uint4 *>(k_snap + size_t(l * snap_stride + a) * NANO_REC);
    constexpr size_t VECS = size_t(NANO_REC) / 16u;
    size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
    size_t stride = (size_t)gridDim.x * 256u;
    for (; idx < VECS; idx += stride) dst[idx] = src[idx];
}

// DFlash2 single-lane pack for K in 1..15 (S = K + 1 <= 16 verification tokens).
// Drafted tokens live at ids[NANO_DRAFT_OFF .. NANO_DRAFT_OFF + K - 1].
// Moves p[3] from P - 1 to P and sets p[0] = -(K + 1).
extern "C" __global__ void nano_lanes_pack_df2(int *ids, int *p, int K) {
    if (threadIdx.x != 0) return;
    int t0 = p[4];
    int d[15];
    for (int j = 0; j < K; ++j) d[j] = ids[NANO_DRAFT_OFF + j];
    p[0] = -(K + 1);
    p[3] = p[3] + 1;
    ids[0] = t0;
    for (int j = 0; j < K; ++j) {
        ids[1 + j] = unsigned(d[j]) < 262144u ? d[j] : 0;
    }
}

// DFlash2 single-lane pick for K in 1..15: compare y[0..K] against d[0..K-1],
// publish [a, y0..y15] at ids[NANO_OUT_OFF .. NANO_OUT_OFF + 16], and set p[0] = -K
// so nano_lanes_commit_snap reads snap_stride = K + 1 identically.
extern "C" __global__ void nano_lanes_pick_df2(int *ids, int *p, int K) {
    if (threadIdx.x != 0) return;
    int s = K + 1;
    int y[16];
    int d[15];
    for (int j = 0; j < s; ++j) y[j] = ids[j];
    for (int j = 0; j < K; ++j) d[j] = ids[NANO_DRAFT_OFF + j];
    int a = 0;
    while (a < K && y[a] == d[a]) ++a;
    p[0] = -K;
    int *out = ids + NANO_OUT_OFF;
    out[0] = a;
    for (int j = 0; j < s; ++j) out[1 + j] = y[j];
}

// Tree-DFlash2 pack: loads S <= 16 DFS pre-order tree tokens from tree_meta[288..288+S]
// (row 0 uses p[4] = committed anchor), sets p[0] = -S and advances p[3] from P-1 to P.
extern "C" __global__ void nano_tree_pack(int *ids, int *p, const int *tree_meta, int S) {
    if (threadIdx.x != 0) return;
    int t0 = p[4];
    const int *tree_toks = tree_meta + 288;
    p[0] = -S;
    p[3] = p[3] + 1;
    ids[0] = t0;
    for (int r = 1; r < S; ++r) {
        int tok = tree_toks[r];
        ids[r] = unsigned(tok) < 262144u ? tok : 0;
    }
}

// Tree-DFlash2 greedy tree walk: walks from root 0 along children matching target argmax y[cur],
// publishing [a, y0..ya] at ids[NANO_OUT_OFF..] and winning tree row indices in win_path[0..=a].
extern "C" __global__ void nano_tree_pick_greedy(
    int *ids, int *p, const int *tree_meta, int *win_path, int S
) {
    if (threadIdx.x != 0) return;
    const int *tree_parent = tree_meta;
    const int *tree_toks = tree_meta + 288;
    int y[16];
    for (int r = 0; r < S; ++r) y[r] = ids[r];
    int *out = ids + NANO_OUT_OFF;
    int cur = 0;
    int a = 0;
    win_path[0] = 0;
    out[1] = y[0];
    while (a < S - 1) {
        int want = y[cur];
        int next = -1;
        for (int c = cur + 1; c < S; ++c) {
            if (tree_parent[c] == cur && tree_toks[c] == want) {
                next = c;
                break;
            }
        }
        if (next < 0) break;
        ++a;
        win_path[a] = next;
        out[1 + a] = y[next];
        cur = next;
    }
    out[0] = a;
    p[0] = -(S - 1);
}

// Tree-DFlash2 recurrent state commit: row 0 already wrote a==0 into src; for a >= 1,
// copies k_snap[win_path[a]] directly into src (parity remains unchanged!).
extern "C" __global__ void nano_tree_commit_snap(
    unsigned char *recurrent, unsigned char *saved, const unsigned char *k_snap,
    const int *win_path, const int *ids, const int *p
) {
    int a = ids[NANO_OUT_OFF];
    if (a < 1) return;
    int leaf = win_path[a];
    int slot = p[2], parity = p[5];
    uint4 *dst = reinterpret_cast<uint4 *>((parity ? saved : recurrent) + size_t(slot) * NANO_REC);
    const uint4 *src = reinterpret_cast<const uint4 *>(k_snap + size_t(leaf) * NANO_REC);
    constexpr size_t VECS = size_t(NANO_REC) / 16u;
    size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
    size_t stride = (size_t)gridDim.x * 256u;
    for (; idx < VECS; idx += stride) dst[idx] = src[idx];
}

// Tree-DFlash2 KV cache commit: copies the (a + 1) winning tree KV rows from scratch tree_kv
// [8, 16, 640] BF16 into the lane's main KV bank at positions base_pos .. base_pos + a.
// Grid: (8, 16, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_tree_commit_kv(
    B *kv, const B *tree_kv, const int *p, const int *win_path, const int *ids, int cap
) {
    int layer = blockIdx.x;
    int t = blockIdx.y;
    int a = ids[NANO_OUT_OFF];
    if (t > a) return;
    int slot = p[2], bank_stride = p[1], base_pos = p[3];
    int src_r = win_path[t];
    const B *src = tree_kv + (size_t(layer) * 16u + src_r) * 640u;
    B *dst = kv + (size_t(slot) * bank_stride + size_t(layer) * cap + size_t(base_pos + t)) * 640u;
    for (int i = threadIdx.x; i < 640; i += 256) dst[i] = src[i];
}

// Keep MTP layer-0 KV + prev hidden state 100% synced after Tree-DFlash2 so multi-lane
// requests (e.g. Staggered C4) can immediately resume MTP with zero df2_dirty fallback!
// Saves prev[slot] = x[win_path[a]], packs prime[0..S-1] = x[win_path[min(r, a)]],
// packs ids[0..S-1] = out[1 + min(r, a)], and sets p[0] = -(S - 1) (p[3] is already P).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_tree_prep_prime(
    const B *x, B *prev, B *prime, int *ids, int *p, const int *win_path, int S
) {
    int slot = p[2], t = threadIdx.x;
    int a = ids[NANO_OUT_OFF];
    int k = S - 1;
    int leaf = win_path[a];
    for (int j = t; j < D; j += 256) {
        prev[slot * D + j] = x[leaf * D + j];
        for (int r = 0; r < k; ++r) {
            int src_r = win_path[r < a ? r : a];
            prime[r * D + j] = x[src_r * D + j];
        }
    }
    if (t == 0) {
        p[0] = -k;
        for (int r = 0; r < k; ++r) {
            int tok = ids[NANO_OUT_OFF + 1 + (r < a ? r : a)];
            ids[r] = unsigned(tok) < 262144u ? tok : 0;
        }
    }
}

// Linear DFlash2 equivalent of nano_tree_prep_prime: preserves MTP KV + prev[slot] = x[a].
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nano_df2_prep_prime(
    const B *x, B *prev, B *prime, int *ids, int *p, int K
) {
    int slot = p[2], t = threadIdx.x;
    int a = ids[NANO_OUT_OFF];
    for (int j = t; j < D; j += 256) {
        prev[slot * D + j] = x[a * D + j];
        for (int r = 0; r < K; ++r) {
            int src_r = r < a ? r : a;
            prime[r * D + j] = x[src_r * D + j];
        }
    }
    if (t == 0) {
        p[0] = -K;
        for (int r = 0; r < K; ++r) {
            int tok = ids[NANO_OUT_OFF + 1 + (r < a ? r : a)];
            ids[r] = unsigned(tok) < 262144u ? tok : 0;
        }
    }
}
