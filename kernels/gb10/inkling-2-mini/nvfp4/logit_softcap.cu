// SPDX-License-Identifier: AGPL-3.0-only

// Logit softcapping: logits = cap * tanh(logits / cap), in place on BF16 logits.
// Copied unchanged from gemma-4-26b-a4b/nvfp4/logit_softcap.cu (this repository);
// Inkling 2 Mini caps at final_logit_softcapping = 30.
//
// Grid: (ceil(N/256), 1, 1)  Block: (256, 1, 1); vectorized uint4 (8 BF16/thread).

#include <cuda_bf16.h>

extern "C" __global__ void logit_softcap_bf16(
    __nv_bfloat16* __restrict__ logits,
    unsigned int N,
    float inv_cap,   // 1.0 / cap
    float cap        // softcap value (e.g. 30.0)
) {
    const unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (base >= N) return;
    if (base + 8u <= N && (((unsigned long long)(logits + base)) & 15ull) == 0ull) {
        const uint4 v = *(const uint4*)(logits + base);
        const unsigned int ws[4] = {v.x, v.y, v.z, v.w};
        unsigned int out[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float x0 = __uint_as_float(ws[i] << 16);
            const float x1 = __uint_as_float(ws[i] & 0xffff0000u);
            const __nv_bfloat162 y = __floats2bfloat162_rn(
                cap * tanhf(x0 * inv_cap), cap * tanhf(x1 * inv_cap));
            out[i] = *(const unsigned int*)&y;
        }
        *(uint4*)(logits + base) = make_uint4(out[0], out[1], out[2], out[3]);
    } else {
        for (unsigned int i = base; i < min(base + 8u, N); i++) {
            float x = __bfloat162float(logits[i]);
            logits[i] = __float2bfloat16(cap * tanhf(x * inv_cap));
        }
    }
}
