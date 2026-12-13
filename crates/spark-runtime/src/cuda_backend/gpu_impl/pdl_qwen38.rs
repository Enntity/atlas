// SPDX-License-Identifier: AGPL-3.0-only

//! Qwen3.8-27B PDL kernel lists (`ATLAS_QWEN38_PDL=1` prefill and
//! `ATLAS_QWEN38_PDL_DECODE=1` decode).

/// Qwen3.8-27B (`ATLAS_QWEN38_PDL=1`, kernels of qwen3.6-27b's tree): the
/// dense prefill GEMMs with their activation quantizers and the GDN BA gates
/// (`dense_bf16mma_prefill.cu`, `gdn_ba_gates_prefill.cu`), and the prefill
/// glue that already enters first. The prefill norms, the GDN scan and conv,
/// and prefill attention are not PDL-entered: a listed kernel after one of
/// them launches when it completes. The decode chain has its own switch
/// ([`QWEN38_PDL_DECODE_KERNELS`]).
pub(super) const QWEN38_PDL_KERNELS: &[&str] = &[
    "dense_bf16mma_gate_up_silu",
    "dense_bf16mma_nvfp4",
    "dense_bf16mma_fp8",
    "dense_w4a4_gate_up_silu",
    "dense_w4a4_nvfp4",
    "dense_w4a8_gate_up_silu",
    "dense_w4a8_nvfp4",
    "dense_w4a8_gate_up_silu_mx",
    "dense_w4a8mx_nvfp4",
    "dense_w4a8ws_gate_up_silu",
    "dense_w4a8ws_nvfp4",
    "dense_w4a4ws_gate_up_silu",
    "dense_w4a4ws_nvfp4",
    "dense_w4a4wsl_gate_up_silu",
    "dense_w4a4wsl_nvfp4",
    "dense_w8a8_fp8",
    "dense_w8a8_fp8t",
    "dl_quant_nvfp4",
    "dl_quant_fp8",
    "gdn_ba_gates_prefill",
    "gdn_ba_gates_prefill_small",
    "bf16_residual_add",
    "rope_forward_mrope_interleaved",
    "reshape_and_cache_flash",
];

/// Qwen3.8-27B decode (`ATLAS_QWEN38_PDL_DECODE=1`, independent of
/// `ATLAS_QWEN38_PDL`): the single-token chain of a GDN layer, an attention
/// layer (FP8 and BF16 KV) and the dense FFN, the final norm and the LM head,
/// each `atlas_pdl_enter()` first. PDL is a property of the kernel, so a
/// listed kernel also launches with PDL where prefill or verify calls it.
/// Not listed: argmax and sampling (after the graph, behind a copy) and the
/// arms a default decode does not take (`--gdn-fused-norm`,
/// `ATLAS_NO_DECODE_SPLIT_SILU`, the TC/batch GEMV tiers).
pub(super) const QWEN38_PDL_DECODE_KERNELS: &[&str] = &[
    // Layer input norm and the residual + post-mixer norm.
    "rms_norm_residual",
    "residual_add_rms_norm",
    // GDN mixer: projections (FP8 block / NVFP4 / per-row FP8 / BF16), the
    // four small kernels.
    "w8a16_gemv",
    "w4a16_gemv",
    "w4a16_gemv_sw",
    "dense_gemv_fp8w",
    "dense_gemv_bf16",
    "dense_gemv_ba_gates",
    "causal_conv1d_update_l2norm_f32",
    "gated_delta_rule_decode_f32",
    "gated_rms_norm_f32_input",
    // Their fused twin (ATLAS_QWEN38_DECODE_FUSE).
    "qwen35_gdn_decode_fused",
    // Attention mixer: Q+gate and K/V GEMVs, q/k norm, MRoPE, the KV write
    // and paged decode attention (split-K and its reduce), the output gate.
    "w4a16_gemv_qg",
    "w4a16_gemv_dual",
    "rms_norm",
    "rope_forward_mrope_interleaved",
    "reshape_and_cache_flash",
    "reshape_and_cache_flash_fp8",
    "paged_decode_attn",
    "paged_decode_attn_fp8",
    "paged_decode_attn_splitk_fp8",
    "paged_decode_attn_reduce_fp8",
    "sigmoid_gate_mul",
    // Dense FFN: gate/up, SiLU-mul, down (the plain and `_sw` arms), and the
    // residual add.
    "w4a16_gemv_dual_sw",
    "moe_silu_mul",
    "bf16_residual_add",
    // The row-invariant tensor-core twins of the GEMVs above
    // (ATLAS_SKINNY_MMA), which take their place in decode and verify.
    "skinny_w4a16_t1",
    "skinny_w4a16_t2",
    "skinny_qg_t1",
    "skinny_qg_t2",
    "skinny_w8a16_t1",
    "skinny_w8a16_t2",
    // Their wide arms past 16 rows (batched decode and verify).
    "skinny_w4a16_w4",
    "skinny_w4a16_w8",
    "skinny_w4a16_w16",
    "skinny_w4a16_x8",
    "skinny_qg_w4",
    "skinny_qg_w8",
    "skinny_qg_w16",
    "skinny_qg_x8",
    "skinny_w8a16_w4",
    "skinny_w8a16_w8",
    "skinny_w8a16_w16",
];
