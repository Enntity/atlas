// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from ALDRISE Q4-DSpark-16 (Apache-2.0) and Flux Engine `dflash2_conv.rs` (AGPL-3.0-only).

//! GPU kernel dispatch wrappers for ALDRISE `Q4-DSpark-16` (`dspark16_head.cu`):
//! - `dspark16_add_bf16_inplace` (`fc(tap5) + fc_hc4(hn)` before `hidden_norm`)
//! - `dspark16_quantize_succ_cb_i8` (load-time symmetric per-row INT8 codebook quantization)
//! - `dspark16_prep_slot_projs` (fused `d_hp`, `d_q34`, `d_q56` projections)
//! - `dspark16_engram56_markov_vec_batched` (Dual-Gated 8-Table WideEngram-56 + Markov)
//! - `dspark16_dp4a_score_topk_batched` / `dspark16_dp4a_score_topk_multi_b` (INT8 DP4A scoring)
//! - `dspark16_topk_reduce_batched` (global Top-16 reduction, sub_ids remap, rolling history shift)
//! - `dspark16_prep_pass2` (optional 2-pass unmask preparation)

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// In-place BF16 vector add: `dst[i] = bf16(dst[i] + add[i])` for `i < n_elems`.
pub fn dspark16_add_bf16_inplace(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    dst: DevicePtr,
    add: DevicePtr,
    n_elems: u64,
    stream: u64,
) -> Result<()> {
    if n_elems == 0 {
        return Ok(());
    }
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_add_bf16_inplace requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        !dst.is_null() && !add.is_null(),
        "dspark16_add_bf16_inplace pointers must be non-null"
    );
    let vec8 = n_elems.div_ceil(8);
    let grid_x = u32::try_from(vec8.div_ceil(256))
        .map_err(|_| anyhow::anyhow!("dspark16_add_bf16_inplace grid exceeds u32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(dst)
        .arg_ptr(add)
        .arg_u64(n_elems)
        .launch(stream)
}

/// Load-time per-row symmetric INT8 quantization of `sel_succ_cb.weight` `[vocab_sub, 256]` BF16.
pub fn dspark16_quantize_succ_cb_i8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src_bf16: DevicePtr,
    dst_i8: DevicePtr,
    dst_sc: DevicePtr,
    vocab_sub: usize,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_quantize_succ_cb_i8 requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        vocab_sub > 0,
        "dspark16_quantize_succ_cb_i8 requires vocab_sub > 0"
    );
    anyhow::ensure!(
        !src_bf16.is_null() && !dst_i8.is_null() && !dst_sc.is_null(),
        "dspark16_quantize_succ_cb_i8 pointers must be non-null"
    );
    let vocab_i32 = i32::try_from(vocab_sub)
        .map_err(|_| anyhow::anyhow!("dspark16_quantize_succ_cb_i8 vocab_sub exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([vocab_i32 as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(src_bf16)
        .arg_ptr(dst_i8)
        .arg_ptr(dst_sc)
        .arg_i32(vocab_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_prep_slot_projs`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16PrepProjsArgs {
    pub pred_h: DevicePtr,
    pub sel_hidden_proj: DevicePtr,
    pub eng_q_proj: DevicePtr,
    pub eng_q_proj_56: DevicePtr,
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub num_rows: usize,
    pub has_engram: bool,
}

/// Precompute `d_hp [M, 256]`, `d_q34 [M, 64]`, and `d_q56 [M, 64]` across all `M = B * K` slots.
pub fn dspark16_prep_slot_projs(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16PrepProjsArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_prep_slot_projs requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.num_rows > 0,
        "dspark16_prep_slot_projs requires num_rows > 0"
    );
    anyhow::ensure!(
        !args.pred_h.is_null() && !args.sel_hidden_proj.is_null() && !args.d_hp.is_null(),
        "dspark16_prep_slot_projs required pointers must be non-null"
    );
    let m_i32 = i32::try_from(args.num_rows)
        .map_err(|_| anyhow::anyhow!("dspark16_prep_slot_projs num_rows exceeds i32"))?;
    let grid_x = if args.has_engram { 384u32 } else { 256u32 };
    KernelLaunch::new(gpu, kernel)
        .grid([grid_x, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(args.pred_h)
        .arg_ptr(args.sel_hidden_proj)
        .arg_ptr(args.eng_q_proj)
        .arg_ptr(args.eng_q_proj_56)
        .arg_ptr(args.d_hp)
        .arg_ptr(args.d_q34)
        .arg_ptr(args.d_q56)
        .arg_i32(m_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_engram56_markov_vec_batched`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16EngramMarkovArgs {
    pub d_hp: DevicePtr,
    pub d_q34: DevicePtr,
    pub d_q56: DevicePtr,
    pub sel_pred_cb: DevicePtr,
    pub eng_tables: [DevicePtr; 8],
    pub eng_k_proj: DevicePtr,
    pub eng_k_proj_56: DevicePtr,
    pub gate_scale: f32,
    pub gate_bias: f32,
    pub gate_scale_56: f32,
    pub gate_bias_56: f32,
    pub slots_34: usize,
    pub slots_56: usize,
    pub vocab_full: usize,
    pub d_hist_init: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
}

/// Compute quantized symmetric INT8 WideEngram-56 + context-modulated Markov vectors
/// for all `batch_size` sequences at draft position `slot_j`.
pub fn dspark16_engram56_markov_vec_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16EngramMarkovArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_engram56_markov_vec_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0 && args.k_per_seq > 0 && args.slot_j < args.k_per_seq,
        "dspark16_engram56_markov_vec_batched invalid batch/slot geometry"
    );
    anyhow::ensure!(
        !args.d_hp.is_null()
            && !args.sel_pred_cb.is_null()
            && !args.d_hist_init.is_null()
            && !args.d_hist_cur.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null(),
        "dspark16_engram56_markov_vec_batched required pointers must be non-null"
    );
    let slots_34 =
        i32::try_from(args.slots_34).map_err(|_| anyhow::anyhow!("slots_34 exceeds i32"))?;
    let slots_56 =
        i32::try_from(args.slots_56).map_err(|_| anyhow::anyhow!("slots_56 exceeds i32"))?;
    let vocab_full =
        i32::try_from(args.vocab_full).map_err(|_| anyhow::anyhow!("vocab_full exceeds i32"))?;
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([args.batch_size as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(args.d_hp)
        .arg_ptr(args.d_q34)
        .arg_ptr(args.d_q56)
        .arg_ptr(args.sel_pred_cb)
        .arg_ptr(args.eng_tables[0])
        .arg_ptr(args.eng_tables[1])
        .arg_ptr(args.eng_tables[2])
        .arg_ptr(args.eng_tables[3])
        .arg_ptr(args.eng_tables[4])
        .arg_ptr(args.eng_tables[5])
        .arg_ptr(args.eng_tables[6])
        .arg_ptr(args.eng_tables[7])
        .arg_ptr(args.eng_k_proj)
        .arg_ptr(args.eng_k_proj_56)
        .arg_f32(args.gate_scale)
        .arg_f32(args.gate_bias)
        .arg_f32(args.gate_scale_56)
        .arg_f32(args.gate_bias_56)
        .arg_i32(slots_34)
        .arg_i32(slots_56)
        .arg_i32(vocab_full)
        .arg_ptr(args.d_hist_init)
        .arg_ptr(args.d_hist_cur)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_i32(j)
        .arg_i32(k_b)
        .launch(stream)
}

/// Arguments for [`dspark16_dp4a_score_topk_batched`] and [`dspark16_dp4a_score_topk_multi_b`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16Dp4aScoreArgs {
    pub base_bf16: DevicePtr,
    pub sel_succ_i8: DevicePtr,
    pub sel_succ_sc: DevicePtr,
    pub d_ei8: DevicePtr,
    pub d_esc: DevicePtr,
    pub d_temps: DevicePtr,
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
    pub vocab_sub: usize,
}

/// Score all `vocab_sub` sub-vocab rows via INT8 DP4A + base unary logits and emit per-CTA Top-8 & LSE.
pub fn dspark16_dp4a_score_topk_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16Dp4aScoreArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_dp4a_score_topk_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && args.vocab_sub > 0,
        "dspark16_dp4a_score_topk_batched invalid geometry"
    );
    anyhow::ensure!(
        !args.base_bf16.is_null()
            && !args.sel_succ_i8.is_null()
            && !args.sel_succ_sc.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null()
            && !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null(),
        "dspark16_dp4a_score_topk_batched required pointers must be non-null"
    );
    let n_blks = args.vocab_sub.div_ceil(256);
    anyhow::ensure!(
        n_blks <= 128,
        "dspark16_dp4a_score_topk_batched n_blks={n_blks} exceeds 128"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let v_sub =
        i32::try_from(args.vocab_sub).map_err(|_| anyhow::anyhow!("vocab_sub exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([n_blks as u32, args.batch_size as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(args.base_bf16)
        .arg_ptr(args.sel_succ_i8)
        .arg_ptr(args.sel_succ_sc)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(v_sub)
        .launch(stream)
}

/// Multi-sequence weight-sharing variant of [`dspark16_dp4a_score_topk_batched`] for `2 <= B <= 8`.
pub fn dspark16_dp4a_score_topk_multi_b(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16Dp4aScoreArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_dp4a_score_topk_multi_b requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        (2..=8).contains(&args.batch_size)
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && args.vocab_sub > 0,
        "dspark16_dp4a_score_topk_multi_b invalid geometry"
    );
    anyhow::ensure!(
        !args.base_bf16.is_null()
            && !args.sel_succ_i8.is_null()
            && !args.sel_succ_sc.is_null()
            && !args.d_ei8.is_null()
            && !args.d_esc.is_null()
            && !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null(),
        "dspark16_dp4a_score_topk_multi_b required pointers must be non-null"
    );
    let n_blks = args.vocab_sub.div_ceil(256);
    anyhow::ensure!(
        n_blks <= 128,
        "dspark16_dp4a_score_topk_multi_b n_blks={n_blks} exceeds 128"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let v_sub =
        i32::try_from(args.vocab_sub).map_err(|_| anyhow::anyhow!("vocab_sub exceeds i32"))?;
    let b_i32 =
        i32::try_from(args.batch_size).map_err(|_| anyhow::anyhow!("batch_size exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([n_blks as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(args.base_bf16)
        .arg_ptr(args.sel_succ_i8)
        .arg_ptr(args.sel_succ_sc)
        .arg_ptr(args.d_ei8)
        .arg_ptr(args.d_esc)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(v_sub)
        .arg_i32(b_i32)
        .launch(stream)
}

/// Arguments for [`dspark16_topk_reduce_batched`].
#[derive(Debug, Clone, Copy)]
pub struct Dspark16TopkReduceArgs {
    pub d_blk_ids: DevicePtr,
    pub d_blk_vals: DevicePtr,
    pub d_blk_max: DevicePtr,
    pub d_blk_sum: DevicePtr,
    pub d_sub_ids: DevicePtr,
    pub d_hist_cur: DevicePtr,
    pub out_tokens: DevicePtr,
    pub out_probs: DevicePtr,
    pub d_seeds: DevicePtr,
    pub d_step0_pos: DevicePtr,
    pub d_temps: DevicePtr,
    pub d_top_ks: DevicePtr,
    pub d_top_ps: DevicePtr,
    pub d_min_ps: DevicePtr,
    pub batch_size: usize,
    pub slot_j: usize,
    pub k_per_seq: usize,
    pub n_blks: usize,
}

/// Reduce per-CTA Top-8 into global Top-16, map sub-vocab -> full-vocab IDs,
/// write `out_tokens[b, j]` (+ optional `out_probs`), and shift `d_hist_cur` in-place.
pub fn dspark16_topk_reduce_batched(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    args: &Dspark16TopkReduceArgs,
    stream: u64,
) -> Result<()> {
    anyhow::ensure!(
        kernel.0 != 0,
        "dspark16_topk_reduce_batched requires a non-zero kernel handle"
    );
    anyhow::ensure!(
        args.batch_size > 0
            && args.k_per_seq > 0
            && args.slot_j < args.k_per_seq
            && (1..=128).contains(&args.n_blks),
        "dspark16_topk_reduce_batched invalid geometry"
    );
    anyhow::ensure!(
        !args.d_blk_ids.is_null()
            && !args.d_blk_vals.is_null()
            && !args.d_blk_max.is_null()
            && !args.d_blk_sum.is_null()
            && !args.d_sub_ids.is_null()
            && !args.d_hist_cur.is_null()
            && !args.out_tokens.is_null(),
        "dspark16_topk_reduce_batched required pointers must be non-null"
    );
    let j = i32::try_from(args.slot_j).map_err(|_| anyhow::anyhow!("slot_j exceeds i32"))?;
    let k_b =
        i32::try_from(args.k_per_seq).map_err(|_| anyhow::anyhow!("k_per_seq exceeds i32"))?;
    let n_blks = i32::try_from(args.n_blks).map_err(|_| anyhow::anyhow!("n_blks exceeds i32"))?;
    KernelLaunch::new(gpu, kernel)
        .grid([args.batch_size as u32, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(args.d_blk_ids)
        .arg_ptr(args.d_blk_vals)
        .arg_ptr(args.d_blk_max)
        .arg_ptr(args.d_blk_sum)
        .arg_ptr(args.d_sub_ids)
        .arg_ptr(args.d_hist_cur)
        .arg_ptr(args.out_tokens)
        .arg_ptr(args.out_probs)
        .arg_ptr(args.d_seeds)
        .arg_ptr(args.d_step0_pos)
        .arg_ptr(args.d_temps)
        .arg_ptr(args.d_top_ks)
        .arg_ptr(args.d_top_ps)
        .arg_ptr(args.d_min_ps)
        .arg_i32(j)
        .arg_i32(k_b)
        .arg_i32(n_blks)
        .launch(stream)
}
