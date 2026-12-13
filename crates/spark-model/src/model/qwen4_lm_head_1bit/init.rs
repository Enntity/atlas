// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qwen4_lm_head_1bit.rs` (AGPL-3.0-only) and
// ALDRISE Engine `q4_weight_loader.cpp` (Apache-2.0).

//! Load-time vocab partitioning and GPU quantization for `qwen4_lm_head_1bit`.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{
    ALIGN_BYTES, CUDA_MODULE, LMHEAD_HOT_VOCAB_FILE_ENV, LmHead1BitKernels, LmHead1BitState,
    MAX_ROWS, STATE, SUPPORTED_HIDDEN, ScratchLayout, align_up, enabled,
};

/// Pinned Qwen4 XML/tool-call/delimiter token IDs always placed in the 3-bit hot tier.
pub(super) const PINNED_TOOL_TOKS: &[i32] = &[
    1, 11, 14, 25, 27, 28, 29, 58, 60, 90, 92, 198, 271, 510, 1628, 15229, 15449, 15704, 79114,
    248058, 248059, 248068, 248069,
];

/// Disjoint hot (3-bit) and cold (1-bit) vocab partition, both multiples of 128.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VocabPartition {
    pub(super) hot_ids: Vec<i32>,
    pub(super) cold_ids: Vec<i32>,
}

/// Builds the disjoint hot/cold vocab partition, interleaving hot IDs across
/// 128-row tiles so every persistent CTA sees balanced hot rows.
pub(super) fn build_hot_cold_vocab_partition(
    vocab_size: usize,
    freq_hot: &[i32],
) -> Result<VocabPartition> {
    ensure!(
        vocab_size >= 256,
        "qwen4_lm_head_1bit requires vocab_size >= 256, got {vocab_size}"
    );
    let mut is_hot = vec![false; vocab_size];
    let mut hot_ordered = Vec::with_capacity(34_000.min(vocab_size));

    {
        let mut push_hot = |gid: i32| {
            if gid >= 0 {
                let idx = gid as usize;
                if idx < vocab_size && !is_hot[idx] {
                    is_hot[idx] = true;
                    hot_ordered.push(gid);
                }
            }
        };

        if freq_hot.is_empty() {
            let fallback_n = 32_768.min(vocab_size);
            for gid in 0..fallback_n {
                push_hot(gid as i32);
            }
        } else {
            for &gid in freq_hot {
                push_hot(gid);
            }
        }
        for &gid in PINNED_TOOL_TOKS {
            push_hot(gid);
        }
        let tail_start = vocab_size.saturating_sub(384);
        for gid in tail_start..vocab_size {
            push_hot(gid as i32);
        }
    }

    let max_hot_aligned = (vocab_size / 128) * 128;
    let hot_pad_target = hot_ordered
        .len()
        .div_ceil(128)
        .saturating_mul(128)
        .max(128)
        .min(max_hot_aligned);
    for (gid, hot) in is_hot.iter_mut().enumerate() {
        if hot_ordered.len() >= hot_pad_target {
            break;
        }
        if !*hot {
            *hot = true;
            hot_ordered.push(gid as i32);
        }
    }
    hot_ordered.truncate(hot_pad_target);
    is_hot.fill(false);
    for &gid in &hot_ordered {
        is_hot[gid as usize] = true;
    }

    let hot_total = hot_ordered.len();
    ensure!(
        hot_total.is_multiple_of(128),
        "internal error: hot_total={hot_total} not divisible by 128"
    );
    let hot_tiles = hot_total / 128;
    let mut hot_ids = vec![0i32; hot_total];
    for (idx, &gid) in hot_ordered.iter().enumerate() {
        hot_ids[(idx % hot_tiles) * 128 + (idx / hot_tiles)] = gid;
    }

    let cold_valid = vocab_size - hot_total;
    let cold_padded = cold_valid.div_ceil(128).saturating_mul(128);
    let mut cold_ids = Vec::with_capacity(cold_padded);
    for (gid, &hot) in is_hot.iter().enumerate() {
        if !hot {
            cold_ids.push(gid as i32);
        }
    }
    cold_ids.resize(cold_padded, -1);
    ensure!(
        cold_ids.len() == cold_padded && cold_padded.is_multiple_of(128),
        "internal error: cold_padded={} mismatch",
        cold_ids.len()
    );

    Ok(VocabPartition { hot_ids, cold_ids })
}

fn load_hot_vocab_file(path: &Path) -> Option<Vec<i32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut ids = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        ids.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some(ids)
}

#[inline]
fn to_le_bytes(ids: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

/// Eagerly builds the GPU tiered 3-bit hot + 1-bit cold index and pre-allocates
/// fixed verify scratch for `M <= 64` from the resident BF16 `lm_head.weight`.
pub(crate) fn ensure_ready(
    gpu: &dyn GpuBackend,
    lm_bf16: DevicePtr,
    vocab_size: usize,
    hidden: usize,
    draft_dir_hint: Option<&Path>,
    stream: u64,
) -> Result<()> {
    super::super::qwen4_lm_head_q2::ensure_ready(gpu, lm_bf16, vocab_size, hidden, stream)?;
    if !enabled() {
        return Ok(());
    }
    if let Some(existing) = STATE.get() {
        ensure!(
            existing.lm_bf16_key == lm_bf16.0 && existing.vocab_size == vocab_size,
            "qwen4_lm_head_1bit already initialized for a different lm_head weight"
        );
        return Ok(());
    }
    if !SUPPORTED_HIDDEN.contains(&hidden) || lm_bf16.is_null() || vocab_size < 256 {
        tracing::warn!(
            hidden,
            vocab_size,
            lm_bf16_null = lm_bf16.is_null(),
            "ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1 ignored (requires resident BF16 H in {:?}, V>=256)",
            SUPPORTED_HIDDEN
        );
        return Ok(());
    }

    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(CUDA_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {CUDA_MODULE}::{name}"))
    };

    let hot_amax_k = req("qwen4_lm_head_hot_amax_k")?;
    let quant_hot_k = req("qwen4_lm_head_quant_hot_3bit_k")?;
    let quant_cold_k = req("qwen4_lm_head_quant_cold_1bit_k")?;
    let kernels = LmHead1BitKernels {
        had32_prerot: req("qwen4_lm_head_had32_prerot_k")?,
        tc_top32_m8: req("qwen4_lm_head_1bit_tc_top32_m8")?,
        tc_top32_m16: req("qwen4_lm_head_1bit_tc_top32_m16")?,
        tc_top32_m24: req("qwen4_lm_head_1bit_tc_top32_m24")?,
        tc_top32_m32: req("qwen4_lm_head_1bit_tc_top32_m32")?,
        merge_top128: req("qwen4_lm_head_merge_top128_k")?,
        bf16_refine: req("qwen4_lm_head_bf16_refine_k")?,
        argmax_top128: req("qwen4_lm_head_argmax_top128_k")?,
    };

    let freq_hot = std::env::var_os(LMHEAD_HOT_VOCAB_FILE_ENV)
        .filter(|v| !v.is_empty())
        .and_then(|p| load_hot_vocab_file(Path::new(&p)))
        .or_else(|| {
            draft_dir_hint.and_then(|d| {
                load_hot_vocab_file(&d.join("vocab_q4_32768_hot.bin"))
                    .or_else(|| load_hot_vocab_file(&d.join("vocab_q4_dspark_32768.bin")))
            })
        })
        .unwrap_or_default();
    let used_freq_file = !freq_hot.is_empty();

    let part = build_hot_cold_vocab_partition(vocab_size, &freq_hot)?;
    let hot_total = part.hot_ids.len();
    let cold_rows = part.cold_ids.len();

    let num_sg = hidden / 128;
    let q3_bytes = (hot_total / 32) * num_sg * 3 * 32 * 16;
    let s3_bytes = (hot_total / 32) * num_sg * 32 * 4;
    let hot_ids_bytes = hot_total * 4;
    let q1_bytes = (cold_rows / 32) * num_sg * 32 * 16;
    let rs1_bytes = cold_rows * 2;
    let cold_ids_bytes = cold_rows * 4;

    let mut idx_off = 0usize;
    let q3_off = idx_off;
    idx_off = align_up(idx_off + q3_bytes, ALIGN_BYTES);
    let s3_off = idx_off;
    idx_off = align_up(idx_off + s3_bytes, ALIGN_BYTES);
    let hot_ids_off = idx_off;
    idx_off = align_up(idx_off + hot_ids_bytes, ALIGN_BYTES);
    let q1_off = idx_off;
    idx_off = align_up(idx_off + q1_bytes, ALIGN_BYTES);
    let rs1_off = idx_off;
    idx_off = align_up(idx_off + rs1_bytes, ALIGN_BYTES);
    let cold_ids_off = idx_off;
    idx_off = align_up(idx_off + cold_ids_bytes, ALIGN_BYTES);
    let index_total_bytes = idx_off;

    let index_base = gpu.alloc(index_total_bytes)?;
    let w_q3_hot = index_base.offset(q3_off);
    let w_s3_hot = index_base.offset(s3_off);
    let w_hot_ids = index_base.offset(hot_ids_off);
    let w_q1 = index_base.offset(q1_off);
    let w_rs1 = index_base.offset(rs1_off);
    let w_cold_ids = index_base.offset(cold_ids_off);

    gpu.copy_h2d(&to_le_bytes(&part.hot_ids), w_hot_ids)?;
    gpu.copy_h2d(&to_le_bytes(&part.cold_ids), w_cold_ids)?;

    let amax_dev = gpu.alloc(ALIGN_BYTES)?;
    gpu.memset(amax_dev, 0, 4)?;
    KernelLaunch::new(gpu, hot_amax_k)
        .grid([hot_total as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(lm_bf16)
        .arg_ptr(w_hot_ids)
        .arg_ptr(amax_dev)
        .arg_i32(hot_total as i32)
        .launch(stream)?;
    gpu.synchronize(stream)?;
    let mut amax_host = [0u8; 4];
    gpu.copy_d2h(amax_dev, &mut amax_host)?;
    let _ = gpu.free(amax_dev);
    let amax = f32::from_bits(u32::from_le_bytes(amax_host));
    let ws2_3b = (amax / (2.15195_f32 * 448.0_f32)).max(1e-12_f32);

    KernelLaunch::new(gpu, quant_hot_k)
        .grid([hot_total as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(lm_bf16)
        .arg_ptr(w_hot_ids)
        .arg_ptr(w_q3_hot)
        .arg_ptr(w_s3_hot)
        .arg_i32(hot_total as i32)
        .arg_f32(ws2_3b)
        .launch(stream)?;

    if cold_rows > 0 {
        KernelLaunch::new(gpu, quant_cold_k)
            .grid([cold_rows as u32, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(lm_bf16)
            .arg_ptr(w_cold_ids)
            .arg_ptr(w_q1)
            .arg_ptr(w_rs1)
            .arg_i32(cold_rows as i32)
            .launch(stream)?;
    }

    let scratch = ScratchLayout::compute(MAX_ROWS, hidden);
    let scratch_base = gpu.alloc(scratch.total_bytes)?;
    gpu.memset(scratch_base, 0, scratch.total_bytes)?;
    gpu.synchronize(stream)?;

    let state = LmHead1BitState {
        lm_bf16_key: lm_bf16.0,
        hidden,
        vocab_size,
        padded_vocab_size: hot_total + cold_rows,
        hot_total,
        ws2_3b,
        kernels,
        w_q3_hot,
        w_s3_hot,
        w_hot_ids,
        w_q1,
        w_rs1,
        w_cold_ids,
        scratch_base,
        scratch,
    };

    if STATE.set(state).is_err() {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(index_base);
    } else {
        tracing::info!(
            "QWEN4_LMHEAD_1BIT_REFINE_READY vocab={} hot_rows={} cold_rows={} freq_vocab={} \
             ws2_3b={:.6e} index_mib={:.2} scratch_mib={:.2}",
            vocab_size,
            hot_total,
            cold_rows,
            used_freq_file,
            ws2_3b,
            index_total_bytes as f64 / (1024.0 * 1024.0),
            scratch.total_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}
