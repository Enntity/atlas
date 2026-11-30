// SPDX-License-Identifier: AGPL-3.0-only

//! Cascade shared-prefix attention launcher and prefix-range detector for
//! Inkling 2 multi-sequence decode/verify batches.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::attn_ops::FlashDecode;
use super::ops::{Inkling2Kernels, u32_of};

/// Shared `[k_start, k_end)` key range (multiples of 64) common to every
/// sequence in the batch with zero causal/window masking and zero relative bias.
pub(crate) fn cascade_prefix_range(
    seqs: &[(usize, &[u32])],
    rows_per_seq: usize,
    bs: usize,
    sliding_window: usize,
    rel_extent: usize,
) -> Option<(usize, usize)> {
    if seqs.len() < 16 || bs == 0 {
        return None;
    }
    let first_tbl = seqs[0].1;
    let mut common_blocks = first_tbl.len();
    let mut min_q = seqs[0].0;
    let mut max_q = seqs[0].0 + rows_per_seq.saturating_sub(1);
    for &(start, tbl) in &seqs[1..] {
        min_q = min_q.min(start);
        max_q = max_q.max(start + rows_per_seq.saturating_sub(1));
        common_blocks = common_blocks.min(tbl.len());
        let mut k = 0usize;
        while k < common_blocks && first_tbl[k] == tbl[k] {
            k += 1;
        }
        common_blocks = k;
        if common_blocks == 0 {
            return None;
        }
    }
    let k_end = (common_blocks * bs).min(min_q.saturating_sub(rel_extent) + 1) & !63usize;
    let k_start = if sliding_window > 0 {
        (max_q + 1).saturating_sub(sliding_window).next_multiple_of(64)
    } else {
        0
    };
    (k_end >= k_start + 128).then_some((k_start, k_end))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_prefix(
    gpu: &dyn GpuBackend,
    k: &Inkling2Kernels,
    a: &FlashDecode,
    partials: DevicePtr,
    k_start: usize,
    k_end: usize,
    k_bounds: DevicePtr,
    stream: u64,
) -> Result<()> {
    let total_rows = a.num_seqs * a.rows_per_seq;
    let m_q = total_rows * (a.heads / a.kv_heads);
    KernelLaunch::new(gpu, k.flash_prefix)
        .grid([
            u32_of(m_q.div_ceil(64), "prefix q tiles")?,
            u32_of(a.kv_heads, "kv heads")?,
            1,
        ])
        .block([128, 1, 1])
        .arg_ptr(a.q)
        .arg_ptr(a.k_cache)
        .arg_ptr(a.v_cache)
        .arg_ptr(partials)
        .arg_ptr(a.block_tables)
        .arg_u32(u32_of(total_rows, "total rows")?)
        .arg_u32(u32_of(k_start, "k_start")?)
        .arg_u32(u32_of(k_end, "k_end")?)
        .arg_u32(u32_of(a.heads, "heads")?)
        .arg_u32(u32_of(a.kv_heads, "kv heads")?)
        .arg_u32(u32_of(a.block_size, "block size")?)
        .arg_u32(u32_of(a.q_stride, "q stride")?)
        .arg_f32((a.head_dim as f32).powf(-0.5))
        .arg_ptr(k_bounds)
        .launch(stream)
}

#[cfg(test)]
mod tests {
    use super::cascade_prefix_range;

    #[test]
    fn detects_shared_global_and_swa_ranges() {
        let shared: Vec<u32> = (10..164).collect(); // 154 blocks = 2464 tokens
        let mut tables: Vec<Vec<u32>> = (0..16)
            .map(|i| {
                let mut t = shared.clone();
                t.extend([1000 + i * 4, 1001 + i * 4, 1002 + i * 4]);
                t
            })
            .collect();
        let seqs: Vec<(usize, &[u32])> = tables
            .iter()
            .enumerate()
            .map(|(i, t)| (2500 + (i % 4), t.as_slice()))
            .collect();
        // Global: [0, 2368) (2500 - 128 + 1 = 2373 -> 2368)
        assert_eq!(
            cascade_prefix_range(&seqs, 5, 16, 0, 128),
            Some((0, 2368))
        );
        // SWA (window=1024): max_q = 2503 + 4 = 2507 -> (2508 - 1024).next_multiple_of(64) = 1536
        assert_eq!(
            cascade_prefix_range(&seqs, 5, 16, 1024, 128),
            Some((1536, 2368))
        );
        // Divergent block 0 disables cascade completely
        tables[7][0] = 9999;
        let seqs_div: Vec<(usize, &[u32])> = tables
            .iter()
            .map(|t| (2500, t.as_slice()))
            .collect();
        assert_eq!(cascade_prefix_range(&seqs_div, 5, 16, 0, 128), None);
    }
}
