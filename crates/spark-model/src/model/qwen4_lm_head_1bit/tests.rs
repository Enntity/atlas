// SPDX-License-Identifier: AGPL-3.0-only

use super::init::{PINNED_TOOL_TOKS, build_hot_cold_vocab_partition};
use super::{ALIGN_BYTES, MAX_ROWS, SUPPORTED_HIDDEN, ScratchLayout};

#[test]
fn vocab_partition_is_disjoint_complete_and_aligned() {
    let vocab = 248_320usize;
    let fake_freq: Vec<i32> = (0..32_768).map(|i| (i * 7) % (vocab as i32)).collect();
    let part = build_hot_cold_vocab_partition(vocab, &fake_freq).unwrap();
    assert_eq!(part.hot_ids.len() % 128, 0);
    assert_eq!(part.cold_ids.len() % 128, 0);
    assert_eq!(part.hot_ids.len() + part.cold_ids.len(), vocab);

    let mut seen = vec![false; vocab];
    for &id in part.hot_ids.iter().chain(part.cold_ids.iter()) {
        let idx = usize::try_from(id).unwrap();
        assert!(!seen[idx], "duplicate vocab id {idx}");
        seen[idx] = true;
    }
    assert!(seen.into_iter().all(|v| v));
    let hot_set: std::collections::HashSet<i32> = part.hot_ids.iter().copied().collect();
    for &tok in PINNED_TOOL_TOKS {
        assert!(hot_set.contains(&tok));
    }
    for tok in (vocab - 384)..vocab {
        assert!(hot_set.contains(&(tok as i32)));
    }
}

#[test]
fn vocab_partition_handles_unaligned_qwen4_vocab_248077() {
    let vocab = 248_077usize;
    let fake_freq: Vec<i32> = (0..32_768).map(|i| (i * 7) % (vocab as i32)).collect();
    let part = build_hot_cold_vocab_partition(vocab, &fake_freq).unwrap();
    assert_eq!(part.hot_ids.len() % 128, 0);
    assert_eq!(part.cold_ids.len() % 128, 0);
    let mut seen = vec![false; vocab];
    let mut pad_count = 0usize;
    for &id in part.hot_ids.iter().chain(part.cold_ids.iter()) {
        if id < 0 {
            pad_count += 1;
            continue;
        }
        let idx = usize::try_from(id).unwrap();
        assert!(!seen[idx], "duplicate vocab id {idx}");
        seen[idx] = true;
    }
    assert!(seen.into_iter().all(|v| v));
    assert!(pad_count < 128);
}

#[test]
fn scratch_layout_aligned_and_compact() {
    for &h in SUPPORTED_HIDDEN {
        let s = ScratchLayout::compute(MAX_ROWS, h);
        assert_eq!(s.x_had_h2_off % ALIGN_BYTES, 0);
        assert_eq!(s.x_sc_off % ALIGN_BYTES, 0);
        assert_eq!(s.cta_top32_off % ALIGN_BYTES, 0);
        assert_eq!(s.cand_ids_off % ALIGN_BYTES, 0);
        assert_eq!(s.cand_vals_off % ALIGN_BYTES, 0);
        assert!(s.total_bytes < 6 * 1024 * 1024);
    }
}
