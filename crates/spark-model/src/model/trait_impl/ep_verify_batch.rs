// SPDX-License-Identifier: AGPL-3.0-only

//! The batched multi-sequence verify (`verify_e`) over a parallel
//! communicator: qwen4_exp at TP=EP=2 under `ATLAS_QWEN4EXP_BATCH_FAST=1` and
//! `ATLAS_QWEN4EXP_EXACT_VERIFY=1` (`model/qwen4exp_batch_fast.rs`).
//!
//! Wire protocol (v2, after the head's scheduler picked the batch):
//!
//! ```text
//! preamble seq_id = n | (R << 16)  (n = batch seqs, R = sum ks)
//! cmd = EP_CMD_VERIFY_BATCH
//! payload[2*n + R] = seq_ids[n] || ks[n] || tokens[R]  (one bulk broadcast)
//!   ... both ranks run `decode_verify_batched_dispatch`: the same layers,
//!       the same row counts, the same collectives in the same order ...
//! accepted[n]  (one bulk broadcast, after the head's picks: drafts accepted
//!               per sequence, in batch order)
//! ```
//!
//! The worker then commits each sequence exactly as the head's
//! `k4_apply_verdict` does (`ep_worker_apply_verdict`: rewind, trim, commit
//! the accepted SSM prefix, roll the PLE carry and the QSA ingest back; a
//! one-row decode row commits its row and trims nothing). The
//! head sends the verdicts once every row has been read and before any
//! commit or re-propose, so nothing the worker waits on can interleave.

use anyhow::{Result, ensure};

use super::super::types::TransformerModel;
use crate::traits::SequenceState;

/// The batched-verify command word.
pub(in crate::model) const EP_CMD_VERIFY_BATCH: u32 = 0xFFFF_FFE6;

/// Pack `(n, r_total)` into the 32-bit preamble word of `EP_CMD_VERIFY_BATCH`.
fn pack_verify_meta(n: usize, r_total: usize) -> Result<u32> {
    ensure!(
        n <= u16::MAX as usize && r_total <= u16::MAX as usize,
        "EP batched verify meta overflow: n={n} R={r_total}"
    );
    Ok((n as u32) | ((r_total as u32) << 16))
}

/// Unpack `(n, r_total)` from the preamble word of `EP_CMD_VERIFY_BATCH`.
fn unpack_verify_meta(word: u32) -> (usize, usize) {
    ((word & 0xFFFF) as usize, (word >> 16) as usize)
}

impl TransformerModel {
    /// Whether the batched verify may run under this model's parallel
    /// communicator: the exact-batching lane with exact verify rows on a
    /// qwen4_exp pair speaking the v2 protocol, MTP (not DFlash).
    pub(in crate::model) fn batched_verify_under_comm(&self) -> bool {
        self.levers.qwen4exp_batch_fast
            && self.levers.qwen4exp_exact_verify
            && self.ep_protocol_v2
            && self.multi_rank_protocol_active()
            && self.dflash_hidden_save.is_none()
    }

    /// Head: announce a batched verify of `seqs` (`ks[i]` rows each, rows in
    /// `tokens` seq-major) so the worker runs the same forward. No-op without
    /// a multi-rank protocol.
    pub(in crate::model) fn ep_broadcast_verify_batch(
        &self,
        tokens: &[u32],
        ks: &[usize],
        seqs: &[&mut SequenceState],
    ) -> Result<()> {
        if !self.multi_rank_protocol_active() {
            return Ok(());
        }
        ensure!(
            self.batched_verify_under_comm(),
            "batched verify under a parallel communicator needs \
             ATLAS_QWEN4EXP_BATCH_FAST=1 + ATLAS_QWEN4EXP_EXACT_VERIFY=1 + ATLAS_EP_PROTOCOL=v2"
        );
        let n = seqs.len();
        let meta_word = pack_verify_meta(n, tokens.len())?;
        let mut payload = Vec::with_capacity(2 * n + tokens.len());
        payload.extend(seqs.iter().map(|s| s.slot_idx as u32));
        payload.extend(ks.iter().map(|&k| k as u32));
        payload.extend_from_slice(tokens);
        self.ep_broadcast_seq_and_cmd(meta_word, EP_CMD_VERIFY_BATCH, true)?;
        self.ep_broadcast_tokens(&payload)?;
        Ok(())
    }

    /// Head: the drafts each sequence of the last batched verify accepted,
    /// in batch order. No-op without a multi-rank protocol.
    pub(in crate::model) fn ep_broadcast_verify_verdicts_impl(
        &self,
        accepted: &[u32],
    ) -> Result<()> {
        if !self.multi_rank_protocol_active() {
            return Ok(());
        }
        self.ep_broadcast_tokens(accepted)?;
        Ok(())
    }

    /// Worker side of [`EP_CMD_VERIFY_BATCH`].
    pub(in crate::model) fn ep_worker_verify_batch(
        &self,
        meta_word: u32,
        slots: &mut [Option<SequenceState>],
    ) -> Result<bool> {
        let (n, r_total) = unpack_verify_meta(meta_word);
        // One sequence: a lone window past its own 4-row verify (`verify_rows.rs`).
        ensure!(
            (1..=slots.len()).contains(&n) && r_total <= super::verify_e2::VERIFY_ROW_CAP,
            "EP batched verify: n={n} (slots={}) R={r_total}",
            slots.len()
        );
        let payload = self.ep_broadcast_tokens(&vec![0u32; 2 * n + r_total])?;
        let seq_ids = &payload[..n];
        let ks: Vec<usize> = payload[n..2 * n].iter().map(|&k| k as usize).collect();
        let ks_sum: usize = ks.iter().sum();
        ensure!(
            // 1 = a decode row; `decode_verify_batched_dispatch` holds the
            // batch to this rank's own row-count gate.
            ks.iter().all(|k| (1..=32).contains(k)) && ks_sum == r_total,
            "EP batched verify: rows {ks:?} sum {ks_sum} != R={r_total}"
        );
        let tokens = &payload[2 * n..];

        let mut refs = self.ep_worker_slot_refs(seq_ids, slots)?;
        let stream = self.gpu.default_stream();
        self.wait_secondary_dispatch()?;
        self.ssm_pool.require_verify_rollback_supported()?;
        for (seq, &k) in refs.iter_mut().zip(&ks) {
            self.mark_gdn_deferred_commit(seq, k)?;
        }
        self.decode_verify_batched_dispatch(tokens, &ks, &mut refs, stream)?;

        let accepted = self.ep_broadcast_tokens(&vec![0u32; n])?;
        let mut row = 0usize;
        for ((seq, &k), &na) in refs.iter_mut().zip(&ks).zip(&accepted) {
            let window = &tokens[row..row + k];
            row += k;
            ensure!(
                (na as usize) < k,
                "EP batched verify: {na} drafts accepted of a {k}-row window"
            );
            self.ep_worker_apply_verdict(seq, window, na as usize)?;
        }
        Ok(true)
    }

    /// `&mut` to the addressed slots, in `seq_ids` order (bounds and
    /// duplicates checked before any state is touched).
    pub(in crate::model) fn ep_worker_slot_refs<'a>(
        &self,
        seq_ids: &[u32],
        slots: &'a mut [Option<SequenceState>],
    ) -> Result<Vec<&'a mut SequenceState>> {
        let mut seen = std::collections::HashSet::new();
        for &id in seq_ids {
            ensure!(
                (id as usize) < slots.len() && seen.insert(id),
                "EP batch: seq_id {id} out of range or repeated ({} slots)",
                slots.len()
            );
        }
        let mut by_slot: Vec<(usize, &'a mut SequenceState)> = slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, s)| s.as_mut().map(|s| (i, s)))
            .collect();
        let mut refs = Vec::with_capacity(seq_ids.len());
        for &id in seq_ids {
            let pos = by_slot
                .iter()
                .position(|(i, _)| *i == id as usize)
                .ok_or_else(|| anyhow::anyhow!("EP batch: slot {id} not allocated"))?;
            refs.push(by_slot.swap_remove(pos).1);
        }
        Ok(refs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_meta_word_round_trips() {
        for (n, r) in [(1, 8), (8, 64), (16, 128), (32, 96)] {
            let w = pack_verify_meta(n, r).unwrap();
            assert_eq!(unpack_verify_meta(w), (n, r));
        }
        assert!(pack_verify_meta(u16::MAX as usize + 1, 1).is_err());
        assert!(pack_verify_meta(1, u16::MAX as usize + 1).is_err());
    }
}
