// SPDX-License-Identifier: AGPL-3.0-only

//! Model side of Inkling 2 Mini in-pass tail prefix-cache checkpointing.
//!
//! Replaces the 2-pass `tail_split_cut` (which ran an extra ~100 ms 16-31 token
//! forward pass on every prompt >= 512 tokens) with an in-pass capture of each
//! visit's 4 finite-impulse-response short-conv states at `cut = tail_cut(total, bs)`.
//! Sliding-window KV blocks for `[cut - window .. cut)` are pinned via
//! `kv_window.queue_pin_at(seq, cut)` BEFORE `kv_window.trim` releases anything.

use anyhow::Result;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::super::types::TransformerModel;
use super::midchunk_capture::MidCapturePlan;
use crate::layers::inkling2::tail_ckpt;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Whether Inkling 2 handles its tail checkpoint in-pass (no tail split).
    pub(super) fn inkling2_ckpt_takes_tail(&self) -> bool {
        self.config.model_type == "inkling2_loop"
            && self.config.inkling2.is_some()
            && tail_ckpt::enabled()
    }

    fn inkling2_conv_state_bytes(&self) -> Option<usize> {
        let ink = self.config.inkling2.as_ref()?;
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        let h = self.config.hidden_size;
        let km1 = ink.sconv_kernel_size.checked_sub(1)?;
        Some((2 * kv_dim + 2 * h) * km1 * 4)
    }

    /// Plan an in-pass tail conv capture when `[proc_start, proc_start + proc_count)`
    /// strictly straddles `cut = pc_policy::tail_cut(tokens.len(), bs)`.
    pub(super) fn prepare_inkling2_ckpt(
        &self,
        tokens: &[u32],
        seq: &SequenceState,
        kv_cache: &mut PagedKvCache,
        [proc_start, proc_count]: [usize; 2],
        stream: u64,
    ) -> Result<Option<MidCapturePlan>> {
        let _ = tail_ckpt::disarm();
        if !self.inkling2_ckpt_takes_tail()
            || !self.ssm_snapshots.is_enabled()
            || !self.prefix_cache.is_active()
            || tokens.len() < self.config.tail_split_min_tokens()
            || !self.tail_split_snapshots()
            || super::pc_policy::tail_split_disabled()
            || self.pc_key(seq, tokens).is_none()
        {
            return Ok(None);
        }
        let bs = kv_cache.block_size();
        let cut = super::pc_policy::tail_cut(tokens.len(), bs);
        if !(proc_start < cut && cut < proc_start + proc_count) {
            return Ok(None);
        }
        let cap_local = cut - proc_start;
        let Some(bpv) = self.inkling2_conv_state_bytes() else {
            return Ok(None);
        };
        if cap_local < 3 || self.layers.is_empty() {
            return Ok(None);
        }
        let Some(slot) = self.reserve_snapshot_slot(seq.session_hash, kv_cache) else {
            return Ok(None);
        };
        if let Err(e) = tail_ckpt::arm(self.gpu.as_ref(), self.layers.len(), bpv, cap_local, stream)
        {
            self.ssm_snapshots.free(slot);
            return Err(e);
        }
        Ok(Some(MidCapturePlan {
            cap_local,
            snap_slot: slot,
            tb: cut,
            h_dsts: Vec::new(),
            conv_dsts: Vec::new(),
            h_bytes: 0,
            conv_bytes: 0,
            bs,
            cap_local_early: None,
            snap_slot_early: None,
            tb_early: None,
            h_dsts_early: Vec::new(),
            conv_dsts_early: Vec::new(),
            ckpt: true,
            extra: Vec::new(),
            ckpt_points: vec![(cut, slot, false)],
        }))
    }

    /// Pin the sliding-window KV blocks needed by the in-pass checkpoint at `cut`
    /// BEFORE `kv_window.trim` runs for the chunk end.
    pub(super) fn inkling2_ckpt_queue_pin(
        &self,
        seq: &SequenceState,
        midcap_plan: &Option<MidCapturePlan>,
    ) {
        if !self.inkling2_ckpt_takes_tail() {
            return;
        }
        let Some(plan) = midcap_plan.as_ref().filter(|p| p.ckpt) else {
            return;
        };
        for &(cut, _, _) in &plan.ckpt_points {
            self.kv_window.queue_pin_at(seq, cut);
        }
    }

    /// Copy the staged in-pass conv states D2H and register the intermediate
    /// prefix-cache checkpoint at `cut`.
    pub(super) fn inkling2_ckpt_saves(
        &self,
        tokens: &[u32],
        seq: &SequenceState,
        kv_cache: &mut PagedKvCache,
        midcap_plan: &Option<MidCapturePlan>,
        stream: u64,
    ) -> Result<()> {
        let armed = tail_ckpt::disarm();
        if !self.inkling2_ckpt_takes_tail() {
            return Ok(());
        }
        let Some(plan) = midcap_plan.as_ref().filter(|p| p.ckpt) else {
            return Ok(());
        };
        let Some(&(cut, slot, branch)) = plan.ckpt_points.first() else {
            return Ok(());
        };
        let Some((stage_base, num_visits, bpv)) = armed else {
            self.ssm_snapshots.free(slot);
            return Ok(());
        };
        if seq.kv_valid_tokens / plan.bs < cut / plan.bs {
            self.ssm_snapshots.free(slot);
            return Ok(());
        }
        let mut flat = vec![0u8; num_visits * bpv];
        if let Err(e) = crate::layers::aux_d2h::copy(self.gpu.as_ref(), stage_base, &mut flat, stream)
        {
            self.ssm_snapshots.free(slot);
            return Err(e);
        }
        let aux: Vec<(u32, Vec<u8>)> = (0..num_visits)
            .map(|i| (i as u32, flat[i * bpv..(i + 1) * bpv].to_vec()))
            .collect();
        self.ssm_snapshots.set_aux(slot, aux);
        if self.register_intermediate_checkpoint(tokens, seq, kv_cache, cut, slot, branch) {
            tracing::info!(
                "inkling2 in-pass tail checkpoint saved at token {cut} (snapshot_id {slot})"
            );
        }
        Ok(())
    }
}
