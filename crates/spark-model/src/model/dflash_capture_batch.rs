// SPDX-License-Identifier: AGPL-3.0-only

//! Slot-addressed batched DFlash capture and temporary commit-front packing.

use super::types::TransformerModel;
use anyhow::Result;

impl TransformerModel {
    /// Batched UNIFIED_CTX capture: seq i owns rows
    /// `[i * kmax, i * kmax + ks[i])` of `dflash_hidden_save`.
    pub(super) fn try_dflash_capture_batched(
        &self,
        layer_idx: usize,
        ks: &[usize],
        off: &[usize],
        stream: u64,
    ) -> Result<()> {
        Self::try_dflash_capture_batched_at(self, layer_idx, ks, off, None, stream)
    }

    /// Slot-indexed variant: `slots[i]` is sequence i's live SSM slot
    /// (`SequenceState::dflash_hidden_save_slot`, exclusive among live
    /// sequences). The capture region is `slots[i] * kmax`, not the batch
    /// position — after
    /// any mid-batch finish (churn/EOS/max_tokens) the pending set reorders,
    /// and a batch-position region would hand the re-propose another (or a
    /// dead) sequence's hiddens, poisoning the drafter ctx accumulator (the
    /// release-binary churn ILA; see the wave-12 session evidence). `None`
    /// keeps the historical batch-position layout for the single-seq path.
    /// Pre-stage the row-scatter destination map into `self.dflash_capture_rows`
    /// once before a batched verify forward (graph-safe: zero H2D inside capture
    /// or replay). Returns `Ok(true)` when staged for all `R` rows.
    pub(super) fn stage_dflash_capture_rows(
        &self,
        ks: &[usize],
        off: &[usize],
        slots: Option<&[usize]>,
        stream: u64,
    ) -> Result<bool> {
        if self.dflash_hidden_save.is_none()
            || self.dflash_capture_rows.is_null()
            || self.dflash_capture_layers.is_empty()
            || ks.len() < 2
            || self.config.hc_mult > 1
            || self.config.model_type != "inkling2_loop"
            || crate::layers::glm_sp::capture_source().is_some()
            || std::env::var("ATLAS_DFLASH_CAPTURE_TRACE").as_deref() == Ok("1")
        {
            return Ok(false);
        }
        if let Some(ref c) = self.comm
            && c.rank() != 0
        {
            return Ok(false);
        }
        let kmax = self.dflash_hidden_save_rows;
        let nseq = self.dflash_hidden_save_nseq;
        let mut expected = 0usize;
        for (i, &k) in ks.iter().enumerate() {
            let region = slots.map(|s| s[i]).unwrap_or(i);
            anyhow::ensure!(
                region < nseq,
                "DFlash batched capture owner slot {region} exceeds capacity {nseq}"
            );
            if off[i] != expected || k > kmax {
                return Ok(false);
            }
            expected += k;
        }
        if expected == 0 || expected > super::trait_impl::verify_e2::INKLING2_VERIFY_ROW_CAP {
            return Ok(false);
        }
        let mut dst_rows = Vec::with_capacity(expected * 4);
        for (i, &k) in ks.iter().enumerate() {
            let region = slots.map(|s| s[i]).unwrap_or(i);
            for t in 0..k {
                dst_rows.extend(((region * kmax + t) as u32).to_le_bytes());
            }
        }
        self.gpu
            .copy_h2d_async(&dst_rows, self.dflash_capture_rows, stream)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dflash_capture_batched_at(
        &self,
        layer_idx: usize,
        ks: &[usize],
        off: &[usize],
        slots: Option<&[usize]>,
        stream: u64,
    ) -> Result<()> {
        self.try_dflash_capture_batched_staged(layer_idx, ks, off, slots, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dflash_capture_batched_staged(
        &self,
        layer_idx: usize,
        ks: &[usize],
        off: &[usize],
        slots: Option<&[usize]>,
        rows_staged: bool,
        stream: u64,
    ) -> Result<()> {
        let dst = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        if let Some(ref c) = self.comm
            && c.rank() != 0
        {
            return Ok(());
        }
        let slot = match self
            .dflash_capture_layers
            .iter()
            .position(|&l| l == layer_idx)
        {
            Some(s) => s,
            None => return Ok(()),
        };
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let ctx_slot_bytes = self.dflash_capture_layers.len() * h * bf16;
        let kmax = self.dflash_hidden_save_rows;
        let nseq = self.dflash_hidden_save_nseq;
        if let Some(slots) = slots {
            anyhow::ensure!(
                slots.len() == ks.len(),
                "DFlash batched capture owner-slot width {} != batch width {}",
                slots.len(),
                ks.len()
            );
        }
        // Single-launch vectorized scatter for Inkling 2 batched verify: replaces
        // sum(ks) separate cuMemcpyDtoDAsync calls per capture layer with one kernel.
        if ks.len() >= 2
            && self.config.hc_mult <= 1
            && self.config.model_type == "inkling2_loop"
            && crate::layers::glm_sp::capture_source().is_none()
            && std::env::var("ATLAS_DFLASH_CAPTURE_TRACE").as_deref() != Ok("1")
        {
            static SCATTER: std::sync::OnceLock<spark_runtime::gpu::KernelHandle> =
                std::sync::OnceLock::new();
            let kernel = *SCATTER.get_or_init(|| {
                crate::layers::try_kernel(
                    self.gpu.as_ref(),
                    "inkling2_misc",
                    "inkling2_dflash_capture_scatter",
                )
            });
            let mut contiguous = true;
            let mut expected = 0usize;
            for (i, &k) in ks.iter().enumerate() {
                let region = slots.map(|s| s[i]).unwrap_or(i);
                anyhow::ensure!(
                    region < nseq,
                    "DFlash batched capture owner slot {region} exceeds capacity {nseq}"
                );
                if off[i] != expected || k > kmax {
                    contiguous = false;
                }
                expected += k;
            }
            if kernel.0 != 0 && contiguous && expected > 0 {
                let rows_dev = if rows_staged && !self.dflash_capture_rows.is_null() {
                    self.dflash_capture_rows
                } else {
                    let mut dst_rows = Vec::with_capacity(expected * 4);
                    for (i, &k) in ks.iter().enumerate() {
                        let region = slots.map(|s| s[i]).unwrap_or(i);
                        for t in 0..k {
                            dst_rows.extend(((region * kmax + t) as u32).to_le_bytes());
                        }
                    }
                    let dev = self.buffers.norm_output();
                    self.gpu.copy_h2d_async(&dst_rows, dev, stream)?;
                    dev
                };
                return spark_runtime::kernel_args::KernelLaunch::new(self.gpu.as_ref(), kernel)
                    .grid([expected as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(self.buffers.hidden_states())
                    .arg_ptr(dst)
                    .arg_ptr(rows_dev)
                    .arg_u32(h as u32)
                    .arg_u32((ctx_slot_bytes / bf16) as u32)
                    .arg_u32((slot * h) as u32)
                    .launch(stream);
            }
        }
        for (i, &k) in ks.iter().enumerate() {
            let region = slots.map(|s| s[i]).unwrap_or(i);
            anyhow::ensure!(
                region < nseq,
                "DFlash batched capture owner slot {region} exceeds capacity {nseq}"
            );
            let seq_base = dst.offset(region * kmax * ctx_slot_bytes);
            self.dflash_capture_rows(
                off[i],
                k.min(kmax),
                seq_base.offset(slot * h * bf16),
                ctx_slot_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    /// Preserve the current C=1 front before any slot-addressed batch region is
    /// packed over it. The preserve area is the extra sequence-sized region
    /// allocated after all owner slots.
    pub(super) fn preserve_dflash_save_front(&self, k: usize, _stream: u64) -> Result<()> {
        let dst = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let ctx_slot_bytes = self.dflash_capture_layers.len() * self.config.hidden_size * 2;
        if ctx_slot_bytes == 0 {
            return Ok(());
        }
        let kmax = self.dflash_hidden_save_rows;
        let n = k.min(kmax);
        if n == 0 {
            return Ok(());
        }
        // default_stream, not the caller arg: the front is written by the
        // capture and read by commit_ctx on the model's (non-blocking)
        // default stream. The scheduler boundary passes the legacy 0 —
        // honoring it would leave this copy unordered with both sides.
        let stream = self.gpu.default_stream();
        let preserve = dst.offset(self.dflash_hidden_save_nseq * kmax * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(dst, preserve, n * ctx_slot_bytes, stream)
    }

    /// Compact a slot-addressed capture region to the C=1 front for the
    /// commit_ctx reader. The slot-0 region already is the front; its original
    /// rows are preserved once before the batch and restored after the loop.
    pub(super) fn pack_dflash_save_seq(&self, seq_i: usize, k: usize, stream: u64) -> Result<()> {
        Self::pack_dflash_save_region(self, seq_i, k, stream)
    }

    /// Slot-addressed pack: copies the sequence's slot-indexed capture
    /// region to the front for the commit_ctx reader.
    pub(super) fn pack_dflash_save_region(
        &self,
        slot: usize,
        k: usize,
        _stream: u64,
    ) -> Result<()> {
        let dst = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let h = self.config.hidden_size;
        let ctx_slot_bytes = self.dflash_capture_layers.len() * h * 2;
        if ctx_slot_bytes == 0 {
            return Ok(());
        }
        let kmax = self.dflash_hidden_save_rows;
        anyhow::ensure!(
            slot < self.dflash_hidden_save_nseq,
            "DFlash hidden-save owner slot {slot} exceeds capacity {}",
            self.dflash_hidden_save_nseq
        );
        let n = k.min(kmax);
        if slot == 0 || n == 0 {
            return Ok(());
        }
        // See preserve_dflash_save_front: must be ordered with the capture
        // (writer) and commit_ctx (reader), both on the default stream.
        let stream = self.gpu.default_stream();
        let src = dst.offset(slot * kmax * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(src, dst, n * ctx_slot_bytes, stream)
    }

    /// Restore the original C=1 front after the batched commit loop packed
    /// owner regions over it. The scheduler calls this only when owner slot 0
    /// was present and therefore was explicitly preserved before the loop.
    pub(super) fn restore_dflash_save_front(&self, k: usize, _stream: u64) -> Result<()> {
        let dst = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        let ctx_slot_bytes = self.dflash_capture_layers.len() * self.config.hidden_size * 2;
        if ctx_slot_bytes == 0 {
            return Ok(());
        }
        let kmax = self.dflash_hidden_save_rows;
        let n = k.min(kmax);
        if n == 0 {
            return Ok(());
        }
        // See preserve_dflash_save_front: must be ordered with the capture
        // (writer) and commit_ctx (reader), both on the default stream.
        let stream = self.gpu.default_stream();
        let preserve = dst.offset(self.dflash_hidden_save_nseq * kmax * ctx_slot_bytes);
        self.gpu
            .copy_d2d_async(preserve, dst, n * ctx_slot_bytes, stream)
    }

    /// K=gamma EAGLE capture: copy the per-layer hidden of ALL `k` verify rows into
    /// the row-major `dflash_hidden_save` ([row0 | row1 | ... ], each row =
    /// n_capture * hidden_size * bf16). Called once per capture layer inside the
    /// verify graph (k is fixed per captured graph). After verify, the scheduler
    /// appends rows 0..=num_accepted to ctx so every committed position gets its
    /// target hidden (fixes the ctx-undercount) and the bonus generator (row
    /// num_accepted) is the freshest slot (EAGLE). No-op unless DFlash is on,
    /// this layer is a capture layer, and rank 0.
    pub(super) fn try_dflash_capture_all(
        &self,
        layer_idx: usize,
        k: usize,
        stream: u64,
    ) -> Result<()> {
        let dst = match self.dflash_hidden_save {
            Some(p) => p,
            None => return Ok(()),
        };
        if let Some(ref c) = self.comm
            && c.rank() != 0
        {
            return Ok(());
        }
        let slot = match self
            .dflash_capture_layers
            .iter()
            .position(|&l| l == layer_idx)
        {
            Some(s) => s,
            None => return Ok(()),
        };
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let ctx_slot_bytes = self.dflash_capture_layers.len() * h * bf16;
        let kmax = self.dflash_hidden_save_rows;
        debug_assert!(
            k <= kmax,
            "try_dflash_capture_all: k={k} exceeds dflash_hidden_save_rows={kmax}"
        );
        self.dflash_capture_rows(
            0,
            k.min(kmax),
            dst.offset(slot * h * bf16),
            ctx_slot_bytes,
            stream,
        )
    }
}
