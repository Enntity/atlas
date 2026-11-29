// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash2 bilinear candidate selector over the staged `[B, gamma]` rows.
//!
//! Mirrors the serial `argmax_block_logits` selector arm: ONE projected-hidden
//! GEMM `batch_norm [B*gamma, H] @ hidden_projection^T -> [B*gamma, rank]`
//! (weights read once for the whole batch), then one
//! `dflash2_candidate_selector` launch per sequence — the chain is sequential
//! within a sequence, so it never merges across boundaries. Only the device
//! kernel is supported here; the host fallback stays serial-only. A batched
//! rank-split propose with the candidate swap (`ATLAS_GLM_DRAFT_TP_TOPK`)
//! walks each sequence over every rank's lists in place of that launch.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::BlockDiffusionDraftHead;
use crate::layers::ops;

impl BlockDiffusionDraftHead {
    /// `lists`: the batched split propose's candidate lists, when it swapped
    /// them (`rank_split_topk`); the logits are then not joined.
    pub(super) fn run_batched_dflash2_tail(
        &self,
        batch_size: u32,
        last_tokens: &[u32],
        has_end_ban: bool,
        lists: Option<&super::rank_split::TopkSelect>,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let gamma =
            u32::try_from(self.gamma).map_err(|_| anyhow::anyhow!("DFlash gamma exceeds u32"))?;
        self.run_batched_dflash2_tail_with_norm(
            batch_size,
            gamma,
            self.batch_norm,
            last_tokens,
            has_end_ban,
            lists,
            ctx,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batched_dflash2_tail_with_norm(
        &self,
        batch_size: u32,
        gamma: u32,
        norm_in: DevicePtr,
        last_tokens: &[u32],
        has_end_ban: bool,
        lists: Option<&super::rank_split::TopkSelect>,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let selector = self
            .candidate_selector
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DFlash batched tail without a candidate selector"))?;
        let kernel = self
            .kernels
            .dflash2_candidate_selector
            .filter(|k| k.0 != 0)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "DFlash batched tail: dflash2_candidate_selector device kernel is \
                     unresolved; the host fallback stays serial-only"
                )
            })?;
        anyhow::ensure!(
            self.batch_dflash2_projected != DevicePtr::NULL
                && self.batch_dflash2_selector_scratch != DevicePtr::NULL,
            "DFlash batched selector scratch is null"
        );
        anyhow::ensure!(
            last_tokens.len() == batch_size as usize,
            "DFlash batched selector last_tokens {} != batch {}",
            last_tokens.len(),
            batch_size
        );
        let hidden = u32::try_from(self.hidden_size)
            .map_err(|_| anyhow::anyhow!("DFlash hidden width exceeds u32"))?;
        let vocab = u32::try_from(self.vocab_size)
            .map_err(|_| anyhow::anyhow!("DFlash vocab exceeds u32"))?;
        let rank = u32::try_from(selector.rank)
            .map_err(|_| anyhow::anyhow!("DFlash selector rank exceeds u32"))?;
        let total_rows = batch_size
            .checked_mul(gamma)
            .ok_or_else(|| anyhow::anyhow!("DFlash batched selector rows overflow"))?;
        // A lone sequence's buffers serve a tree verify's lattice
        // (`tree_lattice`); a batch's or a rank split's do not.
        self.note_select((batch_size == 1 && lists.is_none()).then(|| {
            super::tree_lattice::LastSelect {
                logits: self.batch_logits,
                projected: self.batch_dflash2_projected,
                scratch: self.batch_dflash2_selector_scratch,
                anchor: self.batch_markov_prev,
                ban_depth: self.batch_ban_depth(),
            }
        }));

        // (a) Projected-hidden GEMM
        let seq_hidden_bytes = (gamma as usize)
            .checked_mul(hidden as usize)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("DFlash selector hidden stride overflow"))?;
        let seq_projected_bytes = (gamma as usize)
            .checked_mul(selector.rank)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("DFlash selector projected stride overflow"))?;
        let joint_proj =
            total_rows >= super::small_m_gemm::DRAFTER_CUBLAS_MIN_M && !self.startup.native_batch_authoritative;
        if !joint_proj && (self.kernels.small_m_gemv || self.drafter_cublas) {
            for sequence in 0..batch_size as usize {
                self.drafter_dense_gemm(
                    ctx.gpu,
                    norm_in.offset(sequence * seq_hidden_bytes),
                    &selector.hidden_projection,
                    self.batch_dflash2_projected
                        .offset(sequence * seq_projected_bytes),
                    gamma,
                    rank,
                    hidden,
                    stream,
                )?;
            }
        } else {
            self.drafter_dense_gemm(
                ctx.gpu,
                norm_in,
                &selector.hidden_projection,
                self.batch_dflash2_projected,
                total_rows,
                rank,
                hidden,
                stream,
            )?;
        }

        // Scratch layout (`df2_sel_scratch(scratch, gamma)`) places row tickets at
        // an offset dependent on `gamma`. When `gamma` changes across steps, reset
        // the scratch to zero so stale slice values from a wider `gamma` cannot
        // corrupt the new `row_tickets` atomic counters.
        let prev_gamma = self
            .batch_selector_gamma
            .swap(gamma, std::sync::atomic::Ordering::Relaxed);
        if prev_gamma != 0 && prev_gamma != gamma {
            ctx.gpu.memset_zero_async(
                self.batch_dflash2_selector_scratch,
                ops::dflash2_selector_scratch_bytes(self.gamma),
                stream,
            )?;
        }

        // (b) Selector chain: one grid-wide launch (CTA = sequence) when
        // the batched kernel resolved — job 596: 16 × 4.70 ms sequential
        // launches on one SM each. The batched entry retains its per-CTA
        // selector body; the single-sequence entry uses the grid-wide
        // selector. Both read the same per-sequence anchors from
        // `batch_markov_prev`. Confidence output or end-token bans require
        // the per-sequence fallback below on CUDA. HIP keeps upstream's
        // unmasked draft picks; its target verifier enforces min_tokens.
        if self.startup.diagnostics.draft_conf
            && lists.is_none()
            && self.kernels.dflash2_candidate_selector_batched_conf.0 != 0
            && (!has_end_ban || !ops::DFLASH2_SELECTOR_BANS_END_TOKENS)
            && batch_size >= 2
            && selector.top_k <= ops::DFLASH2_SELECTOR_MAX_TOP_K
        {
            let out_stride_words = (self.draft_record_bytes() / 4) as u32;
            let conf_gamma = self.gamma as u32;
            return spark_runtime::kernel_args::KernelLaunch::new(
                ctx.gpu,
                self.kernels.dflash2_candidate_selector_batched_conf,
            )
            .grid([batch_size, 1, 1])
            .block([ops::DFLASH2_SELECTOR_THREADS, 1, 1])
            .arg_ptr(self.batch_logits)
            .arg_ptr(self.batch_dflash2_projected)
            .arg_ptr(selector.predecessor_codebook.weight)
            .arg_ptr(selector.successor_codebook.weight)
            .arg_ptr(self.batch_tokens)
            .arg_ptr(self.batch_markov_prev)
            .arg_u32(gamma)
            .arg_u32(out_stride_words)
            .arg_u32(conf_gamma)
            .arg_u32(vocab)
            .arg_u32(rank)
            .arg_u32(selector.top_k as u32)
            .launch(stream);
        }
        if self.kernels.dflash2_candidate_selector_batched.0 != 0
            && !self.startup.diagnostics.draft_conf
            && (!has_end_ban || !ops::DFLASH2_SELECTOR_BANS_END_TOKENS)
        {
            return ops::dflash2_candidate_selector_batched(
                ctx.gpu,
                self.kernels.dflash2_candidate_selector_batched,
                self.batch_logits,
                self.batch_dflash2_projected,
                selector.predecessor_codebook.weight,
                selector.successor_codebook.weight,
                self.batch_tokens,
                self.batch_markov_prev,
                batch_size,
                gamma,
                vocab,
                rank,
                selector.top_k as u32,
                stream,
            );
        }
        let seq_logits_bytes = (gamma as usize)
            .checked_mul(vocab as usize)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("DFlash selector logits stride overflow"))?;
        let seq_token_bytes = self.draft_record_bytes();
        // Anchors and min_tokens ban depths were uploaded beside each other
        // in batch_markov_prev (`batch_ban_depth`).
        let end_ids = crate::traits::EosBan::model_end_ids();
        if let Some(t) = lists {
            for sequence in 0..batch_size as usize {
                let anchor = super::selector::SelectorAnchor {
                    token: last_tokens[sequence],
                    token_dev: self.batch_markov_prev.offset(sequence * 4),
                    ban_depth: 0,
                    ban_depth_dev: self.batch_ban_depth().offset(sequence * 4),
                    end_ids,
                };
                selector.walk_lists(
                    anchor,
                    t.sequence(sequence),
                    self.batch_dflash2_projected
                        .offset(sequence * seq_projected_bytes),
                    self.batch_tokens.offset(sequence * seq_token_bytes),
                    gamma as usize,
                    ctx.gpu,
                    t.walk,
                    stream,
                )?;
            }
            return Ok(());
        }
        for sequence in 0..batch_size as usize {
            ops::dflash2_candidate_selector(
                ctx.gpu,
                kernel,
                self.batch_logits.offset(sequence * seq_logits_bytes),
                self.batch_dflash2_projected
                    .offset(sequence * seq_projected_bytes),
                selector.predecessor_codebook.weight,
                selector.successor_codebook.weight,
                self.batch_tokens.offset(sequence * seq_token_bytes),
                self.batch_markov_prev.offset(sequence * 4),
                self.batch_ban_depth().offset(sequence * 4),
                end_ids,
                gamma,
                vocab,
                rank,
                selector.top_k as u32,
                self.batch_dflash2_selector_scratch,
                stream,
            )?;
        }
        Ok(())
    }

    /// Compact active `(num_drafts + 1)` rows per sequence before the shared LM
    /// head and DFlash2 candidate selector.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_compacted_dflash2_tail(
        &self,
        batch_rows: u32,
        batch_size: u32,
        num_drafts: usize,
        last_tokens: &[u32],
        has_end_ban: bool,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let eff_gamma = (num_drafts + 1).max(2).min(self.gamma);
        let row_bytes = self.hidden_size * 2;
        self.batched_final_norm(batch_rows, ctx, stream)?;
        ctx.gpu.copy_d2d_2d_async(
            self.batch_norm,
            self.gamma * row_bytes,
            self.batch_query_embed,
            eff_gamma * row_bytes,
            eff_gamma * row_bytes,
            batch_size as usize,
            stream,
        )?;
        self.batched_head_logits_from(
            self.batch_query_embed,
            batch_size * eff_gamma as u32,
            ctx,
            stream,
        )?;
        self.run_batched_dflash2_tail_with_norm(
            batch_size,
            eff_gamma as u32,
            self.batch_query_embed,
            last_tokens,
            has_end_ban,
            None,
            ctx,
            stream,
        )
    }
}
