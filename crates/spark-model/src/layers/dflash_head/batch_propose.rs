// SPDX-License-Identifier: AGPL-3.0-only

//! The post-prepare remainder of `DraftProposer::propose_batch`: input
//! validation, scratch upload, the staged B×gamma forward, the token
//! readback, and the tail dispatch — plus the per-sequence fallback runner
//! for generic authoritative mode.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::batch_execution;
use super::parity_report;
use super::{
    BlockDiffusionDraftHead, CaptureDescriptor, DflashProposerState, DsparkBatchInput,
    LIGHTNING_SERVED_GAMMA, SequenceGeneration,
};

impl BlockDiffusionDraftHead {
    /// Everything after per-sequence `prepare_drafts_state`: returns the
    /// staged/serial proposals. Errors bubble to `propose_batch`, which for
    /// `generic_auth` turns them into a per-sequence fallback instead of
    /// an Err to the scheduler.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_batch_staged_dispatch(
        &self,
        last_tokens: &[u32],
        target_hiddens: &[DevicePtr],
        positions: &[usize],
        num_drafts: usize,
        states: &mut [&mut dyn crate::speculative::ProposerState],
        expected_owners: &[SequenceGeneration],
        native_authoritative: bool,
        generic_auth: bool,
        parity_oracle: Option<Vec<Vec<u32>>>,
        parity_hidden_oracle: Option<Vec<u8>>,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
        grammar_bitmasks: Option<&[Option<Vec<i32>>]>,
        batch_split: Option<(&super::rank_split::RankSplit, &dyn spark_comm::CommBackend)>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        let n = last_tokens.len();

        // any stream/event dispatch. The current implementation below remains
        // serial-per-sequence or pinned-lane compute; this is only its validated
        // B×gamma input seam. Its capacity is the already-admitted call width,
        // so this does not widen propose_batch_max or allocate batch scratch.
        // Causal `Q4-DSpark-16` with causal 2-tap conv: rows >= `num_drafts + 1`
        // cannot influence rows `0..=num_drafts`, so shrink batched backbone width
        // from `self.gamma` (16) to `num_drafts + 1` (e.g., 6 at C8 -> 2.7x faster).
        let active_gamma = if self.dspark16.is_some()
            && self.attn_causal()
            && !native_authoritative
            && parity_oracle.is_none()
        {
            (num_drafts + 1).min(self.gamma).max(2)
        } else {
            self.gamma
        };
        let mut owners = Vec::with_capacity(n);
        let mut lifecycles = Vec::with_capacity(n);
        let mut block_table_ptrs = Vec::with_capacity(n);
        let mut batch_kv_lens = Vec::with_capacity(n);
        let mut batch_block_tables = Vec::with_capacity(n);
        let mut batch_ctx_counts = Vec::with_capacity(n);
        let mut ban_depths: Vec<u32> = Vec::with_capacity(n);
        // Inkling 2: each sequence's context accumulator, for its f_rnn row.
        let mut ink_accs: Vec<Option<(DevicePtr, usize)>> = Vec::with_capacity(n);
        let mut dspark16_hists: Vec<[i32; 5]> = Vec::with_capacity(n);
        for (sequence, state) in states.iter_mut().enumerate() {
            let dstate = state
                .as_any_mut()
                .downcast_mut::<DflashProposerState>()
                .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;
            dspark16_hists.push(dstate.dspark16_hist5);
            let lifecycle = dstate.lifecycle.clone();
            let owner = lifecycle
                .as_ref()
                .map(CaptureDescriptor::owner)
                .unwrap_or(expected_owners[owners.len()]);
            owners.push(owner);
            lifecycles.push(lifecycle);
            ban_depths.push(positions.get(sequence).map_or(0, |&anchor| {
                crate::traits::EosBan::banned_draft_depth(
                    dstate.end_floor,
                    anchor,
                    self.gamma.saturating_sub(1),
                )
            }));
            ink_accs.push((dstate.ctx_len > 0).then_some((dstate.ctx_hidden_acc, dstate.ctx_len)));
            let block_table_dev = dstate.block_table_dev.unwrap_or(DevicePtr::NULL);
            block_table_ptrs.push(block_table_dev.0);
            batch_ctx_counts.push(dstate.ctx_count_drafter);
            batch_block_tables.push(dstate.block_table.clone());
            batch_kv_lens.push(
                dstate
                    .ctx_count_drafter
                    .checked_add(active_gamma)
                    .ok_or_else(|| anyhow::anyhow!("DFlash batch KV length overflow"))?,
            );
        }
        let batch_slot_mapping = batch_execution::paged_slot_mapping(
            &batch_block_tables,
            &batch_ctx_counts,
            active_gamma,
            16,
        )?;
        let batch_slots_ready =
            block_table_ptrs.iter().all(|&pointer| pointer != 0) && batch_slot_mapping.is_some();
        if self.startup.diagnostics.batch_parity {
            tracing::info!(
                "DFlash Bxgamma parity cache gate: batch={} slots_ready={} device_tables={}/{}",
                n,
                batch_slots_ready,
                block_table_ptrs
                    .iter()
                    .filter(|&&pointer| pointer != 0)
                    .count(),
                n
            );
        }
        if native_authoritative {
            anyhow::ensure!(
                batch_slots_ready,
                "Lightning DSpark native batch cache slots are not ready"
            );
            anyhow::ensure!(
                self.lane_count() == 1,
                "Lightning DSpark native batch requires exactly one proposal lane"
            );
        }
        let batch_slot_mapping = batch_slot_mapping.unwrap_or_default();
        // Row contract: the Lightning product pins LIGHTNING_SERVED_GAMMA;
        // generic DFlash validates against its active batched gamma.
        let expected_gamma = if native_authoritative {
            LIGHTNING_SERVED_GAMMA
        } else {
            active_gamma
        };
        let batch_inputs = DsparkBatchInput::validate(
            active_gamma,
            expected_gamma,
            self.batch_capacity,
            &owners,
            last_tokens,
            positions,
            target_hiddens,
            expected_owners,
            &lifecycles,
        )?;
        // Materialize the exact host execution plan now. The next native slice
        // uploads these packed queries and depth rows into batch scratch; the
        // current serial/lane compute below remains the output oracle.
        let packed_query_tokens = batch_inputs.packed_query_tokens(self.mask_token_id);
        let _markov_depth_rows: Vec<Vec<usize>> = (1..batch_inputs.gamma())
            .map(|query| batch_inputs.rows_at_query(query))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let query_bytes: Vec<u8> = packed_query_tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        let packed_positions = batch_inputs.packed_positions()?;
        let position_bytes: Vec<u8> = packed_positions
            .iter()
            .flat_map(|position| position.to_le_bytes())
            .collect();
        let last_token_bytes: Vec<u8> = last_tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        ctx.gpu
            .copy_h2d_async_retained(&query_bytes, self.batch_query_ids_dev, stream)?;
        ctx.gpu
            .copy_h2d_async_retained(&position_bytes, self.batch_position_ids, stream)?;
        ctx.gpu
            .copy_h2d_async_retained(&last_token_bytes, self.batch_markov_prev, stream)?;
        let ban_depth_bytes: Vec<u8> = ban_depths.iter().flat_map(|d| d.to_le_bytes()).collect();
        ctx.gpu
            .copy_h2d_async_retained(&ban_depth_bytes, self.batch_ban_depth(), stream)?;
        let ptr_bytes: Vec<u8> = block_table_ptrs
            .iter()
            .flat_map(|pointer| pointer.to_le_bytes())
            .collect();
        let cu_seqlens: Vec<i32> = (0..=n)
            .map(|sequence| {
                i32::try_from(sequence * active_gamma)
                    .map_err(|_| anyhow::anyhow!("DFlash batch cu_seqlens overflow"))
            })
            .collect::<Result<_>>()?;
        let cu_bytes: Vec<u8> = cu_seqlens
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let kv_lens_i32: Vec<i32> = batch_kv_lens
            .iter()
            .copied()
            .map(|value| {
                i32::try_from(value)
                    .map_err(|_| anyhow::anyhow!("DFlash batch KV length i32 overflow"))
            })
            .collect::<Result<_>>()?;
        let kv_bytes: Vec<u8> = kv_lens_i32
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut attention_args = Vec::with_capacity(n * 12);
        for sequence in 0..n {
            let kv_len = u32::try_from(batch_kv_lens[sequence])
                .map_err(|_| anyhow::anyhow!("DFlash attention kv_len exceeds u32"))?;
            let q_offset = u32::try_from(batch_ctx_counts[sequence])
                .map_err(|_| anyhow::anyhow!("DFlash attention q_offset exceeds u32"))?;
            let q_rope_pos = u32::try_from(positions[sequence])
                .map_err(|_| anyhow::anyhow!("DFlash attention q_rope_pos exceeds u32"))?;
            attention_args.extend_from_slice(&kv_len.to_le_bytes());
            attention_args.extend_from_slice(&q_offset.to_le_bytes());
            attention_args.extend_from_slice(&q_rope_pos.to_le_bytes());
        }
        ctx.gpu
            .copy_h2d_async_retained(&ptr_bytes, self.batch_block_table_ptrs, stream)?;
        ctx.gpu
            .copy_h2d_async_retained(&cu_bytes, self.batch_cu_seqlens, stream)?;
        ctx.gpu
            .copy_h2d_async_retained(&kv_bytes, self.batch_kv_lens, stream)?;
        ctx.gpu
            .copy_h2d_async_retained(&attention_args, self.batch_attention_args, stream)?;
        if batch_slots_ready {
            let slot_bytes: Vec<u8> = batch_slot_mapping
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            ctx.gpu
                .copy_h2d_async_retained(&slot_bytes, self.batch_slot_mapping, stream)?;
        }
        crate::layers::ops::batched_embed(
            ctx.gpu,
            self.kernels.batched_embed,
            self.batch_query_ids_dev,
            self.embed_tokens_shared,
            self.batch_query_embed,
            batch_inputs.total_rows() as u32,
            self.hidden_size as u32,
            stream,
        )?;
        // Inkling 2: the block input and each sequence's f_rnn row.
        self.inkling_batch_prepare(ctx.gpu, &ink_accs, stream)?;
        let batch_rows = u32::try_from(batch_inputs.total_rows())
            .map_err(|_| anyhow::anyhow!("DFlash batch row count exceeds u32"))?;
        let batch_size =
            u32::try_from(n).map_err(|_| anyhow::anyhow!("DFlash batch width exceeds u32"))?;
        let native_staged = batch_slots_ready && self.lane_count() == 1;
        if native_staged {
            let max_kv_len =
                u32::try_from(batch_kv_lens.iter().copied().max().unwrap_or(self.gamma))
                    .map_err(|_| anyhow::anyhow!("DFlash batched KV length exceeds u32"))?;
            // Use the single-launch batched paged-attention kernel whenever
            // available for n >= 2 (honoring `self.attn_causal()` and NULL sinks).
            let (serial_tables, serial_args) = if native_authoritative
                || (n >= 2 && self.kernels.prefill_attn_dflash_bf16_batched_sink.0 != 0)
            {
                (None, None)
            } else {
                (
                    Some(block_table_ptrs.as_slice()),
                    Some(self.batch_attention_args),
                )
            };
            // ATLAS_GLM_DRAFT_TP_BATCH: the same layers and tail base, the
            // MLP and head halves swapped with the worker (no parity oracle).
            let walked = match batch_split {
                Some((split, comm)) => {
                    let a = super::batch_forward::BatchLayerArgs {
                        batch_rows,
                        batch_size,
                        max_kv_len,
                        serial_block_tables: serial_tables,
                        serial_attention_args: serial_args,
                        ctx,
                        stream,
                    };
                    self.walk_batch_split(split, comm, a)?;
                    true
                }
                None => false,
            };
            if !walked {
                for layer_idx in 0..self.layers.len() {
                    self.run_batched_layer_stage(
                        layer_idx,
                        batch_rows,
                        batch_size,
                        max_kv_len,
                        serial_tables,
                        serial_args,
                        ctx,
                        stream,
                    )?;
                }
            }
            if let Some(expected) = parity_hidden_oracle.as_ref() {
                ctx.gpu.synchronize(stream)?;
                let mut actual = vec![0u8; expected.len()];
                ctx.gpu.copy_d2h(self.batch_query_embed, &mut actual)?;
                if native_authoritative {
                    if actual != *expected {
                        let first = actual
                            .chunks_exact(2)
                            .zip(expected.chunks_exact(2))
                            .position(|(lhs, rhs)| lhs != rhs)
                            .unwrap_or(0);
                        let per_sequence = self.gamma * self.hidden_size;
                        let sequence = first / per_sequence;
                        let local = first % per_sequence;
                        anyhow::bail!(
                            "DFlash Bxgamma backbone parity mismatch at sequence {sequence} BF16 element {local}"
                        );
                    }
                    tracing::info!("DFlash Bxgamma backbone parity PASS: batch={n}");
                } else {
                    // M going γ → B·γ changes GEMM tiling and reduction order,
                    // so backbone bytes are a report, not a bail.
                    let (mismatched, max_abs_diff) = parity_report::bf16_diff(&actual, expected);
                    tracing::info!(
                        "DFlash Bxgamma backbone parity: batch={} mismatched={}/{} max_abs_diff={:.4e}",
                        n,
                        mismatched,
                        actual.len() / 2,
                        max_abs_diff
                    );
                }
            }
            if self.dspark16.is_some() {
                anyhow::ensure!(!walked, "Q4-DSpark-16 has no rank-split batch");
                let gamma_eff = num_drafts.min(active_gamma.saturating_sub(1)).max(1);
                let row_bytes = self.hidden_size * 2;
                self.dspark16_upload_hist_batched(ctx.gpu, &dspark16_hists, stream)?;
                self.batched_final_norm(batch_rows, ctx, stream)?;
                ctx.gpu.copy_d2d_2d_async(
                    self.batch_norm.offset(row_bytes),
                    active_gamma * row_bytes,
                    self.batch_query_embed,
                    gamma_eff * row_bytes,
                    gamma_eff * row_bytes,
                    n,
                    stream,
                )?;
                self.dspark16_run_head(
                    ctx.gpu,
                    self.batch_query_embed,
                    n,
                    gamma_eff,
                    self.batch_tokens,
                    DevicePtr::NULL,
                    stream,
                )?;
            } else if self.inkling.is_some() {
                // Inkling 2: the head and its recurrent tail (`inkling_batch.rs`).
                anyhow::ensure!(!walked, "Inkling 2 DSpark has no rank-split batch");
                let inputs = (batch_rows, n, num_drafts);
                self.inkling_batch_head_tail(inputs, grammar_bitmasks, ctx, stream)?;
            } else if self.candidate_selector.is_some()
                && !walked
                && n >= 2
                && !self.startup.native_batch_authoritative
                && (num_drafts + 1) < self.gamma
                && !grammar_bitmasks.is_some_and(|m| m.iter().any(|e| e.is_some()))
            {
                self.run_compacted_dflash2_tail(
                    batch_rows,
                    batch_size,
                    num_drafts,
                    last_tokens,
                    ban_depths.iter().any(|&depth| depth > 0),
                    ctx,
                    stream,
                )?;
            } else if self.candidate_selector.is_some()
                && !walked
                && self.twins.lm_head_hot.is_some()
                && !grammar_bitmasks.is_some_and(|m| m.iter().any(|e| e.is_some()))
            {
                self.batched_final_norm(batch_rows, ctx, stream)?;
                let gamma_u32 = u32::try_from(self.gamma)
                    .map_err(|_| anyhow::anyhow!("DFlash gamma exceeds u32"))?;
                if !self.try_batched_hot_vocab_tail(
                    batch_size,
                    gamma_u32,
                    self.batch_norm,
                    last_tokens,
                    ban_depths.iter().any(|&depth| depth > 0),
                    ctx,
                    stream,
                )? {
                    self.batched_head_logits(batch_rows, ctx, stream)?;
                    self.run_batched_dflash2_tail(
                        batch_size,
                        last_tokens,
                        ban_depths.iter().any(|&depth| depth > 0),
                        None,
                        ctx,
                        stream,
                    )?;
                }
            } else {
                if !walked {
                    self.run_batched_tail_base(batch_rows, ctx, stream)?;
                }
                self.mask_batched_draft_logits(n, grammar_bitmasks, ctx, stream)?;
                if self.candidate_selector.is_some() {
                    // ATLAS_GLM_DRAFT_TP_TOPK: the split swapped candidate lists.
                    let lists = batch_split
                        .filter(|(split, _)| split.plan().topk)
                        .and_then(|(split, _)| split.topk.as_ref());
                    self.run_batched_dflash2_tail(
                        batch_size,
                        last_tokens,
                        ban_depths.iter().any(|&depth| depth > 0),
                        lists,
                        ctx,
                        stream,
                    )?;
                } else if let Some(d) = self.dspine.as_ref() {
                    self.dspine_tail(
                        ctx.gpu,
                        self.batch_logits,
                        batch_rows,
                        self.dspine_batch_blocks(),
                        &d.batch,
                        self.batch_tokens,
                        stream,
                    )?;
                } else {
                    self.run_batched_markov(batch_size, ctx, stream)?;
                }
            }
        }

        // One selector record per sequence: gamma tokens, then its draft
        // confidences when the head reports them (`draft_conf`).
        let record_bytes = self.draft_record_bytes();
        let mut records = Vec::new();
        let native = if native_staged
            && (native_authoritative || self.startup.diagnostics.batch_parity || generic_auth)
        {
            ctx.gpu.synchronize(stream)?;
            if self.dspark16.is_some() {
                let gamma_eff = num_drafts.min(self.gamma.saturating_sub(1)).max(1);
                let total_bytes = n * gamma_eff * 4;
                let mut raw = vec![0u8; total_bytes];
                let mapped = self
                    .batch_tokens_host
                    .load(std::sync::atomic::Ordering::Acquire);
                if !mapped.is_null() {
                    // SAFETY: UMA host-pinned alias of `batch_tokens`, synced above.
                    raw.copy_from_slice(unsafe {
                        std::slice::from_raw_parts(mapped, total_bytes)
                    });
                } else {
                    ctx.gpu.copy_d2h(self.batch_tokens, &mut raw)?;
                }
                let out: Vec<Vec<u32>> = raw
                    .chunks_exact(gamma_eff * 4)
                    .map(|seq_bytes| {
                        seq_bytes
                            .chunks_exact(4)
                            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect()
                    })
                    .collect();
                Some(out)
            } else {
                records.resize(n * record_bytes, 0u8);
                let mapped = self
                    .batch_tokens_host
                    .load(std::sync::atomic::Ordering::Acquire);
                if !mapped.is_null() {
                    // SAFETY: UMA host-pinned alias of `batch_tokens` (sized `batch_capacity * record_bytes`), synced above.
                    records.copy_from_slice(unsafe {
                        std::slice::from_raw_parts(mapped, n * record_bytes)
                    });
                } else {
                    ctx.gpu.copy_d2h(self.batch_tokens, &mut records)?;
                }
                let row_tokens: Vec<u32> = records
                    .chunks_exact(record_bytes)
                    .flat_map(|record| record.chunks_exact(4).take(self.gamma))
                    .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect();
                Some(batch_inputs.reorder_sampled_rows(&row_tokens)?)
            }
        } else {
            None
        };

        let lanes_n = self.lane_count();
        if lanes_n == 1 {
            if let Some(oracle) = parity_oracle {
                let native = native.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("DFlash Bxgamma parity did not stage native tokens")
                })?;
                if native_authoritative {
                    for (sequence, (native_tokens, oracle_tokens)) in
                        native.iter().zip(oracle.iter()).enumerate()
                    {
                        anyhow::ensure!(
                            native_tokens.get(..oracle_tokens.len())
                                == Some(oracle_tokens.as_slice()),
                            "DFlash Bxgamma parity mismatch at sequence {sequence}: native={native_tokens:?} oracle={oracle_tokens:?}"
                        );
                    }
                    tracing::info!(
                        "DFlash Bxgamma staged parity PASS: batch={} gamma={} rows={}",
                        n,
                        self.gamma,
                        batch_inputs.total_rows()
                    );
                } else {
                    // GEMM tiling differs at B·γ rows, so drafts are a report;
                    // parity mode still returns the oracle's serial drafts.
                    let (sequences_exact, tokens_equal, tokens_total) =
                        parity_report::draft_agreement(native, &oracle);
                    tracing::info!(
                        "DFlash Bxgamma draft parity: batch={} sequences_exact={}/{} tokens_equal={}/{}",
                        n,
                        sequences_exact,
                        n,
                        tokens_equal,
                        tokens_total
                    );
                }
                return Ok(Some(oracle));
            }
            if native_authoritative {
                let mut out = native.ok_or_else(|| {
                    anyhow::anyhow!("Lightning DSpark native batch returned no staged tokens")
                })?;
                let cap = num_drafts.min(self.gamma.saturating_sub(1)).max(1);
                for (i, tokens) in out.iter_mut().enumerate() {
                    tokens.truncate(cap);
                    let dstate = states[i]
                        .as_any_mut()
                        .downcast_mut::<DflashProposerState>()
                        .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;
                    dstate.last_num_drafted = tokens.len();
                }
                return Ok(Some(out));
            }
            if generic_auth {
                // Authoritative: the staged Bxgamma tokens ARE the response —
                // truncated to the draft cap (the diagnostic override stays
                // honoured), with last_num_drafted set like serial.
                let mut out = native.ok_or_else(|| {
                    anyhow::anyhow!(
                        "DFlash batched propose produced no staged tokens \
                         (cache slots not ready or staging skipped)"
                    )
                })?;
                // Plus the optional tighter cap for owner-batched steps.
                let cap = super::batch_plan::batched_draft_cap(
                    self.draft_cap(num_drafts),
                    super::batch_plan::multi_owner_draft_cap(),
                    n,
                );
                for (i, tokens) in out.iter_mut().enumerate() {
                    tokens.truncate(cap);
                    let dstate = states[i]
                        .as_any_mut()
                        .downcast_mut::<DflashProposerState>()
                        .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;
                    dstate.last_num_drafted = tokens.len();
                    dstate.last_draft_conf = records
                        .chunks_exact(record_bytes)
                        .nth(i)
                        .map(|record| {
                            super::draft_conf::draft_conf(record, self.gamma, tokens.len())
                        })
                        .unwrap_or_default();
                }
                return Ok(Some(out));
            }
            // Generic single-lane serial path: reached only when the authoritative
            // arm is off (rollback ATLAS_DFLASH_BATCHED_PROPOSE=0, unmet Option B/lane
            // preconditions) or a parity oracle is active.
            let mut serial = Vec::with_capacity(n);
            for i in 0..n {
                serial.push(self.propose_drafts(
                    last_tokens[i],
                    target_hiddens[i],
                    positions[i],
                    num_drafts,
                    states[i],
                    Some(expected_owners[i]),
                    ctx,
                    stream,
                    None,
                    None,
                    Some(target_hiddens[i]),
                )?);
            }
            return Ok(Some(serial));
        }
        if generic_auth {
            anyhow::bail!("DFlash batched propose: generic authoritative requires one lane");
        }
        self.propose_on_lanes(
            last_tokens,
            target_hiddens,
            positions,
            num_drafts,
            states,
            expected_owners,
            ctx,
            grammar_bitmasks,
        )
        .map(Some)
    }
}
