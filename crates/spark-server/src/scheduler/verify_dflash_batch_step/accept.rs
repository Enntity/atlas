// SPDX-License-Identifier: AGPL-3.0-only

//! The per-sequence DSpark accept of a batched verify (`step_verify_dflash_batched`).

use super::*;

/// Try to commit aux verify state for the entire uniform-`k` batch in one shot.
pub(super) fn try_commit_batch_aux(
    model: &dyn Model,
    batch: &mut [&mut ActiveSeq],
    ks: &[usize],
    drafts_per_seq: &[Vec<u32>],
    verifieds: &[Vec<u32>],
) -> std::result::Result<bool, anyhow::Error> {
    let Some(k_verify) = ks.first().copied().filter(|&k0| ks.iter().all(|&k| k == k0)) else {
        return Ok(false);
    };
    let total_accepts: Vec<usize> = drafts_per_seq
        .iter()
        .zip(verifieds.iter())
        .map(|(drafts, verified)| {
            let mut n = 0usize;
            for i in 0..drafts.len() {
                if i + 1 >= verified.len() || drafts[i] != verified[i] {
                    break;
                }
                n += 1;
            }
            n + 1
        })
        .collect();
    let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
        batch.iter_mut().map(|a| &mut a.seq).collect();
    model.commit_accepted_prefix_batch(&mut seq_refs, &total_accepts, k_verify)
}

/// Shared DSpark accept / emit / UNIFIED_CTX / re-propose. `seq` has already
/// been advanced by `drafts.len()+1` (same contract as `decode_verify_dflash`).
#[cfg(test)]
pub(in crate::scheduler) fn apply_dflash_accept(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    verified: &[u32],
    num_drafts: usize,
    dflash_verify_raw_argmax: bool,
) {
    apply_dflash_accept_with_commit(
        model,
        a,
        sched,
        drafts,
        verified,
        num_drafts,
        dflash_verify_raw_argmax,
        false,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_dflash_accept_with_commit(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    verified: &[u32],
    _num_drafts: usize,
    _dflash_verify_raw_argmax: bool,
    aux_committed: bool,
    owner_slot: Option<usize>,
) {
    let mut num_accepted = 0usize;
    for i in 0..drafts.len() {
        if i + 1 >= verified.len() {
            break;
        }
        if drafts[i] == verified[i] {
            num_accepted += 1;
        } else {
            break;
        }
    }
    if !drafts.is_empty() {
        crate::scheduler::mtp_accept_debug::record(
            1,
            drafts.len(),
            drafts.first() == verified.first(),
            num_accepted,
        );
        crate::metrics::SPEC_DECODE_NUM_DRAFTS.inc();
        crate::metrics::SPEC_DECODE_NUM_DRAFT_TOKENS.inc_by(drafts.len() as u64);
        crate::metrics::SPEC_DECODE_NUM_ACCEPTED_TOKENS
            .inc_by(num_accepted.min(drafts.len()) as u64);
    }
    if crate::scheduler::adaptive_spec::judges_block(drafts.len()) {
        crate::scheduler::adaptive_spec::record_verify(a, num_accepted, drafts.len(), sched);
    } else {
        crate::scheduler::adaptive_spec::note_narrow(a, num_accepted, drafts.len(), sched);
    }

    let tokens_len = drafts.len() + 1;
    let pre_verify_len = a.seq.seq_len.saturating_sub(tokens_len);
    let target_seq_len = pre_verify_len + num_accepted + 1;
    let to_drop = a.seq.seq_len.saturating_sub(target_seq_len);
    if to_drop > 0 {
        a.seq.seq_len = target_seq_len;
        let pop_n = to_drop.min(a.seq.tokens.len());
        for _ in 0..pop_n {
            a.seq.tokens.pop();
        }
    }

    if sched.levers.dflash_unified_ctx {
        let res = match owner_slot {
            Some(slot) => {
                model.commit_ctx_from_slot(&mut a.seq, slot, num_accepted + 1, pre_verify_len)
            }
            None => model.commit_ctx(&mut a.seq, num_accepted + 1, pre_verify_len),
        };
        if let Err(e) = res {
            tracing::error!("commit_ctx (kgamma batched): {e:#}");
        }
    }

    // Committed before emission (see `verify_dflash_tail`): an emit that
    // finishes the sequence returns, and finish caches the committed state.
    let k_verify = drafts.len() + 1;
    let total_accepted = num_accepted + 1;
    if !aux_committed
        && let Err(e) = model.commit_accepted_prefix(&mut a.seq, total_accepted, k_verify)
    {
        tracing::error!("commit_accepted_prefix (dflash batched): {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }

    for i in 0..num_accepted {
        emit_span_row(a, drafts[i], None, sched, i, total_accepted);
        if a.finished {
            return;
        }
    }
    let bonus_idx = num_accepted;
    if bonus_idx < verified.len() {
        let bonus = verified[bonus_idx];
        emit_span_row(a, bonus, None, sched, bonus_idx, total_accepted);
        if a.finished {
            return;
        }
        a.last_token = bonus;
    }

    crate::metrics::SPEC_DECODE_VERIFY
        .with_label_values(&[
            "dflash",
            if num_accepted == drafts.len() {
                "accept_all"
            } else {
                "accept_partial"
            },
        ])
        .inc();

    let bonus_token_idx = total_accepted.saturating_sub(1);
    if let Err(e) = model.save_hidden_for_mtp(bonus_token_idx, 0) {
        tracing::error!("save_hidden_for_mtp (dflash batched): {e:#}");
    }
    if let Err(e) = model.trim_proposer_state(&mut a.seq, num_accepted, 0) {
        tracing::error!("trim_proposer_state (dflash batched): {e:#}");
    }
    // Propose is deferred to step_verify_dflash_batched so every seq
    // uses stash hiddens + eager propose_batch (no shared-graph clobber).
}
