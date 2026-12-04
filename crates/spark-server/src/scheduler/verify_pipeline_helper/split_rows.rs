// SPDX-License-Identifier: AGPL-3.0-only

//! Verify picks on an argmax-only vocabulary-split head that can still sample
//! (`Model::verify_split_sampling`: GLM over the TP2 pair or the TP4 chain).
//!
//! The head's logits buffer holds only this rank's part of each row, so the
//! host pipeline cannot read the rows. A sampled sequence whose pipeline only
//! masks or biases a few special tokens (the think and tool tags) picks from
//! the ranks' candidates (`spark_model::model::SplitRow`): its present tokens
//! at their logits, the absent ones NaN, through the same pipeline and the
//! same sampler as a whole row, which picks exactly what the whole row would
//! or answers that the candidates do not decide it. Only then, and for every
//! other sequence (penalties, grammar, a forced token, ...), are the rows
//! fetched whole and picked as on any other head. Rows are picked in order
//! and stop at the first that rejects its draft, so a sampled row's pick is
//! its sample and the draft is accepted exactly while the samples match it:
//! exact rejection sampling for a one-hot draft.

use super::{ActiveSeq, HostRows, LogitsContext, Model, pick_processed, verify_pick_with_pipeline};
use crate::scheduler::mtp_timing::Phase;

thread_local! {
    /// The vocabulary-wide row a candidates pick runs on, reused.
    static VIEW: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The split head's picks for verify rows `[0, argmax_ids.len())`, judged
/// against `drafts`: the span ends at the first pick that is not its draft.
pub(in crate::scheduler) fn split_verify_picks(
    model: &dyn Model,
    argmax_ids: &[u32],
    drafts: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
) -> anyhow::Result<Vec<u32>> {
    let k = argmax_ids.len();
    let vocab = model.vocab_size();
    let mut rows: Option<Vec<spark_model::model::SplitRow>> = None;
    let mut rows_checked = false;
    let mut whole: Option<HostRows> = None;
    let mut view = VIEW.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let mut ids: Vec<u32> = Vec::new();
    let picks = super::selection::span_picks(k, a, ctx, Some(drafts), |i, a| {
        if let Some(pick) = greedy_raw_pick(argmax_ids[i], a, ctx) {
            return Ok(pick);
        }
        if !rows_checked {
            rows_checked = true;
            if candidates_serve(a, ctx, k) {
                let t = std::time::Instant::now();
                let temp = if a.temperature > 0.0 && !ctx.sampling.force_temp_zero {
                    a.temperature
                } else {
                    1.0
                };
                rows = Some(model.verify_split_candidates(k, temp, &specials(a, ctx))?);
                ctx.timing.record(Phase::D2h, t);
            }
        }
        if let Some(row) = rows.as_ref().map(|r| &r[i]) {
            view.clear();
            view.resize(vocab, f32::NAN);
            ids.clear();
            for &(id, v) in &row.present {
                view[id as usize] = v;
                ids.push(id);
            }
            let absent = row.absent.map(|absent| (absent, ids.as_slice()));
            if let Some(pick) = pick_processed(&mut view, vocab, a, ctx, absent) {
                return Ok(pick);
            }
        }
        if whole.is_none() {
            let t = std::time::Instant::now();
            let mut buf = HostRows::take(&ctx.scratch.host_bytes, k * vocab * 2);
            model.verify_split_full_rows(k, &mut buf)?;
            ctx.timing.record(Phase::D2h, t);
            whole = Some(buf);
        }
        let buf = whole.as_ref().expect("fetched above");
        Ok::<_, anyhow::Error>(verify_pick_with_pipeline(
            &buf[i * vocab * 2..(i + 1) * vocab * 2],
            false,
            vocab,
            a,
            ctx,
        ))
    });
    VIEW.with(|v| *v.borrow_mut() = view);
    picks
}

/// Whether `ForcedThinkEndInjector` can fire or tick `sentence_defer_count` on
/// this row's state.
fn forced_think_end_armed(a: &ActiveSeq) -> bool {
    use crate::scheduler::confidence::{
        MAX_SENTENCE_DEFER_TOKENS, THINK_DEFER_ABS_CEILING, THINK_DEFER_BUDGET_FACTOR,
    };
    if !a.inside_thinking {
        return false;
    }
    let defer_hard_override = match a.thinking_budget {
        Some(b) => a.thinking_tokens >= b.saturating_mul(THINK_DEFER_BUDGET_FACTOR),
        None => a.thinking_tokens >= THINK_DEFER_ABS_CEILING,
    } || a.sentence_defer_count >= MAX_SENTENCE_DEFER_TOKENS;
    a.force_end_thinking || defer_hard_override
}

/// Per-row greedy fast path on the split head: when `raw` (already computed by
/// the split GPU argmax) is provably invariant under every active pipeline
/// stage and penalty at this row's `SpanShadow` state, return `Some(raw)` with
/// zero RDMA gather, zero stream sync, and zero host dequant.
fn greedy_raw_pick(raw: u32, a: &ActiveSeq, ctx: &LogitsContext) -> Option<u32> {
    if !ctx.sampling.fast_masked || ctx.sampling.adadec_diagnostic {
        return None;
    }
    let greedy = a.temperature == 0.0 || ctx.sampling.force_temp_zero;
    if !greedy {
        return None;
    }
    if crate::scheduler::min_tokens_ban::banned_ids(a).is_some_and(|b| b.contains(&raw))
        || crate::scheduler::loop_steer::banned_token(a) == Some(raw)
    {
        return None;
    }
    if ctx.sampling.force_temp_zero {
        return Some(raw);
    }
    // Stage 1 (F2): mutates confidence streak from full softmax.
    let f2_runs = !ctx.sampling.disable_watchdogs
        && a.inside_thinking
        && !a.force_end_thinking
        && a.thinking_tokens >= 400
        && ctx.watchdog.confidence_early_stop;
    if f2_runs || forced_think_end_armed(a) {
        return None;
    }
    // Stage 2 (MidWordThinkEndMask): masks `think_end` while thinking.
    if !ctx.sampling.disable_watchdogs
        && ctx.glm_tool_boundary.is_none()
        && ctx.limits.message_open.is_none()
        && a.inside_thinking
        && Some(raw) == ctx.think_end_token
    {
        return None;
    }
    // Stage 3 (PostCloseThinkMask): masks `think_end` / `think_start`.
    if a.think_ended {
        if ctx.limits.message_open.is_some() {
            if a.think_force_closed && Some(raw) == a.think_start_token {
                return None;
            }
        } else if Some(raw) == ctx.think_end_token || Some(raw) == a.think_start_token {
            return None;
        }
    }
    // Stage 4 (ToolCallDuringThinkingMask): masks or lowers `tool_call_start`.
    let native_boundary = a.tools_present
        && ctx.glm_tool_boundary.is_some()
        && ctx.glm_tool_boundary == ctx.tool_call_start_token;
    if ((a.inside_thinking && !native_boundary) || (!a.inside_thinking && a.suppress_tool_call))
        && Some(raw) == ctx.tool_call_start_token
    {
        return None;
    }
    // Stage 6 (PinToToolCallStart) and Stages 7-8 (active grammar).
    if (crate::scheduler::fast_greedy::tool_pin_armed(a) && ctx.tool_call_start_token.is_some())
        || a.grammar_state
            .as_ref()
            .is_some_and(|gs| !gs.is_terminated())
    {
        return None;
    }
    // Penalties + bias: non-raising biases that do not touch `raw` (including
    // the A4 `-8.0` floor on `</think>` and hard `-inf` bans) cannot move the
    // argmax away from `raw`.
    let p = crate::scheduler::sample_step::verify_penalty_params(a);
    let penalties_neutral = p.repetition_penalty == 1.0
        && p.presence_penalty == 0.0
        && p.frequency_penalty == 0.0
        && p.lz_penalty == 0.0
        && p.dry_multiplier == 0.0
        && p.logit_bias
            .iter()
            .all(|&(id, delta)| delta <= 0.0 && (id != raw || delta == 0.0));
    penalties_neutral.then_some(raw)
}

/// Whether the candidates can serve this sequence's rows: either a sampled row
/// whose pipeline acts on the special tokens alone (no grammar, neutral
/// penalties and bias, nothing forced, no loop steer, no F2 confidence sums),
/// or a greedy row with non-raising biases (e.g. a masked special token or A4
/// floor) whose argmax can be decided by the top-64 candidates without
/// fetching whole `[K, vocab]` rows.
fn candidates_serve(a: &ActiveSeq, ctx: &LogitsContext, k: usize) -> bool {
    use crate::scheduler::fast_greedy::{PenaltyGate, classify_penalties, tool_pin_armed};
    let common = !ctx.sampling.adadec_diagnostic
        && a.grammar_state.is_none()
        && !a.require_tool_call
        && !tool_pin_armed(a)
        && !forced_think_end_armed(a)
        && a.loop_steers >= a.loop_steer_max
        && !super::prepick::f2_may_run(a, ctx, k);
    if !common {
        return false;
    }
    let p = crate::scheduler::sample_step::verify_penalty_params(a);
    if a.temperature > 0.0 && ctx.sampling.mtp_verify_sample && !ctx.sampling.force_temp_zero {
        classify_penalties(&p) == PenaltyGate::Neutral
    } else if a.temperature == 0.0 || ctx.sampling.force_temp_zero {
        p.repetition_penalty == 1.0
            && p.presence_penalty == 0.0
            && p.frequency_penalty == 0.0
            && p.lz_penalty == 0.0
            && p.dry_multiplier == 0.0
            && p.logit_bias.iter().all(|&(_, delta)| delta <= 0.0)
    } else {
        false
    }
}

/// The tokens the pipeline masks or biases on such a row.
fn specials(a: &ActiveSeq, ctx: &LogitsContext) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::with_capacity(4);
    for id in [
        ctx.think_end_token,
        a.think_start_token,
        ctx.tool_call_start_token,
        ctx.glm_tool_boundary,
    ]
    .into_iter()
    .flatten()
    {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

#[cfg(test)]
#[path = "split_rows_tests.rs"]
mod tests;
