// SPDX-License-Identifier: AGPL-3.0-only

//! One-shot thread-local reuse of `next_layer`'s `hc_attn_pre` readout when
//! DFlash taps a `qwen4_exp` layer (`[19, 23, 27, 31, 35]`).
//!
//! At each tapped layer `i`, `qwen4_dflash_next_pre_into_norm` computes
//! `layers[i + 1]`'s exact `hc_attn_pre` (`y_out` into `norm_output`,
//! `post_out` into `hc_post`) to capture the drafter's context row. Without
//! this reuse, `layers[i + 1]` immediately runs the identical `hc_attn_pre`
//! again (5 redundant `stage + down + finish` triplets per decode/verify step).
//!
//! Keyed strictly on `(streams, norm_w, post_out, num_tokens, hidden_size,
//! stream)` plus `hc_rows` (or `num_tokens == 1`), consumed on first check,
//! and cleared unconditionally by every highway-mutating op (`hc_post*`,
//! `hc_head*`, `hc_expand`) so stale hits are structurally impossible.

use std::cell::Cell;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

#[derive(Clone, Copy)]
struct Entry {
    streams: DevicePtr,
    norm_w: DevicePtr,
    src_y: DevicePtr,
    post_out: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_rows: u32,
    stream: u64,
}

thread_local! {
    static CACHED: Cell<Option<Entry>> = const { Cell::new(None) };
}

/// Clear any pending precomputed `hc_attn_pre` entry (called whenever the
/// highway is mutated or before a non-reusable readout).
pub fn clear() {
    CACHED.with(|c| c.set(None));
}

/// Record a fresh `hc_attn_pre` readout whose `y_out` (`src_y`) and `post_out`
/// can be consumed directly by the immediately following layer's `hc_attn_pre`.
#[allow(clippy::too_many_arguments)]
pub fn record(
    streams: DevicePtr,
    norm_w: DevicePtr,
    src_y: DevicePtr,
    post_out: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_rows: u32,
    stream: u64,
) {
    CACHED.with(|c| {
        c.set(Some(Entry {
            streams,
            norm_w,
            src_y,
            post_out,
            num_tokens,
            hidden_size,
            hc_rows,
            stream,
        }));
    });
}

/// Consume the pending precomputed `hc_attn_pre` entry if it matches this
/// launch identically. Copies `src_y -> y_out` only when the caller requested
/// a different output buffer (e.g. `hidden_states` vs `norm_output`).
#[allow(clippy::too_many_arguments)]
pub fn take_if_match(
    gpu: &dyn GpuBackend,
    streams: DevicePtr,
    norm_w: DevicePtr,
    y_out: DevicePtr,
    post_out: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_rows: Option<u32>,
    stream: u64,
) -> Result<bool> {
    let Some(e) = CACHED.with(|c| c.take()) else {
        return Ok(false);
    };
    let rows_match = match hc_rows {
        Some(r) => e.hc_rows == r,
        None => num_tokens == 1,
    };
    if e.streams == streams
        && e.norm_w == norm_w
        && e.post_out == post_out
        && e.num_tokens == num_tokens
        && e.hidden_size == hidden_size
        && e.stream == stream
        && rows_match
    {
        if e.src_y != y_out {
            gpu.copy_d2d_async(
                e.src_y,
                y_out,
                num_tokens as usize * hidden_size as usize * 2,
                stream,
            )?;
        }
        return Ok(true);
    }
    Ok(false)
}
