// SPDX-License-Identifier: AGPL-3.0-only

//! Last-layer (`L = num_layers - 1`) early token crop for prefill (`llama.cpp` #33734).
//!
//! Once the final layer's attention writes all `T` tokens into the KV cache
//! (and QSA indexer cache), no downstream layer reads rows `0..T-1` of the
//! final layer's attention output, mHC streams, FFN/MoE, or `hc_head`:
//! - On intermediate chunks (`!is_last_chunk`), ALL `T` post-KV rows are dead
//!   (`SkipAll`) when prompt logprobs / DFlash capture / MTP prompt priming are off.
//! - On the final chunk (`is_last_chunk`), ONLY row `T - 1` is read by
//!   `final_norm_rows` + `lm_head` (`LastRowOnly`).
//!
//! Bit-exact (`0.0000` KL) and prefix-cache-safe (100% of KV & QSA cache writes run).

use std::cell::Cell;

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::types_layer::Qwen3AttentionLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;
use crate::layers::qwen3_attention::HcWeights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CropMode {
    Off,
    SkipAll,
    /// Run post-attention mHC + FFN + `hc_post` on ONLY the last `keep` rows
    /// (`1 <= keep <= num_tokens / 2`). When `keep > 1`, copies the updated
    /// `hc_streams[0..keep)` back to `hc_streams[num_tokens - keep..num_tokens)`
    /// so post-layer HC4 capture sees bit-identical tail rows. Always writes
    /// `hc_head` output for the final token into `hidden[num_tokens - 1]`.
    LastRows(usize),
}

thread_local! {
    static CROP_MODE: Cell<CropMode> = const { Cell::new(CropMode::Off) };
}

pub(crate) struct CropGuard(CropMode);

impl Drop for CropGuard {
    fn drop(&mut self) {
        CROP_MODE.with(|c| c.set(self.0));
    }
}

/// Enter a scoped last-layer crop state (`Off`, `SkipAll`, or `LastRows(keep)`).
pub(crate) fn enter_mode(mode: CropMode) -> CropGuard {
    let prev = CROP_MODE.with(|c| c.replace(mode));
    CropGuard(prev)
}

#[inline]
pub(crate) fn skip_all() -> bool {
    CROP_MODE.with(|c| c.get() == CropMode::SkipAll)
}

#[inline]
pub(crate) fn last_rows_keep() -> Option<usize> {
    CROP_MODE.with(|c| match c.get() {
        CropMode::LastRows(k) if k > 0 => Some(k),
        _ => None,
    })
}

impl Qwen3AttentionLayer {
    /// Run layer `L-1`'s post-attention mHC + FFN/MoE + `hc_head` on ONLY the
    /// last `keep` rows (`1 <= keep <= num_tokens / 2`), writing bit-identically
    /// into `hidden[num_tokens - 1]` (and restoring `hc_streams[start..num_tokens)`
    /// when `keep > 1` for post-layer HC4 capture).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_last_layer_tail_rows(
        &self,
        hc: &HcWeights,
        attn_out: DevicePtr,
        hc_streams: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        hidden: DevicePtr,
        num_tokens: usize,
        keep: usize,
        h: usize,
        hc_mult: u32,
        eps: f32,
        block_norm: bool,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let start = num_tokens - keep;
        let last = num_tokens - 1;
        let hc_m = hc_mult as usize;
        let k_u32 = keep as u32;
        // Copy rows `[start..num_tokens)` to `[0..keep)` so standard row-0 ops
        // (`hc_pre_prefill_site` reads `ctx.buffers.hc_streams()` at offset 0)
        // run cleanly on `n = keep`. Caller enforces `keep <= num_tokens / 2`
        // so source and destination ranges are strictly disjoint.
        ctx.gpu.copy_d2d_async(
            attn_out.offset(start * h * 2),
            attn_out,
            keep * h * 2,
            stream,
        )?;
        ctx.gpu.copy_d2d_async(
            hc_streams.offset(start * hc_m * h * 4),
            hc_streams,
            keep * hc_m * h * 4,
            stream,
        )?;
        ctx.gpu.copy_d2d_async(
            post.offset(start * hc_m * 4),
            post,
            keep * hc_m * 4,
            stream,
        )?;
        if !comb.is_null() {
            ctx.gpu.copy_d2d_async(
                comb.offset(start * hc_m * hc_m * 4),
                comb,
                keep * hc_m * hc_m * 4,
                stream,
            )?;
        }

        ops::hc_post_site(
            ctx.gpu,
            self.hc_post_k,
            hc,
            attn_out,
            hc_streams,
            post,
            comb,
            hc_streams,
            k_u32,
            h as u32,
            stream,
        )?;
        let normed2 = ctx.buffers.norm_output();
        let ffn_norm = block_norm
            .then(|| self.hc_prefill_norm(&self.post_attn_norm, normed2, ctx))
            .flatten();
        let ffn_normed =
            self.hc_pre_prefill_site(&hc.ffn, hc, hidden, k_u32, ffn_norm, ctx, stream)?;
        if block_norm && !ffn_normed {
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                hidden,
                &self.post_attn_norm,
                normed2,
                k_u32,
                h as u32,
                eps,
                stream,
            )?;
        } else if !block_norm {
            ctx.gpu
                .copy_d2d_async(hidden, normed2, keep * h * 2, stream)?;
        }
        self.ffn
            .forward_prefill(normed2, keep, ctx, stream)
            .map_err(|e| anyhow::anyhow!("ffn.forward_prefill (last-layer crop) failed: {e}"))?;
        let dense_out = ctx.buffers.moe_output();
        ops::hc_post_site(
            ctx.gpu,
            self.hc_post_k,
            hc,
            dense_out,
            hc_streams,
            post,
            comb,
            hc_streams,
            k_u32,
            h as u32,
            stream,
        )?;
        let last_local_hc = hc_streams.offset((keep - 1) * hc_m * h * 4);
        if let Some(ref head) = hc.head {
            ops::hc_head_site(
                ctx.gpu,
                self.hc_head_k,
                last_local_hc,
                head,
                hc,
                hidden.offset(last * h * 2),
                ctx.buffers.hc_lowrank_scratch(),
                1,
                h as u32,
                eps,
                stream,
            )?;
        } else if ctx.config.model_type == "glm5_next" {
            self.hc_contract_prefill(
                last_local_hc,
                hidden.offset(last * h * 2),
                1,
                hc_mult,
                ctx,
                stream,
            )?;
        }
        if keep > 1 {
            // Restore updated tail rows back into `[start..num_tokens)` so
            // post-layer HC4 capture reads them at their original positions.
            ctx.gpu.copy_d2d_async(
                hc_streams,
                hc_streams.offset(start * hc_m * h * 4),
                keep * hc_m * h * 4,
                stream,
            )?;
        }
        Ok(())
    }
}
