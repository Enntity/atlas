// SPDX-License-Identifier: AGPL-3.0-only
//! Multi-owner GLM DFlash verify: piecewise-captured KDA runs
//! (`ATLAS_GLM_VERIFY_GRAPH=1`), mirroring `verify_d_pieces.rs`.

use anyhow::Result;
use atlas_core::config::LayerType;
use spark_runtime::kv_cache::PagedKvCache;

use super::super::TransformerModel;
use super::super::verify_pieces::{self, LongPieceKey};
use crate::layer::glm_long_owner::{GlmLongOwner, GlmLongStage};
use crate::layer::{AttnMetadataDev, ForwardContext};
use crate::traits::SequenceState;

impl TransformerModel {
    pub(super) fn glm_long_pieces_admitted(
        &self,
        kv_cache: &PagedKvCache,
        verify_profile: bool,
        serial_kda: bool,
        n: usize,
        rows: usize,
    ) -> bool {
        let kda_suppress = (self
            .suppress_graphs
            .load(std::sync::atomic::Ordering::Relaxed)
            && kv_cache.latent_shard().is_none())
            || crate::model::graph_flags::debug_no_graph();
        verify_pieces::requested()
            && self.config.model_type == "glm5_next"
            && matches!(self.config.tp_world_size, 2 | 4)
            && self.comm.is_some()
            && self.lora.is_none()
            && !kda_suppress
            && !verify_profile
            && !serial_kda
            && !verify_pieces::diagnostics_sync()
            && !crate::det_trace::on()
            && (1..=8).contains(&n)
            && rows <= u8::MAX as usize
            && self.layers.len() <= u8::MAX as usize
    }

    /// Run the maximal run of KDA layers starting at `layer_idx` through the
    /// multi-owner piecewise graph cache. `Ok(true)` when handled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn glm_long_kda_run(
        &self,
        (layer_idx, rows, dead_rows): (usize, usize, bool),
        seqs: &mut [&mut SequenceState],
        metas: &[AttnMetadataDev],
        save_slots: Option<&[usize]>,
        stage: &GlmLongStage,
        kv_cache: &mut PagedKvCache,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let kda = |i: usize| self.config.layer_type(i) == LayerType::LinearAttention;
        if !kda(layer_idx) {
            return Ok(false);
        }
        if layer_idx > 0 && kda(layer_idx - 1) {
            return Ok(true);
        }
        let n = seqs.len();
        let mut slots = [u16::MAX; 8];
        for (i, seq) in seqs.iter().enumerate() {
            let Ok(slot) = u16::try_from(seq.slot_idx) else {
                return Ok(false);
            };
            if slot == u16::MAX {
                return Ok(false);
            }
            slots[i] = slot;
        }
        let end = (layer_idx..self.layers.len())
            .find(|&i| !kda(i))
            .unwrap_or(self.layers.len());
        let comm = ctx.comm.ok_or_else(|| {
            anyhow::anyhow!("piecewise long-verify graph needs the TP communicator")
        })?;
        let key: LongPieceKey = (slots, n as u8, rows as u8, dead_rows, layer_idx as u8);
        let ks = vec![rows; n];
        let offs: Vec<usize> = (0..n).map(|o| o * rows).collect();
        self.glm_long_pieces
            .run(key, self.gpu.as_ref(), comm, stream, |comm| {
                let ctx = ForwardContext {
                    comm: Some(comm),
                    midchunk_capture: None,
                    ..*ctx
                };
                for li in layer_idx..end {
                    let mut owners: Vec<GlmLongOwner<'_>> = seqs
                        .iter_mut()
                        .zip(metas)
                        .map(|(seq, &meta)| GlmLongOwner {
                            positions: (seq.seq_len..seq.seq_len + rows).collect(),
                            state: seq.layer_states[li].as_mut(),
                            meta,
                        })
                        .collect();
                    self.layers[li].decode_glm_long_owners(
                        &mut owners,
                        kv_cache,
                        stage,
                        &ctx,
                        stream,
                    )?;
                    if let Some(regions) = save_slots {
                        self.try_dflash_capture_batched_at(li, &ks, &offs, Some(regions), stream)?;
                    }
                }
                Ok(())
            })?;
        Ok(true)
    }
}
