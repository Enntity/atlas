// SPDX-License-Identifier: AGPL-3.0-only

//! One visit of an Inkling 2 physical layer: its weights, its per-sequence
//! conv state, and the engine's entry points. Every entry point runs
//! [`Inkling2Layer::forward`] over a [`Batch`]: a decode step, a prefill chunk
//! or a verify run of one sequence, or one decode token each of several. The
//! model runs layer-major, so every per-token state the visits pass along
//! (block stack, prelude save, messages) is kept per row in `Shared`.

use std::any::Any;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use super::batch::Batch;
use super::glue::GlueKernels;
use super::ops::{self, Inkling2Kernels};
use super::owner_runs::owner_runs;
use super::schedule::Visit;
use super::shared::{Dims, Shared};
use super::weights::{GlobalWeights, PhysicalWeights};
use crate::layer::{ForwardContext, LayerState, TransformerLayer};

/// Numerics shared by every visit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_n_floor: f32,
    pub log_alpha: f32,
    pub conv_k: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub gate_rank: usize,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub route_scale: f32,
}

/// Per-sequence conv state of one visit: k, v, post-attention and post-MLP
/// convs, `[channels, k - 1]` fp32 each.
pub(crate) struct Inkling2SeqState {
    pub conv: DevicePtr,
    /// Verify journal: the conv state before the last verify, then that
    /// verify's conv inputs (k, v, post-attention, post-MLP), so a rejected
    /// tail can be rolled back.
    pub journal: DevicePtr,
    /// Rows the journal holds for the last verify (0 = none).
    pub journal_rows: usize,
    /// True when the verify conv inputs live in `Shared::c1_verify_inputs`.
    pub journal_in_shared: bool,
    /// A graph-padding row's state: the shared pad buffer, owned by no one.
    pub pad: bool,
    /// True when `(conv, journal)` came from `Inkling2Layer::state_pool`.
    pub pooled: bool,
}

impl LayerState for Inkling2SeqState {
    fn as_any(&self) -> &dyn Any { self }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

pub(crate) struct Inkling2Layer {
    pub visit_idx: usize,
    pub visit: Visit,
    pub w: PhysicalWeights,
    pub g: GlobalWeights,
    /// `[core, 4, H]` fp32: per loop layer the q, k, v, mlp message queries
    pub msg_queries: DevicePtr,
    pub k: Inkling2Kernels,
    pub gk: GlueKernels,
    pub dims: Dims,
    pub p: Params,
    pub shared: Shared,
    /// The conv-state bases this visit's state table holds on the device.
    pub bound_states: Mutex<Vec<u64>>,
    /// The verify-journal bases this visit's journal table holds on the device.
    pub bound_journals: Mutex<Vec<u64>>,
    /// Recycled pre-allocated `(conv, journal)` slabs for sequences (zero runtime alloc/free).
    pub state_pool: Mutex<Vec<(DevicePtr, DevicePtr)>>,
    /// Whether the visit's input projections run as one launch (`proj.rs`)
    pub fused_proj: bool,
    /// Whether one decode row's input projections, NVFP4 ones among them, run
    /// as one launch (`proj.rs`)
    pub fused_mixed: bool,
    /// LoopCD's last reference visit: the hidden buffer of the forward that
    /// last wrote `Shared::loopcd_ref` (`loopcd.rs`), shared with the head.
    pub loopcd_rows: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl Inkling2Layer {
    pub(super) fn conv_state_bytes(&self) -> usize {
        self.dims.conv_state_bytes()
    }

    /// Each conv's channels, its offset in the state (fp32 elements) and its
    /// input rows' offset in the journal (bytes past the saved state).
    pub(super) fn conv_layout(&self) -> [(usize, usize, usize); 4] {
        let (kv, h, km1) = (self.dims.kv_dim, self.dims.hidden, self.p.conv_k - 1);
        let rows = MAX_VERIFY_ROWS * 2;
        [
            (kv, 0, 0),
            (kv, kv * km1, kv * rows),
            (h, 2 * kv * km1, 2 * kv * rows),
            (h, (2 * kv + h) * km1, (2 * kv + h) * rows),
        ]
    }

    pub(crate) fn journal_bytes(&self) -> usize {
        self.conv_state_bytes() + self.dims.verify_inputs_bytes()
    }

    pub(super) fn c1_journal_inputs(&self) -> DevicePtr {
        self.shared
            .c1_verify_inputs
            .offset(self.visit_idx * self.dims.verify_inputs_bytes())
    }
}

/// Verify rows a journal holds (a DSpark block is 8).
pub(crate) const MAX_VERIFY_ROWS: usize = 16;

fn seq_state(state: &mut dyn LayerState) -> Result<&mut Inkling2SeqState> {
    state
        .as_any_mut()
        .downcast_mut::<Inkling2SeqState>()
        .context("inkling2 layer state")
}

pub(super) fn conv_base(state: &mut dyn LayerState) -> Result<DevicePtr> {
    Ok(seq_state(state)?.conv)
}

impl Inkling2Layer {
    /// `rows` consecutive tokens of one sequence from `seq_len`, journaled
    /// (when it fits) so a verify's rejected rows can be rolled back.
    #[allow(clippy::too_many_arguments)]
    fn verify_run(
        &self, hidden: DevicePtr, rows: usize, state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache, seq_len: usize, block_table: &[u32],
        ctx: &ForwardContext, stream: u64,
    ) -> Result<()> {
        let st = seq_state(state)?;
        let mut batch = Batch::one(seq_len, rows, block_table);
        st.journal_rows = 0;
        st.journal_in_shared = false;
        if rows <= MAX_VERIFY_ROWS {
            if ctx.graph_capture {
                batch.journals.push(self.c1_journal_inputs());
                batch.journal_inputs_only = true;
                st.journal_in_shared = true;
            } else {
                batch.journals.push(st.journal);
            }
            st.journal_rows = rows;
        }
        self.forward(hidden, &batch, &[st.conv], kv_cache, ctx, stream)
    }
}

impl TransformerLayer for Inkling2Layer {
    fn decode(
        &self, hidden: DevicePtr, _residual: DevicePtr, state: &mut dyn LayerState,
        kv_cache: &mut PagedKvCache, seq_len: usize, block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>, _disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext, stream: u64,
    ) -> Result<()> {
        let batch = Batch::one(seq_len, 1, block_table);
        self.forward(hidden, &batch, &[conv_base(state)?], kv_cache, ctx, stream)
    }

    fn prefill(
        &self, hidden: DevicePtr, _residual: DevicePtr, num_tokens: usize,
        state: &mut dyn LayerState, kv_cache: &mut PagedKvCache, seq_len_start: usize,
        block_table: &mut Vec<u32>, _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>, _kv_write_start: usize,
        ctx: &ForwardContext, stream: u64,
    ) -> Result<()> {
        let batch = Batch::one(seq_len_start, num_tokens, block_table);
        self.forward(hidden, &batch, &[conv_base(state)?], kv_cache, ctx, stream)
    }

    fn prefill_multi(&self, pass: &mut crate::layer::MultiPass<'_, '_>) -> Result<()> {
        self.prefill_multi_forward(pass)
    }

    fn decode_batched(
        &self, hidden: DevicePtr, _residual: DevicePtr, num_tokens: usize,
        state: &mut dyn LayerState, kv_cache: &mut PagedKvCache, seq_len: usize,
        block_table: &mut Vec<u32>, _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>, ctx: &ForwardContext, stream: u64,
    ) -> Result<()> {
        self.verify_run(hidden, num_tokens, state, kv_cache, seq_len, block_table, ctx, stream)
    }

    fn rollback_aux_verify(
        &self, state: &mut dyn LayerState, num_accepted: usize, k: usize,
        gpu: &dyn GpuBackend, stream: u64,
    ) -> Result<()> {
        let st = seq_state(state)?;
        if num_accepted >= k {
            st.journal_rows = 0;
            st.journal_in_shared = false;
            return Ok(());
        }
        ensure!(
            st.journal_rows == k,
            "inkling2 visit {}: no journal for a {k}-row verify (have {})",
            self.visit_idx,
            st.journal_rows
        );
        gpu.copy_d2d_async(st.journal, st.conv, self.conv_state_bytes(), stream)?;
        if num_accepted > 0 {
            let inputs = if st.journal_in_shared {
                self.c1_journal_inputs()
            } else {
                st.journal.offset(self.conv_state_bytes())
            };
            for (channels, state_off, journal_off) in self.conv_layout() {
                ops::sconv_rewind(
                    gpu, &self.k, inputs.offset(journal_off), st.conv.offset(state_off * 4),
                    channels, self.p.conv_k, num_accepted, stream,
                )?;
            }
        }
        st.journal_rows = 0;
        st.journal_in_shared = false;
        Ok(())
    }

    fn rollback_aux_verify_batch(
        &self, states: &mut [&mut dyn LayerState], num_accepted: &[usize], k: usize,
        gpu: &dyn GpuBackend, stream: u64,
    ) -> Result<bool> {
        self.rollback_aux_batch(states, num_accepted, k, gpu, stream)
    }

    /// One token each of `num_seqs` rows: `active_seqs` sequences, then graph
    /// padding (the model's seq_len 0, dummy block and pad state), so a graph
    /// of this width replays for any batch that pads to it.
    fn decode_multi_seq<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_seqs: usize,
        _active_seqs: usize,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let batch = Batch {
            seqs: (0..num_seqs)
                .map(|i| (seq_lens[i], block_tables[i].as_slice()))
                .collect(),
            rows_per_seq: 1,
            journals: Vec::new(),
            journal_inputs_only: false,
        };
        let bases = states[..num_seqs]
            .iter_mut()
            .map(|s| conv_base(&mut **s))
            .collect::<Result<Vec<_>>>()?;
        self.forward(hidden, &batch, &bases, kv_cache, ctx, stream)
    }

    /// Verify rows, journaled like [`Self::decode_batched`] (the default
    /// would give each row a throwaway state, losing the conv history). Each
    /// sequence's rows are consecutive tokens, in sequence order; equal row
    /// counts run as one batch, uneven ones one sequence at a time.
    fn decode_multi_seq_rows<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_rows: usize,
        seq_states: &'a mut [&'b mut (dyn LayerState + 'static)],
        row_owner: &[usize],
        kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let runs = owner_runs(
            &row_owner[..num_rows.min(row_owner.len())],
            seq_states.len(),
        )?;
        ensure!(
            runs.iter().map(|r| r.1).sum::<usize>() == num_rows,
            "inkling2: {num_rows} verify rows but {} owned rows",
            row_owner.len()
        );
        let k = runs[0].1;
        if runs.iter().all(|r| r.1 == k) && k <= MAX_VERIFY_ROWS {
            let graphed_c1 = runs.len() == 1 && ctx.graph_capture;
            let mut batch = Batch {
                seqs: runs
                    .iter()
                    .map(|&(first, _)| (seq_lens[first], block_tables[first].as_slice()))
                    .collect(),
                rows_per_seq: k,
                journals: Vec::with_capacity(runs.len()),
                journal_inputs_only: graphed_c1,
            };
            let mut bases = Vec::with_capacity(runs.len());
            for state in seq_states.iter_mut() {
                let st = seq_state(&mut **state)?;
                if graphed_c1 {
                    batch.journals.push(self.c1_journal_inputs());
                    st.journal_in_shared = true;
                } else {
                    batch.journals.push(st.journal);
                    st.journal_in_shared = false;
                }
                st.journal_rows = k;
                bases.push(st.conv);
            }
            return self.forward(hidden, &batch, &bases, kv_cache, ctx, stream);
        }
        anyhow::bail!(
            "inkling2: decode_multi_seq_rows requires uniform rows_per_seq <= {MAX_VERIFY_ROWS} \
             (got runs {runs:?}); caller must split ragged batches across all visits"
        )
    }

    /// Bind the decode sequence's conv state into this visit's table before
    /// the step's graph capture or replay.
    fn decode_prestage(
        &self,
        _token: u32,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        self.bind_states(gpu, &[conv_base(state)?], false, stream)
            .map(|_| ())
    }

    /// Bind conv state and save pre-verify state outside C1 verify CUDA graphs.
    fn verify_prestage(
        &self,
        tokens: &[u32],
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let st = seq_state(state)?;
        self.bind_states(gpu, &[st.conv], false, stream)?;
        if tokens.len() <= MAX_VERIFY_ROWS {
            gpu.copy_d2d_async(st.conv, st.journal, self.conv_state_bytes(), stream)?;
            st.journal_rows = tokens.len();
            st.journal_in_shared = true;
        } else {
            st.journal_rows = 0;
            st.journal_in_shared = false;
        }
        Ok(())
    }

    fn verify_multi_prestage(
        &self, states: &mut [&mut dyn LayerState], k: usize, seqs: &[(usize, &[u32])],
        block_size: usize, gpu: &dyn GpuBackend, stream: u64,
    ) -> Result<()> {
        self.verify_multi_prestage_impl(states, k, seqs, block_size, gpu, stream)
    }

    fn batched_decode_graph_unsupported(&self) -> bool { false }

    fn multi_seq_decode_graph_unsupported(&self) -> bool { false }

    /// Bind the step's conv states, then the pad state up to `padded_n`.
    fn multi_seq_prestage(
        &self,
        states: &mut [&mut dyn LayerState],
        padded_n: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let mut bases = states
            .iter_mut()
            .map(|s| conv_base(&mut **s))
            .collect::<Result<Vec<_>>>()?;
        bases.resize(padded_n.max(bases.len()), self.shared.pad_conv);
        self.bind_states(gpu, &bases, false, stream).map(|_| ())
    }

    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        let bytes = self.conv_state_bytes();
        let pooled = self.state_pool.lock().ok().and_then(|mut p| p.pop());
        let (conv, journal, is_pooled) = match pooled {
            Some((c, j)) => (c, j, true),
            None => (
                gpu.alloc(bytes).context("allocate inkling2 conv state")?,
                gpu.alloc(self.journal_bytes())
                    .context("allocate inkling2 verify journal")?,
                false,
            ),
        };
        gpu.memset_async(conv, 0, bytes, gpu.default_stream())?;
        Ok(Box::new(Inkling2SeqState {
            conv, journal, journal_rows: 0, journal_in_shared: false, pad: false, pooled: is_pooled,
        }))
    }

    /// Prefix-cache snapshots carry each visit's conv state (its only
    /// per-sequence state besides KV) as an aux blob: copied out at a
    /// snapshot, back in on a hit before the remaining prefill runs.
    fn has_aux_state(&self) -> bool {
        true
    }

    fn snapshot_aux_into(
        &self,
        state: &dyn LayerState,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        let st = state
            .as_any()
            .downcast_ref::<Inkling2SeqState>()
            .context("inkling2: foreign layer state")?;
        if st.pad {
            return Ok(false);
        }
        buf.resize(self.conv_state_bytes(), 0);
        crate::layers::aux_d2h::copy(gpu, st.conv, buf, stream)?;
        Ok(true)
    }

    fn restore_aux(
        &self,
        state: &mut dyn LayerState,
        blob: &[u8],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let bytes = self.conv_state_bytes();
        let st = state
            .as_any_mut()
            .downcast_mut::<Inkling2SeqState>()
            .context("inkling2: foreign layer state")?;
        ensure!(
            !st.pad && blob.len() == bytes,
            "inkling2: conv-state blob of {} bytes for a {bytes}-byte state",
            blob.len()
        );
        gpu.copy_h2d_async(blob, st.conv, stream)?;
        // a restored state has no verify behind it to roll back
        st.journal_rows = 0;
        Ok(())
    }

    /// Every padding row writes the one shared pad state.
    fn padding_state(&self, _gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        ensure!(
            self.shared.is_attached(),
            "inkling2: padding state before attach"
        );
        Ok(Box::new(Inkling2SeqState {
            conv: self.shared.pad_conv, journal: DevicePtr::NULL,
            journal_rows: 0, journal_in_shared: false, pad: true, pooled: false,
        }))
    }

    fn free_state(&self, gpu: &dyn GpuBackend, state: &mut dyn LayerState) -> Result<()> {
        if let Some(st) = state.as_any_mut().downcast_mut::<Inkling2SeqState>()
            && !st.pad
            && !st.conv.is_null()
        {
            let (conv, journal) = (st.conv, st.journal);
            (st.conv, st.journal) = (DevicePtr::NULL, DevicePtr::NULL);
            if st.pooled && let Ok(mut pool) = self.state_pool.lock() {
                pool.push((conv, journal));
                return Ok(());
            }
            gpu.free(conv)?;
            if !journal.is_null() { gpu.free(journal)?; }
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> { Some(self) }
}
