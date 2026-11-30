// SPDX-License-Identifier: AGPL-3.0-only

//! The sequences one Inkling 2 forward carries, and the metadata the visits
//! read for them: a run of consecutive tokens of one sequence (a decode step,
//! a prefill chunk), or one token each of several sequences (a decode batch),
//! plus each visit's table of the sequences' conv states.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::layer::{Inkling2Layer, Inkling2SeqState, MAX_VERIFY_ROWS};
use crate::layer::{ForwardContext, LayerState};

pub(super) struct Batch<'a> {
    /// Per sequence: the position of its first row, and its block table.
    pub seqs: Vec<(usize, &'a [u32])>,
    /// Rows of each sequence (consecutive tokens from its first position).
    pub rows_per_seq: usize,
    /// A verify run's journals, one per sequence (see
    /// `Inkling2SeqState::journal`); empty when the run is not journaled.
    pub journals: Vec<DevicePtr>,
    /// True when `journals` points directly at the inputs region (the pre-step
    /// conv state was already saved in `verify_prestage` outside CUDA graphs).
    pub journal_inputs_only: bool,
}

impl<'a> Batch<'a> {
    pub(super) fn one(start: usize, rows: usize, table: &'a [u32]) -> Self {
        Self {
            seqs: vec![(start, table)],
            rows_per_seq: rows,
            journals: Vec::new(),
            journal_inputs_only: false,
        }
    }

    pub(super) fn rows(&self) -> usize {
        self.seqs.len() * self.rows_per_seq
    }

    /// Block-table entries between two rows' tables: 0 when every row reads
    /// one sequence's table, else the longest table (one table per row).
    pub(super) fn table_stride(&self) -> usize {
        if self.seqs.len() == 1 {
            0
        } else {
            self.seqs.iter().map(|(_, t)| t.len()).max().unwrap_or(0)
        }
    }
}

/// Where a forward's row metadata lives: the model's staged decode metadata
/// (stable buffers, refreshed before a graph replay), or the rows visit 0
/// uploads itself (prefill and verify runs, which the model stages without a
/// device block table).
#[derive(Clone, Copy)]
pub(super) struct Meta {
    /// `[rows]` positions (u32 or i32)
    pub positions: DevicePtr,
    /// `[rows]` i64 KV slots
    pub slots: DevicePtr,
    /// block tables, one per row `table_stride` apart (0 = one shared table)
    pub block_table: DevicePtr,
    pub table_stride: usize,
}

impl Inkling2Layer {
    /// This forward's metadata; the first visit uploads it when the model has
    /// not staged it (every visit resolves the same way from the same batch).
    pub(super) fn meta(
        &self,
        gpu: &dyn GpuBackend,
        batch: &Batch<'_>,
        ctx: &ForwardContext,
        bs: usize,
        first: bool,
        stream: u64,
    ) -> Result<Meta> {
        let seqs = batch.seqs.len();
        let d = &self.dims;
        ensure!(
            batch.rows() <= d.max_rows && seqs <= d.max_seqs,
            "inkling2: {} rows of {seqs} sequences over the buffers ({} rows, {} sequences)",
            batch.rows(),
            d.max_rows,
            d.max_seqs
        );
        let rows = batch.rows();
        if let Some(m) = ctx.attn_metadata.as_ref()
            && m.num_seqs as usize >= rows
            && !m.block_table.is_null()
            && !m.slot.is_null()
        {
            return Ok(Meta {
                positions: m.positions,
                slots: m.slot,
                block_table: m.block_table,
                table_stride: if seqs == 1 {
                    0
                } else {
                    m.max_blocks_per_seq as usize
                },
            });
        }
        let s = &self.shared;
        if first {
            self.upload_meta(gpu, batch, bs, stream)?;
        }
        Ok(Meta {
            positions: s.positions,
            slots: s.slots,
            block_table: s.block_table,
            table_stride: batch.table_stride(),
        })
    }

    /// Upload the batch's positions, KV slots and block tables.
    fn upload_meta(
        &self,
        gpu: &dyn GpuBackend,
        batch: &Batch<'_>,
        bs: usize,
        stream: u64,
    ) -> Result<()> {
        let (s, d) = (&self.shared, &self.dims);
        let (n, seqs) = (batch.rows(), batch.seqs.len());
        ensure!(
            n <= d.max_rows,
            "inkling2: {n} rows over the {}-row buffers",
            d.max_rows
        );
        ensure!(
            seqs <= d.max_seqs,
            "inkling2: {seqs} sequences over the {}-sequence buffers",
            d.max_seqs
        );
        let mut pos_u32 = Vec::with_capacity(n);
        let mut slot_i64 = Vec::with_capacity(n);
        for &(start, table) in &batch.seqs {
            ensure!(
                table.len() <= d.max_blocks_per_seq,
                "inkling2: block table over its buffer"
            );
            for p in start..start + batch.rows_per_seq {
                let blk = *table
                    .get(p / bs)
                    .with_context(|| format!("inkling2: no KV block for position {p}"))?;
                pos_u32.push(p as i32);
                slot_i64.push(i64::from(blk) * bs as i64 + (p % bs) as i64);
            }
        }
        // one table per row (each sequence's for its rows), or one shared
        let stride = batch.table_stride();
        let tables_u32: Vec<u32> = if stride == 0 {
            batch.seqs[0].1.to_vec()
        } else {
            let mut v = vec![0u32; n * stride];
            let mut row = 0usize;
            for &(_, t) in &batch.seqs {
                for _ in 0..batch.rows_per_seq {
                    v[row * stride..row * stride + t.len()].copy_from_slice(t);
                    row += 1;
                }
            }
            v
        };
        let table_bytes = tables_u32.len() * 4;
        ensure!(
            table_bytes <= d.block_table_bytes(),
            "inkling2: {n} rows' block tables over the table buffer"
        );
        // SAFETY: POD little-endian slices on aarch64/x86_64; copy_h2d_async
        // stages pageable memory before returning.
        let (pos, slot, tables) = unsafe {
            (
                std::slice::from_raw_parts(pos_u32.as_ptr() as *const u8, pos_u32.len() * 4),
                std::slice::from_raw_parts(slot_i64.as_ptr() as *const u8, slot_i64.len() * 8),
                std::slice::from_raw_parts(tables_u32.as_ptr() as *const u8, table_bytes),
            )
        };
        // stream-ordered after earlier kernels; pageable slices are staged by the driver
        gpu.copy_h2d_async(pos, s.positions, stream)?;
        gpu.copy_h2d_async(slot, s.slots, stream)?;
        gpu.copy_h2d_async(tables, s.block_table, stream)?;
        Ok(())
    }

    /// This visit's table of the sequences' conv-state bases, re-uploaded only
    /// when the batch's sequences change. Under graph capture a change is an
    /// error (the capture falls back to eager): `decode_prestage` binds the
    /// single decode sequence before every capture and replay.
    pub(super) fn bind_states(
        &self,
        gpu: &dyn GpuBackend,
        conv_states: &[DevicePtr],
        capturing: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        let d = &self.dims;
        ensure!(
            conv_states.len() <= d.max_seqs,
            "inkling2: {} conv states over the {}-sequence table",
            conv_states.len(),
            d.max_seqs
        );
        let table = self
            .shared
            .state_tables
            .offset(self.visit_idx * d.max_seqs * 8);
        let ptrs: Vec<u64> = conv_states.iter().map(|p| p.0).collect();
        let mut bound = self
            .bound_states
            .lock()
            .map_err(|_| anyhow::anyhow!("inkling2: state table lock poisoned"))?;
        if *bound != ptrs {
            ensure!(
                !capturing,
                "inkling2 visit {}: conv-state table changed under graph capture",
                self.visit_idx
            );
            // stream-ordered after the previous forward's convs
            let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_le_bytes()).collect();
            gpu.copy_h2d_async(&bytes, table, stream)?;
            *bound = ptrs;
        }
        Ok(table)
    }

    /// This visit's table of the sequences' verify-journal bases, cached like `bind_states`.
    pub(super) fn bind_journals(
        &self,
        gpu: &dyn GpuBackend,
        journals: &[DevicePtr],
        capturing: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        let d = &self.dims;
        ensure!(
            journals.len() <= d.max_seqs,
            "inkling2: {} journals over the {}-sequence table",
            journals.len(),
            d.max_seqs
        );
        let table = self
            .shared
            .journal_tables
            .offset(self.visit_idx * d.max_seqs * 8);
        let ptrs: Vec<u64> = journals.iter().map(|p| p.0).collect();
        let mut bound = self
            .bound_journals
            .lock()
            .map_err(|_| anyhow::anyhow!("inkling2: journal table lock poisoned"))?;
        if *bound != ptrs {
            ensure!(
                !capturing,
                "inkling2 visit {}: journal table changed under graph capture",
                self.visit_idx
            );
            let bytes: Vec<u8> = ptrs.iter().flat_map(|p| p.to_le_bytes()).collect();
            gpu.copy_h2d_async(&bytes, table, stream)?;
            *bound = ptrs;
        }
        Ok(table)
    }

    /// Save pre-verify conv states to journals; returns the device journal table
    /// when batched journal kernels are active.
    pub(super) fn save_journals(
        &self,
        gpu: &dyn GpuBackend,
        batch: &Batch<'_>,
        conv_states: &[DevicePtr],
        states_table: DevicePtr,
        capturing: bool,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        if batch.journals.is_empty() || batch.journal_inputs_only {
            return Ok(None);
        }
        if batch.journals.len() >= 2
            && self.k.journal_save_batch.0 != 0
            && self.k.journal_inputs_batch.0 != 0
        {
            let jtable = self.bind_journals(gpu, &batch.journals, capturing, stream)?;
            let conv_f32s = (self.conv_state_bytes() / 4) as u32;
            let num_seqs = batch.journals.len() as u32;
            KernelLaunch::new(gpu, self.k.journal_save_batch)
                .grid([conv_f32s.div_ceil(1024), num_seqs, 1])
                .block([256, 1, 1])
                .arg_ptr(states_table)
                .arg_ptr(jtable)
                .arg_u32(conv_f32s)
                .arg_u32(num_seqs)
                .launch(stream)?;
            return Ok(Some(jtable));
        }
        for (j, state) in batch.journals.iter().zip(conv_states) {
            gpu.copy_d2d_async(*state, *j, self.conv_state_bytes(), stream)?;
        }
        Ok(None)
    }

    /// A verify run's conv inputs `xs` (convs `first..`) into its journal.
    pub(super) fn journal_inputs<const N: usize>(
        &self,
        gpu: &dyn GpuBackend,
        batch: &Batch<'_>,
        jtable: Option<DevicePtr>,
        xs: [DevicePtr; N],
        first: usize,
        stream: u64,
    ) -> Result<()> {
        let layout = self.conv_layout();
        let rows = batch.rows_per_seq;
        let base_off = if batch.journal_inputs_only {
            0
        } else {
            self.conv_state_bytes()
        };
        if let Some(jt) = jtable {
            let num_seqs = batch.journals.len() as u32;
            for (i, x) in xs.iter().enumerate() {
                let (channels, _, off) = layout[first + i];
                let elems = (rows * channels) as u32;
                let dst_off = (base_off + off) as u32;
                KernelLaunch::new(gpu, self.k.journal_inputs_batch)
                    .grid([elems.div_ceil(2048), num_seqs, 1])
                    .block([256, 1, 1])
                    .arg_ptr(*x)
                    .arg_ptr(jt)
                    .arg_u32(dst_off)
                    .arg_u32(elems)
                    .arg_u32(num_seqs)
                    .launch(stream)?;
            }
            return Ok(());
        }
        for (s, journal) in batch.journals.iter().enumerate() {
            for (i, x) in xs.iter().enumerate() {
                let (channels, _, off) = layout[first + i];
                let src = x.offset(s * rows * channels * 2);
                let dst = journal.offset(base_off + off);
                gpu.copy_d2d_async(src, dst, rows * channels * 2, stream)?;
            }
        }
        Ok(())
    }

    /// Batched verify rollback across `states` in one launch per visit.
    pub(super) fn rollback_aux_batch(
        &self,
        states: &mut [&mut dyn LayerState],
        num_accepted: &[usize],
        k: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        let n = states.len();
        if n < 2 || n > self.dims.max_seqs || self.k.rollback_batch.0 == 0 {
            return Ok(false);
        }
        ensure!(num_accepted.len() == n, "inkling2 rollback_aux_batch len mismatch");
        let mut convs = Vec::with_capacity(n);
        let mut journals = Vec::with_capacity(n);
        let mut any_reject = false;
        for (s, state) in states.iter_mut().enumerate() {
            let st = state
                .as_any_mut()
                .downcast_mut::<Inkling2SeqState>()
                .context("inkling2 layer state")?;
            if st.journal_in_shared {
                return Ok(false);
            }
            if num_accepted[s] < k {
                ensure!(
                    st.journal_rows == k,
                    "inkling2 visit {}: no journal for a {k}-row verify (have {})",
                    self.visit_idx,
                    st.journal_rows
                );
                any_reject = true;
            }
            convs.push(st.conv);
            journals.push(st.journal);
        }
        if any_reject {
            let states_table = self.bind_states(gpu, &convs, false, stream)?;
            let journals_table = self.bind_journals(gpu, &journals, false, stream)?;
            if self.visit_idx == 0 {
                let bytes: Vec<u8> = num_accepted
                    .iter()
                    .flat_map(|&a| (a as u32).to_le_bytes())
                    .collect();
                gpu.copy_h2d_async(&bytes, self.shared.rollback_accepted, stream)?;
            }
            let max_c = self.dims.kv_dim.max(self.dims.hidden) as u32;
            KernelLaunch::new(gpu, self.k.rollback_batch)
                .grid([max_c.div_ceil(256), n as u32, 4])
                .block([256, 1, 1])
                .arg_ptr(states_table)
                .arg_ptr(journals_table)
                .arg_ptr(self.shared.rollback_accepted)
                .arg_u32(k as u32)
                .arg_u32(self.conv_state_bytes() as u32)
                .arg_u32(self.dims.kv_dim as u32)
                .arg_u32(self.dims.hidden as u32)
                .arg_u32(self.p.conv_k as u32)
                .arg_u32(MAX_VERIFY_ROWS as u32)
                .arg_u32(n as u32)
                .launch(stream)?;
        }
        for state in states.iter_mut() {
            let st = state
                .as_any_mut()
                .downcast_mut::<Inkling2SeqState>()
                .context("inkling2 layer state")?;
            st.journal_rows = 0;
            st.journal_in_shared = false;
        }
        Ok(true)
    }

    /// Run shared-prefix tensor-core decode/verify attention when eligible.
    /// Returns `Ok(true)` if handled (output already sink-folded and gated).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_flash_decode(
        &self,
        gpu: &dyn GpuBackend,
        batch: &Batch<'_>,
        exact_small: bool,
        graph_capture: bool,
        k_pool: DevicePtr,
        v_pool: DevicePtr,
        kv_table: DevicePtr,
        meta: &Meta,
        bs: usize,
        stream: u64,
    ) -> Result<bool> {
        let (s, v, w, d, p) = (&self.shared, self.visit, &self.w, &self.dims, &self.p);
        let (seqs, rows_per_seq) = (batch.seqs.len(), batch.rows_per_seq);
        let m_rows = rows_per_seq * (p.heads / p.kv_heads);
        if (seqs <= 4 || (seqs < super::ops::MOE_GROUPED_MIN_ROWS && rows_per_seq < 2))
            || exact_small
            || self.k.flash_decode.0 == 0
            || (m_rows > 16 && self.k.flash_decode_m32.0 == 0)
            || w.rel_proj_t.is_null()
            || p.d_rel != 16
            || p.head_dim != 128
            || !bs.is_power_of_two()
            || bs < 16
            || m_rows > 32
        {
            return Ok(false);
        }
        let sliding_window = if v.full { 0 } else { p.sliding_window };
        let graph_cascade = graph_capture && seqs >= 16 && self.k.flash_prefix.0 != 0;
        let cascade = (!graph_capture && self.k.flash_prefix.0 != 0)
            .then(|| super::ops::cascade_prefix_range(&batch.seqs, rows_per_seq, bs, sliding_window, p.rel_extent))
            .flatten();
        let mut fd = super::ops::FlashDecode {
            q: s.qn, k_cache: k_pool, v_cache: v_pool, gated: s.gated, gate: s.gate,
            block_tables: kv_table, positions: meta.positions, rel: s.rn, rel_proj_t: w.rel_proj_t,
            sinks: s.sink, max_blocks_per_seq: meta.table_stride, num_seqs: seqs, rows_per_seq,
            heads: p.heads, kv_heads: p.kv_heads, head_dim: p.head_dim, block_size: bs,
            q_stride: d.q_dim, sliding_window, rel_extent: p.rel_extent,
            pre_partials: DevicePtr::NULL, skip_tlo: 0, skip_thi: 0, k_bounds: DevicePtr::NULL,
        };
        if graph_cascade {
            let kb = if v.full { s.cascade_bounds } else { s.cascade_bounds.offset(8) };
            super::ops::flash_prefix(gpu, &self.k, &fd, s.attn_partials, 0, 0, kb, stream)?;
            fd.pre_partials = s.attn_partials;
            fd.k_bounds = kb;
        } else if let Some((k_start, k_end)) = cascade {
            super::ops::flash_prefix(gpu, &self.k, &fd, s.attn_partials, k_start, k_end, DevicePtr::NULL, stream)?;
            fd.pre_partials = s.attn_partials;
            fd.skip_tlo = k_start / 16;
            fd.skip_thi = k_end / 16;
        }
        super::ops::flash_decode(gpu, &self.k, &fd, stream)?;
        Ok(true)
    }
}
