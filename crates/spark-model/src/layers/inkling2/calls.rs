// SPDX-License-Identifier: AGPL-3.0-only

//! The Inkling 2 kernel calls a visit's forward makes over its `n` rows.

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::layer::Inkling2Layer;
use super::ops::{self, BlockRes, HeadNorm, HeadNormArgs, MoeDecode, MsgGate, ShortConv};
use super::weights::KvConv;

impl Inkling2Layer {
    /// One short conv over the batch's rows; `states` is this visit's state
    /// table, `state_offset` the conv's place (fp32 elements) in each state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        num_seqs: usize,
        x: DevicePtr,
        out: ops::ConvOut,
        states: DevicePtr,
        state_offset: usize,
        conv: KvConv,
        dyn_taps: DevicePtr,
        channels: usize,
        head_dim: usize,
        stream: u64,
    ) -> Result<()> {
        let (weight, dyn_taps) = match conv {
            KvConv::Static { weight } => (weight, DevicePtr::NULL),
            KvConv::Dynamic { static_w, .. } => (static_w, dyn_taps),
        };
        ops::short_conv(
            gpu,
            &self.k,
            &ShortConv {
                x,
                out,
                states,
                state_offset,
                rows_per_seq: n / num_seqs,
                weight,
                dyn_taps,
                rows: n,
                num_seqs,
                channels,
                k: self.p.conv_k,
                x_stride: channels,
                out_stride: channels,
                dyn_stride: self.p.kv_heads * self.p.conv_k,
                head_dim,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_res(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        blocks: DevicePtr,
        nb: usize,
        partial_f32: DevicePtr,
        partial_bf16: DevicePtr,
        queries: DevicePtr,
        nq: usize,
        (out, sq, norm, p_out): (DevicePtr, DevicePtr, Option<ops::ResNorm>, DevicePtr),
        stream: u64,
    ) -> Result<()> {
        ops::block_res(
            gpu,
            &self.k,
            &BlockRes {
                blocks,
                partial_f32,
                partial_bf16,
                queries,
                out,
                rows: n,
                hidden: self.dims.hidden,
                num_blocks: nb,
                row_stride: self.dims.hidden,
                block_stride: self.dims.block_stride(),
                num_queries: nq,
                sums: self.shared.res_sums,
                sq,
                norm,
                p_out,
                eps: 1e-6,
            },
            stream,
        )
    }

    /// Message gates `which` (consecutive, at most three) of this loop layer;
    /// strides in fp32 elements between the gates' `h`, `m` and `out` rows;
    /// `sq` the `h` and `m` rows' sums of squares (`MsgGate::sq_h`, `sq_m`);
    /// `msg` the messages' sources when the fused gate rebuilds them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn msg_gates(
        &self,
        gpu: &dyn GpuBackend,
        (n, prefill): (usize, bool),
        which: std::ops::Range<usize>,
        (h, h_stride): (DevicePtr, usize),
        (m, m_stride): (DevicePtr, usize),
        (out, out_stride): (DevicePtr, usize),
        (sq_h, sq_m): (DevicePtr, DevicePtr),
        msg: Option<ops::MsgSources>,
        stream: u64,
    ) -> Result<()> {
        let gates = self
            .w
            .messages
            .context("inkling2: message gate on a layer outside the loop")?;
        ops::msg_gate(
            gpu,
            &self.k,
            &MsgGate {
                gates: &gates[which],
                h,
                h_stride,
                m,
                m_stride,
                out,
                out_stride,
                sq_h,
                sq_m,
                msg,
                z: self.shared.gate_z,
                rows: n,
                decode_rows: !prefill,
                hidden: self.dims.hidden,
                rank: self.p.gate_rank,
                eps: self.p.eps,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn head_norm(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        x: DevicePtr,
        y: DevicePtr,
        scale: DevicePtr,
        // the rows' positions for the log-length scale; NULL = none
        positions: DevicePtr,
        heads: usize,
        head_dim: usize,
        norm: HeadNorm,
        stream: u64,
    ) -> Result<()> {
        ops::head_norm(
            gpu,
            self.k.head_norm,
            &HeadNormArgs {
                x,
                y,
                scale,
                positions,
                rows: n,
                heads,
                head_dim,
                in_stride: heads * head_dim,
                out_stride: heads * head_dim,
                norm,
                log_n_floor: self.p.log_n_floor,
                log_alpha: self.p.log_alpha,
            },
            stream,
        )
    }

    /// The routed experts over this forward's `n` rows (router output in
    /// `ids` / `weights`, input `mlp_normed`, output `moe_out`): grouped GEMMs
    /// for prefill-sized row counts, the decode GEMVs otherwise and for every
    /// verify run (`exact`: the decode numerics, BF16 expert inputs).
    pub(super) fn routed_experts(
        &self,
        gpu: &dyn GpuBackend,
        n: usize,
        seqs: usize,
        exact: bool,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, w, d, p, h) = (&self.shared, &self.w, &self.dims, &self.p, self.dims.hidden);
        if n > 1 {
            // C1..C4 verify keeps exact decode MoE (`moe_batched`); above 4 seqs,
            // grouped W4A4/W8A8 MoE reads each expert once on tensor cores.
            // Decode/verify rows use `w.experts` (Spark NVFP4 overlay for L20-23);
            // prefill chunks keep `w.prefill_experts` (checkpoint MXFP8).
            let grouped = n >= ops::MOE_GROUPED_MIN_ROWS && (!exact || seqs > 4);
            let args = ops::MoePrefill {
                x: s.mlp_normed,
                experts: if prefill {
                    w.prefill_experts
                } else {
                    w.experts
                },
                expert_ids: s.ids,
                weights: s.weights,
                gu: s.gu,
                act: s.act,
                y: s.y,
                out: s.moe_out,
                sort: s.moe_sort,
                rows: n,
                top_k: d.top_k,
                hidden: h,
                inter: d.inter,
                num_experts: d.experts,
                gate_softcap: p.gate_softcap,
                up_softcap: p.up_softcap,
            };
            if grouped {
                ops::moe_prefill(gpu, &self.k, &args, stream)?;
            } else {
                ops::moe_batched(gpu, &self.k, &args, stream)?;
            }
        } else {
            ops::moe_decode(
                gpu,
                &self.k,
                &MoeDecode {
                    x: s.mlp_normed,
                    experts: w.experts,
                    expert_ids: s.ids,
                    weights: s.weights,
                    act: s.act,
                    y: s.y,
                    out: s.moe_out,
                    rows: n,
                    top_k: d.top_k,
                    hidden: h,
                    inter: d.inter,
                    out_stride: h,
                    gate_softcap: p.gate_softcap,
                    up_softcap: p.up_softcap,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Pre-stage per-visit conv/journal tables, journal row counts, and Cascade
    /// shared-prefix bounds before batched verify graph capture or replay.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_multi_prestage_impl(
        &self,
        states: &mut [&mut dyn crate::layer::LayerState],
        k: usize,
        seqs: &[(usize, &[u32])],
        block_size: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let mut convs = Vec::with_capacity(states.len());
        let mut journals = Vec::with_capacity(states.len());
        let journaled = k <= super::layer::MAX_VERIFY_ROWS;
        for state in states.iter_mut() {
            let st = state
                .as_any_mut()
                .downcast_mut::<super::layer::Inkling2SeqState>()
                .context("inkling2 layer state")?;
            st.journal_rows = if journaled { k } else { 0 };
            st.journal_in_shared = false;
            convs.push(st.conv);
            if journaled {
                journals.push(st.journal);
            }
        }
        self.bind_states(gpu, &convs, false, stream)?;
        if journaled && journals.len() >= 2 && self.k.journal_save_batch.0 != 0 {
            self.bind_journals(gpu, &journals, false, stream)?;
        }
        if self.visit.first && !self.shared.cascade_bounds.is_null() {
            let (g_lo, g_hi) = ops::cascade_prefix_range(seqs, k, block_size, 0, self.p.rel_extent)
                .unwrap_or((0, 0));
            let (s_lo, s_hi) = ops::cascade_prefix_range(
                seqs,
                k,
                block_size,
                self.p.sliding_window,
                self.p.rel_extent,
            )
            .unwrap_or((0, 0));
            let bounds: [u32; 4] = [g_lo as u32, g_hi as u32, s_lo as u32, s_hi as u32];
            let mut bytes = [0u8; 16];
            for (i, w) in bounds.iter().enumerate() {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            gpu.copy_h2d_async(&bytes, self.shared.cascade_bounds, stream)?;
        }
        Ok(())
    }
}
