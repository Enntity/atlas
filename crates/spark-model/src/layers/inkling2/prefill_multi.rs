// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence prefill for Inkling 2 (`Inkling2Layer::prefill_multi`):
//! packs short prompts and cached-prefix suffixes back to back in one pass so
//! all row-wise work (block residuals, message gates, norms, dense projections,
//! head norms, router, grouped MoE experts) streams the 18 GB model weights
//! ONCE across all sequences instead of once per prompt, while only the short
//! convolutions, KV writes, and paged prefill attention run per segment.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::batch::Meta;
use super::layer::{Inkling2Layer, conv_base};
use super::ops::{self, HeadNorm};
use super::weights::{InputNorms, KvConv};
use crate::layer::{MultiPass, MultiSeg};

const SQ_RES3: usize = 0;
const SQ_MSG4: usize = 3;
const SQ_MLP: usize = 7;

impl Inkling2Layer {
    /// Run a short convolution across `segs`, grouping contiguous equal-length
    /// segments into single launches while offsetting inputs/outputs by `row0`.
    #[allow(clippy::too_many_arguments)]
    fn conv_segs(
        &self,
        gpu: &dyn GpuBackend,
        segs: &[MultiSeg<'_, '_>],
        x: DevicePtr,
        out_kind: SegConvOut,
        states: DevicePtr,
        state_offset: usize,
        conv: KvConv,
        dyn_taps: DevicePtr,
        channels: usize,
        head_dim: usize,
        stream: u64,
    ) -> Result<()> {
        let mut i = 0usize;
        while i < segs.len() {
            let rlen = segs[i].rows;
            let row0 = segs[i].row0;
            let mut j = i + 1;
            while j < segs.len() && segs[j].rows == rlen && segs[j].row0 == row0 + (j - i) * rlen {
                j += 1;
            }
            let num_seqs = j - i;
            let total_rows = num_seqs * rlen;
            let x_off = x.offset(row0 * channels * 2);
            let dyn_off = if dyn_taps.is_null() {
                DevicePtr::NULL
            } else {
                dyn_taps.offset(row0 * self.dims.dyn_dim * 2)
            };
            let out = match out_kind {
                SegConvOut::Plain(y) => ops::ConvOut::Plain(y.offset(row0 * channels * 2)),
                SegConvOut::AddTo { x: rx, restart, r } => ops::ConvOut::AddTo {
                    x: rx.offset(row0 * channels * 2),
                    restart,
                    r: r.offset(row0 * channels * 4),
                },
                SegConvOut::Finish { r, out } => ops::ConvOut::Finish {
                    r: r.offset(row0 * channels * 4),
                    out: out.offset(row0 * channels * 2),
                },
            };
            self.conv(
                gpu,
                total_rows,
                num_seqs,
                x_off,
                out,
                states.offset(i * 8),
                state_offset,
                conv,
                dyn_off,
                channels,
                head_dim,
                stream,
            )?;
            i = j;
        }
        Ok(())
    }

    pub(super) fn prefill_multi_forward(&self, pass: &mut MultiPass<'_, '_>) -> Result<()> {
        let (hidden, n, ctx, stream) = (pass.hidden, pass.total, pass.ctx, pass.stream);
        let (segs, kv_cache) = (&mut pass.segs, &mut *pass.kv_cache);
        let gpu = ctx.gpu;
        let (s, v, w, d, p, gm) = (&self.shared, self.visit, &self.w, &self.dims, &self.p, &self.gk);
        ensure!(
            s.is_attached(),
            "inkling2 visit {} has no shared buffers (attach_layer_buffers)",
            self.visit_idx
        );
        ensure!(
            n <= d.max_rows && segs.len() <= d.max_seqs,
            "inkling2 prefill_multi: {n} rows / {} seqs over buffers ({} rows / {} seqs)",
            segs.len(),
            d.max_rows,
            d.max_seqs
        );
        let (h, rb, rf) = (d.hidden, n * d.hidden * 2, n * d.hidden * 4);
        let bstride = d.block_stride() * 2;
        let bs = kv_cache.block_size();
        let window = kv_cache.window_map_ptr();

        // Visit 0 uploads concatenated positions for full-layer log scaling and
        // builds each segment's window-bounded local slots & block table.
        if v.first {
            let mut pos_u32 = Vec::with_capacity(n);
            for seg in segs.iter() {
                for pos in seg.start..seg.start + seg.rows {
                    pos_u32.push(pos as i32);
                }
            }
            // SAFETY: POD little-endian i32 slice; copy_h2d_async stages pageable bytes.
            let pos_bytes = unsafe {
                std::slice::from_raw_parts(pos_u32.as_ptr() as *const u8, pos_u32.len() * 4)
            };
            gpu.copy_h2d_async(pos_bytes, s.positions, stream)?;
            if !window.is_null() {
                for (si, seg) in segs.iter().enumerate() {
                    let m = seg
                        .ctx
                        .attn_metadata
                        .as_ref()
                        .context("inkling2 prefill_multi: missing seg attn_metadata")?;
                    ensure!(
                        seg.block_table.len() <= d.max_blocks_per_seq,
                        "inkling2 prefill_multi: seg block table over max_blocks_per_seq"
                    );
                    let meta = Meta {
                        positions: m.positions,
                        slots: m.slot,
                        block_table: m.block_table,
                        table_stride: 0,
                    };
                    let local = (
                        s.local_slots.offset(seg.row0 * 8),
                        s.local_table.offset(si * d.max_blocks_per_seq * 4),
                    );
                    gm.window_meta(gpu, &meta, window, local, seg.rows, bs, p.sliding_window, stream)?;
                }
            }
        }

        self.loopcd_enter(gpu, hidden, n, stream)?;
        let conv_bases = segs
            .iter_mut()
            .map(|seg| conv_base(&mut *seg.state))
            .collect::<Result<Vec<_>>>()?;
        let states = self.bind_states(gpu, &conv_bases, false, stream)?;

        if v.restart {
            for j in 0..v.message_blocks {
                let src = s.blocks.offset((v.blocks_before + 1 + j) * bstride);
                gpu.copy_d2d_async(src, s.msg_blocks.offset(j * bstride), rb, stream)?;
            }
            gpu.copy_d2d_async(hidden, s.msg_h, rb, stream)?;
            gpu.copy_d2d_async(s.prelude_h, hidden, rb, stream)?;
        }
        let x = hidden;
        let res = |i: usize| s.res3.offset(i * rf);
        let normed = |i: usize| s.normed3.offset(i * rb);
        let wide_fused = true;
        let gated_inputs = v.pass > 0;
        let fused_gate = gated_inputs && ops::fused_takes(n, false, p.gate_rank, h);
        let fused_gate_norm = fused_gate && !cfg!(atlas_scale) && self.k.msg_gate_norm_r16.0 != 0;
        let rebuilt_msgs = fused_gate && !fused_gate_norm && !cfg!(atlas_scale);
        let sq = |plane: usize| {
            if fused_gate { s.res_sq.offset(plane * n * 4) } else { DevicePtr::NULL }
        };
        let msg = |first: usize| {
            rebuilt_msgs.then(|| ops::MsgSources {
                blocks: s.msg_blocks,
                block_stride: d.block_stride(),
                num_blocks: v.message_blocks,
                partial: s.msg_h,
                p: s.msg_p,
                first,
            })
        };
        let n_in = if v.full { 3 } else { 1 };
        let has_res = !w.attn_query.is_null();
        let ws = match w.input_norms {
            InputNorms::Shared(nw) if !self.inputs_split() => vec![nw],
            InputNorms::Shared(nw) => vec![nw; 3],
            InputNorms::Separate { q, k, v: vn } => vec![q, k, vn],
        };
        let res_norm = |ws: &[DevicePtr], y: DevicePtr| {
            let fused = wide_fused && !gated_inputs;
            let wq = |q: usize| ws[q.min(ws.len() - 1)];
            fused.then(|| ops::ResNorm { w: [wq(0), wq(1), wq(2)], y, eps: p.eps })
        };
        let in_norm = if has_res && ws.len() == n_in { res_norm(&ws, normed(0)) } else { None };
        if has_res {
            let (out, out_bf16) = if in_norm.is_some() {
                (DevicePtr::NULL, DevicePtr::NULL)
            } else if fused_gate_norm {
                (DevicePtr::NULL, s.res3)
            } else {
                (s.res3, DevicePtr::NULL)
            };
            self.block_res(
                gpu, n, s.blocks, v.blocks_before, DevicePtr::NULL, x, w.attn_query, n_in,
                (out, out_bf16, sq(SQ_RES3), in_norm, DevicePtr::NULL), stream,
            )?;
        }
        if gated_inputs {
            let ll = v.loop_layer.context("inkling2: later pass outside the loop")?;
            let q = self.msg_queries.offset(ll * 4 * h * 4);
            let msg_out = if fused_gate_norm {
                (DevicePtr::NULL, s.msg4, sq(SQ_MSG4), None, DevicePtr::NULL)
            } else if rebuilt_msgs {
                (DevicePtr::NULL, DevicePtr::NULL, sq(SQ_MSG4), None, s.msg_p)
            } else {
                (s.msg4, DevicePtr::NULL, sq(SQ_MSG4), None, DevicePtr::NULL)
            };
            self.block_res(
                gpu, n, s.msg_blocks, v.message_blocks, DevicePtr::NULL, s.msg_h, q, 4, msg_out,
                stream,
            )?;
            let row_elems = n * h;
            let gate_out = if fused_gate_norm {
                DevicePtr::NULL
            } else if rebuilt_msgs {
                s.msg4
            } else {
                res(0)
            };
            let gate_norm = fused_gate_norm.then(|| ops::MsgNorm {
                w: [ws[0], ws[1], ws[2]],
                tmp_bf16: s.msg4.offset(4 * rb),
                normed: normed(0),
                eps: p.eps,
            });
            self.msg_gates(
                gpu, (n, true), 0..3,
                (res(0), if v.full { row_elems } else { 0 }),
                (s.msg4, row_elems), (gate_out, row_elems),
                (sq(SQ_RES3), sq(SQ_MSG4)), msg(0), gate_norm, stream,
            )?;
        }
        if in_norm.is_none() && !(gated_inputs && fused_gate_norm) {
            let src_f32 = match (gated_inputs && rebuilt_msgs, has_res) {
                (true, _) => s.msg4,
                (false, true) => res(0),
                (false, false) => DevicePtr::NULL,
            };
            let src_bf16 = if has_res { DevicePtr::NULL } else { x };
            let in_plane = if has_res { n * h } else { 0 };
            gm.rmsnorms(gpu, n, src_f32, src_bf16, in_plane, &ws, normed(0), h, p.eps, stream)?;
        }
        self.project(gpu, n, false, true, stream)?;

        let kvs = d.kv_dim * (p.conv_k - 1);
        let hs = h * (p.conv_k - 1);
        let clip = HeadNorm::Clip { threshold: p.qk_clip };
        let log_pos = if v.full { s.positions } else { DevicePtr::NULL };
        self.head_norm(gpu, n, s.q, s.qn, w.q_scale, log_pos, p.heads, p.head_dim, clip, stream)?;
        self.head_norm(
            gpu, n, s.r, s.rn, w.rel_scale, log_pos, p.heads, p.d_rel,
            HeadNorm::Clip { threshold: p.rel_clip }, stream,
        )?;
        let fused_kv = self.k.kv_conv_norm_cache.0 != 0
            && p.head_dim == 128
            && p.kv_heads == 8
            && p.conv_k == 4;
        if !fused_kv {
            self.conv_segs(
                gpu, segs, s.k_lin, SegConvOut::Plain(s.kc), states, 0, w.k_conv, s.dyn_k,
                d.kv_dim, p.head_dim, stream,
            )?;
            self.conv_segs(
                gpu, segs, s.v_lin, SegConvOut::Plain(s.vc), states, kvs, w.v_conv, s.dyn_v,
                d.kv_dim, p.head_dim, stream,
            )?;
            self.head_norm(
                gpu, n, s.kc, s.kn, DevicePtr::NULL, DevicePtr::NULL, p.kv_heads, p.head_dim, clip, stream,
            )?;
            self.head_norm(
                gpu, n, s.vc, s.vn, DevicePtr::NULL, DevicePtr::NULL, p.kv_heads, p.head_dim,
                HeadNorm::Rms { eps: p.eps }, stream,
            )?;
        }

        let (k_pool, v_pool) = (kv_cache.k_pool_ptr(self.visit_idx), kv_cache.v_pool_ptr(self.visit_idx));
        let sliding_window = if v.full { 0 } else { p.sliding_window };
        for (si, seg) in segs.iter().enumerate() {
            let m = seg
                .ctx
                .attn_metadata
                .as_ref()
                .context("inkling2 prefill_multi: missing seg attn_metadata")?;
            let (seg_slots, seg_table) = if v.full || window.is_null() {
                (m.slot, m.block_table)
            } else {
                (
                    s.local_slots.offset(seg.row0 * 8),
                    s.local_table.offset(si * d.max_blocks_per_seq * 4),
                )
            };
            let w_off = seg.kv_write_start.min(seg.rows);
            if fused_kv {
                self.kv_conv_norm_cache(
                    gpu, seg.row0, seg.rows, 1, states.offset(si * 8), k_pool, v_pool, seg_slots,
                    bs, w_off, stream,
                )?;
            } else {
                let w_rows = seg.rows - w_off;
                if w_rows > 0 {
                    gm.kv_write(
                        gpu,
                        w_rows,
                        s.kn.offset((seg.row0 + w_off) * d.kv_dim * 2),
                        s.vn.offset((seg.row0 + w_off) * d.kv_dim * 2),
                        k_pool,
                        v_pool,
                        seg_slots.offset(w_off * 8),
                        p.kv_heads,
                        p.head_dim,
                        bs,
                        stream,
                    )?;
                }
            }
            let gated = ops::prefill_attn(
                gpu,
                &self.k,
                &ops::PrefillAttn {
                    q: s.qn.offset(seg.row0 * d.q_dim * 2),
                    k_cache: k_pool,
                    v_cache: v_pool,
                    out: s.attn.offset(seg.row0 * d.q_dim * 2),
                    gate: s.gate.offset(seg.row0 * d.q_dim * 2),
                    gated: s.gated.offset(seg.row0 * d.q_dim * 2),
                    block_table: seg_table,
                    rel: s.rn.offset(seg.row0 * d.rel_dim * 2),
                    rel_proj: w.rel_proj,
                    rel_proj_t: w.rel_proj_t,
                    bias: s.rel_table,
                    sinks: s.sink.offset(seg.row0 * p.heads * 2),
                    q_len: seg.rows,
                    q_offset: seg.start,
                    heads: p.heads,
                    kv_heads: p.kv_heads,
                    head_dim: p.head_dim,
                    block_size: bs,
                    sliding_window,
                    d_rel: p.d_rel,
                    rel_extent: p.rel_extent,
                    wo_nvfp4: None,
                },
                stream,
            )?;
            if !gated {
                gm.gate_mul(
                    gpu,
                    s.attn.offset(seg.row0 * d.q_dim * 2),
                    s.gate.offset(seg.row0 * d.q_dim * 2),
                    s.gated.offset(seg.row0 * d.q_dim * 2),
                    seg.rows * d.q_dim,
                    stream,
                )?;
            }
        }

        self.project_wo(gpu, n, false, true, stream)?;
        self.conv_segs(
            gpu, segs, s.proj,
            SegConvOut::AddTo { x, restart: v.boundary, r: s.resid },
            states, 2 * kvs, KvConv::Static { weight: w.attn_conv }, DevicePtr::NULL,
            h, h, stream,
        )?;

        if v.boundary {
            gpu.copy_d2d_async(x, s.blocks.offset(v.blocks_before * bstride), rb, stream)?;
        }
        let nb_mlp = v.blocks_before + usize::from(v.boundary);
        let mlp_norm = res_norm(&[w.mlp_norm], s.mlp_normed);
        self.block_res(
            gpu, n, s.blocks, nb_mlp, s.resid, DevicePtr::NULL, w.mlp_query, 1,
            match mlp_norm {
                Some(_) => (DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, mlp_norm, DevicePtr::NULL),
                None if fused_gate_norm => (DevicePtr::NULL, s.mlp_in, sq(SQ_MLP), None, DevicePtr::NULL),
                None => (s.mlp_in, DevicePtr::NULL, sq(SQ_MLP), None, DevicePtr::NULL),
            },
            stream,
        )?;
        if gated_inputs {
            let mlp_msg = s.msg4.offset(3 * if fused_gate_norm { rb } else { rf });
            let mlp_gate_norm = fused_gate_norm.then(|| ops::MsgNorm {
                w: [w.mlp_norm; 3],
                tmp_bf16: s.msg4.offset(4 * rb),
                normed: s.mlp_normed,
                eps: p.eps,
            });
            self.msg_gates(
                gpu, (n, true), 3..4,
                (s.mlp_in, 0), (mlp_msg, 0),
                (if fused_gate_norm { DevicePtr::NULL } else { s.mlp_in }, 0),
                (sq(SQ_MLP), sq(SQ_MSG4 + 3)), msg(3), mlp_gate_norm, stream,
            )?;
        }
        if mlp_norm.is_none() && !(gated_inputs && fused_gate_norm) {
            gm.rmsnorm(gpu, n, s.mlp_in, DevicePtr::NULL, w.mlp_norm, s.mlp_normed, h, p.eps, stream)?;
        }

        self.project_router(gpu, n, false, true, stream)?;
        gm.route(gpu, n, s.logits, w.router_bias, s.ids, s.weights, d.experts, d.top_k, p.route_scale, stream)?;
        match self.routed_experts(gpu, n, 1, false, true, stream)? {
            super::calls::MoePost::FusedUnpermuteSconv => {
                let mut i = 0usize;
                while i < segs.len() {
                    let rlen = segs[i].rows;
                    let row0 = segs[i].row0;
                    let mut j = i + 1;
                    while j < segs.len() && segs[j].rows == rlen && segs[j].row0 == row0 + (j - i) * rlen {
                        j += 1;
                    }
                    self.moe_reduce_sconv(
                        gpu, n, row0, rlen, j - i, states.offset(i * 8), 2 * kvs + hs, hidden, 0,
                        stream,
                    )?;
                    i = j;
                }
            }
            super::calls::MoePost::Standard => {
                self.conv_segs(
                    gpu, segs, s.moe_out,
                    SegConvOut::Finish { r: s.resid, out: hidden },
                    states, 2 * kvs + hs, KvConv::Static { weight: w.mlp_conv }, DevicePtr::NULL,
                    h, h, stream,
                )?;
            }
        }

        if v.save_prelude {
            gpu.copy_d2d_async(hidden, s.prelude_h, rb, stream)?;
        }
        let leaves = self.loopcd_leaves();
        if v.last || leaves {
            self.block_res(
                gpu, n, s.blocks, nb_mlp, DevicePtr::NULL, hidden, self.g.output_query, 1,
                (s.final_out, DevicePtr::NULL, DevicePtr::NULL, None, DevicePtr::NULL), stream,
            )?;
            let out = if leaves { s.loopcd_ref } else { hidden };
            gm.cast_bf16(gpu, s.final_out, out, n * h, stream)?;
        }
        if leaves {
            self.loopcd_leave(gpu, hidden, n, stream)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SegConvOut {
    Plain(DevicePtr),
    AddTo { x: DevicePtr, restart: bool, r: DevicePtr },
    Finish { r: DevicePtr, out: DevicePtr },
}
