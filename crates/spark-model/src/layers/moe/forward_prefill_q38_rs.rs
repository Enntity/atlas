// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_QWEN4EXP_PREFILL_SP_RS_PIPE=1`: the q38 local-route unpermute of a
//! qwen4_exp SP chunk, row range by row range, with the MoE reduce-scatter
//! pipelined behind it (`layers::qwen4exp_sp_pipe::compute_and_reduce_scatter`).
//!
//! `moe_q38_unpermute_local` is one CTA per token reading only that token's
//! routes, so a row range launched apart (pointers advanced to its first
//! token) writes exactly the bytes the whole-chunk launch writes there.

use super::*;

impl MoeLayer {
    /// Unpermute this chunk into `ptrs[1]` and reduce-scatter it, the peer's
    /// window first. `ptrs` = [expert_down_out, output, token_to_perm,
    /// topk_ids, topk_weights]; `dims` = [hidden, top_k]. With `blend` (the
    /// MoE input), each row range also takes its shared-expert partial from
    /// `attn_output` (`moe_batched_blend`, a block per row) before it leaves.
    /// `Ok(false)`: not taken (switch off, the q38 unpermute does not serve,
    /// or the pair cannot pipeline); nothing was launched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn q38_unpermute_reduce_scatter(
        &self,
        sp: crate::layers::glm_sp::SpRows,
        ptrs: [DevicePtr; 5],
        dims: [u32; 2],
        blend: Option<DevicePtr>,
        ctx: &ForwardContext,
        stream: u64,
        on_wire: impl FnOnce(u64) -> Result<()>,
    ) -> Result<bool> {
        let [expert_out, output, token_to_perm, topk_ids, topk_weights] = ptrs;
        let [hidden, topk] = dims;
        if topk_ids.is_null() || !self.q38_rs_pipe_serves(sp, hidden, ctx) {
            return Ok(false);
        }
        let route = |r0: usize| (r0 * topk as usize * 4) as u64;
        crate::layers::qwen4exp_sp_pipe::compute_and_reduce_scatter(
            sp,
            output,
            hidden as usize,
            ctx,
            stream,
            |r0, n, s| {
                let row = r0 * hidden as usize * 2;
                let out_slice = output.offset(row);
                let perm_slice = DevicePtr(token_to_perm.0 + route(r0));
                let ids_slice = DevicePtr(topk_ids.0 + route(r0));
                let w_slice = DevicePtr(topk_weights.0 + route(r0));
                if let Some(input) = blend {
                    let k_fused = crate::layers::try_kernel(
                        ctx.gpu,
                        "moe_q38_unpermute_blend",
                        "moe_q38_unpermute_blend",
                    );
                    if k_fused.0 != 0 && (hidden / 8).is_multiple_of(32) {
                        let (local_start, local_end) = if ctx.config.ep_world_size > 1 {
                            let (s, e) = ctx.config.local_expert_range();
                            (s as u32, e as u32)
                        } else {
                            (0u32, ctx.config.num_experts as u32)
                        };
                        return spark_runtime::kernel_args::KernelLaunch::new(ctx.gpu, k_fused)
                            .grid([n as u32, 1, 1])
                            .block([hidden / 8, 1, 1])
                            .arg_ptr(expert_out)
                            .arg_ptr(out_slice)
                            .arg_ptr(perm_slice)
                            .arg_ptr(ids_slice)
                            .arg_ptr(w_slice)
                            .arg_ptr(ctx.buffers.attn_output().offset(row))
                            .arg_ptr(input.offset(row))
                            .arg_ptr(self.weights.shared_expert_gate.weight)
                            .arg_u32(hidden)
                            .arg_u32(n as u32)
                            .arg_u32(topk)
                            .arg_u32(local_start)
                            .arg_u32(local_end)
                            .launch(s);
                    }
                }
                let served = self.try_q38_unpermute(
                    expert_out,
                    out_slice,
                    perm_slice,
                    ids_slice,
                    w_slice,
                    [hidden, n as u32, topk],
                    ctx,
                    s,
                )?;
                anyhow::ensure!(served, "q38 unpermute refused a row range it served");
                let Some(input) = blend else {
                    return Ok(());
                };
                ops::moe_batched_blend(
                    ctx.gpu,
                    self.moe_batched_blend,
                    out_slice,
                    ctx.buffers.attn_output().offset(row),
                    input.offset(row),
                    self.weights.shared_expert_gate.weight,
                    hidden,
                    n as u32,
                    s,
                )
            },
            on_wire,
        )
    }

    /// Whether [`Self::q38_unpermute_reduce_scatter`] runs for this layer's
    /// split (the q38 unpermute serves and the pipe is available).
    pub(super) fn q38_rs_pipe_serves(
        &self,
        sp: crate::layers::glm_sp::SpRows,
        hidden: u32,
        ctx: &ForwardContext,
    ) -> bool {
        let inter = ctx.config.routed_inter_local() as u32;
        hidden.is_multiple_of(8)
            && hidden / 8 <= 1024
            && self.lora.is_none()
            && self.q38_routed_serves(hidden, inter, ctx)
            && crate::layers::qwen4exp_sp_pipe::rs_available(sp, hidden as usize, ctx)
    }

    /// ATLAS_QWEN4EXP_PREFILL_SP_RS_PIPE with `_SP_SHARED`: the shared
    /// expert of this rank's rows runs while the MoE reduce-scatter is on the
    /// wire (after the unpermute) instead of before the routed experts. It
    /// reads `input` and writes its own scratch and `attn_output`, which the
    /// routed path and the unpermute never touch, so its bytes are unchanged.
    pub(super) fn defer_shared_to_rs(
        &self,
        sp: Option<crate::layers::glm_sp::SpRows>,
        has_shared: bool,
        overlap_shared_reduce: bool,
        hidden: u32,
        ctx: &ForwardContext,
    ) -> bool {
        has_shared
            && !overlap_shared_reduce
            && sp.is_some_and(|sp| !sp.full_shared && self.q38_rs_pipe_serves(sp, hidden, ctx))
    }
}
