// SPDX-License-Identifier: AGPL-3.0-only

//! DSpine serial-table tail, rank-split top-k merge, confidence output, and
//! optional NVFP4 bridge twins (`dspine`).

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::super::BlockDiffusionDraftHead;
use super::{Dspine, DspineBlocks, DspineScratch, TAIL_THREADS, TOPK};
use crate::layers::ops;
use crate::weight_map::{DenseWeight, QuantizedWeight};

/// Optional transition weight multiplier for `dspine_serial_table_conf`
/// (`ATLAS_DSPINE_BETA`, default `1.0`). Proposals only; target verify is exact.
fn dspine_beta() -> f32 {
    static BETA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *BETA.get_or_init(|| {
        std::env::var("ATLAS_DSPINE_BETA")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=4.0).contains(v))
            .unwrap_or(1.0)
    })
}

/// NVFP4 twins of the bridge's linear projections (`read[l]`, `packed_w`,
/// `write[l]`) for fast tensor-core GEMVs on DSpine2.
pub(super) struct DspineNvfp4Twins {
    pub(super) read: Vec<QuantizedWeight>,
    pub(super) packed: QuantizedWeight,
    pub(super) write: Vec<QuantizedWeight>,
}

impl Dspine {
    /// Quantize the bridge's `read`, `packed_w`, and `write` matrices to NVFP4
    /// when `ATLAS_DFLASH_NVFP4_TC=1` and `ATLAS_DSPINE_BRIDGE_NVFP4` is not
    /// `"0"` (default on for SpecForge `raw_read` DSpine2 checkpoints, opt-in
    /// `"1"` for legacy Tencent checkpoints).
    pub(super) fn install_nvfp4_twins(
        &mut self,
        hidden: usize,
        gpu: &dyn GpuBackend,
    ) -> Result<()> {
        let env = std::env::var("ATLAS_DSPINE_BRIDGE_NVFP4").ok();
        let want = match env.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => self.spec.raw_read,
        };
        if !want {
            return Ok(());
        }
        let (c, r) = (self.spec.code_size, self.spec.rank);
        if !hidden.is_multiple_of(16) || !c.is_multiple_of(16) || !r.is_multiple_of(16) {
            return Ok(());
        }
        let absmax = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
        let quant = gpu.kernel(
            "quantize_nvfp4",
            crate::weight_loader::glm5_mode::weight_quantizer()?,
        )?;
        let stream = gpu.default_stream();
        let q4 = |ptr: DevicePtr, n: usize, k: usize| {
            crate::weight_map::quantize_to_nvfp4(
                &DenseWeight { weight: ptr },
                n,
                k,
                gpu,
                absmax,
                quant,
                stream,
            )
        };
        let read: Vec<QuantizedWeight> = self
            .read
            .iter()
            .map(|&p| q4(p, c, hidden))
            .collect::<Result<_>>()?;
        let packed = q4(self.packed_w, 3 * r, c)?;
        let write: Vec<QuantizedWeight> = self
            .write
            .iter()
            .map(|&p| q4(p, hidden, r))
            .collect::<Result<_>>()?;
        gpu.synchronize(stream)?;
        tracing::info!(
            "DSpine bridge NVFP4 twins installed: {} layers (read [{c},{hidden}], packed [{},{c}], write [{hidden},{r}])",
            read.len(),
            3 * r
        );
        self.nvfp4 = Some(DspineNvfp4Twins {
            read,
            packed,
            write,
        });
        Ok(())
    }
}

impl BlockDiffusionDraftHead {
    /// Install optional NVFP4 bridge twins when the drafter uses NVFP4 TC twins.
    pub(in crate::layers::dflash_head) fn install_dspine_nvfp4_twins(
        &mut self,
        gpu: &dyn GpuBackend,
    ) -> Result<()> {
        if !self.twins.nvfp4_tc {
            return Ok(());
        }
        let h = self.hidden_size;
        if let Some(d) = self.dspine.as_mut() {
            d.install_nvfp4_twins(h, gpu)?;
        }
        Ok(())
    }

    /// Run the DSpine serial-table tail from full `[rows, vocab]` logits.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::dflash_head) fn dspine_tail(
        &self,
        gpu: &dyn GpuBackend,
        logits: DevicePtr,
        rows: u32,
        blocks: DspineBlocks,
        sc: &DspineScratch,
        out_tokens: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let d = self
            .dspine
            .as_ref()
            .context("DSpine tail on a non-DSpine head")?;
        let (g, v) = (self.gamma as u32, self.vocab_size as u32);
        anyhow::ensure!(
            rows as usize <= sc.rows && rows.is_multiple_of(g),
            "DSpine tail: {rows} rows (scratch {}, γ {g})",
            sc.rows
        );
        ops::dflash2_selector_topk(
            gpu,
            d.k.topk,
            logits,
            v,
            v,
            0,
            rows,
            sc.lists,
            sc.topk_scratch,
            stream,
        )?;
        self.dspine_table_and_walk(gpu, d, rows, blocks, sc, out_tokens, stream)
    }

    /// Run the DSpine serial-table tail from rank-split top-16 candidate lists
    /// (`ATLAS_GLM_DRAFT_TP_TOPK=1`): merges all ranks' lists into `sc.lists`
    /// on-device, then runs the serial table and walk without gathering logits.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::layers::dflash_head) fn dspine_tail_split(
        &self,
        gpu: &dyn GpuBackend,
        lists: &super::super::rank_split::TopkSelect,
        ranks: usize,
        rows: u32,
        blocks: DspineBlocks,
        sc: &DspineScratch,
        out_tokens: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let d = self
            .dspine
            .as_ref()
            .context("DSpine split tail on a non-DSpine head")?;
        let g = self.gamma as u32;
        anyhow::ensure!(
            rows as usize <= sc.rows && rows.is_multiple_of(g),
            "DSpine split tail: {rows} rows (scratch {}, γ {g})",
            sc.rows
        );
        let (base, stride) = lists.base_and_stride();
        KernelLaunch::new(gpu, d.k.merge_topk)
            .grid([rows, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(base)
            .arg_u64(stride as u64)
            .arg_u32(ranks as u32)
            .arg_u32(rows)
            .arg_u32(g)
            .arg_ptr(sc.lists)
            .launch(stream)?;
        self.dspine_table_and_walk(gpu, d, rows, blocks, sc, out_tokens, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn dspine_table_and_walk(
        &self,
        gpu: &dyn GpuBackend,
        d: &Dspine,
        rows: u32,
        blocks: DspineBlocks,
        sc: &DspineScratch,
        out_tokens: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let (h, r, g, v) = (
            self.hidden_size as u32,
            d.spec.rank as u32,
            self.gamma as u32,
            self.vocab_size as u32,
        );
        let (head_bf16, packed, scales, scale2) = match self.lm_head_nvfp4.as_ref() {
            Some(q) => (DevicePtr::NULL, q.weight, q.weight_scale, q.weight_scale_2),
            None if !self.lm_head_shared.is_null() => {
                (self.lm_head_shared, DevicePtr::NULL, DevicePtr::NULL, 0.0)
            }
            None => {
                let q = self
                    .twins
                    .lm_head_q4
                    .as_ref()
                    .context("DSpine tail: no resident BF16 or NVFP4 lm_head")?;
                (DevicePtr::NULL, q.weight, q.weight_scale, q.weight_scale_2)
            }
        };
        let end = crate::traits::EosBan::model_end_ids();
        let want_conf = self.startup.diagnostics.draft_conf;
        let use_fast_table = want_conf || d.spec.raw_read;
        let beta = dspine_beta();
        if use_fast_table {
            let conf_ptr = if want_conf {
                sc.conf_table
            } else {
                DevicePtr::NULL
            };
            KernelLaunch::new(gpu, d.k.table_conf)
                .grid([rows, 1, 1])
                .block([TAIL_THREADS, 1, 1])
                .arg_ptr(sc.lists)
                .arg_ptr(sc.raw)
                .arg_ptr(sc.rms)
                .arg_ptr(sc.packed)
                .arg_ptr(self.norm.weight)
                .arg_ptr(d.gate_bias)
                .arg_ptr(d.tg)
                .arg_ptr(d.tsv)
                .arg_ptr(blocks.anchors)
                .arg_u32(blocks.anchor_stride)
                .arg_ptr(blocks.ban_depth)
                .arg_u32(blocks.ban_stride)
                .arg_ptr(head_bf16)
                .arg_ptr(packed)
                .arg_ptr(scales)
                .arg_ptr(DevicePtr::NULL)
                .arg_f32(scale2)
                .arg_u32(h)
                .arg_ptr(sc.cand)
                .arg_ptr(sc.idx)
                .arg_ptr(conf_ptr)
                .arg_u32(rows)
                .arg_u32(g)
                .arg_u32(r)
                .arg_u32(v)
                .arg_u32(end[0])
                .arg_u32(end[1])
                .arg_u32(end[2])
                .arg_u32(end[3])
                .arg_f32(beta)
                .launch(stream)?;
        } else {
            KernelLaunch::new(gpu, d.k.table)
                .grid([rows, 1, 1])
                .block([TAIL_THREADS, 1, 1])
                .arg_ptr(sc.lists)
                .arg_ptr(sc.raw)
                .arg_ptr(sc.rms)
                .arg_ptr(sc.packed)
                .arg_ptr(self.norm.weight)
                .arg_ptr(d.gate_bias)
                .arg_ptr(d.tg)
                .arg_ptr(d.tsv)
                .arg_ptr(blocks.anchors)
                .arg_u32(blocks.anchor_stride)
                .arg_ptr(blocks.ban_depth)
                .arg_u32(blocks.ban_stride)
                .arg_ptr(head_bf16)
                .arg_ptr(packed)
                .arg_ptr(scales)
                .arg_ptr(DevicePtr::NULL)
                .arg_f32(scale2)
                .arg_u32(h)
                .arg_ptr(sc.cand)
                .arg_ptr(sc.idx)
                .arg_u32(rows)
                .arg_u32(g)
                .arg_u32(r)
                .arg_u32(v)
                .arg_u32(end[0])
                .arg_u32(end[1])
                .arg_u32(end[2])
                .arg_u32(end[3])
                .launch(stream)?;
        }
        let _ = TOPK;
        if want_conf {
            KernelLaunch::new(gpu, d.k.walk_conf)
                .grid([rows / g, 1, 1])
                .block([32, 1, 1])
                .arg_ptr(sc.lists)
                .arg_ptr(sc.cand)
                .arg_ptr(sc.idx)
                .arg_ptr(sc.conf_table)
                .arg_ptr(out_tokens)
                .arg_u32(rows)
                .arg_u32(g)
                .launch(stream)
        } else {
            KernelLaunch::new(gpu, d.k.walk)
                .grid([rows / g, 1, 1])
                .block([32, 1, 1])
                .arg_ptr(sc.lists)
                .arg_ptr(sc.cand)
                .arg_ptr(sc.idx)
                .arg_ptr(out_tokens)
                .arg_u32(rows)
                .arg_u32(g)
                .launch(stream)
        }
    }
}
