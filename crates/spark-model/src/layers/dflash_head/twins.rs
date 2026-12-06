// SPDX-License-Identifier: AGPL-3.0-only

//! Quantized drafter twins on the tensor-core / skinny-MMA GEMV tiers.
//!
//! All levers below change drafts only — the target verifies every token:
//! - `ATLAS_DFLASH_NVFP4_TC=1`: NVFP4 layer twins on `w4a16_gemv_tc*` or `ATLAS_SKINNY_MMA`.
//! - `ATLAS_DFLASH_MXFP8=1`: MXFP8 layer twins on `mxfp8_gemv_tc{8,16,32}`.
//! - `ATLAS_DFLASH_NVFP4_HEAD=1` / `ATLAS_DFLASH_MXFP8_HEAD=1`: drafter twin of BF16 `lm_head`.
//! - `ATLAS_DFLASH_CTX_NVFP4=1`: NVFP4 twins of `fc` and `fused_kv` (≤32 rows).
//! - `ATLAS_DFLASH_CONV_TWIN=nvfp4|mxfp8`: twin of each DFlash2 conv's `kernel_projection`.
//! - `ATLAS_DFLASH_CTX_ASYNC_POS=1` / `ATLAS_DFLASH_ASYNC_UPLOADS=1`: stream-ordered uploads.
//!
//! Row blocks the tiers cannot take fall back to the BF16 weights.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::BlockDiffusionDraftHead;
use super::conv::{ConvTwin, Dflash2Conv};
use crate::layers::ops;
use crate::weight_map::{DenseWeight, Mxfp8Weight, QuantizedWeight};

/// The format `ATLAS_DFLASH_CONV_TWIN` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvTwinKind {
    Nvfp4,
    Mxfp8,
}

impl ConvTwinKind {
    /// `nvfp4` or `mxfp8`; unset, empty or `0` = no twin. Anything else is
    /// refused: a typo must not silently draft from BF16.
    pub(crate) fn parse(value: Option<&str>) -> Result<Option<Self>> {
        match value.map(str::trim) {
            None | Some("") | Some("0") => Ok(None),
            Some("nvfp4") => Ok(Some(Self::Nvfp4)),
            Some("mxfp8") => Ok(Some(Self::Mxfp8)),
            Some(other) => {
                anyhow::bail!("ATLAS_DFLASH_CONV_TWIN must be nvfp4, mxfp8 or 0, got '{other}'")
            }
        }
    }

    /// `ATLAS_DFLASH_CONV_TWIN`, read once.
    pub fn requested() -> Result<Option<Self>> {
        static KIND: std::sync::OnceLock<std::result::Result<Option<ConvTwinKind>, String>> =
            std::sync::OnceLock::new();
        KIND.get_or_init(|| {
            Self::parse(std::env::var("ATLAS_DFLASH_CONV_TWIN").ok().as_deref())
                .map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
    }

    /// The startup-parity word: 0 off, 1 NVFP4, 2 MXFP8.
    pub fn word(kind: Option<Self>) -> u64 {
        match kind {
            None => 0,
            Some(Self::Nvfp4) => 1,
            Some(Self::Mxfp8) => 2,
        }
    }
}

/// Startup-resolved twin state beyond main's per-layer NVFP4/FP8 fields.
#[derive(Default)]
pub struct DflashTwins {
    /// `ATLAS_DFLASH_NVFP4_TC=1`: layer projections take the NVFP4 twins on
    /// the tensor-core tiers at any row count (main: only up to 4 rows).
    pub nvfp4_tc: bool,
    /// Draft-only hot-vocab NVFP4 LM head (`ATLAS_DFLASH_HOT_VOCAB=<N>`).
    pub lm_head_hot: Option<super::hot_vocab::HotVocabHead>,
    /// NVFP4 twin of the shared BF16 lm_head (`ATLAS_DFLASH_NVFP4_HEAD=1`),
    /// half the MXFP8 bytes, on the tensor-core tiers in 32-row pieces.
    /// Unlike a target NVFP4 head it is the drafter's own copy.
    pub lm_head_q4: Option<QuantizedWeight>,
    /// MXFP8 twin of the shared BF16 lm_head (`ATLAS_DFLASH_MXFP8_HEAD=1`,
    /// superseded by the NVFP4 head), up to 32 rows.
    pub lm_head_mx: Option<Mxfp8Weight>,
    /// CUTLASS SM120 SFB + static `input_scale` for a target NVFP4 `lm_head`
    /// (`ATLAS_DFLASH_HEAD_CUTLASS_W4A4=1`), used on wide batched proposes (`m >= 32`)
    /// when `vocab_size` is a multiple of 128.
    pub lm_head_cutlass: Option<(spark_runtime::cutlass::Nvfp4WeightSfb, f32)>,
    /// Read-only view of the target's padded transposed NVFP4 `lm_head` twin
    /// plus its `w4a16_gemm_t` kernel (`ATLAS_DFLASH_HEAD_TGEMM=1`), used on
    /// wide batched proposes (`m >= 32`) for any vocab (including unaligned
    /// vocabs like 248077 padded to 248192). Zero extra GPU memory.
    pub lm_head_nvfp4_t: Option<(QuantizedWeight, u32, spark_runtime::gpu::KernelHandle)>,
    /// NVFP4 twins of `[fc, fused_kv_weight]` (`ATLAS_DFLASH_CTX_NVFP4=1`).
    pub ctx_q4: Option<[QuantizedWeight; 2]>,
    /// `ATLAS_DFLASH_CTX_ASYNC_POS=1`: the context precompute's position
    /// upload does not drain the stream.
    pub ctx_async_positions: bool,
    /// `ATLAS_DFLASH_ASYNC_UPLOADS=1`: neither do the block forward's.
    pub async_uploads: bool,
}

/// MXFP8 twins of a layer's five large projections (`ATLAS_DFLASH_MXFP8=1`);
/// k/v stay BF16 (the context precompute reads them through the fused K/V).
pub struct LayerMxfp8 {
    pub q_proj: Mxfp8Weight,
    pub o_proj: Mxfp8Weight,
    pub gate_proj: Mxfp8Weight,
    pub up_proj: Mxfp8Weight,
    pub down_proj: Mxfp8Weight,
}

fn env_on(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

/// Shared install/dispatch eligibility: skinny-MMA or tensor-core 32-row pieces.
pub(super) fn nvfp4_tc_supported(m: u32) -> bool {
    m > 0
        && (ops::skinny_mma::active().is_some()
            || (0..m)
                .step_by(32)
                .all(|r0| crate::layers::w4a16_gemv_tiers::tc_kernel((m - r0).min(32)).0 != 0))
}

impl BlockDiffusionDraftHead {
    /// Whether the drafter has its own quantized copy of the shared LM head
    /// (NVFP4, MXFP8, or FP8 mirror), so freeing the target's BF16 `lm_head`
    /// on a non-leader worker rank leaves no reader behind.
    pub(crate) fn has_quantized_lm_head(&self) -> bool {
        self.twins.lm_head_q4.is_some()
            || self.twins.lm_head_mx.is_some()
            || self.lm_head_shared_fp8.is_some()
    }

    /// Clear the shared BF16 LM-head pointer after the target frees it.
    pub(crate) fn clear_lm_head_shared(&mut self) {
        self.lm_head_shared = DevicePtr::NULL;
    }

    /// Install the twins the `ATLAS_DFLASH_*` levers request, after the
    /// Phase G FP8 install. main's NVFP4 install is skipped when MXFP8 serves
    /// the layers (its twins would never be read at γ > 4).
    pub(super) fn install_twins(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let mxfp8 = env_on("ATLAS_DFLASH_MXFP8");
        let nvfp4_tc = env_on("ATLAS_DFLASH_NVFP4_TC");
        if mxfp8 && !nvfp4_tc {
            self.install_mxfp8_layers(gpu)?;
        } else {
            self.try_install_nvfp4(gpu, nvfp4_tc)?;
        }
        self.twins.nvfp4_tc =
            nvfp4_tc && matches!(self.quant, super::DflashQuantization::Nvfp4Weights);
        if nvfp4_tc && !self.twins.nvfp4_tc {
            tracing::warn!(
                "ATLAS_DFLASH_NVFP4_TC=1 but the drafter NVFP4 twins were not installed \
                 (ATLAS_NO_DFLASH_DRAFTER_NVFP4, drafter FP8, or missing quantizer)"
            );
        }
        self.install_head_twin(gpu)?;
        if env_on("ATLAS_DFLASH_CTX_NVFP4") {
            self.install_ctx_twins(gpu)?;
        }
        if let Some(kind) = ConvTwinKind::requested()? {
            self.install_conv_twins(gpu, kind)?;
        }
        self.twins.ctx_async_positions = env_on("ATLAS_DFLASH_CTX_ASYNC_POS");
        self.twins.async_uploads = env_on("ATLAS_DFLASH_ASYNC_UPLOADS");
        tracing::info!(
            "DFlash twins: NVFP4 tensor-core layers {}, MXFP8 layers {}, head NVFP4 {} / MXFP8 {}, context NVFP4 {}, conv {:?} x {}, async context positions {}, async uploads {}",
            self.twins.nvfp4_tc,
            self.layers.iter().filter(|l| l.mx.is_some()).count(),
            self.twins.lm_head_q4.is_some(),
            self.twins.lm_head_mx.is_some(),
            self.twins.ctx_q4.is_some(),
            ConvTwinKind::requested()?,
            self.layers
                .iter()
                .flat_map(|l| [&l.attention_conv, &l.mlp_conv])
                .filter(|c| c.as_ref().is_some_and(|c| c.twin.is_some()))
                .count(),
            self.twins.ctx_async_positions,
            self.twins.async_uploads,
        );
        Ok(())
    }

    /// A twin of every conv's `kernel_projection` (`ATLAS_DFLASH_CONV_TWIN`).
    fn install_conv_twins(&mut self, gpu: &dyn GpuBackend, kind: ConvTwinKind) -> Result<()> {
        if kind == ConvTwinKind::Nvfp4
            && crate::layers::w4a16_gemv_tiers::tc_kernel(8).0 == 0
            && ops::skinny_mma::active().is_none()
        {
            tracing::warn!(
                "ATLAS_DFLASH_CONV_TWIN=nvfp4 without tensor-core/skinny tiers: convs keep BF16"
            );
        }
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            let [attention, mlp] = [&layer.attention_conv, &layer.mlp_conv]
                .map(|conv| conv.as_ref().map(|c| self.conv_twin(gpu, c, kind)));
            let (attention, mlp) = (attention.transpose()?, mlp.transpose()?);
            let layer = &mut self.layers[i];
            if let Some(conv) = layer.attention_conv.as_mut() {
                conv.twin = attention;
            }
            if let Some(conv) = layer.mlp_conv.as_mut() {
                conv.twin = mlp;
            }
        }
        gpu.synchronize(gpu.default_stream())
    }

    /// The `kind` twin of `conv`'s `[2 * taps * groups, H]` projection.
    pub(super) fn conv_twin(
        &self,
        gpu: &dyn GpuBackend,
        conv: &Dflash2Conv,
        kind: ConvTwinKind,
    ) -> Result<ConvTwin> {
        let n = conv.delta_row_elems();
        let k = conv.hidden_size;
        Ok(match kind {
            ConvTwinKind::Nvfp4 => ConvTwin::Nvfp4(crate::weight_map::quantize_to_nvfp4(
                &conv.kernel_projection,
                n,
                k,
                gpu,
                gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
                gpu.kernel(
                    "quantize_nvfp4",
                    crate::weight_loader::glm5_mode::weight_quantizer()?,
                )?,
                gpu.default_stream(),
            )?),
            ConvTwinKind::Mxfp8 => {
                ConvTwin::Mxfp8(self.quantize_mxfp8(gpu, &conv.kernel_projection, n, k)?)
            }
        })
    }

    /// The `gemm` a conv's delta projection takes (`Dflash2Conv::prepare`,
    /// `project_deltas`): `out[m, n] = input[m, k] · kernel_projectionᵀ` from
    /// the conv's twin when its tiers take `m` rows, else from `w` (the BF16
    /// projection) through `drafter_dense_gemm`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv_delta_gemm(
        &self,
        gpu: &dyn GpuBackend,
        conv: &Dflash2Conv,
        input: DevicePtr,
        w: &DenseWeight,
        out: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<()> {
        let served = match conv.twin.as_ref() {
            Some(ConvTwin::Nvfp4(w)) => self.nvfp4_tc_rows(gpu, w, input, out, m, n, k, stream)?,
            Some(ConvTwin::Mxfp8(w)) => self.mxfp8_rows(gpu, w, input, out, m, n, k, stream)?,
            None => false,
        };
        if served {
            return Ok(());
        }
        self.drafter_dense_gemm(gpu, input, w, out, m, n, k, stream)
    }

    fn install_ctx_twins(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let Some(fused_kv) = self.fused_kv_weight else {
            return Ok(());
        };
        let h = self.hidden_size;
        let fc_in = self.target_layer_ids.len() * self.target_hidden_size;
        let fused_n = self.num_layers * 2 * self.num_kv_heads * self.head_dim;
        let absmax = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
        let quant = gpu.kernel(
            "quantize_nvfp4",
            crate::weight_loader::glm5_mode::weight_quantizer()?,
        )?;
        let stream = gpu.default_stream();
        let q4 = |w: &DenseWeight, n, k| {
            crate::weight_map::quantize_to_nvfp4(w, n, k, gpu, absmax, quant, stream)
        };
        self.twins.ctx_q4 = Some([
            q4(&self.fc, h, fc_in)?,
            q4(&DenseWeight { weight: fused_kv }, fused_n, h)?,
        ]);
        gpu.synchronize(stream)
    }

    /// Context projection `out[n, n_out] = input[n, k] · Wᵀ` for the twin at
    /// `which` (0 = `fc`, 1 = fused K/V) of up to 32 rows on the tensor-core
    /// tiers, else the BF16 `w`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ctx_projection(
        &self,
        gpu: &dyn GpuBackend,
        which: usize,
        w: &DenseWeight,
        input: DevicePtr,
        out: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<()> {
        if m <= 32
            && let Some(q4) = self.twins.ctx_q4.as_ref()
            && self.nvfp4_tc_rows(gpu, &q4[which], input, out, m, n, k, stream)?
        {
            return Ok(());
        }
        self.drafter_dense_gemm(gpu, input, w, out, m, n, k, stream)
    }

    /// Share the target's already-resident padded transposed NVFP4 `lm_head`
    /// twin with this drafter (and any `--draft-model-alt` head) when
    /// `ATLAS_DFLASH_HEAD_TGEMM=1`, enabling fast tile-GEMM logits on wide
    /// batched proposes (`m >= 32`) with zero extra VRAM.
    pub fn set_lm_head_nvfp4_t(&mut self, twin: (QuantizedWeight, u32), gpu: &dyn GpuBackend) {
        if let Some(alt) = self.alt.as_deref_mut() {
            alt.set_lm_head_nvfp4_t(twin, gpu);
        }
        if !env_on("ATLAS_DFLASH_HEAD_TGEMM") || self.lm_head_nvfp4.is_none() {
            return;
        }
        let k = crate::layers::tgemm_kernel(gpu);
        if k.0 != 0 {
            self.twins.lm_head_nvfp4_t = Some((twin.0, twin.1, k));
            tracing::info!(
                "DFlash LM head: shared target padded NVFP4 twin active for wide batched propose (vocab={}, ldb={})",
                self.vocab_size,
                twin.1
            );
        }
    }

    /// Drafter-owned twin of a BF16 shared lm_head, or load-time CUTLASS SFB
    /// for a target NVFP4 head (`ATLAS_DFLASH_HEAD_CUTLASS_W4A4=1`).
    fn install_head_twin(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        if let Some(nvfp4) = self.lm_head_nvfp4.as_ref() {
            if env_on("ATLAS_DFLASH_HEAD_CUTLASS_W4A4")
                && self.vocab_size.is_multiple_of(128)
                && !nvfp4.input_scale.is_null()
            {
                let mut bytes = [0u8; 4];
                gpu.copy_d2h(nvfp4.input_scale, &mut bytes)?;
                let in_scale = f32::from_le_bytes(bytes);
                if in_scale.is_finite() && in_scale > 0.0 {
                    use spark_runtime::cutlass::{Nvfp4WeightSfb, nvfp4_sf_bytes, pack_weight_sfb};
                    let (n, k) = (self.vocab_size, self.hidden_size);
                    let sfb = gpu.alloc(nvfp4_sf_bytes(n, k))?;
                    let stream = gpu.default_stream();
                    match pack_weight_sfb(
                        nvfp4.weight_scale.0,
                        sfb.0,
                        n as u32,
                        k as u32,
                        true,
                        stream,
                    ) {
                        Ok(()) => {
                            gpu.synchronize(stream)?;
                            self.twins.lm_head_cutlass = Some((
                                Nvfp4WeightSfb {
                                    packed: nvfp4.weight.0,
                                    sfb: sfb.0,
                                },
                                in_scale,
                            ));
                            tracing::info!(
                                "DFlash LM head: CUTLASS SM120 W4A4 SFB packed for wide batched propose (vocab={n}, h={k})"
                            );
                        }
                        Err(e) => {
                            gpu.free(sfb)?;
                            tracing::warn!("DFlash LM head CUTLASS SFB pack skipped: {e:#}");
                        }
                    }
                }
            }
            return Ok(());
        }
        if self.lm_head_shared.0 == 0 {
            return Ok(());
        }
        let head = DenseWeight {
            weight: self.lm_head_shared,
        };
        let (vocab, h) = (self.vocab_size, self.hidden_size);
        if self.install_hot_vocab_head(gpu)? {
            return Ok(());
        }
        if env_on("ATLAS_DFLASH_NVFP4_HEAD") {
            let stream = gpu.default_stream();
            self.twins.lm_head_q4 = Some(crate::weight_map::quantize_to_nvfp4(
                &head,
                vocab,
                h,
                gpu,
                gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
                gpu.kernel(
                    "quantize_nvfp4",
                    crate::weight_loader::glm5_mode::weight_quantizer()?,
                )?,
                stream,
            )?);
            gpu.synchronize(stream)?;
        } else if env_on("ATLAS_DFLASH_MXFP8_HEAD") {
            self.twins.lm_head_mx = Some(self.quantize_mxfp8(gpu, &head, vocab, h)?);
            gpu.synchronize(gpu.default_stream())?;
        }
        Ok(())
    }

    /// Drafter logits `out[rows, vocab] = input[rows, H] · lm_headᵀ` for a
    /// BF16 shared head: the NVFP4 twin on the tensor-core tiers (32-row
    /// pieces: the NVFP4 head read twice still beats one BF16 read), else the
    /// MXFP8 twin (≤32 rows), else the BF16 head.
    pub(super) fn project_head(
        &self,
        gpu: &dyn GpuBackend,
        input: DevicePtr,
        out: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        let (vocab, h) = (self.vocab_size as u32, self.hidden_size as u32);
        if let Some(q4) = self.twins.lm_head_q4.as_ref()
            && self.nvfp4_tc_rows(gpu, q4, input, out, rows, vocab, h, stream)?
        {
            return Ok(());
        }
        if let Some(mx) = self.twins.lm_head_mx.as_ref()
            && self.mxfp8_rows(gpu, mx, input, out, rows, vocab, h, stream)?
        {
            return Ok(());
        }
        let head = DenseWeight {
            weight: self.lm_head_shared,
        };
        self.drafter_dense_gemm(gpu, input, &head, out, rows, vocab, h, stream)
    }

    fn install_mxfp8_layers(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let h = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let inter = self.intermediate_size;
        for i in 0..self.layers.len() {
            let layer = &self.layers[i];
            let mx = LayerMxfp8 {
                q_proj: self.quantize_mxfp8(gpu, &layer.q_proj, q_dim, h)?,
                o_proj: self.quantize_mxfp8(gpu, &layer.o_proj, h, q_dim)?,
                gate_proj: self.quantize_mxfp8(gpu, &layer.gate_proj, inter, h)?,
                up_proj: self.quantize_mxfp8(gpu, &layer.up_proj, inter, h)?,
                down_proj: self.quantize_mxfp8(gpu, &layer.down_proj, h, inter)?,
            };
            self.layers[i].mx = Some(mx);
        }
        gpu.synchronize(gpu.default_stream())
    }

    /// E4M3 `[n, k]` + E8M0 `[n, k/32]` twin of a BF16 `[n, k]` weight.
    pub(super) fn quantize_mxfp8(
        &self,
        gpu: &dyn GpuBackend,
        w: &DenseWeight,
        n: usize,
        k: usize,
    ) -> Result<Mxfp8Weight> {
        let quant = self.kernels.mxfp8_quantize;
        anyhow::ensure!(
            quant.0 != 0 && self.kernels.mxfp8_gemv.iter().all(|k| k.0 != 0),
            "ATLAS_DFLASH_MXFP8 twins need the mxfp8_gemv kernels (GLM-5.3 kernel target)"
        );
        anyhow::ensure!(
            w.weight.0 != 0,
            "DFlash MXFP8 twin of a dropped BF16 weight"
        );
        let data = gpu.alloc(n * k)?;
        let scales = gpu.alloc(n * k / ops::MXFP8_BLOCK)?;
        ops::mxfp8_quantize(
            gpu,
            quant,
            w.weight,
            data,
            scales,
            n,
            k,
            gpu.default_stream(),
        )?;
        Ok(Mxfp8Weight {
            data,
            scales,
            tiled: false,
        })
    }

    /// `out[m, n] = input[m, k] · Wᵀ` from an NVFP4 twin on the tensor-core
    /// tiers, in 64-row pieces when the wide canonical tier is resolved (else
    /// 32-row pieces). `Ok(false)` (nothing launched) when a tier covering a
    /// piece is not resolved (`ATLAS_W4A16_TC` unset, or a target without the
    /// tiers).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_tc_rows(
        &self,
        gpu: &dyn GpuBackend,
        w: &QuantizedWeight,
        input: DevicePtr,
        out: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<bool> {
        let tier = crate::layers::w4a16_gemv_tiers::tc_kernel;
        let step = if tier(64).0 != 0 { 64 } else { 32 };
        let pieces = || {
            (0..m)
                .step_by(step as usize)
                .map(move |r0| (r0, (m - r0).min(step)))
        };
        let tc_ok = m > 0 && pieces().all(|(_, rows)| tier(rows).0 != 0);
        if !tc_ok {
            return self.nvfp4_skinny_rows(gpu, w, input, out, m, n, k, stream);
        }
        for (r0, rows) in pieces() {
            ops::w4a16_gemv_batchm(
                gpu,
                tier(rows),
                input.offset(r0 as usize * k as usize * 2),
                w,
                out.offset(r0 as usize * n as usize * 2),
                rows,
                n,
                k,
                stream,
            )?;
        }
        Ok(true)
    }

    /// `out[m, n] = input[m, k] · Wᵀ` from an MXFP8 twin (up to 32 rows).
    /// `Ok(false)` when the row count or the kernels rule it out.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mxfp8_rows(
        &self,
        gpu: &dyn GpuBackend,
        w: &Mxfp8Weight,
        input: DevicePtr,
        out: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<bool> {
        let kernel = match m {
            1..=8 => self.kernels.mxfp8_gemv[0],
            9..=16 => self.kernels.mxfp8_gemv[1],
            17..=32 => self.kernels.mxfp8_gemv[2],
            _ => return Ok(false),
        };
        if kernel.0 == 0 {
            return Ok(false);
        }
        ops::mxfp8_gemv(
            gpu, kernel, input, w.data, w.scales, out, m, n, k, n, stream,
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "conv_twin_tests.rs"]
mod conv_twin_tests;
