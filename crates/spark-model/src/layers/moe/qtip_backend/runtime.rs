// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qtip_backend.rs` (AGPL-3.0-only) and
// ALDRISE Engine `q4_qtip_kernels.cuh` (Apache-2.0).

//! GPU scratch layout, kernel table, HYB-2048 LUT upload, and layer registry
//! for the Hadamard-64 QTIP MoE backend.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use parking_lot::RwLock;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use super::{
    QTIP_ALIGN_BYTES, QTIP_BITS_X2_TABLE, QTIP_CUDA_MODULE, QTIP_LUT_ENTRIES, QTIP_MAX_BATCH_ROWS,
    QTIP_PF64_M_TILE, QTIP_QWEN4_HAD_SIZE, QTIP_SMALL_M_MAX_ROWS, QTIP_SMALL_M_TILES,
    QtipMoeGeometry, QtipQwen4RoutedExperts,
};

#[inline]
const fn align_up(offset: usize, align: usize) -> usize {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Byte offsets within the pre-allocated contiguous QTIP scratch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QtipScratchLayout {
    pub(crate) max_rows: usize,
    pub(crate) max_picks: usize,
    pub(crate) small_m_picks: usize,
    pub(crate) max_pf_tiles: usize,
    pub(crate) x_had_h2_off: usize,
    pub(crate) x_had_sc_off: usize,
    pub(crate) inter_f32_off: usize,
    pub(crate) inter_amax_off: usize,
    pub(crate) active_exps_off: usize,
    pub(crate) active_offsets_off: usize,
    pub(crate) num_active_off: usize,
    pub(crate) exp_counts_off: usize,
    pub(crate) exp_toks_off: usize,
    pub(crate) exp_slots_off: usize,
    pub(crate) exp_wts_off: usize,
    pub(crate) pf_tiles_off: usize,
    pub(crate) total_bytes: usize,
}

impl QtipScratchLayout {
    pub(crate) fn compute(
        max_rows: usize,
        hidden: usize,
        inter: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            max_rows > 0 && hidden > 0 && inter > 0 && num_experts > 0 && top_k > 0,
            "QTIP scratch dimensions must be positive"
        );
        ensure!(
            hidden.is_multiple_of(QTIP_QWEN4_HAD_SIZE) && inter.is_multiple_of(QTIP_QWEN4_HAD_SIZE),
            "QTIP scratch requires H ({hidden}) and I ({inter}) divisible by {QTIP_QWEN4_HAD_SIZE}"
        );
        let max_picks = max_rows.checked_mul(top_k).context("max_picks overflow")?;
        let small_m_picks = max_rows
            .min(QTIP_SMALL_M_MAX_ROWS)
            .checked_mul(top_k)
            .context("small_m_picks overflow")?;
        let max_pf_tiles = (max_picks / QTIP_PF64_M_TILE)
            .checked_add(num_experts)
            .context("max_pf_tiles overflow")?;

        let mut cur = 0usize;
        let mut alloc = |bytes: usize| -> Result<usize> {
            let off = align_up(cur, QTIP_ALIGN_BYTES);
            cur = off
                .checked_add(bytes.max(QTIP_ALIGN_BYTES))
                .context("QTIP scratch offset overflow")?;
            Ok(off)
        };

        let x_had_h2_off = alloc(max_rows * hidden * 2)?;
        let x_had_sc_off = alloc(max_rows * 4)?;
        let inter_f32_off = alloc(small_m_picks * inter * 4)?;
        let inter_amax_off = alloc(small_m_picks * 4)?;
        let active_exps_off = alloc(num_experts * 4)?;
        let active_offsets_off = alloc(num_experts * 4)?;
        let num_active_off = alloc(4)?;
        let exp_counts_off = alloc(num_experts * 4)?;
        let exp_toks_off = alloc(max_picks * 4)?;
        let exp_slots_off = alloc(max_picks * 4)?;
        let exp_wts_off = alloc(max_picks * 4)?;
        let pf_tiles_off = alloc(max_pf_tiles * 8)?;
        let total_bytes = align_up(cur, QTIP_ALIGN_BYTES);

        Ok(Self {
            max_rows,
            max_picks,
            small_m_picks,
            max_pf_tiles,
            x_had_h2_off,
            x_had_sc_off,
            inter_f32_off,
            inter_amax_off,
            active_exps_off,
            active_offsets_off,
            num_active_off,
            exp_counts_off,
            exp_toks_off,
            exp_slots_off,
            exp_wts_off,
            pf_tiles_off,
            total_bytes,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct QtipQwen4Kernels {
    pub(super) prerot_and_buckets: KernelHandle,
    pub(super) reduce_slots8_bf16: KernelHandle,
    pub(super) reduce_slots8_blend_bf16: KernelHandle,
    pub(super) stage1_small: [[KernelHandle; 4]; 7],
    pub(super) stage2_small: [[KernelHandle; 4]; 7],
    pub(super) stage1_pf64_8w: [KernelHandle; 7],
    pub(super) stage2_pf64_8w: [KernelHandle; 7],
}

#[derive(Clone, Copy)]
pub(super) struct QtipRuntimeState {
    pub(super) geom: QtipMoeGeometry,
    pub(super) kernels: QtipQwen4Kernels,
    pub(super) d_lut256: DevicePtr,
    pub(super) lut_checksum: u64,
    pub(super) scratch_base: DevicePtr,
    pub(super) layout: QtipScratchLayout,
}

impl QtipRuntimeState {
    #[inline]
    pub(super) fn x_had_h2(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.x_had_h2_off)
    }
    #[inline]
    pub(super) fn x_had_sc(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.x_had_sc_off)
    }
    #[inline]
    pub(super) fn inter_f32(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.inter_f32_off)
    }
    #[inline]
    pub(super) fn inter_amax(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.inter_amax_off)
    }
    #[inline]
    pub(super) fn active_exps(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.active_exps_off)
    }
    #[inline]
    pub(super) fn active_offsets(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.active_offsets_off)
    }
    #[inline]
    pub(super) fn num_active(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.num_active_off)
    }
    #[inline]
    pub(super) fn exp_counts(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_counts_off)
    }
    #[inline]
    pub(super) fn exp_toks(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_toks_off)
    }
    #[inline]
    pub(super) fn exp_slots(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_slots_off)
    }
    #[inline]
    pub(super) fn exp_wts(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.exp_wts_off)
    }
    #[inline]
    pub(super) fn pf_tiles(&self) -> DevicePtr {
        self.scratch_base.offset(self.layout.pf_tiles_off)
    }
}

static QTIP_RUNTIME_STATE: OnceLock<QtipRuntimeState> = OnceLock::new();
static QTIP_ANY_ATTACHED: AtomicBool = AtomicBool::new(false);
static QTIP_LAYER_REGISTRY: OnceLock<RwLock<HashMap<u64, Arc<QtipQwen4RoutedExperts>>>> =
    OnceLock::new();

fn layer_registry() -> &'static RwLock<HashMap<u64, Arc<QtipQwen4RoutedExperts>>> {
    QTIP_LAYER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn fnv1a_u32_slice(words: &[u32; QTIP_LUT_ENTRIES]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub(crate) fn ensure_qtip_runtime_ready(
    gpu: &dyn GpuBackend,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    lut_hyb2048: &[u32; QTIP_LUT_ENTRIES],
) -> Result<()> {
    let geom = QtipMoeGeometry::match_runtime(hidden, inter, num_experts, top_k).with_context(
        || format!("QTIP runtime requires Qwen4-35B-A3B (H=2048,I=512,E=256,k=8), got ({hidden},{inter},{num_experts},{top_k})"),
    )?;
    let lut_checksum = fnv1a_u32_slice(lut_hyb2048);
    if let Some(existing) = QTIP_RUNTIME_STATE.get() {
        ensure!(existing.geom == geom, "QTIP runtime geometry mismatch");
        ensure!(
            existing.lut_checksum == lut_checksum,
            "QTIP HYB-2048 LUT checksum mismatch across sidecar loads"
        );
        return Ok(());
    }

    let req = |name: &str| -> Result<KernelHandle> {
        gpu.kernel(QTIP_CUDA_MODULE, name)
            .with_context(|| format!("missing CUDA kernel {QTIP_CUDA_MODULE}::{name}"))
    };
    let mut stage1_small = [[KernelHandle(0); 4]; 7];
    let mut stage2_small = [[KernelHandle(0); 4]; 7];
    let mut stage1_pf64_8w = [KernelHandle(0); 7];
    let mut stage2_pf64_8w = [KernelHandle(0); 7];
    for (bi, &bits_x2) in QTIP_BITS_X2_TABLE.iter().enumerate() {
        for (mi, &mt) in QTIP_SMALL_M_TILES.iter().enumerate() {
            stage1_small[bi][mi] = req(&format!("qwen4_qtip_stage1_b{bits_x2}_m{mt}"))?;
            stage2_small[bi][mi] = req(&format!("qwen4_qtip_stage2_b{bits_x2}_m{mt}"))?;
        }
        stage1_pf64_8w[bi] = req(&format!("qwen4_qtip_stage1_pf64_8w_b{bits_x2}"))?;
        stage2_pf64_8w[bi] = req(&format!("qwen4_qtip_stage2_pf64_8w_b{bits_x2}"))?;
    }

    let kernels = QtipQwen4Kernels {
        prerot_and_buckets: req("qwen4_qtip_prerot_and_buckets")?,
        reduce_slots8_bf16: req("qwen4_qtip_reduce_slots8_bf16")?,
        reduce_slots8_blend_bf16: req("qwen4_qtip_reduce_slots8_blend_bf16")?,
        stage1_small,
        stage2_small,
        stage1_pf64_8w,
        stage2_pf64_8w,
    };
    let layout = QtipScratchLayout::compute(QTIP_MAX_BATCH_ROWS, hidden, inter, num_experts, top_k)?;

    let mut lut_bytes = Vec::with_capacity(QTIP_LUT_ENTRIES * 4);
    for &w in lut_hyb2048 {
        lut_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let d_lut256 = gpu.alloc(lut_bytes.len().max(QTIP_ALIGN_BYTES))?;
    if let Err(err) = gpu.copy_h2d(&lut_bytes, d_lut256) {
        let _ = gpu.free(d_lut256);
        return Err(err);
    }
    let scratch_base = match gpu.alloc(layout.total_bytes) {
        Ok(p) => p,
        Err(err) => {
            let _ = gpu.free(d_lut256);
            return Err(err);
        }
    };
    if let Err(err) = gpu.memset(scratch_base, 0, layout.total_bytes) {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(d_lut256);
        return Err(err);
    }

    let state = QtipRuntimeState {
        geom,
        kernels,
        d_lut256,
        lut_checksum,
        scratch_base,
        layout,
    };
    if QTIP_RUNTIME_STATE.set(state).is_err() {
        let _ = gpu.free(scratch_base);
        let _ = gpu.free(d_lut256);
    } else {
        tracing::info!(
            "QWEN4_QTIP_RUNTIME_READY scratch_mib={:.2} max_rows={} max_picks={}",
            layout.total_bytes as f64 / (1024.0 * 1024.0),
            layout.max_rows,
            layout.max_picks,
        );
    }
    Ok(())
}

pub(super) fn runtime_state_ready() -> Result<QtipRuntimeState> {
    QTIP_RUNTIME_STATE
        .get()
        .copied()
        .context("QTIP runtime scratch not initialized")
}

pub(crate) fn register_qtip_layer(
    layer_key: DevicePtr,
    experts: Arc<QtipQwen4RoutedExperts>,
) -> Result<()> {
    ensure!(!layer_key.is_null(), "QTIP layer key cannot be null");
    layer_registry().write().insert(layer_key.0, experts);
    QTIP_ANY_ATTACHED.store(true, Ordering::Release);
    Ok(())
}

#[inline]
#[must_use]
pub(crate) fn lookup_qtip_layer(layer_key: DevicePtr) -> Option<Arc<QtipQwen4RoutedExperts>> {
    if !QTIP_ANY_ATTACHED.load(Ordering::Acquire) || layer_key.is_null() {
        return None;
    }
    layer_registry().read().get(&layer_key.0).cloned()
}
