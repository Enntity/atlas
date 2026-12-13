// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qtip_backend.rs` (AGPL-3.0-only) and
// ALDRISE Engine `qtip_moe_loader.h` / `q4_qtip_kernels.cuh` (Apache-2.0).

//! Native 3.25-bpw Hadamard-64 QTIP (`L=16, V=2, HYB-2048`) decode/verify
//! routed MoE backend for `Qwen4-35B-A3B` (`H=2048, I=512, E=256, top_k=8, L=40`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::DevicePtr;

pub(crate) mod dispatch;
pub(crate) mod loader;
pub(crate) mod runtime;
#[cfg(test)]
mod tests;

pub(crate) use loader::load_qwen4_qtip_layer;
#[cfg(test)]
pub(crate) use runtime::QtipScratchLayout;
pub(crate) use runtime::{ensure_qtip_runtime_ready, lookup_qtip_layer, register_qtip_layer};

/// Directory containing `q4_qtip_w13_optA_tp1.bin` and `q4_qtip_w2_353b_tp1.bin`.
pub(crate) const QTIP_MOE_DIR_ENV: &str = "ATLAS_QWEN4_QTIP_MOE_DIR";
/// Optional comma-separated list of layer indices/ranges (`"0-3,39"`) kept in native NVFP4.
pub(crate) const QTIP_SKIP_LAYERS_ENV: &str = "ATLAS_QWEN4_QTIP_SKIP_LAYERS";

pub(crate) const QTIP_W13_FILENAME: &str = "q4_qtip_w13_optA_tp1.bin";
pub(crate) const QTIP_W2_FILENAME: &str = "q4_qtip_w2_353b_tp1.bin";

pub(crate) const QTIP_QWEN4_HIDDEN: usize = 2048;
pub(crate) const QTIP_QWEN4_INTER: usize = 512;
pub(crate) const QTIP_QWEN4_EXPERTS: usize = 256;
pub(crate) const QTIP_QWEN4_TOP_K: usize = 8;
pub(crate) const QTIP_QWEN4_LAYERS: usize = 40;
pub(crate) const QTIP_QWEN4_HAD_SIZE: usize = 64;
pub(crate) const QTIP_MAX_LAYERS: usize = 64;

pub(crate) const QTIP_MAX_BATCH_ROWS: usize = 256;
pub(crate) const QTIP_SMALL_M_MAX_ROWS: usize = 64;
pub(crate) const QTIP_MIN_BITS_X2: u32 = 4;
pub(crate) const QTIP_MAX_BITS_X2: u32 = 10;

pub(super) const QTIP_CUDA_MODULE: &str = "qwen4_qtip_moe";
pub(super) const QTIP_ALIGN_BYTES: usize = 256;
pub(super) const QTIP_PF64_M_TILE: usize = 64;
pub(crate) const QTIP_LUT_ENTRIES: usize = 256;
pub(super) const QTIP_SMALL_M_TILES: [u32; 4] = [8, 16, 24, 32];
pub(super) const QTIP_BITS_X2_TABLE: [u32; 7] = [4, 5, 6, 7, 8, 9, 10];

/// Supported QTIP MoE geometry (`Qwen4-35B-A3B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QtipMoeGeometry {
    pub num_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub num_routed: usize,
    pub top_k: usize,
}

impl QtipMoeGeometry {
    pub const QWEN4_35B: Self = Self {
        num_layers: QTIP_QWEN4_LAYERS,
        hidden: QTIP_QWEN4_HIDDEN,
        inter: QTIP_QWEN4_INTER,
        num_routed: QTIP_QWEN4_EXPERTS,
        top_k: QTIP_QWEN4_TOP_K,
    };

    #[must_use]
    pub const fn match_dims(
        num_layers: usize,
        hidden: usize,
        inter: usize,
        num_routed: usize,
    ) -> Option<Self> {
        if num_layers == Self::QWEN4_35B.num_layers
            && hidden == Self::QWEN4_35B.hidden
            && inter == Self::QWEN4_35B.inter
            && num_routed == Self::QWEN4_35B.num_routed
        {
            Some(Self::QWEN4_35B)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn match_runtime(
        hidden: usize,
        inter: usize,
        num_routed: usize,
        top_k: usize,
    ) -> Option<Self> {
        if hidden == Self::QWEN4_35B.hidden
            && inter == Self::QWEN4_35B.inter
            && num_routed == Self::QWEN4_35B.num_routed
            && top_k == Self::QWEN4_35B.top_k
        {
            Some(Self::QWEN4_35B)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn header_bytes(self) -> usize {
        64 + 1024 + self.num_layers * 24
    }

    #[must_use]
    pub const fn w13_layer_bytes(self, bits_x2: u32) -> usize {
        let experts = self.num_routed + 1;
        let u4_pair = (2 * bits_x2) as usize;
        let q_bytes = experts * (self.inter / 16) * (self.hidden / 16) * u4_pair * 16;
        let rs_bytes = experts * (self.inter / 16) * 32 * 2;
        q_bytes + rs_bytes
    }

    #[must_use]
    pub const fn w2_layer_bytes(self, bits_x2: u32) -> usize {
        let experts = self.num_routed + 1;
        let u4_pair = (2 * bits_x2) as usize;
        let q_bytes = experts * (self.hidden / 32) * (self.inter / 16) * u4_pair * 16;
        let rs_bytes = experts * self.hidden * 2;
        q_bytes + rs_bytes
    }
}

/// Resident GPU 3.25-bpw Hadamard-64 QTIP routed experts for one layer.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct QtipQwen4RoutedExperts {
    pub(crate) layer_idx: usize,
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_size: usize,
    pub(crate) w13_bits_x2: u32,
    pub(crate) w2_bits_x2: u32,
    pub(crate) w13_q: DevicePtr,
    pub(crate) w13_rs: DevicePtr,
    pub(crate) w2_q: DevicePtr,
    pub(crate) w2_rs: DevicePtr,
    pub(crate) total_device_bytes: usize,
}

#[must_use]
pub(crate) fn qtip_moe_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(QTIP_MOE_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn parse_qtip_skip_layers(spec: &str) -> Result<u64> {
    let mut mask = 0u64;
    for raw in spec.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = item.split_once('-') {
            let start: usize = start_s
                .trim()
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid range start {item:?}"))?;
            let end: usize = end_s
                .trim()
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid range end {item:?}"))?;
            ensure!(
                start <= end && end < QTIP_MAX_LAYERS,
                "{QTIP_SKIP_LAYERS_ENV}: range {item:?} out of bounds 0..{QTIP_MAX_LAYERS}"
            );
            for l in start..=end {
                mask |= 1u64 << l;
            }
        } else {
            let idx: usize = item
                .parse()
                .with_context(|| format!("{QTIP_SKIP_LAYERS_ENV}: invalid layer index {item:?}"))?;
            ensure!(
                idx < QTIP_MAX_LAYERS,
                "{QTIP_SKIP_LAYERS_ENV}: layer index {idx} out of bounds 0..{QTIP_MAX_LAYERS}"
            );
            mask |= 1u64 << idx;
        }
    }
    Ok(mask)
}

pub(crate) fn qtip_skip_layers_mask_from_env() -> Result<u64> {
    match std::env::var(QTIP_SKIP_LAYERS_ENV) {
        Ok(spec) if !spec.trim().is_empty() => parse_qtip_skip_layers(&spec),
        _ => Ok(0),
    }
}

#[must_use]
pub(crate) fn qtip_w13_file_path(dir: &Path) -> PathBuf {
    dir.join(QTIP_W13_FILENAME)
}

#[must_use]
pub(crate) fn qtip_w2_file_path(dir: &Path) -> PathBuf {
    dir.join(QTIP_W2_FILENAME)
}

pub(crate) fn bits_x2_table_index(bits_x2: u32) -> Result<usize> {
    ensure!(
        (QTIP_MIN_BITS_X2..=QTIP_MAX_BITS_X2).contains(&bits_x2),
        "unsupported QTIP bits_x2={bits_x2} (expected {QTIP_MIN_BITS_X2}..={QTIP_MAX_BITS_X2})"
    );
    Ok((bits_x2 - QTIP_MIN_BITS_X2) as usize)
}

pub(crate) fn qtip_w13_routed_q_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    bits_x2: u32,
) -> Result<usize> {
    let _ = bits_x2_table_index(bits_x2)?;
    ensure!(
        num_experts > 0
            && hidden > 0
            && hidden.is_multiple_of(QTIP_QWEN4_HAD_SIZE)
            && inter > 0
            && inter.is_multiple_of(16),
        "QTIP W13 geometry invalid: E={num_experts} H={hidden} I={inter}"
    );
    let u4_pair = (2 * bits_x2) as usize;
    num_experts
        .checked_mul(inter / 16)
        .and_then(|v| v.checked_mul(hidden / 16))
        .and_then(|v| v.checked_mul(u4_pair))
        .and_then(|v| v.checked_mul(16))
        .context("QTIP W13_q byte count overflow")
}

pub(crate) fn qtip_w13_routed_rs_bytes(num_experts: usize, inter: usize) -> Result<usize> {
    ensure!(
        num_experts > 0 && inter > 0 && inter.is_multiple_of(16),
        "QTIP W13_rs geometry invalid: E={num_experts} I={inter}"
    );
    num_experts
        .checked_mul(inter / 16)
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| v.checked_mul(2))
        .context("QTIP W13_rs byte count overflow")
}

pub(crate) fn qtip_w2_routed_q_bytes(
    num_experts: usize,
    hidden: usize,
    inter: usize,
    bits_x2: u32,
) -> Result<usize> {
    let _ = bits_x2_table_index(bits_x2)?;
    ensure!(
        num_experts > 0
            && hidden > 0
            && hidden.is_multiple_of(32)
            && inter > 0
            && inter.is_multiple_of(QTIP_QWEN4_HAD_SIZE),
        "QTIP W2 geometry invalid: E={num_experts} H={hidden} I={inter}"
    );
    let u4_pair = (2 * bits_x2) as usize;
    num_experts
        .checked_mul(hidden / 32)
        .and_then(|v| v.checked_mul(inter / 16))
        .and_then(|v| v.checked_mul(u4_pair))
        .and_then(|v| v.checked_mul(16))
        .context("QTIP W2_q byte count overflow")
}

pub(crate) fn qtip_w2_routed_rs_bytes(num_experts: usize, hidden: usize) -> Result<usize> {
    ensure!(
        num_experts > 0 && hidden > 0,
        "QTIP W2_rs geometry invalid: E={num_experts} H={hidden}"
    );
    num_experts
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(2))
        .context("QTIP W2_rs byte count overflow")
}
