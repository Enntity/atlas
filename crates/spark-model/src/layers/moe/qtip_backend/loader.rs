// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from Flux Engine `qtip_moe.rs` (AGPL-3.0-only) and
// ALDRISE Engine `qtip_moe_loader.h` (Apache-2.0).

//! Streaming binary sidecar loader for 3.25-bpw Hadamard-64 QTIP routed MoE
//! (`q4_qtip_w13_optA_tp1.bin` and `q4_qtip_w2_353b_tp1.bin`, `Qwen4-35B-A3B`).

use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use parking_lot::Mutex;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::{
    QTIP_LUT_ENTRIES, QTIP_MAX_BITS_X2, QTIP_MIN_BITS_X2, QTIP_QWEN4_HAD_SIZE, QtipMoeGeometry,
    QtipQwen4RoutedExperts, ensure_qtip_runtime_ready, qtip_w2_file_path, qtip_w2_routed_q_bytes,
    qtip_w2_routed_rs_bytes, qtip_w13_file_path, qtip_w13_routed_q_bytes, qtip_w13_routed_rs_bytes,
};

pub(crate) const QTIP_MOE_MAGIC: u64 = 0x5133_3651_5449_5001;
pub(crate) const QTIP_MOE_VERSION: u32 = 1;
pub(crate) const QTIP_KIND_W13: u32 = 1;
pub(crate) const QTIP_KIND_W2: u32 = 2;
pub(crate) const QTIP_LUT_MODE_HYB2048: u32 = 1;

const QTIP_PREFIX_BYTES: usize = 64;
const QTIP_PREFIX_AND_LUT_BYTES: usize = QTIP_PREFIX_BYTES + 1024;
const GPU_ALLOC_ALIGN: usize = 256;
const UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[must_use]
pub(crate) const fn qtip_header_bytes(num_layers: usize) -> usize {
    QTIP_PREFIX_AND_LUT_BYTES + num_layers * 24
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QtipLayerEntry {
    pub(crate) byte_offset: u64,
    pub(crate) byte_size: u64,
    pub(crate) bits_x2: u32,
    pub(crate) flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QtipMoeFileHeader {
    pub(crate) version: u32,
    pub(crate) kind: u32,
    pub(crate) num_layers: u32,
    pub(crate) num_routed: u32,
    pub(crate) num_shared: u32,
    pub(crate) moe_inter: u32,
    pub(crate) hidden_size: u32,
    pub(crate) had_size: u32,
    pub(crate) lut_mode: u32,
    pub(crate) flags: u32,
    pub(crate) reserved: [u64; 2],
    pub(crate) lut_hyb2048: [u32; QTIP_LUT_ENTRIES],
    pub(crate) layers: Vec<QtipLayerEntry>,
}

impl QtipMoeFileHeader {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; qtip_header_bytes(self.layers.len())];
        out[0..8].copy_from_slice(&QTIP_MOE_MAGIC.to_le_bytes());
        let u32_fields = [
            self.version,
            self.kind,
            self.num_layers,
            self.num_routed,
            self.num_shared,
            self.moe_inter,
            self.hidden_size,
            self.had_size,
            self.lut_mode,
            self.flags,
        ];
        for (idx, val) in u32_fields.into_iter().enumerate() {
            let off = 8 + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        out[48..56].copy_from_slice(&self.reserved[0].to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved[1].to_le_bytes());
        for (idx, &val) in self.lut_hyb2048.iter().enumerate() {
            let off = QTIP_PREFIX_BYTES + idx * 4;
            out[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for (idx, entry) in self.layers.iter().enumerate() {
            let off = QTIP_PREFIX_AND_LUT_BYTES + idx * 24;
            out[off..off + 8].copy_from_slice(&entry.byte_offset.to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&entry.byte_size.to_le_bytes());
            out[off + 16..off + 20].copy_from_slice(&entry.bits_x2.to_le_bytes());
            out[off + 20..off + 24].copy_from_slice(&entry.flags.to_le_bytes());
        }
        out
    }

    pub(crate) fn from_bytes(bytes: &[u8], expected_kind: u32, file_len: u64) -> Result<Self> {
        ensure!(
            bytes.len() >= QTIP_PREFIX_AND_LUT_BYTES,
            "QTIP header too short: {} < {QTIP_PREFIX_AND_LUT_BYTES}",
            bytes.len()
        );
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rd_u64 = |off: usize| -> u64 {
            u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };

        let magic = rd_u64(0);
        ensure!(
            magic == QTIP_MOE_MAGIC,
            "invalid QTIP magic: expected {QTIP_MOE_MAGIC:#018x}, got {magic:#018x}"
        );

        let num_layers = rd_u32(16);
        let expected_hdr_bytes = qtip_header_bytes(num_layers as usize);
        ensure!(
            bytes.len() == expected_hdr_bytes,
            "QTIP header length mismatch: got {}, expected {expected_hdr_bytes}",
            bytes.len()
        );

        let mut lut_hyb2048 = [0u32; QTIP_LUT_ENTRIES];
        for (idx, slot) in lut_hyb2048.iter_mut().enumerate() {
            *slot = rd_u32(QTIP_PREFIX_BYTES + idx * 4);
        }

        let mut layers = Vec::with_capacity(num_layers as usize);
        for idx in 0..num_layers as usize {
            let off = QTIP_PREFIX_AND_LUT_BYTES + idx * 24;
            layers.push(QtipLayerEntry {
                byte_offset: rd_u64(off),
                byte_size: rd_u64(off + 8),
                bits_x2: rd_u32(off + 16),
                flags: rd_u32(off + 20),
            });
        }

        let hdr = Self {
            version: rd_u32(8),
            kind: rd_u32(12),
            num_layers,
            num_routed: rd_u32(20),
            num_shared: rd_u32(24),
            moe_inter: rd_u32(28),
            hidden_size: rd_u32(32),
            had_size: rd_u32(36),
            lut_mode: rd_u32(40),
            flags: rd_u32(44),
            reserved: [rd_u64(48), rd_u64(56)],
            lut_hyb2048,
            layers,
        };
        hdr.validate(expected_kind, file_len)?;
        Ok(hdr)
    }

    fn validate(&self, expected_kind: u32, file_len: u64) -> Result<()> {
        ensure!(self.version == QTIP_MOE_VERSION, "unsupported QTIP version {}", self.version);
        ensure!(
            self.kind == expected_kind,
            "QTIP sidecar kind mismatch: {}, expected {expected_kind}",
            self.kind
        );
        let geom = QtipMoeGeometry::match_dims(
            self.num_layers as usize,
            self.hidden_size as usize,
            self.moe_inter as usize,
            self.num_routed as usize,
        )
        .with_context(|| {
            format!(
                "QTIP geometry mismatch: got (L={},E={},I={},H={}), expected Qwen4-35B-A3B",
                self.num_layers, self.num_routed, self.moe_inter, self.hidden_size
            )
        })?;
        ensure!(
            self.had_size as usize == QTIP_QWEN4_HAD_SIZE,
            "QTIP had_size={} (expected {QTIP_QWEN4_HAD_SIZE})",
            self.had_size
        );
        ensure!(self.num_shared == 1, "QTIP expects num_shared=1, got {}", self.num_shared);
        ensure!((self.flags & 1) != 0, "QTIP header missing LSB-first bit0");
        ensure!(
            self.lut_mode == QTIP_LUT_MODE_HYB2048,
            "unsupported QTIP lut_mode={} (expected {QTIP_LUT_MODE_HYB2048})",
            self.lut_mode
        );
        ensure!(self.reserved == [0, 0], "non-zero QTIP reserved header fields");
        let hdr_bytes = geom.header_bytes() as u64;
        ensure!(file_len >= hdr_bytes, "QTIP sidecar truncated before header end");
        for (layer_idx, entry) in self.layers.iter().enumerate() {
            ensure!(
                (QTIP_MIN_BITS_X2..=QTIP_MAX_BITS_X2).contains(&entry.bits_x2),
                "QTIP layer {layer_idx} unsupported bits_x2={}",
                entry.bits_x2
            );
            ensure!(
                (entry.flags & 1) != 0 && (entry.flags & 2) == 0,
                "QTIP layer {layer_idx} unsupported flags={:#x}",
                entry.flags
            );
            let min_bytes = if expected_kind == QTIP_KIND_W13 {
                geom.w13_layer_bytes(entry.bits_x2) as u64
            } else {
                geom.w2_layer_bytes(entry.bits_x2) as u64
            };
            ensure!(
                entry.byte_size >= min_bytes,
                "QTIP layer {layer_idx} byte_size={} < required {min_bytes}",
                entry.byte_size
            );
            let end = entry
                .byte_offset
                .checked_add(entry.byte_size)
                .context("QTIP layer range overflow")?;
            ensure!(
                entry.byte_offset >= hdr_bytes && end <= file_len,
                "QTIP layer {layer_idx} range [{}..{end}) out of bounds (len={file_len})",
                entry.byte_offset
            );
        }
        Ok(())
    }
}

struct OpenQtipSidecarPair {
    dir: PathBuf,
    w13_file: File,
    w2_file: File,
    w13_hdr: Box<QtipMoeFileHeader>,
    w2_hdr: Box<QtipMoeFileHeader>,
}

static QTIP_SIDECAR_CACHE: OnceLock<Mutex<Option<Arc<OpenQtipSidecarPair>>>> = OnceLock::new();

fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
            .with_context(|| format!("pread {} bytes at offset {offset}", buf.len()))
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)?;
        Ok(())
    }
}

fn open_sidecar_file(path: &Path, expected_kind: u32) -> Result<(File, Box<QtipMoeFileHeader>)> {
    let file =
        File::open(path).with_context(|| format!("opening QTIP sidecar {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut prefix = [0u8; QTIP_PREFIX_BYTES];
    read_exact_at_file(&file, 0, &mut prefix)?;
    let num_layers = u32::from_le_bytes([prefix[16], prefix[17], prefix[18], prefix[19]]) as usize;
    ensure!(
        num_layers == QtipMoeGeometry::QWEN4_35B.num_layers,
        "unsupported QTIP num_layers={num_layers} in {}",
        path.display()
    );
    let hdr_len = qtip_header_bytes(num_layers);
    let mut hdr_bytes = vec![0u8; hdr_len];
    hdr_bytes[..QTIP_PREFIX_BYTES].copy_from_slice(&prefix);
    read_exact_at_file(&file, QTIP_PREFIX_BYTES as u64, &mut hdr_bytes[QTIP_PREFIX_BYTES..])?;
    let hdr = QtipMoeFileHeader::from_bytes(&hdr_bytes, expected_kind, file_len)
        .with_context(|| format!("validating QTIP header {}", path.display()))?;
    Ok((file, Box::new(hdr)))
}

fn get_or_open_sidecar_pair(dir: &Path) -> Result<Arc<OpenQtipSidecarPair>> {
    let cache = QTIP_SIDECAR_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock();
    if let Some(existing) = guard.as_ref()
        && existing.dir == dir
    {
        return Ok(Arc::clone(existing));
    }
    let w13_path = qtip_w13_file_path(dir);
    let w2_path = qtip_w2_file_path(dir);
    let (w13_file, w13_hdr) = open_sidecar_file(&w13_path, QTIP_KIND_W13)?;
    let (w2_file, w2_hdr) = open_sidecar_file(&w2_path, QTIP_KIND_W2)?;
    ensure!(
        w13_hdr.lut_hyb2048 == w2_hdr.lut_hyb2048,
        "QTIP HYB-2048 LUT mismatch between W13 and W2 sidecars"
    );
    let pair = Arc::new(OpenQtipSidecarPair {
        dir: dir.to_path_buf(),
        w13_file,
        w2_file,
        w13_hdr,
        w2_hdr,
    });
    *guard = Some(Arc::clone(&pair));
    Ok(pair)
}

struct RollbackAllocs<'a> {
    gpu: &'a dyn GpuBackend,
    ptrs: Vec<DevicePtr>,
    total_bytes: usize,
    committed: bool,
}

impl<'a> RollbackAllocs<'a> {
    fn new(gpu: &'a dyn GpuBackend) -> Self {
        Self {
            gpu,
            ptrs: Vec::new(),
            total_bytes: 0,
            committed: false,
        }
    }

    fn alloc_and_stream(
        &mut self,
        file: &File,
        file_offset: u64,
        byte_len: usize,
        bounce: &mut Vec<u8>,
    ) -> Result<DevicePtr> {
        let alloc_len = byte_len.max(GPU_ALLOC_ALIGN);
        let dst = self.gpu.alloc(alloc_len)?;
        self.ptrs.push(dst);
        self.total_bytes += alloc_len;

        let cap = byte_len.min(UPLOAD_CHUNK_BYTES);
        if bounce.len() < cap {
            bounce.resize(cap, 0);
        }
        let mut copied = 0usize;
        while copied < byte_len {
            let chunk = (byte_len - copied).min(UPLOAD_CHUNK_BYTES);
            let slice = &mut bounce[..chunk];
            read_exact_at_file(file, file_offset + copied as u64, slice)?;
            self.gpu.copy_h2d(slice, dst.offset(copied))?;
            copied += chunk;
        }
        Ok(dst)
    }

    fn commit(mut self) -> usize {
        self.committed = true;
        self.total_bytes
    }
}

impl Drop for RollbackAllocs<'_> {
    fn drop(&mut self) {
        if !self.committed {
            for ptr in self.ptrs.drain(..).rev() {
                let _ = self.gpu.free(ptr);
            }
        }
    }
}

/// Streams layer `layer_idx`'s routed Hadamard-64 QTIP `W13` and `W2` slabs +
/// FP16 row scales from `dir` to GPU and initializes the shared QTIP runtime.
pub(crate) fn load_qwen4_qtip_layer(
    dir: &Path,
    layer_idx: usize,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Arc<QtipQwen4RoutedExperts>> {
    ensure!(
        config.tp_world_size <= 1,
        "QTIP TP=1 sidecar requires tp_world_size == 1, got {}",
        config.tp_world_size
    );
    let geom = QtipMoeGeometry::match_dims(
        config.num_hidden_layers,
        config.hidden_size,
        config.moe_intermediate_size,
        config.num_experts,
    )
    .context("QTIP sidecar requires Qwen4-35B-A3B geometry")?;
    ensure!(
        config.num_experts_per_tok == geom.top_k && layer_idx < geom.num_layers,
        "QTIP sidecar layer/top_k mismatch"
    );

    let pair = get_or_open_sidecar_pair(dir)?;
    ensure_qtip_runtime_ready(
        gpu,
        geom.hidden,
        geom.inter,
        geom.num_routed,
        geom.top_k,
        &pair.w13_hdr.lut_hyb2048,
    )?;

    let w13_ent = pair.w13_hdr.layers[layer_idx];
    let w2_ent = pair.w2_hdr.layers[layer_idx];
    let w13_q_bytes =
        qtip_w13_routed_q_bytes(geom.num_routed, geom.hidden, geom.inter, w13_ent.bits_x2)?;
    let w13_rs_bytes = qtip_w13_routed_rs_bytes(geom.num_routed, geom.inter)?;
    let w2_q_bytes =
        qtip_w2_routed_q_bytes(geom.num_routed, geom.hidden, geom.inter, w2_ent.bits_x2)?;
    let w2_rs_bytes = qtip_w2_routed_rs_bytes(geom.num_routed, geom.hidden)?;

    let mut allocs = RollbackAllocs::new(gpu);
    let mut bounce = Vec::new();
    let w13_q = allocs.alloc_and_stream(&pair.w13_file, w13_ent.byte_offset, w13_q_bytes, &mut bounce)?;
    let w13_rs = allocs.alloc_and_stream(
        &pair.w13_file,
        w13_ent.byte_offset + w13_q_bytes as u64,
        w13_rs_bytes,
        &mut bounce,
    )?;
    let w2_q = allocs.alloc_and_stream(&pair.w2_file, w2_ent.byte_offset, w2_q_bytes, &mut bounce)?;
    let w2_rs = allocs.alloc_and_stream(
        &pair.w2_file,
        w2_ent.byte_offset + w2_q_bytes as u64,
        w2_rs_bytes,
        &mut bounce,
    )?;

    let total_device_bytes = allocs.commit();
    if layer_idx == 0 || layer_idx + 1 == geom.num_layers {
        tracing::info!(
            "Layer {layer_idx:02}: loaded dual-resident QTIP Had-64 decode MoE ({:.2} MiB, w13={:.1}b, w2={:.1}b)",
            total_device_bytes as f64 / (1024.0 * 1024.0),
            f64::from(w13_ent.bits_x2) * 0.5,
            f64::from(w2_ent.bits_x2) * 0.5,
        );
    }

    Ok(Arc::new(QtipQwen4RoutedExperts {
        layer_idx,
        num_experts: geom.num_routed,
        hidden_size: geom.hidden,
        inter_size: geom.inter,
        w13_bits_x2: w13_ent.bits_x2,
        w2_bits_x2: w2_ent.bits_x2,
        w13_q,
        w13_rs,
        w2_q,
        w2_rs,
        total_device_bytes,
    }))
}
