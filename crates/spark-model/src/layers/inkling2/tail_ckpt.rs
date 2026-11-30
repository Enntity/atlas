// SPDX-License-Identifier: AGPL-3.0-only

//! Thread-local in-pass tail-checkpoint arm for Inkling 2 Mini.
//!
//! Inkling 2's only per-sequence state besides KV is its 4 finite-impulse-response
//! short convolutions (`k = 4` -> last 3 inputs). During a full prefill chunk that
//! spans `tail_cut`, each visit captures those 3 rows at `cap_local` directly into a
//! reusable device staging buffer (`48 * 79,872 B = 3.66 MiB`), eliminating the
//! separate ~100 ms tail-split forward pass while keeping prefix-cache checkpoints
//! bit-identical.

use std::cell::Cell;
use std::sync::OnceLock;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

thread_local! {
    /// `(cap_local, stage_base, stage_ptrs, num_visits, bytes_per_visit)`.
    static ARMED: Cell<Option<(usize, u64, u64, usize, usize)>> = const { Cell::new(None) };
    /// Cached `(stage_base, stage_ptrs, num_visits, bytes_per_visit)` across chunks.
    static STAGE: Cell<(u64, u64, usize, usize)> = const { Cell::new((0, 0, 0, 0)) };
}

/// Default on (`ATLAS_NO_INKLING2_INPASS_CKPT=1` opts out back to tail-split).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ATLAS_NO_INKLING2_INPASS_CKPT")
            .ok()
            .as_deref()
            != Some("1")
    })
}

/// Arm in-pass tail capture for `num_visits` visits at local row `cap_local`.
pub(crate) fn arm(
    gpu: &dyn GpuBackend,
    num_visits: usize,
    bytes_per_visit: usize,
    cap_local: usize,
    stream: u64,
) -> Result<DevicePtr> {
    let (mut base, mut ptrs, old_v, old_b) = STAGE.with(Cell::get);
    if base == 0 || old_v != num_visits || old_b != bytes_per_visit {
        if base != 0 {
            gpu.synchronize(stream)?;
            gpu.free(DevicePtr(base))?;
            gpu.free(DevicePtr(ptrs))?;
        }
        let stage = gpu.alloc(num_visits * bytes_per_visit)?;
        let table = gpu.alloc(num_visits * 8)?;
        let mut host = Vec::with_capacity(num_visits * 8);
        for i in 0..num_visits {
            let p = stage.0 + (i * bytes_per_visit) as u64;
            host.extend_from_slice(&p.to_le_bytes());
        }
        gpu.copy_h2d(&host, table)?;
        base = stage.0;
        ptrs = table.0;
        STAGE.with(|s| s.set((base, ptrs, num_visits, bytes_per_visit)));
    }
    ARMED.with(|a| a.set(Some((cap_local, base, ptrs, num_visits, bytes_per_visit))));
    Ok(DevicePtr(base))
}

/// Active capture `(cap_local, single_seq_state_ptr_table)` for `visit_idx`, if armed.
pub(crate) fn active(visit_idx: usize) -> Option<(usize, DevicePtr)> {
    let (cap, _, ptrs, num_visits, _) = ARMED.with(Cell::get)?;
    (visit_idx < num_visits).then(|| (cap, DevicePtr(ptrs + (visit_idx * 8) as u64)))
}

/// Disarm and return `(stage_base, num_visits, bytes_per_visit)` if armed.
pub(crate) fn disarm() -> Option<(DevicePtr, usize, usize)> {
    let (_, base, _, num_visits, bytes_per_visit) = ARMED.with(|a| a.replace(None))?;
    Some((DevicePtr(base), num_visits, bytes_per_visit))
}
