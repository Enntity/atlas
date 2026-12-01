// SPDX-License-Identifier: AGPL-3.0-only

//! Scoped activation-quantization reuse across sibling dense prefill GEMMs
//! (e.g. Q, K, and V in attention prefill) sharing one unmodified BF16 input.

use std::cell::Cell;

use spark_runtime::gpu::DevicePtr;

use super::{DenseBf16mma, LowpArgs};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QuantReuseState {
    input: u64,
    m: u32,
    k: u32,
    stream: u64,
    populated: Option<(bool, u64, u64, u64)>,
}

thread_local! {
    static QUANT_REUSE: Cell<Option<QuantReuseState>> = const { Cell::new(None) };
}

/// RAII guard clearing the thread-local reuse state on drop.
pub struct QuantReuseGuard;

impl Drop for QuantReuseGuard {
    fn drop(&mut self) {
        QUANT_REUSE.with(|c| c.set(None));
    }
}

impl DenseBf16mma {
    /// Arm quantization reuse for sibling projections reading `input[m, k]` on
    /// `stream`. The first low-precision projection populates `(codes, scales)`;
    /// subsequent siblings with matching `(input, m, k, stream, nvfp4, codes, scales)`
    /// skip the redundant `dl_quant_*` launch.
    pub fn begin_quant_reuse(input: DevicePtr, m: u32, k: u32, stream: u64) -> QuantReuseGuard {
        QUANT_REUSE.with(|c| {
            c.set(Some(QuantReuseState {
                input: input.0,
                m,
                k,
                stream,
                populated: None,
            }));
        });
        QuantReuseGuard
    }
}

pub(super) fn lookup_reused_quant(
    nvfp4: bool,
    input: DevicePtr,
    lowp: &LowpArgs,
    [m, k]: [u32; 2],
    stream: u64,
) -> Option<DevicePtr> {
    QUANT_REUSE.with(|c| {
        let s = c.get()?;
        let (p_nvfp4, p_codes, p_scales, p_tok) = s.populated?;
        (s.input == input.0
            && s.m == m
            && s.k == k
            && s.stream == stream
            && p_nvfp4 == nvfp4
            && p_codes == lowp.codes.0
            && p_scales == lowp.scales.0)
            .then_some(DevicePtr(p_tok))
    })
}

pub(super) fn record_reused_quant(
    nvfp4: bool,
    input: DevicePtr,
    lowp: &LowpArgs,
    [m, k]: [u32; 2],
    stream: u64,
    token_scales: DevicePtr,
) {
    QUANT_REUSE.with(|c| {
        if let Some(mut s) = c.get()
            && s.input == input.0
            && s.m == m
            && s.k == k
            && s.stream == stream
        {
            s.populated = Some((nvfp4, lowp.codes.0, lowp.scales.0, token_scales.0));
            c.set(Some(s));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_reuse_matches_identical_siblings_and_clears_on_drop() {
        let lowp = LowpArgs {
            group: 4,
            codes: DevicePtr(0x1000),
            scales: DevicePtr(0x2000),
        };
        let input = DevicePtr(0x3000);
        let tok = DevicePtr(0x2010);
        {
            let _guard = DenseBf16mma::begin_quant_reuse(input, 1024, 5120, 7);
            assert_eq!(
                lookup_reused_quant(false, input, &lowp, [1024, 5120], 7),
                None
            );
            record_reused_quant(false, input, &lowp, [1024, 5120], 7, tok);
            assert_eq!(
                lookup_reused_quant(false, input, &lowp, [1024, 5120], 7),
                Some(tok)
            );
            // Different input ptr (e.g. value residual) or format misses cleanly.
            assert_eq!(
                lookup_reused_quant(false, DevicePtr(0x4000), &lowp, [1024, 5120], 7),
                None
            );
            assert_eq!(
                lookup_reused_quant(true, input, &lowp, [1024, 5120], 7),
                None
            );
        }
        assert_eq!(
            lookup_reused_quant(false, input, &lowp, [1024, 5120], 7),
            None
        );
    }
}
