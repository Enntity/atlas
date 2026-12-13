// SPDX-License-Identifier: AGPL-3.0-only

//! Prefill-only FP8 E4M3 QSA attention shadow (`ATLAS_QSA_PREFILL_FP8=1`).
//!
//! Converts a QSA layer's paged BF16 KV `[0..total)` once per prefill chunk
//! into contiguous L2-resident FP8 K + 4-token-transposed FP8 V scratch
//! (keeping the paged decode KV cache pure BF16), then serves each selective
//! slab on `qsa_prefill_attn_fp8_tp2` (`m16n8k32.e4m3.e4m3`).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

pub(super) struct QsaFp8Shadow {
    k_fp8: DevicePtr,
    v_fp8: DevicePtr,
    k_scale: DevicePtr,
    v_scale: DevicePtr,
    k_attn: KernelHandle,
    k_attn_q2: KernelHandle,
    k_attn_q6: KernelHandle,
    nkv: u32,
    n_blocks: u32,
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QSA_PREFILL_FP8").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

impl QsaFp8Shadow {
    /// Build the one-layer contiguous FP8 shadow for `[0..total)` when the flag
    /// is set and the geometry matches `(nkv >= 1, gqa = nq/nkv <= 16, hd == 256, ratio == 4)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_build(
        gpu: &dyn GpuBackend,
        k_pool: DevicePtr,
        v_pool: DevicePtr,
        block_table: DevicePtr,
        total: usize,
        block_size: u32,
        nq: u32,
        nkv: u32,
        hd: u32,
        ratio: u32,
        topk: u32,
        stream: u64,
    ) -> Result<Option<Self>> {
        if !enabled()
            || nkv == 0
            || nq == 0
            || !nq.is_multiple_of(nkv)
            || (nq / nkv) > 16
            || hd != 256
            || ratio != 4
            || topk == 0
            || topk > 512
            || total == 0
        {
            return Ok(None);
        }
        let (conv_name, attn_name) = if nkv == 1 {
            ("qsa_kv_to_fp8_contig", "qsa_prefill_attn_fp8_tp2")
        } else {
            ("qsa_kv_to_fp8_contig_nkv", "qsa_prefill_attn_fp8_nkv")
        };
        let k_conv = crate::layers::try_kernel(gpu, "qsa_attn_fp8", conv_name);
        let k_attn = crate::layers::try_kernel(gpu, "qsa_attn_fp8", attn_name);
        let k_attn_q2 = if nkv > 1 && (nq / nkv) <= 8 {
            crate::layers::try_kernel(gpu, "qsa_attn_fp8", "qsa_prefill_attn_fp8_nkv_q2")
        } else {
            KernelHandle(0)
        };
        let k_attn_q6 = if nkv > 1
            && (nq / nkv) <= 8
            && std::env::var("ATLAS_QSA_FP8_Q6").as_deref() == Ok("1")
        {
            crate::layers::try_kernel(gpu, "qsa_attn_fp8", "qsa_prefill_attn_fp8_nkv_q6")
        } else {
            KernelHandle(0)
        };
        if k_conv.0 == 0 || k_attn.0 == 0 {
            return Ok(None);
        }

        let n_blocks = total.div_ceil(4);
        let total_pad = n_blocks * 4;
        let k_bytes = (nkv as usize * total_pad * 256).next_multiple_of(256);
        let v_bytes = (nkv as usize * n_blocks * 256 * 4).next_multiple_of(256);
        let s_bytes = (nkv as usize * total_pad * 4).next_multiple_of(256);
        let need = k_bytes + v_bytes + 2 * s_bytes;
        let base = gpu.op_cache().scratch(gpu, "qsa_prefill_fp8_shadow", need)?;
        let k_fp8 = base;
        let v_fp8 = k_fp8.offset(k_bytes);
        let k_scale = v_fp8.offset(v_bytes);
        let v_scale = k_scale.offset(s_bytes);

        let mut launch = KernelLaunch::new(gpu, k_conv)
            .grid([n_blocks as u32, nkv, 1])
            .block([128, 1, 1])
            .arg_ptr(k_pool)
            .arg_ptr(v_pool)
            .arg_ptr(block_table)
            .arg_ptr(k_fp8)
            .arg_ptr(v_fp8)
            .arg_ptr(k_scale)
            .arg_ptr(v_scale)
            .arg_u32(total as u32)
            .arg_u32(block_size);
        if nkv > 1 {
            launch = launch.arg_u32(nkv).arg_u32(n_blocks as u32);
        }
        launch.launch(stream)?;

        Ok(Some(Self {
            k_fp8,
            v_fp8,
            k_scale,
            v_scale,
            k_attn,
            k_attn_q2,
            k_attn_q6,
            nkv,
            n_blocks: n_blocks as u32,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_slab(
        &self,
        gpu: &dyn GpuBackend,
        q: DevicePtr,
        lists: DevicePtr,
        attn_out: DevicePtr,
        rows: u32,
        first_pos: u32,
        topk: u32,
        nq: u32,
        inv_sqrt_d: f32,
        stream: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.k_attn_q6.0 != 0 && self.nkv > 1 && rows >= 6 && topk <= 512 && (nq / self.nkv) <= 8
        {
            return KernelLaunch::new(gpu, self.k_attn_q6)
                .grid([rows.div_ceil(6), self.nkv, 1])
                .block([192, 1, 1])
                .arg_ptr(q)
                .arg_ptr(self.k_fp8)
                .arg_ptr(self.v_fp8)
                .arg_ptr(self.k_scale)
                .arg_ptr(self.v_scale)
                .arg_ptr(lists)
                .arg_ptr(attn_out)
                .arg_u32(first_pos)
                .arg_u32(topk)
                .arg_u32(nq)
                .arg_f32(inv_sqrt_d)
                .arg_u32(self.nkv)
                .arg_u32(self.n_blocks)
                .arg_u32(rows)
                .launch(stream);
        }
        if self.k_attn_q2.0 != 0 && self.nkv > 1 && rows >= 2 && (nq / self.nkv) <= 8 {
            return KernelLaunch::new(gpu, self.k_attn_q2)
                .grid([rows.div_ceil(2), self.nkv, 1])
                .block([128, 1, 1])
                .arg_ptr(q)
                .arg_ptr(self.k_fp8)
                .arg_ptr(self.v_fp8)
                .arg_ptr(self.k_scale)
                .arg_ptr(self.v_scale)
                .arg_ptr(lists)
                .arg_ptr(attn_out)
                .arg_u32(first_pos)
                .arg_u32(topk)
                .arg_u32(nq)
                .arg_f32(inv_sqrt_d)
                .arg_u32(self.nkv)
                .arg_u32(self.n_blocks)
                .arg_u32(rows)
                .launch(stream);
        }
        let mut launch = KernelLaunch::new(gpu, self.k_attn)
            .grid([rows, self.nkv, 1])
            .block([128, 1, 1])
            .arg_ptr(q)
            .arg_ptr(self.k_fp8)
            .arg_ptr(self.v_fp8)
            .arg_ptr(self.k_scale)
            .arg_ptr(self.v_scale)
            .arg_ptr(lists)
            .arg_ptr(attn_out)
            .arg_u32(first_pos)
            .arg_u32(topk)
            .arg_u32(nq)
            .arg_f32(inv_sqrt_d);
        if self.nkv > 1 {
            launch = launch.arg_u32(self.nkv).arg_u32(self.n_blocks);
        }
        launch.launch(stream)
    }
}
