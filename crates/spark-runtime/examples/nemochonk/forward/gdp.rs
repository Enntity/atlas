// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
impl Engine<'_> {
    pub(super) fn gdp(&self, a: &str, m: u32, idx: usize) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{a}.{k}"));
        let state = self.recurrent.offset(idx * (STATE + CONV));
        let saved = if (m == 2 || self.parallel != 0 || self.seg_count > 0) && !self.saved.is_null()
        {
            self.saved.offset(idx * (STATE + CONV))
        } else {
            P::NULL
        };
        let mut hist = state.offset(STATE);
        let fused_gate = self.qkv(a, m, [3072, 9216, 4608])?;
        for (c, n, i) in [("q", 3072, 5), ("k", 9216, 6), ("v", 4608, 7)] {
            if self.seg_count > 0 {
                let tmp = t(13).offset(
                    match i {
                        5 => 0,
                        6 => 3072,
                        _ => 12288,
                    } * m as usize
                        * 2,
                );
                let hist_saved = if saved.is_null() {
                    P::NULL
                } else {
                    saved.offset((hist.0 - state.0) as usize)
                };
                self.op(
                    "nano_conv_varlen",
                    n / 256,
                    self.seg_max_len.div_ceil(32),
                    self.seg_count,
                    256,
                    &[
                        t(i),
                        w(&format!("{c}_conv1d.weight")),
                        hist,
                        hist_saved,
                        tmp,
                        self.segs_dev,
                    ],
                    &[n],
                )?;
                self.op(
                    "nano_conv_hist_varlen",
                    n / 256,
                    self.seg_count,
                    1,
                    256,
                    &[t(i), hist, hist_saved, self.segs_dev],
                    &[n],
                )?;
            } else if self.wide(m) {
                let tmp = t(13).offset(
                    match i {
                        5 => 0,
                        6 => 3072,
                        _ => 12288,
                    } * m as usize
                        * 2,
                );
                self.op(
                    "nano_conv_rows",
                    n / 256,
                    m.div_ceil(32),
                    1,
                    256,
                    &[t(i), w(&format!("{c}_conv1d.weight")), hist, tmp],
                    &[n, m],
                )?;
                self.gpu.copy_d2d_async(
                    t(i).offset((m as usize - 3) * n as usize * 2),
                    hist,
                    n as usize * 6,
                    self.gpu.default_stream(),
                )?;
            } else if self.tree_mode {
                let off = (hist.0 - state.0) as usize;
                self.op(
                    "nano_conv_tree",
                    n / 256,
                    1,
                    1,
                    256,
                    &[
                        t(i),
                        w(&format!("{c}_conv1d.weight")),
                        hist,
                        saved.offset(off),
                        self.k_snap.offset(idx * (STATE + CONV) + off),
                        self.pos(),
                        self.tree_meta,
                    ],
                    &[n],
                )?;
            } else if self.parallel != 0 && self.mtp_step > 2 {
                let off = (hist.0 - state.0) as usize;
                self.op(
                    "nano_conv_lanes_k",
                    n / 256,
                    self.parallel,
                    1,
                    256,
                    &[
                        t(i),
                        w(&format!("{c}_conv1d.weight")),
                        hist,
                        saved.offset(off),
                        self.k_snap.offset(idx * (STATE + CONV) + off),
                        self.pos(),
                    ],
                    &[n],
                )?;
            } else if self.parallel != 0 {
                self.op(
                    "nano_conv_lanes",
                    n / 256,
                    self.parallel,
                    1,
                    256,
                    &[
                        t(i),
                        w(&format!("{c}_conv1d.weight")),
                        hist,
                        saved.offset((hist.0 - state.0) as usize),
                        self.pos(),
                    ],
                    &[n],
                )?;
            } else {
                self.op(
                    "nano_conv",
                    n / 256,
                    1,
                    1,
                    256,
                    &[
                        t(i),
                        w(&format!("{c}_conv1d.weight")),
                        hist,
                        if saved.is_null() {
                            saved
                        } else {
                            saved.offset((hist.0 - state.0) as usize)
                        },
                    ],
                    &[n, m],
                )?;
            }
            hist = hist.offset(n as usize * 6);
        }
        if !self.wide(m) && self.accelerated {
            profile::mark("bf16_proj")?;
            KernelLaunch::new(self.gpu, self.gpu.kernel("nano", "nano_bf16_small_n_pair")?)
                .grid([72 + 24, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(t(2))
                .arg_u32(m)
                .arg_u32(3072)
                .arg_ptr(w("w_beta.weight"))
                .arg_ptr(t(8))
                .arg_u32(72)
                .arg_ptr(w("w_decay.weight"))
                .arg_ptr(t(9))
                .arg_u32(24)
                .launch(self.gpu.default_stream())?;
            if !fused_gate {
                self.proj(&format!("{a}.wo_gate.weight"), t(2), t(10), m, 1536, 3072)?;
            }
        } else {
            for (k, n, i) in [("w_beta", 72, 8), ("w_decay", 24, 9), ("wo_gate", 1536, 10)] {
                if i == 10 && fused_gate {
                    continue;
                }
                self.proj(&format!("{a}.{k}.weight"), t(2), t(i), m, n, 3072)?;
            }
        }
        if self.seg_count > 0 || (self.wide(m) && self.accelerated) {
            let q = t(13);
            let k = q.offset(m as usize * 3072 * 2);
            let v = k.offset(m as usize * 9216 * 2);
            let batch = if self.seg_count > 0 {
                self.seg_count
            } else {
                1
            };
            let segs = if self.seg_count > 0 {
                self.segs_dev
            } else {
                P::NULL
            };
            self.op(
                "nano_gdp_chunk_tc",
                4,
                24,
                batch,
                256,
                &[
                    q,
                    k,
                    v,
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    saved,
                    t(11),
                    segs,
                ],
                &[m],
            )?;
        } else if self.wide(m) {
            let q = t(13);
            let k = q.offset(m as usize * 3072 * 2);
            let v = k.offset(m as usize * 9216 * 2);
            let data = t(7);
            self.op(
                "nano_factors",
                24,
                m,
                1,
                128,
                &[
                    q,
                    k,
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    data,
                    t(5),
                    t(6),
                ],
                &[],
            )?;
            self.op(
                "nano_recur",
                24,
                8,
                1,
                256,
                &[t(5), t(6), v, data, state, t(11)],
                &[m],
            )?;
        } else if self.tree_mode {
            self.op(
                "nano_gdp_tree",
                24,
                8,
                1,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.k_snap.offset(idx * (STATE + CONV)),
                    self.pos(),
                    self.tree_meta,
                ],
                &[],
            )?;
        } else if self.parallel != 0 && self.mtp_step > 2 {
            self.op(
                "nano_gdp_lanes_k",
                24,
                8,
                self.parallel,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.k_snap.offset(idx * (STATE + CONV)),
                    self.pos(),
                ],
                &[],
            )?;
        } else if self.parallel != 0 {
            self.op(
                "nano_gdp_lanes",
                24,
                8,
                self.parallel,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                    self.pos(),
                ],
                &[],
            )?;
        } else {
            self.op(
                "nano_gdp",
                24,
                8,
                1,
                256,
                &[
                    t(5),
                    t(6),
                    t(7),
                    t(8),
                    t(9),
                    w("decay.A_log"),
                    w("decay.dt_bias"),
                    state,
                    t(11),
                    saved,
                ],
                &[m],
            )?;
        }
        self.op(
            "nano_gate",
            24 * m,
            1,
            1,
            64,
            &[t(11), t(10), w("o_norm.weight"), t(12)],
            &[],
        )?;
        self.proj(&format!("{a}.wo.weight"), t(12), t(4), m, 3072, 1536)
    }
}
