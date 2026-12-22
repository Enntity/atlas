// SPDX-License-Identifier: AGPL-3.0-only
//! Native TP1 Atlas forward pass. Bounded prompt and decode workspace.
//! All offsets are device byte offsets. No host routing in captured graphs.
use super::*;
mod gdp;
mod head;
mod lowp;
mod mtp;
mod prompt;
mod sparse;
#[cfg(test)]
pub(crate) use prompt::tile;
pub(crate) use prompt::{MQA_WINDOW, layout};
#[cfg(test)]
pub(crate) use prompt::{group, grouped};
use weights::Weights;
pub const STATE: usize = 24 * 64 * 128 * 4;
pub const CONV: usize = 16896 * 3 * 2;
pub const REC: usize = (STATE + CONV) * 32;
const Q2: &str = "lm_head_q2_exact";
const CERT: &str = "lm_head_cert_int8";
const CERT_Q4: &str = "lm_head_cert_q4";
const SLOT: usize = 8 * 40960 * 2;
pub struct Engine<'a> {
    pub gpu: &'a dyn GpuBackend,
    pub w: Weights,
    pub blocks: Vec<Block>,
    pub base: P,
    offsets: [usize; 26],
    pub width: usize,
    pub capacity: usize,
    pub banks: usize,
    pub parallel: u32,
    pub mtp_step: u32,
    pub accelerated: bool,
    pub count_routes: bool,
    pub visible: u32,
    pub pool: Option<pages::Pool>,
    pub kv: P,
    pub recurrent: P,
    pub saved: P,
    pub k_snap: P,
    pub hist_toks: P,
    pub hist_lens: P,
    pub cap: u32,
    pub scores: P,
    pub codes: P,
    pub scales: P,
    pub cert_q: P,
    pub cert_scale: P,
    pub cert_err: P,
    pub cert_q4: bool,
    pub cert_i8_q: P,
    pub cert_i8_scale: P,
    pub cert_i8_err: P,
    pub nv_scratch: P,
    pub segs_dev: P,
    pub sample_params: P,
    pub seg_count: u32,
    pub seg_max_len: u32,
    pub seg_meta: Vec<[usize; 4]>,
    pub dflash2: Option<dflash2::DFlash2>,
    pub capture_taps: bool,
    pub capture_tap_off: u32,
    pub capture_tap_cnt: u32,
    pub capture_tap_spans: Vec<(u32, u32, u32)>,
    pub tree_mode: bool,
    pub tree_kv_off: u32,
    pub tree_meta: P,
    pub tree_kv: P,
    pub win_path: P,
    pub mtp_tree_buf: P,
}
impl Engine<'_> {
    pub(super) fn wide(&self, m: u32) -> bool {
        self.parallel == 0 && m > 8 && (!self.accelerated || m > 64)
    }
    pub(super) fn tile(&self, left: usize) -> usize {
        if self.accelerated && self.width >= 64 && (65..128).contains(&left) {
            left
        } else if self.accelerated && self.width >= 32 && (32..=64).contains(&left) {
            32
        } else {
            prompt::tile(left, self.width)
        }
    }
    pub fn slot(&self, i: usize) -> P {
        self.base.offset(self.offsets[i])
    }
    pub fn token(&self) -> P {
        self.slot(0)
    }
    pub fn pos(&self) -> P {
        self.slot(0).offset(MAX_PROMPT_TILE * 4)
    }
    pub fn new<'a>(
        gpu: &'a dyn GpuBackend,
        mut w: Weights,
        blocks: Vec<Block>,
        model_dir: &Path,
        cap: u32,
        screen: bool,
        draft: bool,
        [width, capacity]: [usize; 2],
    ) -> Result<Engine<'a>> {
        let dynamic = std::env::var_os("NANO_KV_POOL").is_some();
        let banks = if dynamic {
            let n = std::env::var("NANO_SESSION_SLOTS")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(capacity);
            ensure!(
                (capacity..=64).contains(&n),
                "invalid resident session count"
            );
            n
        } else {
            capacity
        };
        let pool = if dynamic {
            ensure!(draft, "dynamic KV requires MTP");
            Some(pages::Pool::new(cap as usize, banks)?)
        } else {
            None
        };
        let accelerated =
            !w.nv4.is_empty() || screen || draft || width > 8 || capacity > 1 || dynamic;
        if accelerated {
            w.transpose_w2_inplace(gpu, &blocks, draft)?;
            w.build_sparse_bf16_w2(gpu, &blocks)?;
        }
        let has_df2_env = std::env::var("NANO_DFLASH2")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        // Use 0-ULP certified LM head in Spark mode too (unless NANO_CERT_HEAD=0).
        // Default greedy verification to block-64 affine Q4 (433 MiB, -1.36 ms/rd faster across
        // C1/C2/C4/C8) and also build a companion INT8 sidecar (805 MiB) for sampled verification
        // (0.0% overflow at T=1.0, min_p=0.005). Explicit NANO_CERT_Q4=0|1 always overrides.
        let cert_mode = screen
            && (w.nv4.is_empty() || std::env::var("NANO_CERT_HEAD").as_deref() != Ok("0"));
        let cert_q4 = cert_mode && std::env::var("NANO_CERT_Q4").as_deref() != Ok("0");
        let cert_dual = cert_mode
            && cert_q4
            && std::env::var("NANO_CERT_DUAL").as_deref() != Ok("0")
            && (has_df2_env || capacity > 1);
        let cap = if dynamic {
            pages::rounded(cap as usize) as u32
        } else {
            cap
        };
        let kv = if let Some(p) = &pool {
            p.base
        } else {
            gpu.alloc(capacity * (8 + usize::from(draft)) * cap as usize * 640 * 2)?
        };
        let recurrent = gpu.alloc(banks * REC)?;
        let score_count = (width * cap as usize)
            .min(32 << 20)
            .max(capacity.clamp(4, 16) * 2 * cap as usize);
        let scores = gpu.alloc(score_count * 4)?;
        let (offsets, bytes) = prompt::layout(width, !w.nv4.is_empty(), cert_mode);
        let base = gpu.alloc(bytes)?;
        let nv_scratch = if !w.nv4.is_empty() {
            gpu.alloc(48 << 20)?
        } else {
            P::NULL
        };
        let segs_dev = gpu.alloc(64 * 20)?;
        let sample_params = gpu.alloc(64 * 16)?;
        spark_runtime::cublaslt::prewarm(gpu.default_stream());
        if width > 8 {
            let ref_m = (width as u32).min(8192);
            let stream = gpu.default_stream();
            let mut mx_shapes = std::collections::BTreeSet::new();
            for key in w.fp8.keys() {
                if let Some(&(n, k)) = w.shapes.get(key) {
                    mx_shapes.insert((n as u32, k as u32));
                }
            }
            for (n, k) in mx_shapes {
                let _ = spark_runtime::cublaslt::fp8_gemm_mx_pinned_prepare(n, k, ref_m, stream);
            }
            let mut nv_shapes = std::collections::BTreeSet::new();
            for key in w.nv4.keys() {
                if let Some(&(n, k)) = w.shapes.get(key) {
                    nv_shapes.insert((n as u32, k as u32));
                }
            }
            for (n, k) in nv_shapes {
                let _ = spark_runtime::cublaslt::nvfp4_gemm_pinned_prepare(n, k, ref_m, stream);
            }
        }
        let [codes, scales, cert_q, cert_scale, cert_err, cert_i8_q, cert_i8_scale, cert_i8_err] =
            head::init_sidecars(
                gpu,
                w.at("output.weight"),
                screen,
                draft,
                cert_mode,
                cert_q4,
                cert_dual,
            )?;
        let dflash2 = match std::env::var("NANO_DFLASH2") {
            Ok(dir) if !dir.trim().is_empty() => Some(dflash2::DFlash2::load(
                gpu,
                Path::new(dir.trim()),
                model_dir,
                w.at("output.weight"),
                banks,
            )?),
            _ => None,
        };
        let (tree_meta, tree_kv, win_path, mtp_tree_buf) = if draft || dflash2.is_some() {
            (
                gpu.alloc(2048)?,
                gpu.alloc(9 * 16 * 640 * 2)?,
                gpu.alloc(128)?,
                gpu.alloc(4096)?,
            )
        } else {
            (P::NULL, P::NULL, P::NULL, P::NULL)
        };
        let snap_slots = if capacity > 1 || dflash2.is_some() {
            32
        } else if draft {
            16
        } else {
            8
        };
        let k_snap = if draft {
            gpu.alloc(snap_slots * REC)?
        } else {
            P::NULL
        };
        let hist_toks = if draft {
            gpu.alloc(banks * 4096 * 4)?
        } else {
            P::NULL
        };
        let hist_lens = if draft {
            let p = gpu.alloc(banks * 4)?;
            gpu.memset_async(p, 0, banks * 4, gpu.default_stream())?;
            p
        } else {
            P::NULL
        };
        Ok(Engine {
            gpu,
            w,
            blocks,
            cap,
            kv,
            recurrent,
            saved: if draft {
                gpu.alloc(banks * REC)?
            } else {
                P::NULL
            },
            k_snap,
            hist_toks,
            hist_lens,
            scores,
            base,
            offsets,
            width,
            capacity,
            banks,
            parallel: 0,
            mtp_step: 1,
            accelerated,
            count_routes: draft && std::env::var("NANO_PROFILE_ROUTES").as_deref() == Ok("1"),
            visible: cap,
            pool,
            codes,
            scales,
            cert_q,
            cert_scale,
            cert_err,
            cert_q4,
            cert_i8_q,
            cert_i8_scale,
            cert_i8_err,
            nv_scratch,
            segs_dev,
            sample_params,
            seg_count: 0,
            seg_max_len: 0,
            seg_meta: Vec::new(),
            dflash2,
            capture_taps: false,
            capture_tap_off: 0,
            capture_tap_cnt: 0,
            capture_tap_spans: Vec::new(),
            tree_mode: false,
            tree_kv_off: 0,
            tree_meta,
            tree_kv,
            win_path,
            mtp_tree_buf,
        })
    }
    fn op(
        &self,
        name: &'static str,
        x: u32,
        y: u32,
        z: u32,
        n: u32,
        ptrs: &[P],
        args: &[u32],
    ) -> Result<()> {
        profile::mark(name)?;
        launch(self.gpu, "nano", name, [x, y, z], n, ptrs, args)
    }
    fn routed(&self, f: &str, m: u32) -> Result<()> {
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(&format!("{f}.{k}"));
        profile::mark("router_proj")?;
        if self.wide(m) {
            spark_runtime::cublaslt::bf16_gemm_act_weight_t_f32out(
                t(3).0,
                w("gate.weight").0,
                t(5).0,
                m,
                512,
                3072,
                self.gpu.default_stream(),
            )?;
        } else if self.accelerated && m > 1 {
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                let kname = if rows <= 8 {
                    "nano_router_tc8"
                } else if rows <= 16 {
                    "nano_router_tc16"
                } else {
                    "nano_router_tc32"
                };
                self.op(
                    kname,
                    32,
                    1,
                    1,
                    256,
                    &[
                        t(3).offset(base * 6144),
                        w("gate.weight"),
                        t(5).offset(base * 2048),
                    ],
                    &[rows, 512, 3072],
                )?;
            }
        } else {
            for r in 0..m as usize {
                launch(
                    self.gpu,
                    "gemv",
                    "dense_gemv_bf16_fp32out",
                    [128, 1, 1],
                    256,
                    &[
                        t(3).offset(r * 6144),
                        w("gate.weight"),
                        t(5).offset(r * 2048),
                    ],
                    &[512, 3072],
                )?;
            }
        }
        self.op(
            "nano_route",
            m,
            1,
            1,
            512,
            &[t(5), w("router_biases"), t(6), t(7)],
            &[],
        )?;
        self.proj(
            &format!("{f}.routed_expert_down_proj.weight"),
            t(3),
            t(8),
            m,
            768,
            3072,
        )?;
        self.expert_pair(f, m)?;
        self.op(
            "nano_combine",
            m,
            1,
            1,
            256,
            &[t(10), t(7), w("routed_expert_norm.weight"), t(11)],
            &[],
        )?;
        self.proj(
            &format!("{f}.routed_expert_up_proj.weight"),
            t(11),
            t(18),
            m,
            3072,
            768,
        )
    }
    fn probe(&self, label: &str, buf: P, len: usize) -> Result<()> {
        if !self.gpu.debug_sync_kernels() {
            return Ok(());
        }
        let mut bytes = vec![0u8; len * 2];
        self.gpu.copy_d2h(buf, &mut bytes)?;
        let mut peak = 0f32;
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let v = half::bf16::from_le_bytes(pair.try_into()?).to_f32();
            ensure!(v.is_finite(), "{label} nonfinite at {i} of {len}");
            peak = peak.max(v.abs());
        }
        eprintln!("probe {label} peak={peak}");
        Ok(())
    }
    pub fn trunk(&self, m: u32, indexed: bool) -> Result<()> {
        self.trunk_impl(m, indexed, None)
    }
    pub fn trunk_impl(
        &self,
        m: u32,
        indexed: bool,
        image: Option<(vision::Placement, usize)>,
    ) -> Result<()> {
        ensure!((1..=self.width as u32).contains(&m), "unsupported tile");
        let t = |i| self.slot(i);
        let w = |k: &str| self.w.at(k);
        self.op(
            "nano_embed",
            m,
            1,
            1,
            256,
            &[w("tok_embeddings.weight"), self.token(), t(1)],
            &[],
        )?;
        if let Some((p, pos)) = image {
            p.insert(self.gpu, pos, m, t(1))?;
        }
        // On wide slabs defer each write until the next reader. Its
        // result and optional shortcut stay live in slots 4 and 18.
        let mut pending = None;
        let transition = |writer: Option<[P; 3]>, inputs: [P; 6]| {
            let [read, norm, out, r2, w2, o2] = inputs;
            if let Some([extra, wr, keep]) = writer {
                self.op(
                    "nano_transition",
                    m,
                    1,
                    1,
                    256,
                    &[t(1), t(4), extra, wr, keep, read, norm, out, r2, w2, o2],
                    &[],
                )
            } else {
                self.op(
                    "nano_read",
                    m,
                    1 + u32::from(!r2.is_null()),
                    1,
                    256,
                    &[t(1), read, norm, out, r2, w2, o2],
                    &[],
                )
            }
        };
        let (mut g, mut s) = (0, 0);
        let mut layer = 0;
        for (bi, b) in self.blocks.iter().enumerate() {
            let a = format!("layers.{}", b.idx);
            let f = format!("layers.{}", b.ffn_key());
            let moe = b.ffn == Some(b'E');
            let read = |previous, base: &str, kind: &str, shortcut: bool| {
                let (r2, w2) = if shortcut {
                    (
                        w(&format!("{f}.shortcut_moe_reader.read_logit")),
                        w(&format!("{f}.shortcut_moe_pre_norm.weight")),
                    )
                } else {
                    (P::NULL, P::NULL)
                };
                transition(
                    previous,
                    [
                        w(&format!("{base}.{kind}_connection.reader.read_logit")),
                        w(&format!("{base}.{kind}_norm.weight")),
                        t(2),
                        r2,
                        w2,
                        t(3),
                    ],
                )
            };
            let write = |base: &str, kind: &str, extra: P| -> Result<Option<[P; 3]>> {
                let p = format!("{base}.{kind}_connection.writer");
                let wr = w(&format!("{p}.write_logit"));
                let keep = w(&format!("{p}.discount.retention_logit"));
                if self.wide(m) || self.accelerated {
                    Ok(Some([extra, wr, keep]))
                } else {
                    self.op(
                        "nano_write",
                        12 * m,
                        1,
                        1,
                        256,
                        &[t(1), t(4), extra, wr, keep],
                        &[],
                    )?;
                    Ok(None)
                }
            };
            read(pending, &a, "attention", moe)?;
            let key = format!("{a}.attention");
            self.probe(&format!("{key}.input"), t(2), m as usize * 3072)?;
            if b.sparse {
                self.sparse(&key, m, s, indexed)?;
                s += 1;
            } else {
                self.gdp(&key, m, g)?;
                g += 1;
            }
            self.probe(&key, t(4), m as usize * 3072)?;
            pending = write(&a, "attention", P::NULL)?;
            if b.ffn.is_some() {
                read(pending, &f, "ffn", false)?;
                let (path, n) = if moe {
                    self.routed(&f, m)?;
                    // Optional diagnostic only. The Lt scratch is unused by
                    // the pair graph. Keep the IDs in original slot order.
                    if m == 2 && self.count_routes {
                        self.gpu.copy_d2d_async(
                            t(6),
                            t(16).offset(layer * 80),
                            80,
                            self.gpu.default_stream(),
                        )?;
                        layer += 1;
                    }
                    self.probe(&format!("{f}.routed"), t(18), m as usize * 3072)?;
                    ("shared_experts", 4096)
                } else {
                    ("ffn.ffn", 12288)
                };
                self.proj(&format!("{f}.{path}.w1.weight"), t(2), t(5), m, n, 3072)?;
                let w2_key = format!("{f}.{path}.w2.weight");
                if self.wide(m)
                    && self.w.nv4.contains_key(&w2_key)
                    && (self.w.w4a4_2term >= 1 || self.w.w4a4_ffn >= 2)
                {
                    profile::mark("nvfp4_proj")?;
                    let s2 = self.w.nv4_scale.get(&w2_key).copied().unwrap_or(1. / 256.);
                    let two_term = self.w.w4a4_2term == 1 || self.w.w4a4_2term == 2;
                    self.nv_relu_w2(
                        [t(5), self.w.at(&w2_key), self.w.nv4[&w2_key], t(4)],
                        s2,
                        [m, 3072, n],
                        two_term,
                    )?;
                } else if self.wide(m)
                    && (self.w.fp8.contains_key(&w2_key) || self.w.nv4.contains_key(&w2_key))
                {
                    profile::mark("mx_proj")?;
                    self.relu_quant_lt(t(5), m, n)?;
                    let wt = if let Some(&sf) = self.w.nv4.get(&w2_key) {
                        let s2 = self.w.nv4_scale.get(&w2_key).copied().unwrap_or(1. / 256.);
                        self.nv_to_mxfp8(self.w.at(&w2_key), sf, s2, 3072, n)?
                    } else {
                        self.w.fp8[&w2_key]
                    };
                    self.mx_product(wt, t(4), [m, 3072, n])?;
                } else {
                    self.op("nano_relu", m * n / 256, 1, 1, 256, &[t(5)], &[])?;
                    self.proj(&w2_key, t(5), t(4), m, 3072, n)?;
                }
                self.probe(&format!("{f}.ffn"), t(4), m as usize * 3072)?;
                pending = write(&f, "ffn", if moe { t(18) } else { P::NULL })?;
            }
            if self.capture_taps
                && (self.capture_tap_cnt > 0 || !self.capture_tap_spans.is_empty())
                && let Some(df2) = &self.dflash2
                && let Some(tap_idx) = dflash2::DF2_TAPS.iter().position(|&id| id == bi)
            {
                if let Some([extra, wr, keep]) = pending.take() {
                    self.op(
                        "nano_write",
                        12 * m,
                        1,
                        1,
                        256,
                        &[t(1), t(4), extra, wr, keep],
                        &[],
                    )?;
                }
                let (read_logit, norm_w) = if matches!(df2.tap_mode, 3 | 5 | 6)
                    && bi + 1 < self.blocks.len()
                {
                    let na = format!("layers.{}", self.blocks[bi + 1].idx);
                    (
                        w(&format!("{na}.attention_connection.reader.read_logit")),
                        w(&format!("{na}.attention_norm.weight")),
                    )
                } else {
                    (w("wide_residual_readout.read_logit"), w("norm.weight"))
                };
                if !self.capture_tap_spans.is_empty() {
                    let tap_row_bytes = 5 * 3072 * 2;
                    for &(src_off, dst_off, cnt) in &self.capture_tap_spans {
                        if cnt == 0 {
                            continue;
                        }
                        launch(
                            self.gpu,
                            "dflash2_nano",
                            "df2_tap_readout",
                            [cnt, 1, 1],
                            256,
                            &[
                                t(1),
                                read_logit,
                                norm_w,
                                df2.tap_buf.offset(dst_off as usize * tap_row_bytes),
                            ],
                            &[tap_idx as u32, df2.tap_mode, src_off],
                        )?;
                    }
                } else {
                    launch(
                        self.gpu,
                        "dflash2_nano",
                        "df2_tap_readout",
                        [self.capture_tap_cnt, 1, 1],
                        256,
                        &[t(1), read_logit, norm_w, df2.tap_buf],
                        &[tap_idx as u32, df2.tap_mode, self.capture_tap_off],
                    )?;
                }
            }
        }
        transition(
            pending,
            [
                w("wide_residual_readout.read_logit"),
                w("norm.weight"),
                t(2),
                P::NULL,
                P::NULL,
                P::NULL,
            ],
        )
    }
}
