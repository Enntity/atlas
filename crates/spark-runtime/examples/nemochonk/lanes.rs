// SPDX-License-Identifier: AGPL-3.0-only
//! Shared verification for static and continuously admitted requests. Prefill in reverse
//! order using the original graphs. Retire finished slots without moving
//! caches or executing dummy rows. One CUDA graph per live width and regime.
use super::*;
use suffix::SuffixCache;

pub(super) fn emit(lane: usize, chunk: &[u32]) {
    println!("{}", json!({"lane":lane,"chunk":chunk}));
}

const DRAFT_OFF_BYTES: usize = 128 * 4;
const OUT_OFF_BYTES: usize = 256 * 4;
const HIST_CAP: usize = 4096;

fn mtp_k_limit() -> usize {
    std::env::var("NANO_MTP_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(7, |k| k.min(7))
}

fn mtp_adaptive() -> bool {
    match std::env::var("NANO_MTP_ADAPT").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => std::env::var_os("NANO_MTP_K").is_none(),
    }
}

fn suffix_enabled() -> bool {
    std::env::var("NANO_SUFFIX").as_deref() == Ok("1")
}

fn hybrid_enabled() -> bool {
    suffix_enabled() && std::env::var("NANO_MTP_HYBRID").as_deref() == Ok("1")
}

fn mtp_batch_k(n: usize, strict: bool) -> usize {
    if n == 2 {
        std::env::var("NANO_MTP_C2_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 3)
    } else if n <= 4 {
        std::env::var("NANO_MTP_C4_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    } else if n <= 8 {
        std::env::var("NANO_MTP_C8_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if strict { 2 } else { 1 })
            .clamp(1, 3)
    } else {
        1
    }
}

impl Engine<'_> {
    fn verify_lanes_commit_and_prime(&self, n: u32, k: u32) -> Result<()> {
        let g = self.gpu;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_pick_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k],
        )?;
        stage(
            "nano_lanes_commit_snap",
            256,
            n,
            256,
            &[
                self.recurrent,
                self.saved,
                self.k_snap,
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        stage(
            "nano_lanes_hidden_k",
            n,
            1,
            256,
            &[
                self.slot(2),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[k],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            (n * k) as usize * 6144,
            g.default_stream(),
        )?;
        self.prime(n * k)
    }

    fn verify_lanes_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        for step_idx in 0..k {
            let dv = if step_idx == 0 { 196608 } else { 65536 };
            self.draft_step(indexed, dv)?;
            if step_idx + 1 < k {
                stage(
                    "nano_lanes_draft_next",
                    1,
                    1,
                    32,
                    &[self.token(), self.pos()],
                    &[n, step_idx],
                )?;
            }
        }
        stage(
            "nano_lanes_pack_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, k)
    }

    /// Tier-0 zero-draft suffix bypass: skips all MTP draft passes, primes position `pos-1`
    /// in MTP KV so contiguity is preserved, then target-verifies `k` host-proposed suffix tokens.
    fn verify_lanes_suffix_k(&self, indexed: bool, k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(n)?;
        stage(
            "nano_lanes_pack_suffix_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, k, 0],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, k)
    }

    /// Tier-1 hybrid MTP + in-graph GPU suffix tail extension: runs `draft_k` (2 or 3) MTP
    /// steps, scans each lane's recent 4K token history on GPU (~3 us) to append up to
    /// `total_k - draft_k` free suffix tokens, then verifies all `total_k + 1` rows in one pass.
    fn verify_lanes_hybrid_k(&self, indexed: bool, draft_k: u32, total_k: u32) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let s = total_k + 1;
        let stage = |name, blocks, y, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, y, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            1,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        for step_idx in 0..draft_k {
            let dv = if step_idx == 0 { 196608 } else { 65536 };
            self.draft_step(indexed, dv)?;
            if step_idx + 1 < draft_k {
                stage(
                    "nano_lanes_draft_next",
                    1,
                    1,
                    32,
                    &[self.token(), self.pos()],
                    &[n, step_idx],
                )?;
            }
        }
        stage(
            "nano_lanes_extend_suffix_k",
            n,
            1,
            256,
            &[self.token(), self.pos(), self.hist_toks, self.hist_lens],
            &[draft_k, total_k],
        )?;
        stage(
            "nano_lanes_pack_suffix_k",
            1,
            1,
            32,
            &[self.token(), self.pos()],
            &[n, total_k, draft_k - 1],
        )?;
        self.trunk(n * s, indexed)?;
        self.score(0, n * s, true, VOCAB, false)?;
        self.verify_lanes_commit_and_prime(n, total_k)
    }

    fn verify_lanes(&self, indexed: bool) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let stage = |name, blocks, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, 1, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.draft(indexed)?;
        stage("nano_lanes_pair", 1, 32, &[self.token(), self.pos()], &[n])?;
        self.trunk(n * 2, indexed)?;
        self.score(0, n * 2, true, VOCAB, false)?;
        stage("nano_lanes_pick", 1, 32, &[self.token(), self.pos()], &[n])?;
        stage(
            "nano_lanes_hidden",
            n,
            256,
            &[
                self.slot(2),
                self.slot(25),
                self.slot(19),
                self.token(),
                self.pos(),
            ],
            &[],
        )?;
        g.copy_d2d_async(
            self.slot(19),
            self.slot(2),
            n as usize * 6144,
            g.default_stream(),
        )?;
        // The next draft replaces this slot on a miss. Prior positions
        // are immutable. No rejected proposal can enter the visible prefix.
        self.prime(n)
    }

    fn verify_lanes_direct(&self, indexed: bool, sample: bool) -> Result<()> {
        let g = self.gpu;
        let n = self.parallel;
        let stage = |name, blocks, threads, p: &[P], args: &[u32]| {
            launch(g, "nano", name, [blocks, 1, 1], threads, p, args)
        };
        stage(
            "nano_lanes_input",
            n,
            256,
            &[self.slot(2), self.slot(25), self.token(), self.pos()],
            &[],
        )?;
        self.prime(n)?;
        stage("nano_lanes_step1", 1, 32, &[self.token(), self.pos()], &[n])?;
        self.trunk(n, indexed)?;
        if sample {
            self.score_sample(0, n)?;
        } else {
            self.score(0, n, true, VOCAB, false)?;
        }
        stage(
            "nano_lanes_save_hidden",
            n,
            256,
            &[self.slot(2), self.slot(25), self.pos()],
            &[],
        )
    }
}

pub(super) struct Lane {
    pub(super) req: Request,
    pub(super) ids: Vec<u32>,
    pub(super) ttft: f64,
    pub(super) end: f64,
    pub(super) drafted: usize,
    pub(super) accepted: usize,
    pub(super) parity: u8,
    pub(super) mtp_k: usize,
    pub(super) streak: u8,
    pub(super) suffix: SuffixCache,
    pub(super) suffix_cooldown: u8,
    pub(super) hist_synced: usize,
}

impl Lane {
    pub(super) fn new(req: Request, ids: Vec<u32>, ttft: f64) -> Self {
        let mut suffix = SuffixCache::from_prompt(&req.ids);
        for &tok in &ids {
            suffix.push(tok);
        }
        Self {
            req,
            ids,
            ttft,
            end: ttft,
            drafted: 0,
            accepted: 0,
            parity: 0,
            mtp_k: 2,
            streak: 0,
            suffix,
            suffix_cooldown: 0,
            hist_synced: 0,
        }
    }

    #[inline]
    pub(super) fn push_token(&mut self, tok: u32) {
        self.ids.push(tok);
        self.suffix.push(tok);
    }

    pub(super) fn active(&self) -> bool {
        self.ids.len() < self.req.max_tokens && self.ids.last() != Some(&self.req.eos)
    }

    fn position(&self) -> usize {
        self.req.ids.len() + self.ids.len() - 1
    }

    fn sync_device_hist(
        &mut self,
        gpu: &dyn GpuBackend,
        hist_toks: P,
        hist_lens: P,
        slot: usize,
    ) -> Result<()> {
        if hist_toks.0 == 0 {
            return Ok(());
        }
        let tail = self.suffix.tail_slice(HIST_CAP);
        let cur_len = tail.len();
        if cur_len == 0 {
            return Ok(());
        }
        let base = hist_toks.offset(slot * HIST_CAP * 4);
        let need_full = self.hist_synced == 0
            || cur_len < self.hist_synced
            || (cur_len == HIST_CAP && self.hist_synced >= HIST_CAP);
        if need_full {
            // Re-upload full tail on first use or every 256 tokens once saturated at 4096.
            if self.hist_synced == 0 || cur_len < self.hist_synced || self.ids.len() % 256 < 8 {
                let bytes: Vec<u8> = tail.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.copy_h2d(&bytes, base)?;
                gpu.copy_h2d(&(cur_len as u32).to_le_bytes(), hist_lens.offset(slot * 4))?;
                self.hist_synced = cur_len;
            }
        } else if cur_len > self.hist_synced {
            let delta = &tail[self.hist_synced..cur_len];
            let bytes: Vec<u8> = delta.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.copy_h2d(&bytes, base.offset(self.hist_synced * 4))?;
            gpu.copy_h2d(&(cur_len as u32).to_le_bytes(), hist_lens.offset(slot * 4))?;
            self.hist_synced = cur_len;
        }
        Ok(())
    }
}

impl Session<'_> {
    fn lane_graph(&mut self, n: usize, indexed: bool, mode: u8) -> Result<()> {
        let g = self.engine.gpu;
        let stream = g.default_stream();
        let step = match mode {
            3..=8 => u32::from(mode),
            11..=16 => u32::from(mode - 8), // Tier-0 suffix bypass: K = mode - 9, step = K + 1
            20 | 21 => 8,                   // Tier-1 hybrid MTP-(2|3) + GPU suffix -> K = 7
            22 => 4,                        // Tier-1 batched hybrid MTP-2 + 1 GPU suffix -> K = 3
            1 => 2,
            _ => 1,
        };
        let run_step = |e: &Engine<'_>| match mode {
            3..=8 => e.verify_lanes_k(indexed, u32::from(mode - 1)),
            11..=16 => e.verify_lanes_suffix_k(indexed, u32::from(mode - 9)),
            20 => e.verify_lanes_hybrid_k(indexed, 2, 7),
            21 => e.verify_lanes_hybrid_k(indexed, 3, 7),
            22 => e.verify_lanes_hybrid_k(indexed, 2, 3),
            1 => e.verify_lanes(indexed),
            2 => e.verify_lanes_direct(indexed, true),
            _ => e.verify_lanes_direct(indexed, false),
        };
        if g.debug_sync_kernels() {
            self.engine.parallel = n as u32;
            self.engine.mtp_step = step;
            let res = run_step(&self.engine);
            self.engine.parallel = 0;
            self.engine.mtp_step = 1;
            return res;
        }
        let key = (n, indexed, mode);
        if let Some(&handle) = self.lane_graphs.get(&key) {
            return g.launch_graph(handle, stream);
        }
        self.engine.parallel = n as u32;
        self.engine.mtp_step = step;
        let capture = (|| -> Result<GraphHandle> {
            g.begin_capture(stream)?;
            run_step(&self.engine)?;
            g.end_capture(stream)
        })();
        if capture.is_err() {
            g.abort_capture_if_active(stream);
        }
        self.engine.parallel = 0;
        self.engine.mtp_step = 1;
        let handle = capture?;
        self.lane_graphs.insert(key, handle);
        g.launch_graph(handle, stream)
    }

    pub(super) fn verify_rows(
        &mut self,
        live: &mut [(usize, usize, Instant, &mut Lane)],
    ) -> Result<()> {
        let bank = 9 * self.engine.cap as usize;
        let g = self.engine.gpu;
        let n = live.len();
        let any_sample = live.iter().any(|(_, _, _, l)| l.req.sample.is_some());
        let min_headroom = live
            .iter()
            .map(|(_, _, _, l)| (self.engine.cap as usize).saturating_sub(l.position() + 1))
            .min()
            .unwrap_or(0);
        let max_k = mtp_k_limit();
        let max_rows = 32usize.min(self.engine.width);
        let single = n == 1;
        let adapt = mtp_adaptive() && single;
        let use_suffix = suffix_enabled() && !any_sample && n <= 8 && max_k > 0;

        // Tier-0 zero-draft consensus suffix bypass (when every live lane has a >=2-token match).
        let mut suffix_bypass_k: usize = 0;
        let mut suffix_drafts: Vec<Vec<u32>> = Vec::new();
        if use_suffix {
            let max_suf_k = if single {
                7.min(max_rows.saturating_sub(1))
            } else if n <= 4 {
                (max_rows / n).saturating_sub(1).min(5)
            } else {
                (max_rows / n).saturating_sub(1).min(3)
            };
            let max_suf_k = max_suf_k.min(min_headroom);
            if max_suf_k >= 2 && live.iter().all(|(_, _, _, l)| l.suffix_cooldown == 0) {
                let mut all_hit = true;
                let mut min_len = max_suf_k;
                suffix_drafts.reserve(n);
                for (_, _, _, l) in live.iter() {
                    let (prop, mlen) = l.suffix.propose(max_suf_k);
                    // Require high-confidence >=4-gram match with >=4 continuation tokens so
                    // Tier-0 suffix bypass only fires on genuine repeats/boilerplate (never
                    // preempting MTP-5 on short 2-gram/3-gram punctuation matches).
                    if mlen < 4 || prop.len() < 4 {
                        all_hit = false;
                        break;
                    }
                    min_len = min_len.min(prop.len());
                    suffix_drafts.push(prop);
                }
                if all_hit && min_len >= 2 {
                    suffix_bypass_k = min_len;
                }
            }
        }

        let mut is_hybrid = false;
        let (target_k, mode): (usize, u8) = if any_sample || n > self.mtp_max_lanes || max_k == 0 {
            (0, if any_sample { 2 } else { 0 })
        } else if suffix_bypass_k >= 2 {
            (suffix_bypass_k, (suffix_bypass_k + 9) as u8)
        } else if single {
            let want = if adapt {
                live[0].3.mtp_k.clamp(1, max_k)
            } else {
                max_k
            };
            // Tier-1 in-graph hybrid: when adaptive depth reaches >= 3 (or fixed max_k >= 3),
            // run MTP-3 + 4 free GPU suffix slots in the exact same m=8 tc8 tile!
            if hybrid_enabled() && want >= 3 && min_headroom >= 7 && max_rows >= 8 {
                is_hybrid = true;
                (7, 21)
            } else {
                let k = want
                    .min(7)
                    .min(max_rows.saturating_sub(1))
                    .min(min_headroom);
                let m = if k >= 2 { (k + 1) as u8 } else { k as u8 };
                (k, m)
            }
        } else if n <= 8 {
            let strict = self.engine.w.nv4.is_empty();
            let bk = mtp_batch_k(n, strict)
                .min(max_k)
                .min((max_rows / n).saturating_sub(1))
                .min(min_headroom);
            if hybrid_enabled() && n <= 4 && bk == 2 && min_headroom >= 3 && 4 * n <= max_rows {
                // Batched Tier-1 hybrid for C=2..4: MTP-2 + 1 free GPU suffix slot = K=3!
                is_hybrid = true;
                (3, 22)
            } else {
                let m = if bk >= 2 { (bk + 1) as u8 } else { bk as u8 };
                (bk, m)
            }
        } else {
            let k = 1.min(min_headroom);
            (k, k as u8)
        };

        if any_sample {
            let specs: Vec<_> = live.iter().map(|(_, _, _, l)| l.req.sample).collect();
            let params = sampling::pack_params(&specs)?;
            g.copy_h2d(&params, self.engine.sample_params)?;
        }
        if suffix_bypass_k >= 2 {
            let mut dwords = vec![0u32; n * 8];
            for (li, prop) in suffix_drafts.iter().enumerate() {
                for j in 0..suffix_bypass_k {
                    dwords[li * 8 + j] = prop[j];
                }
            }
            let dbytes: Vec<u8> = dwords.into_iter().flat_map(u32::to_le_bytes).collect();
            g.copy_h2d(&dbytes, self.engine.token().offset(DRAFT_OFF_BYTES))?;
        } else if is_hybrid {
            let hist_toks = self.engine.hist_toks;
            let hist_lens = self.engine.hist_lens;
            for (slot, _, _, l) in live.iter_mut() {
                l.sync_device_hist(g, hist_toks, hist_lens, *slot)?;
            }
        }

        let mut cmd = Vec::with_capacity(2 + 4 * n);
        cmd.extend([u32::MAX, bank as u32]);
        let mut indexed = false;
        for &(i, _, _, ref l) in live.iter() {
            let pos = l.position();
            indexed |= pos + target_k + 1 > 2048;
            cmd.extend([
                i as u32,
                (pos - 1) as u32,
                *l.ids.last().unwrap(),
                u32::from(l.parity),
            ]);
        }
        let bytes: Vec<_> = cmd.into_iter().flat_map(u32::to_le_bytes).collect();
        g.copy_h2d(&bytes, self.engine.pos())?;
        self.lane_graph(n, indexed, mode)?;

        if target_k == 0 {
            let mut results = [0u8; 32 * 4];
            g.copy_d2h(self.engine.token(), &mut results[..n * 4])?;
            for ((_, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(4)) {
                let first = u32::from_le_bytes(row.try_into()?);
                ensure!(first < VOCAB, "invalid batch logits");
                let begin = l.ids.len();
                l.push_token(first);
                l.end = start.elapsed().as_secs_f64();
                if l.req.stream {
                    emit(*tag, &l.ids[begin..]);
                }
            }
            return Ok(());
        }
        if target_k >= 2 {
            let mut results = [0u8; 16 * 64];
            g.copy_d2h(
                self.engine.token().offset(OUT_OFF_BYTES),
                &mut results[..n * 64],
            )?;
            for ((_, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(64)) {
                let read = |i: usize| u32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
                let accepted = read(0) as usize;
                ensure!(accepted <= target_k, "invalid MTP-K accept count");
                let y = [
                    read(1),
                    read(2),
                    read(3),
                    read(4),
                    read(5),
                    read(6),
                    read(7),
                    read(8),
                ];
                for &tok in &y[..=target_k] {
                    ensure!(tok < VOCAB, "invalid batch logits");
                }
                let begin = l.ids.len();
                l.drafted += target_k;
                l.push_token(y[0]);
                for &bonus in &y[1..=accepted] {
                    if !l.active() {
                        break;
                    }
                    l.accepted += 1;
                    l.push_token(bonus);
                }
                if accepted == 1 {
                    // Row 1 was written directly to alt (zero-copy commit).
                    l.parity ^= 1;
                }
                if suffix_bypass_k >= 2 {
                    if accepted == 0 {
                        l.suffix_cooldown = 2;
                    } else {
                        l.suffix_cooldown = 0;
                    }
                } else {
                    l.suffix_cooldown = l.suffix_cooldown.saturating_sub(1);
                    if adapt {
                        l.streak = 0;
                        if is_hybrid {
                            l.mtp_k = if accepted >= 2 {
                                3.min(max_k)
                            } else if accepted == 1 {
                                2.min(max_k)
                            } else {
                                1
                            };
                        } else {
                            l.mtp_k = if accepted == target_k {
                                (l.mtp_k + 1).min(max_k)
                            } else if accepted == 0 {
                                1
                            } else {
                                (accepted + 1).clamp(1, max_k)
                            };
                        }
                    }
                }
                l.end = start.elapsed().as_secs_f64();
                if l.req.stream {
                    emit(*tag, &l.ids[begin..]);
                }
            }
            return Ok(());
        }
        let mut results = [0u8; 32 * 12];
        g.copy_d2h(
            self.engine.token().offset(OUT_OFF_BYTES),
            &mut results[..n * 12],
        )?;
        for ((_, tag, start, l), row) in live.iter_mut().zip(results.chunks_exact(12)) {
            let first = u32::from_le_bytes(row[..4].try_into()?);
            let bonus = u32::from_le_bytes(row[4..8].try_into()?);
            let proposal = u32::from_le_bytes(row[8..].try_into()?);
            ensure!(
                first < VOCAB && bonus < VOCAB && proposal < VOCAB,
                "invalid batch logits"
            );
            let begin = l.ids.len();
            l.drafted += 1;
            l.suffix_cooldown = l.suffix_cooldown.saturating_sub(1);
            l.push_token(first);
            if l.active() && first == proposal {
                l.accepted += 1;
                l.push_token(bonus);
                // Accepted: switch active state bank to alt (zero rollback copy on miss!).
                l.parity ^= 1;
                if adapt {
                    l.streak = l.streak.saturating_add(1);
                    if l.streak >= 2 {
                        l.mtp_k = 2.min(max_k);
                        l.streak = 0;
                    }
                }
            } else if adapt {
                l.mtp_k = 1;
                l.streak = 0;
            }
            l.end = start.elapsed().as_secs_f64();
            if l.req.stream {
                emit(*tag, &l.ids[begin..]);
            }
        }
        Ok(())
    }

    pub(super) fn batch(&mut self, requests: Vec<Request>) -> Result<serde_json::Value> {
        ensure!(
            self.engine.capacity > 1 && (2..=self.engine.capacity).contains(&requests.len()),
            "batch exceeds slots"
        );
        for r in &requests {
            validate(&r.ids, r.max_tokens, self.engine.cap as usize)?;
            ensure!(
                !r.logprobs
                    && r.sample.is_none()
                    && r.eos <= VOCAB
                    && r.mtp
                    && r.screen
                    && !r.cache
                    && !r.serial,
                "batch requires screened uncached MTP"
            );
        }
        let g = self.engine.gpu;
        let stream = g.default_stream();
        let bank = 9 * self.engine.cap as usize;
        let mut lanes: Vec<_> = requests
            .into_iter()
            .map(|req| Lane::new(req, Vec::new(), 0.))
            .collect();
        let start = Instant::now();
        for (i, l) in lanes.iter_mut().enumerate().rev() {
            let prompt_len = l.req.ids.len();
            let stream_out = l.req.stream;
            let one = self.run(Request {
                images: std::mem::take(&mut l.req.images),
                logprobs: false,
                cache_salt: None,
                sample: None,
                ids: l.req.ids.clone(),
                max_tokens: 1,
                eos: l.req.eos,
                screen: true,
                cache: false,
                serial: false,
                mtp: true,
                stream: false,
            })?;
            let token = one["ids"][0].as_u64().context("missing first token")? as u32;
            let e = &self.engine;
            if i != 0 {
                g.copy_d2d_async(e.recurrent, e.recurrent.offset(i * REC), REC, stream)?;
                for j in 0..9 {
                    let from = e.kv.offset(j * e.cap as usize * 1280);
                    g.copy_d2d_async(
                        from,
                        from.offset(i * bank * 1280),
                        prompt_len * 1280,
                        stream,
                    )?;
                }
            }
            g.copy_d2d_async(e.slot(2), e.slot(25).offset(i * 6144), 6144, stream)?;
            l.push_token(token);
            l.ttft = start.elapsed().as_secs_f64();
            l.end = l.ttft;
            if stream_out {
                emit(i, &l.ids);
            }
        }
        loop {
            let live: Vec<_> = lanes
                .iter()
                .enumerate()
                .filter(|(_, l)| l.active())
                .map(|(i, _)| i)
                .collect();
            if live.is_empty() {
                break;
            }
            let mut rows: Vec<_> = lanes
                .iter_mut()
                .enumerate()
                .filter(|(_, l)| l.active())
                .map(|(i, l)| (i, i, start, l))
                .collect();
            self.verify_rows(&mut rows)?;
        }
        g.synchronize(stream)?;
        Ok(json!({"batch":lanes.iter().map(|l|json!({
            "ids":l.ids,"prompt":l.req.ids.len(),"cached":0,"ttft_s":l.ttft,
            "elapsed_s":l.end,"drafted":l.drafted,"accepted":l.accepted,
            "decode_tps":(l.ids.len()-1) as f64/(l.end-l.ttft).max(1e-9),
        })).collect::<Vec<_>>()}))
    }
}
