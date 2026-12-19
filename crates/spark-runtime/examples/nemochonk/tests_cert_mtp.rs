// SPDX-License-Identifier: AGPL-3.0-only
//! GPU tests for 0-ULP certified INT8 LM head (including overflow fallback) and MTP-K lanes.
use super::super::tests::{bf, put};
use super::super::*;

#[test]
#[ignore = "requires idle SM121"]
fn device_cert_int8_head_exact_and_overflow() -> Result<()> {
    let g = backend()?;
    let (n, k, rows) = (VOCAB, 3072u32, 4u32);
    // Construct realistic BF16 W [262144, 3072] with deterministic non-trivial pattern.
    // To keep host setup fast, build 256 unique rows and tile them across VOCAB with unique
    // row-dependent offsets on rows 17, 4096, 131072, 262143 so argmaxes are distinct.
    let mut w_host = vec![0u8; n as usize * k as usize * 2];
    for r in 0..256usize {
        for c in 0..k as usize {
            let v = (((r * 131 + c * 17) % 251) as f32 - 125.0) / 128.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            w_host[(r * k as usize + c) * 2] = b[0];
            w_host[(r * k as usize + c) * 2 + 1] = b[1];
        }
    }
    let chunk = 256 * k as usize * 2;
    for blk in 1..(n as usize / 256) {
        w_host.copy_within(0..chunk, blk * chunk);
    }
    let set_row = |buf: &mut [u8], row: usize, scale: f32, bias: f32| {
        for c in 0..k as usize {
            let v = bias + scale * (((c * 29 + row * 7) % 127) as f32 - 63.0) / 64.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            buf[(row * k as usize + c) * 2] = b[0];
            buf[(row * k as usize + c) * 2 + 1] = b[1];
        }
    };
    set_row(&mut w_host, 17, 1.0, 0.25);
    set_row(&mut w_host, 18, 1.0, 0.249); // near-tie runner-up
    set_row(&mut w_host, 131077, 1.2, -0.3);
    set_row(&mut w_host, 262140, 0.9, 0.4);

    let w_dev = g.alloc(w_host.len())?;
    for (i, part) in w_host.chunks(64 << 20).enumerate() {
        g.copy_h2d(part, w_dev.offset(i * (64 << 20)))?;
    }
    // Row 0: aligns with row 17 (near-tie with 18); Row 1: aligns with 131077;
    // Row 2: aligns with 262140; Row 3: all-zero (forces full 262144-row overflow fallback -> id 0).
    let mut x_f32 = vec![0.0f32; rows as usize * k as usize];
    for c in 0..k as usize {
        x_f32[c] = 0.25 + (((c * 29 + 17 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[k as usize + c] = -0.3 + 1.2 * (((c * 29 + 131077 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[2 * k as usize + c] =
            0.4 + 0.9 * (((c * 29 + 262140 * 7) % 127) as f32 - 63.0) / 64.0;
        // row 3 remains 0.0 -> triggers overflow fallback!
    }
    let x_dev = bf(&g, &x_f32)?;

    // Reference exact BF16->FP32 logits + argmax.
    let ref_logits = g.alloc(rows as usize * n as usize * 4)?;
    let ref_tok = g.alloc(rows as usize * 4)?;
    for r in 0..rows as usize {
        launch(
            &g,
            "gemv",
            "dense_gemv_bf16_fp32out",
            [n / 4, 1, 1],
            256,
            &[
                x_dev.offset(r * k as usize * 2),
                w_dev,
                ref_logits.offset(r * n as usize * 4),
            ],
            &[n, k],
        )?;
    }
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[ref_logits, P::NULL, P::NULL, P::NULL, ref_tok],
        &[0],
    )?;
    let mut want_bytes = vec![0u8; rows as usize * 4];
    g.copy_d2h(ref_tok, &mut want_bytes)?;

    // Build certified INT8 sidecar and run full certified screen + overflow fallback + refine.
    let cq = g.alloc(n as usize * k as usize)?;
    let cs = g.alloc(n as usize * 4)?;
    let ce = g.alloc(n as usize * 4)?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_row_stats",
        [n, 1, 1],
        256,
        &[w_dev, cs, ce],
        &[n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_pack",
        [n / 16, 96, 1],
        32,
        &[w_dev, cs, cq],
        &[n, k],
    )?;
    let out = g.alloc(rows as usize * n as usize * 4)?;
    let refined = g.alloc(rows as usize * 2048 * 4)?;
    let meta = g.alloc(4096)?;
    let count = g.alloc(rows as usize * 8)?;
    let ids = g.alloc(rows as usize * 2048 * 4)?;
    let got_tok = g.alloc(rows as usize * 4)?;
    let x_norms = meta;
    let exact_top = meta.offset(256);
    let row_best = meta.offset(512);
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_init",
        [rows, 1, 1],
        256,
        &[x_dev, x_norms, row_best, count],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_screen_8",
        [n / 128, 1, 1],
        256,
        &[x_dev, cq, cs, out, row_best],
        &[rows, n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_exact_top",
        [rows, 1, 1],
        64,
        &[x_dev, w_dev, row_best, exact_top],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_filter",
        [n / 2048, rows, 1],
        256,
        &[out, x_norms, ce, exact_top, row_best, count, ids],
        &[n],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_overflow_fallback",
        [256, rows, 1],
        256,
        &[x_dev, w_dev, out, count],
        &[n, k],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [512, rows, 1],
        256,
        &[x_dev, w_dev, refined, count, ids],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[out, refined, count, ids, got_tok],
        &[0],
    )?;
    let mut got_bytes = vec![0u8; rows as usize * 4];
    g.copy_d2h(got_tok, &mut got_bytes)?;
    assert_eq!(got_bytes, want_bytes, "certified INT8 head argmax mismatch");
    // Verify row 3 actually took the overflow sentinel path while rows 0..2 stayed small.
    let mut cnt_bytes = vec![0u8; rows as usize * 8];
    g.copy_d2h(count, &mut cnt_bytes)?;
    let cnt = |i: usize| u32::from_le_bytes(cnt_bytes[i * 4..i * 4 + 4].try_into().unwrap());
    assert!(cnt(0) >= 1 && cnt(0) <= 64, "row 0 survivors={}", cnt(0));
    assert_eq!(cnt(7), 0xFFFFFFFFu32, "row 3 must set overflow sentinel");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_mtp_k_lane_bookkeeping() -> Result<()> {
    let g = backend()?;
    // Simulate 2 lanes with K=2: lane 0 accepts 2/2, lane 1 accepts 1/2.
    let ids = g.alloc(512 * 4)?;
    let pos = put(
        &g,
        &[
            u32::MAX,
            9 * 64,
            0,
            10,
            100,
            0, // lane 0: slot 0, pos 10, tok 100, parity 0
            1,
            20,
            200,
            1, // lane 1: slot 1, pos 20, tok 200, parity 1
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>(),
    )?;
    // Step 0 drafts: d0 = [101, 201].
    g.copy_h2d(
        &[101u32, 201]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_draft_next",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 0],
    )?;
    // Step 1 drafts: d1 = [102, 202].
    g.copy_h2d(
        &[102u32, 202]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_pack_k",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 2],
    )?;
    let mut packed = [0u8; 6 * 4];
    g.copy_d2h(ids, &mut packed)?;
    let got: Vec<u32> = packed
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![100, 101, 102, 200, 201, 202]);
    // Target outputs: lane 0 matches both [101, 102, 103]; lane 1 matches first only [201, 999, 888].
    g.copy_h2d(
        &[101u32, 102, 103, 201, 999, 888]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_pick_k",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 2],
    )?;
    let mut out = [0u8; 32 * 4];
    g.copy_d2h(ids.offset(256 * 4), &mut out)?;
    let rec: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(rec[0], 2);
    assert_eq!(&rec[1..4], &[101, 102, 103]);
    assert_eq!(rec[16], 1);
    assert_eq!(&rec[17..20], &[201, 999, 888]);
    let mut prime_ids = [0u8; 4 * 4];
    g.copy_d2h(ids, &mut prime_ids)?;
    let pids: Vec<u32> = prime_ids
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(pids, vec![101, 102, 201, 999]);
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_moe_nt1() -> Result<()> {
    let g = backend()?;
    // Verify nano_moe_tc_w1_nt1 and nano_moe_tc_w2_nt1 match nano_expert for M=1,4,8.
    let meta = g.alloc(4 * 4096)?;
    for (d, n, k, kname) in [
        (0u32, 4096usize, 768usize, "nano_moe_tc_w1_nt1"),
        (1u32, 768usize, 4096usize, "nano_moe_tc_w2_nt1"),
    ] {
        let codes = g.alloc(17 * n * k / 2)?;
        let sf = g.alloc(17 * n * k / 32)?;
        g.memset(codes, 0x92, 17 * n * k / 2)?;
        g.memset(sf, 120, 17 * n * k / 32)?;
        let input = bf(
            &g,
            &(0..80 * k)
                .map(|i| ((i * 13 % 199) as f32 - 99.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let (out_ref, out_nt1) = (g.alloc(n * 80 * 2)?, g.alloc(n * 80 * 2)?);
        for slots in [10u32, 40, 80] {
            let bytes: Vec<_> = (0..slots)
                .flat_map(|i| ((i * 3) % 17).to_le_bytes())
                .collect();
            let ids = put(&g, &bytes)?;
            let len = n * slots as usize * 2;
            launch(
                &g,
                "nano",
                "nano_expert",
                [n as u32 / 8, slots, 1],
                256,
                &[input, codes, sf, ids, out_ref],
                &[d],
            )?;
            launch(
                &g,
                "nano",
                "nano_moe_plan",
                [1, 1, 1],
                512,
                &[ids, meta],
                &[slots],
            )?;
            g.memset(out_nt1, 0xff, len)?;
            launch(
                &g,
                "nano",
                kname,
                [192, 1, 1],
                256,
                &[input, codes, sf, meta, out_nt1],
                &[],
            )?;
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            g.copy_d2h(out_ref, &mut a)?;
            g.copy_d2h(out_nt1, &mut b)?;
            for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                let (u, v) = (
                    half::bf16::from_le_bytes(x.try_into()?).to_f32(),
                    half::bf16::from_le_bytes(y.try_into()?).to_f32(),
                );
                assert!(
                    (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                    "{kname}: {u} vs {v}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_window_select_exact() -> Result<()> {
    let g = backend()?;
    for (n, all_ties) in [
        (2049u32, false),
        (16385, false),
        (65536, false),
        (4096, true),
    ] {
        let mut host = vec![0.0f32; n as usize];
        for (i, v) in host.iter_mut().enumerate() {
            *v = if all_ties {
                if i == 77 { 0.0 } else { 1.0 }
            } else {
                // Mix distinct scores + deliberate exact ties + zeros + negatives.
                let bucket = ((i * 2654435761usize) >> 18) & 16383;
                if i % 11 == 0 {
                    0.0
                } else {
                    (bucket as f32) * 0.001 - 2.0
                }
            };
        }
        let mut order: Vec<usize> = (0..n as usize).collect();
        order.sort_by(|&a, &b| host[b].total_cmp(&host[a]).then_with(|| a.cmp(&b)));
        let mut expect: Vec<u32> = order[..2048].iter().map(|&i| i as u32).collect();
        expect.sort_unstable();
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scores = put(&g, &bytes)?;
        let pos = put(&g, &(n - 1).to_le_bytes())?;
        let ids = g.alloc(2048 * 4)?;
        g.memset(ids, 0xff, 2048 * 4)?;
        launch(
            &g,
            "nano",
            "nano_window_select",
            [1, 1, 1],
            1024,
            &[scores, ids, pos],
            &[n, 0],
        )?;
        let mut raw = vec![0u8; 2048 * 4];
        g.copy_d2h(ids, &mut raw)?;
        let got: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            got, expect,
            "nano_window_select mismatch for n={n} ties={all_ties}"
        );
    }
    Ok(())
}
