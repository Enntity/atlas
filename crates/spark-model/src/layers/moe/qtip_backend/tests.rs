// SPDX-License-Identifier: AGPL-3.0-only

use super::loader::{
    QTIP_KIND_W2, QTIP_KIND_W13, QTIP_LUT_MODE_HYB2048, QTIP_MOE_VERSION, QtipLayerEntry,
    QtipMoeFileHeader, qtip_header_bytes,
};
use super::{
    QTIP_LUT_ENTRIES, QTIP_MAX_BATCH_ROWS, QTIP_QWEN4_EXPERTS, QTIP_QWEN4_HAD_SIZE,
    QTIP_QWEN4_HIDDEN, QTIP_QWEN4_INTER, QTIP_QWEN4_LAYERS, QTIP_QWEN4_TOP_K, QtipMoeGeometry,
    QtipScratchLayout, parse_qtip_skip_layers, qtip_w2_routed_q_bytes, qtip_w2_routed_rs_bytes,
    qtip_w13_routed_q_bytes, qtip_w13_routed_rs_bytes,
};

#[test]
fn skip_layer_parser_handles_singles_and_ranges() {
    let m = parse_qtip_skip_layers("0, 2-4, 39").unwrap();
    assert_eq!(m, (1u64 << 0) | (1u64 << 2) | (1u64 << 3) | (1u64 << 4) | (1u64 << 39));
    assert!(parse_qtip_skip_layers("5-2").is_err());
    assert!(parse_qtip_skip_layers("64").is_err());
}

#[test]
fn qwen4_geometry_and_scratch_layout_aligned() {
    let g = QtipMoeGeometry::QWEN4_35B;
    assert_eq!(g.header_bytes(), 2048);
    assert_eq!(qtip_header_bytes(40), 2048);
    assert_eq!(
        qtip_w13_routed_q_bytes(256, 2048, 512, 6).unwrap(),
        256 * 32 * 128 * 12 * 16
    );
    assert_eq!(qtip_w13_routed_rs_bytes(256, 512).unwrap(), 256 * 32 * 32 * 2);
    assert_eq!(
        qtip_w2_routed_q_bytes(256, 2048, 512, 7).unwrap(),
        256 * 64 * 32 * 14 * 16
    );
    assert_eq!(qtip_w2_routed_rs_bytes(256, 2048).unwrap(), 256 * 2048 * 2);

    let layout = QtipScratchLayout::compute(
        QTIP_MAX_BATCH_ROWS,
        QTIP_QWEN4_HIDDEN,
        QTIP_QWEN4_INTER,
        QTIP_QWEN4_EXPERTS,
        QTIP_QWEN4_TOP_K,
    )
    .unwrap();
    assert_eq!(layout.total_bytes % 256, 0);
    assert_eq!(layout.x_had_h2_off % 256, 0);
    assert_eq!(layout.inter_f32_off % 256, 0);
    assert_eq!(layout.pf_tiles_off % 256, 0);
}

#[test]
fn header_roundtrip_and_validation() {
    let g = QtipMoeGeometry::QWEN4_35B;
    let mut offset = g.header_bytes() as u64;
    let mut layers = Vec::with_capacity(QTIP_QWEN4_LAYERS);
    for l in 0..QTIP_QWEN4_LAYERS {
        let bits_x2 = if l < 4 { 7 } else { 6 };
        let sz = g.w13_layer_bytes(bits_x2) as u64;
        layers.push(QtipLayerEntry {
            byte_offset: offset,
            byte_size: sz,
            bits_x2,
            flags: 1,
        });
        offset += sz;
    }
    let hdr = QtipMoeFileHeader {
        version: QTIP_MOE_VERSION,
        kind: QTIP_KIND_W13,
        num_layers: QTIP_QWEN4_LAYERS as u32,
        num_routed: QTIP_QWEN4_EXPERTS as u32,
        num_shared: 1,
        moe_inter: QTIP_QWEN4_INTER as u32,
        hidden_size: QTIP_QWEN4_HIDDEN as u32,
        had_size: QTIP_QWEN4_HAD_SIZE as u32,
        lut_mode: QTIP_LUT_MODE_HYB2048,
        flags: 1,
        reserved: [0, 0],
        lut_hyb2048: [0x3c00_3c00; QTIP_LUT_ENTRIES],
        layers,
    };
    let raw = hdr.to_bytes();
    assert_eq!(raw.len(), 2048);
    let parsed = QtipMoeFileHeader::from_bytes(&raw, QTIP_KIND_W13, offset).unwrap();
    assert_eq!(parsed, hdr);
    assert!(QtipMoeFileHeader::from_bytes(&raw, QTIP_KIND_W2, offset).is_err());
    assert!(QtipMoeFileHeader::from_bytes(&raw, QTIP_KIND_W13, offset - 1).is_err());
}
