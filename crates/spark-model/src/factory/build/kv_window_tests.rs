// SPDX-License-Identifier: AGPL-3.0-only

//! Which configs take window-bounded KV, and the budget split.

use super::{
    Exclusions, MIN_PINS, parse_pin_override, plan, primary_blocks,
    primary_blocks_with_pin_override,
};
use atlas_core::config::ModelConfig;
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, WindowPlan};

const NONE: Exclusions = Exclusions {
    high_speed_swap: false,
    disk_tier: false,
    multi_rank: false,
    glm_plan: false,
};

/// Inkling 2 Mini's 48 visits: 8 global (5, 11 x3, 17 x3, 23), 40 local.
fn inkling() -> (ModelConfig, KvCacheConfig) {
    let globals = [5, 11, 23, 29, 35, 41, 47, 17];
    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.model_type = "inkling2_loop".into();
    config.sliding_window = 1024;
    config.sliding_attention_layers = (0..48).filter(|v| !globals.contains(v)).collect();
    let kv = KvCacheConfig {
        block_size: 16,
        num_kv_heads: 8,
        head_dim: 128,
        num_layers: 48,
        dtype: KvCacheDtype::Bf16,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
    };
    (config, kv)
}

#[test]
fn inkling_keeps_forty_window_layers_in_a_bounded_pool() {
    let (config, kv) = inkling();
    let plan = plan(&config, &kv, NONE, 32, 4128).unwrap();
    assert_eq!(plan.layers.len(), 40);
    // pins wait for the budget (`primary_blocks`)
    assert_eq!((plan.window, plan.pins), (1024, 0));
    // 40 layers x K+V x 16 tokens x 8 heads x 128 x 2 bytes
    assert_eq!(plan.local_block_bytes(&kv), 40 * 2 * 16 * 8 * 128 * 2);
    assert_eq!(plan.primary_block_bytes(&kv), 8 * 2 * 16 * 8 * 128 * 2);
}

#[test]
fn anything_that_assumes_one_block_id_per_row_keeps_full_pools() {
    let (config, kv) = inkling();
    for excluded in [
        Exclusions {
            high_speed_swap: true,
            ..NONE
        },
        Exclusions {
            disk_tier: true,
            ..NONE
        },
        Exclusions {
            multi_rank: true,
            ..NONE
        },
        Exclusions {
            glm_plan: true,
            ..NONE
        },
    ] {
        assert!(
            plan(&config, &kv, excluded, 8, 4104).is_none(),
            "{excluded:?}"
        );
    }
    let mut other = config;
    other.model_type = "ricursive".into();
    assert!(plan(&other, &kv, NONE, 8, 4104).is_none());
}

#[test]
fn pins_take_an_eighth_of_the_budget_and_the_rest_buys_primary_blocks() {
    let (config, kv) = inkling();
    let local = plan(&config, &kv, NONE, 8, 4104)
        .unwrap()
        .local_block_bytes(&kv);
    let pin_bytes = WindowPlan::span_blocks(1024, 16, 0) * local;
    let budget: usize = 64 << 30;
    let mut p = plan(&config, &kv, NONE, 8, 4104).unwrap();
    let base = p.blocks;
    let blocks = primary_blocks(&mut p, &kv, budget, 0, 8).unwrap();
    assert_eq!(p.pins, budget / 8 / pin_bytes);
    assert_eq!(
        p.blocks,
        base + p.pins * WindowPlan::span_blocks(1024, 16, 0)
    );
    let primary = p.primary_block_bytes(&kv) + 4;
    assert_eq!(blocks, (budget - p.blocks * local) / primary);
    // sizing again from the sized plan gives the same answer
    assert_eq!(primary_blocks(&mut p, &kv, budget, 0, 8).unwrap(), blocks);
}

#[test]
fn a_small_budget_still_pins_eight_windows_or_refuses() {
    let (config, kv) = inkling();
    let mut p = plan(&config, &kv, NONE, 8, 4104).unwrap();
    assert!(primary_blocks(&mut p, &kv, 1 << 30, 0, 8).is_err());
    assert_eq!(p.pins, 8);
}

#[test]
fn every_concurrent_request_can_keep_a_snapshot_window() {
    let (config, kv) = inkling();
    let local = plan(&config, &kv, NONE, 64, 8192)
        .unwrap()
        .local_block_bytes(&kv);
    let pin_bytes = WindowPlan::span_blocks(1024, 16, 0) * local;
    // an eighth of this budget pins fewer windows than 64 requests resume from
    let budget: usize = 64 << 30;
    assert!(budget / 8 / pin_bytes < 64);
    let mut p = plan(&config, &kv, NONE, 64, 8192).unwrap();
    let blocks = primary_blocks(&mut p, &kv, budget, 0, 64).unwrap();
    assert_eq!(p.pins, 64);
    assert_eq!(primary_blocks(&mut p, &kv, budget, 0, 64).unwrap(), blocks);
}

#[test]
fn parse_pin_override_clamps_small_values_and_rejects_invalid_ones() {
    assert_eq!(parse_pin_override(None), None);
    assert_eq!(parse_pin_override(Some("")), None);
    assert_eq!(parse_pin_override(Some("   ")), None);
    assert_eq!(parse_pin_override(Some("0")), None);
    assert_eq!(parse_pin_override(Some("-4")), None);
    assert_eq!(parse_pin_override(Some("abc")), None);
    assert_eq!(parse_pin_override(Some("3")), Some(MIN_PINS));
    assert_eq!(parse_pin_override(Some("64")), Some(64));
    assert_eq!(parse_pin_override(Some(" 96 ")), Some(96));
}

#[test]
fn pin_override_decouples_snapshot_pins_from_live_seqs() {
    let (config, kv) = inkling();
    let budget: usize = 70 << 30;

    // Swarm-style: more warm snapshot pins (96) than live decode slots (48).
    let mut swarm = plan(&config, &kv, NONE, 48, 8192).unwrap();
    let base_swarm = swarm.blocks;
    let swarm_blocks =
        primary_blocks_with_pin_override(&mut swarm, &kv, budget, 0, 48, Some(96)).unwrap();
    assert_eq!(swarm.pins, 96);
    assert_eq!(
        swarm.blocks,
        base_swarm + 96 * WindowPlan::span_blocks(1024, 16, 0)
    );
    assert_eq!(
        primary_blocks_with_pin_override(&mut swarm, &kv, budget, 0, 48, Some(96)).unwrap(),
        swarm_blocks
    );

    // Fan-out-style: fewer snapshot pins (64) than live decode slots (128),
    // reclaiming the freed local window budget for primary global KV blocks.
    let mut default_128 = plan(&config, &kv, NONE, 128, 8192).unwrap();
    let default_blocks =
        primary_blocks_with_pin_override(&mut default_128, &kv, budget, 0, 128, None).unwrap();
    assert_eq!(default_128.pins, 128);

    let mut trimmed_128 = plan(&config, &kv, NONE, 128, 8192).unwrap();
    let trimmed_blocks =
        primary_blocks_with_pin_override(&mut trimmed_128, &kv, budget, 0, 128, Some(64)).unwrap();
    assert_eq!(trimmed_128.pins, 64);
    assert!(trimmed_blocks > default_blocks);
    assert_eq!(
        primary_blocks_with_pin_override(&mut trimmed_128, &kv, budget, 0, 128, Some(64)).unwrap(),
        trimmed_blocks
    );
}

#[test]
fn pin_override_that_overflows_budget_refuses() {
    let (config, kv) = inkling();
    let mut p = plan(&config, &kv, NONE, 8, 8192).unwrap();
    assert!(primary_blocks_with_pin_override(&mut p, &kv, 4 << 30, 0, 8, Some(512)).is_err());
}
