// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from ALDRISE Q4-DSpark-16 (Apache-2.0) and Flux Engine `dflash_loader.rs` (AGPL-3.0-only).

//! Config reshaping and weight loading for ALDRISE `Q4-DSpark-16` checkpoints
//! (`model_type = "aldrise_q4_dspark16"` / `architectures = ["AldriseQ4DSpark16Model"]`).

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::{DflashConfig, DflashLayerWeights, DflashWeights, conv};
use crate::weight_map::{DenseWeight, dense_auto};

/// Validated metadata for ALDRISE `Q4-DSpark-16`.
#[derive(Debug, Clone, Deserialize)]
pub struct AldriseDSpark16Config {
    pub draft_vocab_size: usize,
    pub selector_rank: usize,
    #[serde(default)]
    pub has_fc_hc4: bool,
    #[serde(default)]
    pub engram_slots: usize,
    #[serde(default)]
    pub engram_slots_56: usize,
    #[serde(default)]
    pub engram_gate_dim: usize,
}

/// Dual-Gated 8-Table `WideEngram-56` device weights for ALDRISE `Q4-DSpark-16`.
#[derive(Clone)]
pub struct WideEngram56Weights {
    pub tables: [DenseWeight; 8],
    pub q_proj: DenseWeight,
    pub q_proj_56: DenseWeight,
    pub k_proj: DenseWeight,
    pub k_proj_56: DenseWeight,
    pub gate_scale: f32,
    pub gate_bias: f32,
    pub gate_scale_56: f32,
    pub gate_bias_56: f32,
    pub slots_34: usize,
    pub slots_56: usize,
    pub gate_dim: usize,
}

/// Loaded device weights for ALDRISE `Q4-DSpark-16`.
#[derive(Clone)]
pub struct AldriseDSpark16Weights {
    pub fc_hc4: Option<DenseWeight>,
    pub lm_head: DenseWeight,
    pub sub_ids: DevicePtr,
    pub sel_hidden_proj: DenseWeight,
    pub sel_pred_cb: DenseWeight,
    pub sel_succ_cb: DenseWeight,
    pub engram: Option<WideEngram56Weights>,
    pub draft_vocab_size: usize,
    pub full_vocab_size: usize,
    pub selector_rank: usize,
}

fn is_raw_dspark16(raw: &serde_json::Value) -> bool {
    raw.get("model_type").and_then(|v| v.as_str()) == Some("aldrise_q4_dspark16")
        || raw
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("AldriseQ4DSpark16Model")))
}

/// Normalize ALDRISE `Q4-DSpark-16` root `config.json` into Atlas's `DflashConfig`
/// fields before serde deserialization.
///
/// Maps 1-based `target_capture_layer_ids` (`[20, 24, 28, 32, 36]`, naming the
/// layer whose `attn_hc` readout is captured) to Atlas's 0-based post-layer capture
/// indices (`[19, 23, 27, 31, 35]`), where Atlas runs `layers[i + 1].hc_attn_pre_readout`.
pub(super) fn reshape_aldrise_q4_dspark16_config(raw: &mut serde_json::Value) -> Result<()> {
    if !is_raw_dspark16(raw) {
        return Ok(());
    }
    let Some(obj) = raw.as_object_mut() else {
        return Ok(());
    };
    let capture_ids: Vec<usize> = obj
        .get("target_capture_layer_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| {
                    let id = x.as_u64().context("target_capture_layer_ids must be u64")? as usize;
                    ensure!(
                        id >= 1,
                        "ALDRISE Q4-DSpark-16 target_capture_layer_ids must be >= 1, got {id}"
                    );
                    Ok(id - 1)
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);

    let mask_token_id = obj
        .get("mask_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(248077);
    let block_size = obj.get("block_size").and_then(|v| v.as_u64()).unwrap_or(16);
    let is_causal = obj
        .get("is_causal")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let sliding_window = obj
        .get("sliding_window")
        .and_then(|v| v.as_u64())
        .unwrap_or(2048);
    let draft_vocab_size = obj
        .get("draft_vocab_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(32768);
    let selector_rank = obj
        .get("selector_rank")
        .and_then(|v| v.as_u64())
        .unwrap_or(256);
    let has_fc_hc4 = obj
        .get("has_fc_hc4")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let engram_slots = obj
        .get("engram_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let engram_slots_56 = obj
        .get("engram_slots_56")
        .and_then(|v| v.as_u64())
        .unwrap_or(engram_slots);
    let engram_gate_dim = obj
        .get("engram_gate_dim")
        .and_then(|v| v.as_u64())
        .unwrap_or(64);
    let use_conv = obj
        .get("use_conv")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    obj.insert("is_causal".to_string(), serde_json::json!(is_causal));
    obj.insert("use_sliding_window".to_string(), serde_json::json!(true));
    obj.insert(
        "sliding_window".to_string(),
        serde_json::json!(sliding_window),
    );
    obj.insert("block_size".to_string(), serde_json::json!(block_size));
    obj.insert(
        "dflash_config".to_string(),
        serde_json::json!({
            "mask_token_id": mask_token_id,
            "target_layer_ids": capture_ids,
            "causal": is_causal,
            "use_swa": true,
            "swa_window_size": sliding_window,
            "block_size": block_size,
            "conv_kernel_size": if use_conv { serde_json::json!(2) } else { serde_json::Value::Null },
            "conv_group_size": if use_conv { serde_json::json!(16) } else { serde_json::Value::Null },
            "selector_rank": selector_rank,
        }),
    );
    obj.insert(
        "aldrise_dspark16".to_string(),
        serde_json::json!({
            "draft_vocab_size": draft_vocab_size,
            "selector_rank": selector_rank,
            "has_fc_hc4": has_fc_hc4,
            "engram_slots": engram_slots,
            "engram_slots_56": engram_slots_56,
            "engram_gate_dim": engram_gate_dim,
        }),
    );
    Ok(())
}

fn require_bf16_shape(
    store: &WeightStore,
    name: &str,
    expected: &[usize],
    gpu: &dyn GpuBackend,
) -> Result<DenseWeight> {
    let t = store
        .get(name)
        .with_context(|| format!("ALDRISE Q4-DSpark-16: missing tensor `{name}`"))?;
    ensure!(
        t.shape == expected,
        "ALDRISE Q4-DSpark-16 tensor `{name}` expected shape {expected:?}, got {:?}",
        t.shape
    );
    dense_auto(store, name, gpu).with_context(|| format!("ALDRISE Q4-DSpark-16: load `{name}`"))
}

fn read_f32_scalar(
    store: &WeightStore,
    name: &str,
    default_val: f32,
    gpu: &dyn GpuBackend,
) -> Result<f32> {
    if !store.contains(name) {
        return Ok(default_val);
    }
    let t = store.get(name)?;
    ensure!(
        t.dtype == WeightDtype::FP32 && (t.shape.is_empty() || t.shape == [1]),
        "ALDRISE Q4-DSpark-16 scalar `{name}` expected F32 [1], got {:?} {:?}",
        t.dtype,
        t.shape
    );
    let mut buf = [0u8; 4];
    gpu.copy_d2h(t.ptr, &mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

/// Load an ALDRISE `Q4-DSpark-16` safetensors checkpoint into [`DflashWeights`].
pub(super) fn load_aldrise_q4_dspark16_weights(
    store: &WeightStore,
    config: &DflashConfig,
    gpu: &dyn GpuBackend,
) -> Result<Option<DflashWeights>> {
    let Some(spec) = config.aldrise_dspark16.as_ref() else {
        return Ok(None);
    };
    let prefix = if store.contains("model.fc.weight") {
        "model."
    } else {
        ""
    };
    let sub = config
        .dflash_config
        .as_ref()
        .context("ALDRISE Q4-DSpark-16 missing normalized dflash_config")?;
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    let q_out = config.num_attention_heads * config.head_dim;
    let kv_out = config.num_key_value_heads * config.head_dim;
    let hd = config.head_dim;
    let v_sub = spec.draft_vocab_size;
    let v_full = config.vocab_size;
    let rank = spec.selector_rank;
    ensure!(
        rank == 256 && v_sub > 0 && v_sub <= v_full,
        "ALDRISE Q4-DSpark-16 invalid selector geometry (rank={rank}, v_sub={v_sub}, v_full={v_full})"
    );

    let fc_in = sub.target_layer_ids.len() * h;
    let fc = require_bf16_shape(store, &format!("{prefix}fc.weight"), &[h, fc_in], gpu)?;
    let hidden_norm = require_bf16_shape(store, &format!("{prefix}hidden_norm.weight"), &[h], gpu)?;
    let norm = require_bf16_shape(store, &format!("{prefix}norm.weight"), &[h], gpu)?;

    let fc_hc4_name = format!("{prefix}fc_hc4.weight");
    let fc_hc4 = if store.contains(&fc_hc4_name) {
        Some(require_bf16_shape(store, &fc_hc4_name, &[h, 4 * h], gpu)?)
    } else {
        ensure!(
            !spec.has_fc_hc4,
            "ALDRISE Q4-DSpark-16 config sets has_fc_hc4=true but `{fc_hc4_name}` is missing"
        );
        None
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let lp = format!("{prefix}layers.{i}");
        let attention_conv = conv::load_conv(store, &format!("{lp}.attention_conv"), config, gpu)?;
        let mlp_conv = conv::load_conv(store, &format!("{lp}.mlp_conv"), config, gpu)?;
        layers.push(DflashLayerWeights {
            input_layernorm: require_bf16_shape(
                store,
                &format!("{lp}.input_layernorm.weight"),
                &[h],
                gpu,
            )?,
            post_attention_layernorm: require_bf16_shape(
                store,
                &format!("{lp}.post_attention_layernorm.weight"),
                &[h],
                gpu,
            )?,
            q_proj: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.q_proj.weight"),
                &[q_out, h],
                gpu,
            )?,
            k_proj: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.k_proj.weight"),
                &[kv_out, h],
                gpu,
            )?,
            v_proj: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.v_proj.weight"),
                &[kv_out, h],
                gpu,
            )?,
            o_proj: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.o_proj.weight"),
                &[h, q_out],
                gpu,
            )?,
            q_norm: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.q_norm.weight"),
                &[hd],
                gpu,
            )?,
            k_norm: require_bf16_shape(
                store,
                &format!("{lp}.self_attn.k_norm.weight"),
                &[hd],
                gpu,
            )?,
            gate_proj: require_bf16_shape(
                store,
                &format!("{lp}.mlp.gate_proj.weight"),
                &[inter, h],
                gpu,
            )?,
            up_proj: require_bf16_shape(
                store,
                &format!("{lp}.mlp.up_proj.weight"),
                &[inter, h],
                gpu,
            )?,
            down_proj: require_bf16_shape(
                store,
                &format!("{lp}.mlp.down_proj.weight"),
                &[h, inter],
                gpu,
            )?,
            attention_sink_bias: None,
            attention_conv,
            mlp_conv,
        });
    }

    let lm_head = require_bf16_shape(store, &format!("{prefix}lm_head.weight"), &[v_sub, h], gpu)?;
    let sub_ids_t = store
        .get(&format!("{prefix}sub_ids"))
        .context("ALDRISE Q4-DSpark-16: missing `sub_ids`")?;
    ensure!(
        sub_ids_t.shape == [v_sub] && sub_ids_t.dtype.byte_size() == 4,
        "ALDRISE Q4-DSpark-16 `sub_ids` expected 4-byte [{v_sub}], got {:?} {:?}",
        sub_ids_t.dtype,
        sub_ids_t.shape
    );
    let sel_hidden_proj = require_bf16_shape(
        store,
        &format!("{prefix}sel_hidden_proj.weight"),
        &[rank, h],
        gpu,
    )?;
    let sel_pred_cb = require_bf16_shape(
        store,
        &format!("{prefix}sel_pred_cb.weight"),
        &[v_full, rank],
        gpu,
    )?;
    let sel_succ_cb = require_bf16_shape(
        store,
        &format!("{prefix}sel_succ_cb.weight"),
        &[v_sub, rank],
        gpu,
    )?;

    let eng_names = [
        "engram.e3_0.weight",
        "engram.e3_1.weight",
        "engram.e4_0.weight",
        "engram.e4_1.weight",
        "engram.e5_0.weight",
        "engram.e5_1.weight",
        "engram.e6_0.weight",
        "engram.e6_1.weight",
    ];
    let engram = if store.contains(&format!("{prefix}{}", eng_names[0])) {
        let slots_34 = store.get(&format!("{prefix}{}", eng_names[0]))?.shape[0];
        let slots_56 = store.get(&format!("{prefix}{}", eng_names[4]))?.shape[0];
        ensure!(
            slots_34.is_power_of_two() && slots_56.is_power_of_two(),
            "ALDRISE Q4-DSpark-16 engram slot counts must be powers of two ({slots_34}/{slots_56})"
        );
        let mut tables = [DenseWeight {
            weight: DevicePtr::NULL,
        }; 8];
        for (idx, name) in eng_names.iter().enumerate() {
            let slots = if idx < 4 { slots_34 } else { slots_56 };
            tables[idx] =
                require_bf16_shape(store, &format!("{prefix}{name}"), &[slots, rank], gpu)?;
        }
        let gate_dim = store
            .get(&format!("{prefix}engram.q_proj.weight"))
            .context("ALDRISE Q4-DSpark-16: missing `engram.q_proj.weight`")?
            .shape
            .first()
            .copied()
            .unwrap_or(0);
        ensure!(
            gate_dim == 64,
            "ALDRISE Q4-DSpark-16 WideEngram-56 requires engram_gate_dim=64, got {gate_dim}"
        );
        Some(WideEngram56Weights {
            tables,
            q_proj: require_bf16_shape(
                store,
                &format!("{prefix}engram.q_proj.weight"),
                &[gate_dim, h],
                gpu,
            )?,
            q_proj_56: require_bf16_shape(
                store,
                &format!("{prefix}engram.q_proj_56.weight"),
                &[gate_dim, h],
                gpu,
            )?,
            k_proj: require_bf16_shape(
                store,
                &format!("{prefix}engram.k_proj.weight"),
                &[gate_dim, rank],
                gpu,
            )?,
            k_proj_56: require_bf16_shape(
                store,
                &format!("{prefix}engram.k_proj_56.weight"),
                &[gate_dim, rank],
                gpu,
            )?,
            gate_scale: read_f32_scalar(store, &format!("{prefix}engram.gate_scale"), 4.0, gpu)?,
            gate_bias: read_f32_scalar(store, &format!("{prefix}engram.gate_bias"), 0.0, gpu)?,
            gate_scale_56: read_f32_scalar(
                store,
                &format!("{prefix}engram.gate_scale_56"),
                4.0,
                gpu,
            )?,
            gate_bias_56: read_f32_scalar(
                store,
                &format!("{prefix}engram.gate_bias_56"),
                0.0,
                gpu,
            )?,
            slots_34,
            slots_56,
            gate_dim,
        })
    } else {
        None
    };

    tracing::info!(
        "ALDRISE Q4-DSpark-16 weights loaded: {} layers, hidden={}, vocab={} (sub={}), \
         block_size={}, target_layers={:?}, fc_hc4={}, engram56={}, rank={}",
        layers.len(),
        h,
        v_full,
        v_sub,
        config.block_size(),
        sub.target_layer_ids,
        fc_hc4.is_some(),
        engram.is_some(),
        rank,
    );

    Ok(Some(DflashWeights {
        config: config.clone(),
        fc,
        hidden_norm,
        norm,
        layers,
        draft_id_to_target_id: None,
        markov_w1: None,
        markov_w2: None,
        markov_rank: 0,
        embed_tokens: None,
        candidate_selector: None,
        lm_head: None,
        dspine: None,
        inkling: None,
        inkling_tap_norm: None,
        dspark16: Some(AldriseDSpark16Weights {
            fc_hc4,
            lm_head,
            sub_ids: sub_ids_t.ptr,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            engram,
            draft_vocab_size: v_sub,
            full_vocab_size: v_full,
            selector_rank: rank,
        }),
    }))
}
