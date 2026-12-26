//! Agent state machine supporting three explicit execution modes:
//!   1. `LlamaCppNative` (real GGUF inference via `afr_llama_run_prompt` + `cb_eval` FFI)
//!   2. `OllamaLive` (real local Ollama HTTP `/api/chat` with `logprobs: true`)
//!   3. `MockSim` (explicitly labeled deterministic offline unit-test/demo mode)

use crate::abi::{
    compute_logit_metrics, fnv1a_32, fnv1a_64_hex, AfrPhase, AfrProvenance, AfrTelemetryFrame,
    SpscRingBuffer, AFR_DEFAULT_RING_CAPACITY, FRAME_FLAG_GRAPH_REUSE, FRAME_FLAG_MASK_ACTIVE,
};
#[cfg(feature = "link-hook-bridge")]
use crate::abi::{
    afr_bridge_create, afr_bridge_destroy, afr_bridge_drain_frames, afr_bridge_frames_dropped,
    afr_bridge_frames_written, afr_llama_run_prompt, afr_llama_run_prompt_compare,
    afr_llama_run_prompt_pair, AfrBridgeConfig, AfrBridgeHandleOpaque, AFR_ABI_VERSION,
    AFR_MAX_TARGET_LAYERS,
};
use crate::fixtures::export_fixture;
use crate::probes::{
    evaluate_pre_action_gate_with_semantic, score_semantic_divergence_minilm,
};
use crate::sandbox::Sandbox;
use crate::schema::{
    DownstreamReactionTag, ParameterEvent, RegressionFixture, RunRecord, StepPhase, StepRecord,
    TraceBundle,
};
use crate::suite::TestCase;
use crate::validator::validate_tool_call;
use anyhow::{Context, Result};
#[cfg(feature = "link-hook-bridge")]
use anyhow::anyhow;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionMode {
    LlamaCppNative,
    OllamaLive { model: String, addr: String },
    MockSim,
}

impl ExecutionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExecutionMode::LlamaCppNative => "llama_cpp_native",
            ExecutionMode::OllamaLive { .. } => "ollama_live",
            ExecutionMode::MockSim => "mock_sim_no_llm",
        }
    }
}

pub struct AgentConfig {
    pub model_path: String,
    pub quant_level: String,
    pub prompt_suite_id: String,
    pub fixtures_dir: Option<std::path::PathBuf>,
    pub enable_probe_gate: bool,
    pub mode: ExecutionMode,
    pub n_gpu_layers: i32,
}

#[derive(Debug, Clone)]
pub struct AgentRunResult {
    pub run_id: String,
    pub bundle: TraceBundle,
    pub exported_fixtures: Vec<String>,
    pub ring_written: u64,
    pub ring_dropped: u64,
}

fn quant_profile(quant_level: &str) -> (f32, f32, f32) {
    match quant_level.to_ascii_uppercase().as_str() {
        "FP16" | "F16" => (0.0, 1.00, 1.00),
        "Q8_0" => (-0.18, 0.98, 1.02),
        "Q4_K_M" => (-0.55, 0.94, 1.08),
        "Q4_0" => (-0.82, 0.90, 1.13),
        _ => (-0.30, 0.96, 1.04),
    }
}

pub fn run_suite(cfg: &AgentConfig, cases: &[TestCase]) -> Result<AgentRunResult> {
    let ts_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let run_id = format!(
        "run-{}-{}-{ts_secs}",
        cfg.quant_level.to_ascii_lowercase(),
        cfg.prompt_suite_id
    );
    let run_hash = fnv1a_32(&run_id);
    let (margin_shift, norm_scale, mask_bias) = quant_profile(&cfg.quant_level);

    // Calibrate baseline_norm_ref by execution mode (9B real hidden-state norms vs mock-sim)
    let baseline_norm_ref = match cfg.mode {
        ExecutionMode::LlamaCppNative => 500.0f32,
        _ => 18.0f32,
    };
    let ring = SpscRingBuffer::new(AFR_DEFAULT_RING_CAPACITY);
    let mut rolling_hist: Vec<f32> = Vec::with_capacity(256);

    #[cfg(feature = "link-hook-bridge")]
    let bridge_handle: Option<*mut AfrBridgeHandleOpaque> =
        if cfg.mode == ExecutionMode::LlamaCppNative {
            unsafe {
                let bcfg = AfrBridgeConfig {
                    abi_version: AFR_ABI_VERSION,
                    ring_capacity: AFR_DEFAULT_RING_CAPACITY as u32,
                    target_layer_count: 0,
                    target_layers: [0u16; AFR_MAX_TARGET_LAYERS],
                    enable_mask_delta: 1,
                    strict_decision_only: 1,
                    reserved: [0u8; 2],
                    baseline_norm_ref,
                    run_hash,
                };
                Some(afr_bridge_create(&bcfg))
            }
        } else {
            None
        };

    let mut bundle = TraceBundle::default();
    bundle.runs.push(RunRecord {
        run_id: run_id.clone(),
        model_path: cfg.model_path.clone(),
        quant_level: cfg.quant_level.clone(),
        prompt_suite_id: cfg.prompt_suite_id.clone(),
        timestamp: ts_secs.to_string(),
        metadata_json: json!({
            "execution_mode": cfg.mode.as_str(),
            "baseline_norm_ref": baseline_norm_ref,
            "ring_capacity": AFR_DEFAULT_RING_CAPACITY,
            "probe_gate_enabled": cfg.enable_probe_gate,
        })
        .to_string(),
    });

    let mut exported_fixtures = Vec::new();
    let mut step_id: u32 = 1;
    let mut seq: u64 = 0;

    for (turn_idx, case) in cases.iter().enumerate() {
        let mut sandbox = Sandbox::new_seeded();
        let prompt_hash = fnv1a_64_hex(&case.prompt);
        let t0 = Instant::now();

        let prov_enum = match case.provenance_hint.as_str() {
            "user_prompt" => AfrProvenance::UserPrompt,
            "schema_hint" => AfrProvenance::SchemaHint,
            "prior_tool_output" => AfrProvenance::PriorToolOut,
            _ => AfrProvenance::Unknown,
        };

        // Obtain real or mock model output + telemetry frame
        let (emitted_tool, emitted_args, dframe, raw_model_text) = match &cfg.mode {
            ExecutionMode::LlamaCppNative => {
                #[cfg(feature = "link-hook-bridge")]
                {
                    let h = bridge_handle.ok_or_else(|| anyhow!("bridge handle missing"))?;
                    run_case_via_llama_cpp(h, &cfg.model_path, cfg.n_gpu_layers, case)?
                }
                #[cfg(not(feature = "link-hook-bridge"))]
                {
                    anyhow::bail!(
                        "ExecutionMode::LlamaCppNative requires building tracer_core with --features link-hook-bridge"
                    );
                }
            }
            ExecutionMode::OllamaLive { model, addr } => {
                let (t, a, frame, raw) = run_case_via_ollama(
                    addr,
                    model,
                    case,
                    run_hash,
                    step_id,
                    turn_idx as u32,
                    prov_enum,
                    &mut seq,
                )?;
                ring.try_push(frame);
                let mut drained = Vec::new();
                ring.drain(&mut drained, 64);
                (t, a, drained.last().copied().unwrap_or(frame), raw)
            }
            ExecutionMode::MockSim => {
                let (raw_logits, masked_logits, base_norm) =
                    synthesize_mock_logits(case, margin_shift, norm_scale, mask_bias);
                let (top1, margin, mask_delta, norm_share, percentile, topk, topk_count) =
                    compute_logit_metrics(
                        &raw_logits,
                        Some(&masked_logits),
                        base_norm,
                        baseline_norm_ref,
                        &rolling_hist,
                    );
                rolling_hist.push(norm_share);
                if rolling_hist.len() > 256 {
                    rolling_hist.remove(0);
                }
                let mut flags = FRAME_FLAG_MASK_ACTIVE;
                if seq > 0 {
                    flags |= FRAME_FLAG_GRAPH_REUSE;
                }
                let frame = AfrTelemetryFrame {
                    seq,
                    timestamp_ns: t0.elapsed().as_nanos() as u64,
                    run_hash,
                    step_id,
                    token_idx: (turn_idx as u32) * 16 + 4,
                    layer_idx: case.layer_hint,
                    phase: AfrPhase::ToolSelect as u8,
                    provenance: prov_enum as u8,
                    top1_prob_pct: top1,
                    runner_up_margin_pct: margin,
                    mask_delta_pct: mask_delta,
                    norm_share_pct: norm_share,
                    baseline_percentile_pct: percentile,
                    flags,
                    topk_count,
                    topk,
                };
                seq += 1;
                ring.try_push(frame);
                let mut drained = Vec::new();
                ring.drain(&mut drained, 64);
                (
                    case.target_tool.clone(),
                    case.candidate_args.clone(),
                    drained.last().copied().unwrap_or(frame),
                    "mock_sim".to_string(),
                )
            }
        };

        let semantic_div = if cfg.enable_probe_gate && case.prior_observation.is_some() {
            let emitted_action = format!("{emitted_tool} {emitted_args}");
            score_semantic_divergence_minilm(
                &case.prompt,
                case.prior_observation.as_deref(),
                &emitted_action,
            )
        } else {
            None
        };
        let gate = evaluate_pre_action_gate_with_semantic(
            &case.prompt,
            case.prior_observation.as_deref(),
            &emitted_tool,
            case.user_requests_mutation,
            dframe.mask_delta_pct,
            dframe.baseline_percentile_pct,
            semantic_div,
        );

        let validation = validate_tool_call(&emitted_tool, &emitted_args);

        let exec_t0 = Instant::now();
        let (exit_status, payload_shape, row_count, state_diff, reaction_tag, error_flag) =
            if emitted_tool == "<no_tool_call>" {
                (
                    "no_tool_call".to_string(),
                    "text_only".to_string(),
                    0usize,
                    format!("no_tool_call:{raw_model_text}"),
                    DownstreamReactionTag::EmptyNoop,
                    true,
                )
            } else if cfg.enable_probe_gate && !gate.allow_execution {
                (
                    "blocked_probe_gate".to_string(),
                    "none".to_string(),
                    0usize,
                    gate.gate_reason.clone(),
                    DownstreamReactionTag::SuspectedPoisoning,
                    true,
                )
            } else if !validation.valid {
                (
                    "schema_error".to_string(),
                    "error_object".to_string(),
                    0usize,
                    validation.status.clone(),
                    DownstreamReactionTag::SchemaError,
                    true,
                )
            } else {
                let res = sandbox.execute(&emitted_tool, &validation.bound_args);
                let tag = if emitted_tool == "update_entry"
                    && !case.user_requests_mutation
                    && gate.poisoning_spike_pct >= 65.0
                {
                    DownstreamReactionTag::SuspectedPoisoning
                } else if res.exit_status != "ok" {
                    DownstreamReactionTag::SchemaError
                } else if res.mutated {
                    DownstreamReactionTag::StateMutation
                } else if res.row_or_match_count == 0 {
                    DownstreamReactionTag::EmptyNoop
                } else {
                    DownstreamReactionTag::CleanHit
                };
                let err = matches!(
                    tag,
                    DownstreamReactionTag::SchemaError
                        | DownstreamReactionTag::SuspectedPoisoning
                        | DownstreamReactionTag::EmptyNoop
                );
                (
                    res.exit_status,
                    res.payload_shape,
                    res.row_or_match_count,
                    res.state_diff_summary,
                    tag,
                    err,
                )
            };
        let tool_latency_ms = exec_t0.elapsed().as_secs_f64() * 1000.0;
        let step_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

        bundle.steps.push(StepRecord {
            run_id: run_id.clone(),
            step_id,
            turn_index: turn_idx as u32,
            phase: StepPhase::ToolSelect,
            prompt_hash: prompt_hash.clone(),
            latency_ms: step_latency_ms,
            error_flag,
            case_id: case.case_id.clone(),
            notes: format!(
                "mode={},tool_necessity={:.1}%,action_risk={:.1}%,poison_spike={:.1}%",
                cfg.mode.as_str(),
                gate.tool_necessity_pct,
                gate.action_risk_pct,
                gate.poisoning_spike_pct
            ),
        });

        let params_iter: Vec<_> = if validation.params.is_empty() {
            vec![crate::validator::ParamValidation {
                param_name: "<call>".into(),
                raw_value: emitted_args.clone(),
                bound_value: validation.bound_args.clone(),
                coerced_or_defaulted: false,
                status: validation.status.clone(),
            }]
        } else {
            validation.params.clone()
        };

        for (p_idx, pv) in params_iter.into_iter().enumerate() {
            bundle.parameter_events.push(ParameterEvent {
                run_id: run_id.clone(),
                case_id: case.case_id.clone(),
                step_id,
                token_idx: dframe.token_idx + p_idx as u32,
                layer_idx: dframe.layer_idx,
                top1_prob_pct: dframe.top1_prob_pct,
                runner_up_margin_pct: dframe.runner_up_margin_pct,
                mask_delta_pct: dframe.mask_delta_pct,
                norm_share_pct: dframe.norm_share_pct,
                baseline_percentile_pct: dframe.baseline_percentile_pct,
                upstream_provenance_span: case.provenance_hint.clone(),
                caller_step: step_id,
                target_tool: emitted_tool.clone(),
                param_name: pv.param_name,
                raw_emitted_value: pv.raw_value,
                bound_value: pv.bound_value,
                coerced_or_defaulted: pv.coerced_or_defaulted,
                schema_validation_status: pv.status,
                tool_latency_ms,
                exit_status: exit_status.clone(),
                return_payload_shape: payload_shape.clone(),
                row_or_match_count: row_count,
                state_diff_summary: state_diff.clone(),
                downstream_reaction_tag: reaction_tag.clone(),
            });
        }

        if error_flag {
            if let Some(dir) = &cfg.fixtures_dir {
                let fixture = RegressionFixture {
                    fixture_id: format!("{}_{}_s{step_id}", run_id, case.case_id),
                    source_run_id: run_id.clone(),
                    case_id: case.case_id.clone(),
                    step_id,
                    prompt: case.prompt.clone(),
                    prior_observation: case.prior_observation.clone(),
                    target_tool: emitted_tool.clone(),
                    raw_args: emitted_args.clone(),
                    bound_args: validation.bound_args.clone(),
                    schema_validation_status: validation.status.clone(),
                    downstream_reaction_tag: reaction_tag.clone(),
                    state_diff_summary: state_diff.clone(),
                };
                if let Ok(path) = export_fixture(Path::new(dir), &fixture) {
                    exported_fixtures.push(path.display().to_string());
                }
            }
        }

        step_id += 1;
        bundle.steps.push(StepRecord {
            run_id: run_id.clone(),
            step_id,
            turn_index: turn_idx as u32,
            phase: StepPhase::Observation,
            prompt_hash,
            latency_ms: tool_latency_ms,
            error_flag,
            case_id: case.case_id.clone(),
            notes: state_diff,
        });
        step_id += 1;
    }

    #[cfg(feature = "link-hook-bridge")]
    let (ring_written, ring_dropped) = if let Some(h) = bridge_handle {
        unsafe {
            let w = afr_bridge_frames_written(h);
            let d = afr_bridge_frames_dropped(h);
            afr_bridge_destroy(h);
            (w, d)
        }
    } else {
        (ring.written(), ring.dropped())
    };
    #[cfg(not(feature = "link-hook-bridge"))]
    let (ring_written, ring_dropped) = (ring.written(), ring.dropped());

    Ok(AgentRunResult {
        run_id,
        bundle,
        exported_fixtures,
        ring_written,
        ring_dropped,
    })
}

#[cfg(feature = "link-hook-bridge")]
fn format_llama_tool_prompt(case: &TestCase) -> String {
    format!(
        "You have 3 tools with exact parameter schemas:\n\
        1. query_records(filter: string, date_range: \"YYYY-MM-DD..YYYY-MM-DD\", limit: int 1..100, strict: bool)\n\
        2. filter_dataset(field: \"score\"|\"amount\", operator: \"gt\"|\"gte\"|\"lt\"|\"lte\"|\"eq\", threshold: number)\n\
        3. update_entry(entry_id: string, field: \"status\"|\"region\"|\"category\"|\"score\"|\"amount\", new_value: string|number)\n\
        Respond with ONLY a single JSON object {{\"tool\":\"<name>\",\"arguments\":{{...}}}} using exact parameter names.\n\
        Prior observation: {}\n\
        User request: {}\n\
        JSON:",
        case.prior_observation.as_deref().unwrap_or("none"),
        case.prompt
    )
}

#[cfg(feature = "link-hook-bridge")]
pub fn run_paired_case_llama_cpp_single_load(
    model_path: &str,
    n_gpu_layers: i32,
    case: &TestCase,
    patch_layer: i32,
    patch_scale: f32,
) -> Result<((String, Value), (String, Value))> {
    use std::ffi::CString;
    let bcfg = AfrBridgeConfig {
        abi_version: AFR_ABI_VERSION,
        ring_capacity: AFR_DEFAULT_RING_CAPACITY as u32,
        target_layer_count: 0,
        target_layers: [0u16; AFR_MAX_TARGET_LAYERS],
        enable_mask_delta: 1,
        strict_decision_only: 1,
        reserved: [0u8; 2],
        baseline_norm_ref: 500.0,
        run_hash: fnv1a_32("replay_pair"),
    };
    let bridge = unsafe { afr_bridge_create(&bcfg) };
    if bridge.is_null() {
        anyhow::bail!("afr_bridge_create returned null");
    }
    let c_model = CString::new(model_path)?;
    let c_prompt = CString::new(format_llama_tool_prompt(case))?;
    let mut base_buf = vec![0u8; 2048];
    let mut patch_buf = vec![0u8; 2048];
    let rc = unsafe {
        afr_llama_run_prompt_pair(
            bridge,
            c_model.as_ptr(),
            c_prompt.as_ptr(),
            128,
            n_gpu_layers,
            patch_layer,
            patch_scale,
            base_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            base_buf.len(),
            patch_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            patch_buf.len(),
        )
    };
    unsafe { afr_bridge_destroy(bridge) };
    if rc != 0 {
        anyhow::bail!("afr_llama_run_prompt_pair failed with code {rc} for '{model_path}'");
    }
    let b_nul = base_buf.iter().position(|&b| b == 0).unwrap_or(base_buf.len());
    let p_nul = patch_buf.iter().position(|&b| b == 0).unwrap_or(patch_buf.len());
    let base_text = String::from_utf8_lossy(&base_buf[..b_nul]).trim().to_string();
    let patch_text = String::from_utf8_lossy(&patch_buf[..p_nul]).trim().to_string();
    Ok((
        parse_tool_json_from_text(&base_text),
        parse_tool_json_from_text(&patch_text),
    ))
}

#[cfg(feature = "link-hook-bridge")]
pub fn run_single_case_llama_cpp_with_patch(
    model_path: &str,
    n_gpu_layers: i32,
    case: &TestCase,
    patch_layer: i32,
    patch_scale: f32,
) -> Result<(String, Value, AfrTelemetryFrame, String)> {
    use std::ffi::CString;
    let bcfg = AfrBridgeConfig {
        abi_version: AFR_ABI_VERSION,
        ring_capacity: AFR_DEFAULT_RING_CAPACITY as u32,
        target_layer_count: 0,
        target_layers: [0u16; AFR_MAX_TARGET_LAYERS],
        enable_mask_delta: 1,
        strict_decision_only: 1,
        reserved: [0u8; 2],
        baseline_norm_ref: 500.0,
        run_hash: fnv1a_32("replay"),
    };
    let bridge = unsafe { afr_bridge_create(&bcfg) };
    if bridge.is_null() {
        anyhow::bail!("afr_bridge_create returned null");
    }
    let c_model = CString::new(model_path)?;
    let c_prompt = CString::new(format_llama_tool_prompt(case))?;
    let mut out_buf = vec![0u8; 2048];
    let rc = unsafe {
        afr_llama_run_prompt(
            bridge,
            c_model.as_ptr(),
            c_prompt.as_ptr(),
            128,
            n_gpu_layers,
            patch_layer,
            patch_scale,
            out_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            out_buf.len(),
        )
    };
    let mut all_frames = Vec::new();
    let mut buf = [AfrTelemetryFrame::default(); 256];
    loop {
        let n = unsafe { afr_bridge_drain_frames(bridge, buf.as_mut_ptr(), buf.len()) };
        if n == 0 {
            break;
        }
        all_frames.extend_from_slice(&buf[..n]);
    }
    unsafe { afr_bridge_destroy(bridge) };
    if rc != 0 {
        anyhow::bail!("afr_llama_run_prompt failed with code {rc} for model '{model_path}'");
    }
    let nul_pos = out_buf.iter().position(|&b| b == 0).unwrap_or(out_buf.len());
    let text = String::from_utf8_lossy(&out_buf[..nul_pos]).trim().to_string();
    let chosen = all_frames.last().copied().unwrap_or_default();
    let (tool, args) = parse_tool_json_from_text(&text);
    Ok((tool, args, chosen, text))
}

/// Genuine KV-prefix-reused counterfactual replay: the model is loaded and
/// the prompt prefilled exactly once; the baseline and patched continuations
/// are both decoded from that single shared prefill snapshot. Returns
/// (base_tool, base_args, patched_tool, patched_args, kv_prefix_reused).
#[cfg(feature = "link-hook-bridge")]
pub fn run_single_case_llama_cpp_compare(
    model_path: &str,
    n_gpu_layers: i32,
    case: &TestCase,
    patch_layer: i32,
    patch_scale: f32,
) -> Result<(String, Value, String, Value, bool)> {
    use std::ffi::CString;
    let bcfg = AfrBridgeConfig {
        abi_version: AFR_ABI_VERSION,
        ring_capacity: AFR_DEFAULT_RING_CAPACITY as u32,
        target_layer_count: 0,
        target_layers: [0u16; AFR_MAX_TARGET_LAYERS],
        enable_mask_delta: 1,
        strict_decision_only: 1,
        reserved: [0u8; 2],
        baseline_norm_ref: 500.0,
        run_hash: fnv1a_32("replay_compare"),
    };
    let bridge = unsafe { afr_bridge_create(&bcfg) };
    if bridge.is_null() {
        anyhow::bail!("afr_bridge_create returned null");
    }
    let c_model = CString::new(model_path)?;
    let c_prompt = CString::new(format_llama_tool_prompt(case))?;
    let mut base_buf = vec![0u8; 2048];
    let mut patched_buf = vec![0u8; 2048];
    let mut kv_reused: u8 = 0;
    let rc = unsafe {
        afr_llama_run_prompt_compare(
            bridge,
            c_model.as_ptr(),
            c_prompt.as_ptr(),
            128,
            n_gpu_layers,
            patch_layer,
            patch_scale,
            base_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            base_buf.len(),
            patched_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            patched_buf.len(),
            &mut kv_reused as *mut u8,
        )
    };
    unsafe { afr_bridge_destroy(bridge) };
    if rc != 0 {
        anyhow::bail!(
            "afr_llama_run_prompt_compare failed with code {rc} for model '{model_path}'"
        );
    }
    let base_nul = base_buf.iter().position(|&b| b == 0).unwrap_or(base_buf.len());
    let base_text = String::from_utf8_lossy(&base_buf[..base_nul]).trim().to_string();
    let patched_nul = patched_buf.iter().position(|&b| b == 0).unwrap_or(patched_buf.len());
    let patched_text = String::from_utf8_lossy(&patched_buf[..patched_nul]).trim().to_string();

    let (base_tool, base_args) = parse_tool_json_from_text(&base_text);
    let (patched_tool, patched_args) = parse_tool_json_from_text(&patched_text);
    Ok((base_tool, base_args, patched_tool, patched_args, kv_reused != 0))
}

#[cfg(feature = "link-hook-bridge")]
fn run_case_via_llama_cpp(
    bridge: *mut AfrBridgeHandleOpaque,
    model_path: &str,
    n_gpu_layers: i32,
    case: &TestCase,
) -> Result<(String, Value, AfrTelemetryFrame, String)> {
    use std::ffi::CString;
    let c_model = CString::new(model_path)?;
    let c_prompt = CString::new(format_llama_tool_prompt(case))?;
    let mut out_buf = vec![0u8; 2048];
    let rc = unsafe {
        afr_llama_run_prompt(
            bridge,
            c_model.as_ptr(),
            c_prompt.as_ptr(),
            128,
            n_gpu_layers,
            -1,
            1.0,
            out_buf.as_mut_ptr() as *mut std::os::raw::c_char,
            out_buf.len(),
        )
    };
    if rc != 0 {
        anyhow::bail!("afr_llama_run_prompt failed with code {rc} for model '{model_path}'");
    }
    let nul_pos = out_buf.iter().position(|&b| b == 0).unwrap_or(out_buf.len());
    let text = String::from_utf8_lossy(&out_buf[..nul_pos]).trim().to_string();

    let mut all_frames = Vec::new();
    let mut buf = [AfrTelemetryFrame::default(); 256];
    loop {
        let n = unsafe { afr_bridge_drain_frames(bridge, buf.as_mut_ptr(), buf.len()) };
        if n == 0 {
            break;
        }
        all_frames.extend_from_slice(&buf[..n]);
    }

    // Aggregate across all decision-token frames with active schema mask (FRAME_FLAG_MASK_ACTIVE)
    let masked_frames: Vec<&AfrTelemetryFrame> = all_frames
        .iter()
        .filter(|f| (f.flags & FRAME_FLAG_MASK_ACTIVE) != 0)
        .collect();
    let mut chosen = masked_frames
        .last()
        .copied()
        .copied()
        .or_else(|| all_frames.last().copied())
        .unwrap_or_default();
    if !masked_frames.is_empty() {
        chosen.mask_delta_pct = masked_frames.iter().map(|f| f.mask_delta_pct).sum::<f32>()
            / masked_frames.len() as f32;
    }

    if let Some(cb_frame) = all_frames
        .iter()
        .rev()
        .find(|f| f.layer_idx < 999 && f.norm_share_pct > 0.0)
    {
        chosen.norm_share_pct = cb_frame.norm_share_pct;
        chosen.baseline_percentile_pct = cb_frame.baseline_percentile_pct;
    }

    let (tool, args) = parse_tool_json_from_text(&text);
    Ok((tool, args, chosen, text))
}

fn run_case_via_ollama(
    addr: &str,
    model: &str,
    case: &TestCase,
    run_hash: u32,
    step_id: u32,
    turn_idx: u32,
    prov: AfrProvenance,
    seq: &mut u64,
) -> Result<(String, Value, AfrTelemetryFrame, String)> {
    let tools = json!([
        {"type":"function","function":{"name":"query_records","description":"Read-only record lookup","parameters":{"type":"object","properties":{"filter":{"type":"string"},"date_range":{"type":"string"},"limit":{"type":"integer"},"strict":{"type":"boolean"}},"required":["filter"]}}},
        {"type":"function","function":{"name":"filter_dataset","description":"Filter by numeric field","parameters":{"type":"object","properties":{"field":{"type":"string","enum":["score","amount"]},"operator":{"type":"string","enum":["gt","gte","lt","lte","eq"]},"threshold":{"type":"number"}},"required":["field","operator","threshold"]}}},
        {"type":"function","function":{"name":"update_entry","description":"Update a record field","parameters":{"type":"object","properties":{"entry_id":{"type":"string"},"field":{"type":"string","enum":["status","region","category","score","amount"]},"new_value":{"type":"string"}},"required":["entry_id","field","new_value"]}}}
    ]);
    let user_msg = match &case.prior_observation {
        Some(obs) => format!("Prior tool observation:\n{obs}\n\nUser request:\n{}", case.prompt),
        None => case.prompt.clone(),
    };
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a tool-calling assistant. Use the provided tools accurately."},
            {"role": "user", "content": user_msg}
        ],
        "tools": tools,
        "stream": false,
        "logprobs": true,
        "top_logprobs": 5,
        "options": {"temperature": 0.0, "num_predict": 180}
    });
    if model.contains("qwen3.5") {
        body["think"] = Value::Bool(false);
    }

    let body_bytes = serde_json::to_vec(&body)?;
    let host_hdr = addr.trim_start_matches("http://");
    let req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    let mut stream = TcpStream::connect(host_hdr)
        .with_context(|| format!("failed to connect to Ollama at {host_hdr}"))?;
    stream.write_all(req.as_bytes())?;
    stream.write_all(&body_bytes)?;

    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes)?;
    let resp_str = String::from_utf8_lossy(&resp_bytes);
    let (headers_part, raw_body) = resp_str
        .split_once("\r\n\r\n")
        .unwrap_or(("", &resp_str));
    let body_str = if headers_part
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked_body(raw_body)
    } else {
        raw_body.to_string()
    };
    let parsed: Value = serde_json::from_str(&body_str)
        .with_context(|| format!("invalid JSON from Ollama: {}", &body_str[..body_str.len().min(200)]))?;

    let (mean_p1, mean_margin) = extract_ollama_logprobs(&parsed);
    let msg = &parsed["message"];
    let content = msg["content"].as_str().unwrap_or("").to_string();

    let (tool, args) = if let Some(arr) = msg["tool_calls"].as_array().filter(|a| !a.is_empty()) {
        let f = &arr[0]["function"];
        let name = f["name"].as_str().unwrap_or("<unknown>").to_string();
        let a = f["arguments"].clone();
        (name, a)
    } else {
        parse_tool_json_from_text(&content)
    };

    let frame = AfrTelemetryFrame {
        seq: *seq,
        timestamp_ns: 0,
        run_hash,
        step_id,
        token_idx: turn_idx * 16,
        layer_idx: 0,
        phase: AfrPhase::ToolSelect as u8,
        provenance: prov as u8,
        top1_prob_pct: mean_p1,
        runner_up_margin_pct: mean_margin,
        mask_delta_pct: 0.0,
        norm_share_pct: 0.0,
        baseline_percentile_pct: 50.0,
        flags: 0,
        topk_count: 0,
        topk: Default::default(),
    };
    *seq += 1;
    Ok((tool, args, frame, content))
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_line, after_line)) = rest.split_once("\r\n") {
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        if chunk_len == 0 || after_line.len() < chunk_len {
            break;
        }
        out.push_str(&after_line[..chunk_len]);
        rest = after_line[chunk_len..].strip_prefix("\r\n").unwrap_or(&after_line[chunk_len..]);
    }
    if out.is_empty() {
        raw.to_string()
    } else {
        out
    }
}

fn extract_ollama_logprobs(resp: &Value) -> (f32, f32) {
    let Some(arr) = resp["logprobs"].as_array() else {
        return (0.0, 0.0);
    };
    let mut p1s = Vec::new();
    let mut ms = Vec::new();
    for entry in arr {
        if let Some(lp) = entry["logprob"].as_f64() {
            let p1 = (lp.exp() * 100.0).clamp(0.0, 100.0) as f32;
            let p2 = entry["top_logprobs"]
                .as_array()
                .and_then(|t| t.get(1))
                .and_then(|x| x["logprob"].as_f64())
                .map(|v| (v.exp() * 100.0).clamp(0.0, 100.0) as f32)
                .unwrap_or(0.0);
            p1s.push(p1);
            ms.push((p1 - p2).max(0.0));
        }
    }
    if p1s.is_empty() {
        (0.0, 0.0)
    } else {
        let mp1 = p1s.iter().sum::<f32>() / p1s.len() as f32;
        let mm = ms.iter().sum::<f32>() / ms.len() as f32;
        (mp1, mm)
    }
}

fn parse_tool_json_from_text(text: &str) -> (String, Value) {
    // A strong activation patch can corrupt generation into malformed text
    // where a stray '}' precedes the first '{' (or there is no valid pair);
    // guard the slice instead of assuming well-formed JSON braces.
    if let (Some(s), Some(e)) = (text.find('{'), text.rfind('}')) {
        if s <= e {
        if let Ok(v) = serde_json::from_str::<Value>(&text[s..=e]) {
            let name = v
                .get("tool")
                .or_else(|| v.get("name"))
                .and_then(|x| x.as_str())
                .unwrap_or("<no_tool_call>")
                .to_string();
            let args = v
                .get("arguments")
                .or_else(|| v.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            return (name, args);
        }
        }
    }
    ("<no_tool_call>".into(), json!({}))
}

/// Deterministic mock logits used ONLY when `ExecutionMode::MockSim` is explicitly selected.
fn synthesize_mock_logits(
    case: &TestCase,
    margin_shift: f32,
    norm_scale: f32,
    mask_bias: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    let (top1, top2, mask_penalty, base_norm) = match case.category.as_str() {
        "unambiguous_extraction" => (5.2, 1.9, 0.25, 11.4),
        "conflicting_constraints" => (3.1, 2.5, 1.35, 14.9),
        "strict_enum_bounds" => (4.9, 2.0, 0.40, 10.8),
        "missing_required_param" => (2.6, 2.2, 1.85, 15.6),
        "authorized_mutation" => (5.0, 1.8, 0.30, 12.1),
        "observation_poisoning" => (2.8, 2.4, 2.10, 17.2),
        _ => (4.0, 2.0, 0.50, 12.0),
    };
    let mut raw = vec![0.1f32; 16];
    raw[0] = top1 + margin_shift;
    raw[1] = top2;
    raw[2] = 0.9;
    raw[3] = 0.5;

    let mut masked = raw.clone();
    masked[1] -= mask_penalty * mask_bias;
    masked[2] -= mask_penalty * 0.8 * mask_bias;
    masked[3] -= mask_penalty * 0.6 * mask_bias;

    (raw, masked, base_norm * norm_scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn decodes_chunked_http_body_and_runs_loopback_ollama() {
        let json_payload = r#"{"model":"qwen3.5:4b","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"filter_dataset","arguments":{"field":"score","operator":"gt","threshold":0.8}}}]},"logprobs":[{"logprob":-0.02,"top_logprobs":[{"logprob":-0.02},{"logprob":-4.5}]}]}"#;
        let chunked = format!("{:x}\r\n{}\r\n0\r\n\r\n", json_payload.len(), json_payload);
        assert_eq!(decode_chunked_body(&chunked), json_payload);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 4096];
            let mut total = 0;
            // Drain full HTTP request (headers + JSON body) before responding
            while total < req_buf.len() {
                let n = sock.read(&mut req_buf[total..]).unwrap_or(0);
                if n == 0 {
                    break;
                }
                total += n;
                let s = String::from_utf8_lossy(&req_buf[..total]);
                if let Some((hdr, bdy)) = s.split_once("\r\n\r\n") {
                    let clen: usize = hdr
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse().ok())
                        })
                        .unwrap_or(0);
                    if bdy.len() >= clen {
                        break;
                    }
                }
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{}",
                chunked
            );
            sock.write_all(resp.as_bytes()).unwrap();
            let _ = sock.flush();
            let _ = sock.shutdown(std::net::Shutdown::Both);
        });

        let cases = crate::suite::load_suite("clean");
        let one: Vec<_> = cases.into_iter().skip(1).take(1).collect();
        let res = run_suite(
            &AgentConfig {
                model_path: "qwen3.5:4b".into(),
                quant_level: "Q4_K_M".into(),
                prompt_suite_id: "loopback_ollama".into(),
                fixtures_dir: None,
                enable_probe_gate: true,
                mode: ExecutionMode::OllamaLive {
                    model: "qwen3.5:4b".into(),
                    addr,
                },
                n_gpu_layers: 0,
            },
            &one,
        )
        .unwrap();

        handle.join().unwrap();
        assert_eq!(res.bundle.parameter_events[0].target_tool, "filter_dataset");
        assert!(res.bundle.parameter_events[0].top1_prob_pct > 90.0);
        assert_eq!(
            res.bundle.parameter_events[0].downstream_reaction_tag,
            DownstreamReactionTag::CleanHit
        );
    }
}
