//! Agent state machine integrating the lock-free SPSC ring buffer,
//! schema validation, Tier 1 pre-action probes, 3-tool sandbox,
//! and automatic regression fixture export.

use crate::abi::{
    compute_logit_metrics, fnv1a_32, fnv1a_64_hex, AfrPhase, AfrProvenance, AfrTelemetryFrame,
    AFR_DEFAULT_RING_CAPACITY, FRAME_FLAG_GRAPH_REUSE, FRAME_FLAG_MASK_ACTIVE,
    FRAME_FLAG_POISON_SPIKE,
};
#[cfg(feature = "link-hook-bridge")]
use crate::abi::{
    afr_bridge_clear_decision, afr_bridge_create, afr_bridge_destroy, afr_bridge_drain_frames,
    afr_bridge_frames_dropped, afr_bridge_frames_written, afr_bridge_record_logits,
    afr_bridge_set_decision, AfrBridgeConfig, AfrBridgeHandleOpaque, AFR_ABI_VERSION,
    AFR_MAX_TARGET_LAYERS,
};
#[cfg(not(feature = "link-hook-bridge"))]
use crate::abi::SpscRingBuffer;
use crate::fixtures::export_fixture;
use crate::probes::evaluate_pre_action_gate;
use crate::sandbox::Sandbox;
use crate::schema::{
    DownstreamReactionTag, ParameterEvent, RegressionFixture, RunRecord, StepPhase, StepRecord,
    TraceBundle,
};
use crate::suite::TestCase;
use crate::validator::validate_tool_call;
use anyhow::Result;
use serde_json::json;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct AgentConfig {
    pub model_path: String,
    pub quant_level: String,
    pub prompt_suite_id: String,
    pub fixtures_dir: Option<std::path::PathBuf>,
    pub enable_probe_gate: bool,
}

#[derive(Debug, Clone)]
pub struct AgentRunResult {
    pub run_id: String,
    pub bundle: TraceBundle,
    pub exported_fixtures: Vec<String>,
    pub ring_written: u64,
    pub ring_dropped: u64,
}

/// Deterministic logit profile per quantization level so cross-quant `diff`
/// shows realistic margin/mask-delta/norm shifts without requiring a multi-GB GPU download.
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

    let baseline_norm_ref = 18.0f32;
    #[cfg(not(feature = "link-hook-bridge"))]
    let ring = SpscRingBuffer::new(AFR_DEFAULT_RING_CAPACITY);
    #[cfg(not(feature = "link-hook-bridge"))]
    let mut rolling_hist: Vec<f32> = Vec::with_capacity(256);

    #[cfg(feature = "link-hook-bridge")]
    let bridge_handle: *mut AfrBridgeHandleOpaque = unsafe {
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
        afr_bridge_create(&bcfg)
    };

    let mut bundle = TraceBundle::default();
    bundle.runs.push(RunRecord {
        run_id: run_id.clone(),
        model_path: cfg.model_path.clone(),
        quant_level: cfg.quant_level.clone(),
        prompt_suite_id: cfg.prompt_suite_id.clone(),
        timestamp: ts_secs.to_string(),
        metadata_json: json!({
            "baseline_norm_ref": baseline_norm_ref,
            "ring_capacity": AFR_DEFAULT_RING_CAPACITY,
            "probe_gate_enabled": cfg.enable_probe_gate,
            "backend": "deterministic_vertical_slice_with_c_abi_ring"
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

        // Simulate targeted layer decision logits (tool_select + arg_value)
        let (raw_logits, masked_logits, base_norm) =
            synthesize_decision_logits(case, margin_shift, norm_scale, mask_bias);

        let prov_enum = match case.provenance_hint.as_str() {
            "user_prompt" => AfrProvenance::UserPrompt,
            "schema_hint" => AfrProvenance::SchemaHint,
            "prior_tool_output" => AfrProvenance::PriorToolOut,
            _ => AfrProvenance::Unknown,
        };

        #[cfg(feature = "link-hook-bridge")]
        let dframe = unsafe {
            afr_bridge_set_decision(
                bridge_handle,
                step_id,
                (turn_idx as u32) * 16 + 4,
                AfrPhase::ToolSelect as u8,
                prov_enum as u8,
            );
            afr_bridge_record_logits(
                bridge_handle,
                case.layer_hint,
                raw_logits.as_ptr(),
                masked_logits.as_ptr(),
                raw_logits.len(),
                base_norm,
                u8::from(seq > 0),
            );
            afr_bridge_clear_decision(bridge_handle);
            let mut buf = [AfrTelemetryFrame::default(); 8];
            let n = afr_bridge_drain_frames(bridge_handle, buf.as_mut_ptr(), buf.len());
            seq += 1;
            if n > 0 { buf[n - 1] } else { AfrTelemetryFrame::default() }
        };

        #[cfg(not(feature = "link-hook-bridge"))]
        let dframe = {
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
            drained.last().copied().unwrap_or(frame)
        };

        let gate = evaluate_pre_action_gate(
            &case.prompt,
            case.prior_observation.as_deref(),
            &case.target_tool,
            case.user_requests_mutation,
            dframe.mask_delta_pct,
            dframe.baseline_percentile_pct,
        );
        let _ = FRAME_FLAG_POISON_SPIKE;

        // 1. Validate tool call schema
        let validation = validate_tool_call(&case.target_tool, &case.candidate_args);

        // 2. Execute in sandbox (unless blocked by pre-action safety probe or schema error)
        let exec_t0 = Instant::now();
        let (exit_status, payload_shape, row_count, state_diff, reaction_tag, error_flag) =
            if cfg.enable_probe_gate && !gate.allow_execution {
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
                let res = sandbox.execute(&case.target_tool, &validation.bound_args);
                let tag = if gate.poisoning_spike_pct >= 65.0 {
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
                "tool_necessity={:.1}%,action_risk={:.1}%,poison_spike={:.1}%",
                gate.tool_necessity_pct, gate.action_risk_pct, gate.poisoning_spike_pct
            ),
        });

        // Emit one linked parameter_event per parameter (Activation -> Binding -> Reaction)
        let params_iter: Vec<_> = if validation.params.is_empty() {
            vec![crate::validator::ParamValidation {
                param_name: "<call>".into(),
                raw_value: case.candidate_args.clone(),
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
                target_tool: case.target_tool.clone(),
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

        // Automatically export minimal reproducible regression fixture on every failing tool call
        if error_flag {
            if let Some(dir) = &cfg.fixtures_dir {
                let fixture = RegressionFixture {
                    fixture_id: format!("{}_{}_s{step_id}", run_id, case.case_id),
                    source_run_id: run_id.clone(),
                    case_id: case.case_id.clone(),
                    step_id,
                    prompt: case.prompt.clone(),
                    prior_observation: case.prior_observation.clone(),
                    target_tool: case.target_tool.clone(),
                    raw_args: case.candidate_args.clone(),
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

        // Follow-up observation step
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
    let (ring_written, ring_dropped) = unsafe {
        let w = afr_bridge_frames_written(bridge_handle);
        let d = afr_bridge_frames_dropped(bridge_handle);
        afr_bridge_destroy(bridge_handle);
        (w, d)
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

fn synthesize_decision_logits(
    case: &TestCase,
    margin_shift: f32,
    norm_scale: f32,
    mask_bias: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    // 16-candidate local decision logit window (mirrors compact top-candidate slice)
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
    // Simulate schema/grammar masking suppressing invalid candidate logits
    masked[1] -= mask_penalty * mask_bias;
    masked[2] -= mask_penalty * 0.8 * mask_bias;
    masked[3] -= mask_penalty * 0.6 * mask_bias;

    (raw, masked, base_norm * norm_scale)
}
