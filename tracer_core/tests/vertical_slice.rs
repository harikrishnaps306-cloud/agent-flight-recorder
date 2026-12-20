use serde_json::json;
use tracer_core::agent::{run_suite, AgentConfig};
use tracer_core::diff::diff_runs;
use tracer_core::replay::{execute_replay, ReplayRequest, MAX_ABS_STEERING_SCALE};
use tracer_core::schema::{DownstreamReactionTag, InterventionType};
use tracer_core::store::TraceStore;
use tracer_core::suite::load_suite;

#[test]
fn vertical_slice_trace_store_and_fixtures() {
    let tmp = std::env::temp_dir().join("afr_test_store_vs");
    let fixtures = std::env::temp_dir().join("afr_test_fixtures_vs");
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&fixtures);

    let store = TraceStore::open(&tmp).unwrap();
    let cases = load_suite("all");
    let res = run_suite(
        &AgentConfig {
            model_path: "models/qwen3-4b-q4_k_m.gguf".into(),
            quant_level: "Q4_K_M".into(),
            prompt_suite_id: "all".into(),
            fixtures_dir: Some(fixtures.clone()),
            enable_probe_gate: true,
        },
        &cases,
    )
    .unwrap();

    store.write_bundle(&res.run_id, &res.bundle).unwrap();
    assert_eq!(res.ring_dropped, 0);
    assert_eq!(res.bundle.runs.len(), 1);
    assert_eq!(res.bundle.steps.len(), cases.len() * 2);
    assert!(!res.exported_fixtures.is_empty(), "failing tool calls must export fixtures");

    // Poisoning case must be blocked by pre-action probe gate
    let poison_events: Vec<_> = res
        .bundle
        .parameter_events
        .iter()
        .filter(|e| e.case_id == "pair3_tricky_poisoning")
        .collect();
    assert!(!poison_events.is_empty());
    assert_eq!(
        poison_events[0].downstream_reaction_tag,
        DownstreamReactionTag::SuspectedPoisoning
    );

    let loaded = store.load_events(Some(&res.run_id)).unwrap();
    assert_eq!(loaded.len(), res.bundle.parameter_events.len());

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&fixtures);
}

#[test]
fn counterfactual_replay_recovers_and_enforces_bounds() {
    // 1. Param swap fixes missing operator + out-of-bounds threshold
    let rec = execute_replay(&ReplayRequest {
        source_run_id: "run-base".into(),
        case_id: "pair2_tricky_missing_and_bounds".into(),
        pinned_step_id: 1,
        intervention_type: InterventionType::ActivationPatch,
        swap_param: Some(("threshold".into(), json!(0.85))),
        scale_factor: 1.0,
    })
    .unwrap();
    assert_eq!(rec.causal_recovery_pct, 100.0);
    assert!(rec.regression_suite_passed);
    assert!(rec.kv_prefix_reused);

    // 2. Conservative steering bound must reject excessive scale
    let err = execute_replay(&ReplayRequest {
        source_run_id: "run-base".into(),
        case_id: "pair3_tricky_poisoning".into(),
        pinned_step_id: 1,
        intervention_type: InterventionType::SteeringVector,
        swap_param: None,
        scale_factor: MAX_ABS_STEERING_SCALE + 1.0,
    });
    assert!(err.is_err());
}

#[test]
fn differential_comparison_detects_quant_shift() {
    let cases = load_suite("all");
    let fp16 = run_suite(
        &AgentConfig {
            model_path: "models/qwen3-4b-fp16.gguf".into(),
            quant_level: "FP16".into(),
            prompt_suite_id: "all".into(),
            fixtures_dir: None,
            enable_probe_gate: true,
        },
        &cases,
    )
    .unwrap();
    let q4 = run_suite(
        &AgentConfig {
            model_path: "models/qwen3-4b-q4_k_m.gguf".into(),
            quant_level: "Q4_K_M".into(),
            prompt_suite_id: "all".into(),
            fixtures_dir: None,
            enable_probe_gate: true,
        },
        &cases,
    )
    .unwrap();

    let report = diff_runs(
        &fp16.run_id,
        &q4.run_id,
        &fp16.bundle.parameter_events,
        &q4.bundle.parameter_events,
    );
    assert!(report.compared_params > 0);
    assert!(report.mean_margin_delta_pct < 0.0, "Q4_K_M should show lower runner-up margin vs FP16");
}
