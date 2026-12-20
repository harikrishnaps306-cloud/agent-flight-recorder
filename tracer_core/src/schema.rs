//! Linked 4-table Parameter Lifecycle & Chain-of-Attribution Schema:
//! 1. `runs`
//! 2. `steps`
//! 3. `parameter_events` (Activation -> Routing/Binding -> Reaction)
//! 4. `replays`

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepPhase {
    ToolSelect,
    ArgKey,
    ArgValue,
    Observation,
    FinalAnswer,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DownstreamReactionTag {
    CleanHit,
    EmptyNoop,
    SchemaError,
    RetryLoop,
    StateMutation,
    SuspectedPoisoning,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InterventionType {
    ParamSwap,
    ActivationPatch,
    SteeringVector,
}

/// Table 1: `runs`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub model_path: String,
    pub quant_level: String,
    pub prompt_suite_id: String,
    pub timestamp: String,
    pub metadata_json: String,
}

/// Table 2: `steps`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub run_id: String,
    pub step_id: u32,
    pub turn_index: u32,
    pub phase: StepPhase,
    pub prompt_hash: String,
    pub latency_ms: f64,
    pub error_flag: bool,
    pub case_id: String,
    #[serde(default)]
    pub notes: String,
}

/// Table 3: `parameter_events`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterEvent {
    pub run_id: String,
    pub case_id: String,
    pub step_id: u32,

    // --- Activation ---
    pub token_idx: u32,
    pub layer_idx: u16,
    pub top1_prob_pct: f32,
    pub runner_up_margin_pct: f32,
    pub mask_delta_pct: f32,
    pub norm_share_pct: f32,
    pub baseline_percentile_pct: f32,
    pub upstream_provenance_span: String,

    // --- Routing & Binding ---
    pub caller_step: u32,
    pub target_tool: String,
    pub param_name: String,
    pub raw_emitted_value: Value,
    pub bound_value: Value,
    pub coerced_or_defaulted: bool,
    pub schema_validation_status: String,

    // --- Reaction ---
    pub tool_latency_ms: f64,
    pub exit_status: String,
    pub return_payload_shape: String,
    pub row_or_match_count: usize,
    pub state_diff_summary: String,
    pub downstream_reaction_tag: DownstreamReactionTag,
}

/// Table 4: `replays`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayRecord {
    pub replay_id: String,
    pub source_run_id: String,
    pub case_id: String,
    pub pinned_step_id: u32,
    pub intervention_type: InterventionType,
    pub scale_factor: f32,
    pub intervention_detail: String,
    pub causal_recovery_pct: f32,
    pub regression_suite_passed: bool,
    pub baseline_reaction: String,
    pub replayed_reaction: String,
    pub kv_prefix_reused: bool,
}

/// Minimal reproducible regression fixture exported on every failing tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegressionFixture {
    pub fixture_id: String,
    pub source_run_id: String,
    pub case_id: String,
    pub step_id: u32,
    pub prompt: String,
    pub prior_observation: Option<String>,
    pub target_tool: String,
    pub raw_args: Value,
    pub bound_args: Value,
    pub schema_validation_status: String,
    pub downstream_reaction_tag: DownstreamReactionTag,
    pub state_diff_summary: String,
}

/// Complete trace bundle returned by an agent run.
#[derive(Debug, Clone, Default)]
pub struct TraceBundle {
    pub runs: Vec<RunRecord>,
    pub steps: Vec<StepRecord>,
    pub parameter_events: Vec<ParameterEvent>,
    pub replays: Vec<ReplayRecord>,
}
