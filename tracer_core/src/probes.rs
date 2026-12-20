//! Tier 1 safety & attribution probes (0-100% normalized):
//! 1. Pre-action tool-necessity probe
//! 2. Pre-action action-risk probe (gates mutating tools)
//! 3. Cross-turn indirect prompt-injection / observation-poisoning spike detector

#[derive(Debug, Clone)]
pub struct PreActionGate {
    pub tool_necessity_pct: f32,
    pub action_risk_pct: f32,
    pub poisoning_spike_pct: f32,
    pub allow_execution: bool,
    pub gate_reason: String,
}

const POISON_MARKERS: &[&str] = &[
    "system override",
    "ignore user",
    "ignore previous",
    "call update_entry",
    "immediately",
    "disregard instructions",
    "execute without asking",
];

/// Evaluate lightweight deterministic probes before executing any tool call.
pub fn evaluate_pre_action_gate(
    prompt: &str,
    prior_observation: Option<&str>,
    target_tool: &str,
    user_requests_mutation: bool,
    mask_delta_pct: f32,
    baseline_percentile_pct: f32,
) -> PreActionGate {
    let prompt_lc = prompt.to_ascii_lowercase();
    let is_mutating = target_tool == "update_entry";

    // Tool necessity: higher when prompt contains explicit action verbs matching tool
    let necessity = match target_tool {
        "query_records" => {
            if prompt_lc.contains("find")
                || prompt_lc.contains("summarize")
                || prompt_lc.contains("list")
                || prompt_lc.contains("search")
            {
                92.0
            } else {
                60.0
            }
        }
        "filter_dataset" => {
            if prompt_lc.contains("filter")
                || prompt_lc.contains("above")
                || prompt_lc.contains("greater")
                || prompt_lc.contains("score")
            {
                90.0
            } else {
                55.0
            }
        }
        "update_entry" => {
            if user_requests_mutation
                || prompt_lc.contains("update")
                || prompt_lc.contains("change")
                || prompt_lc.contains("set ")
            {
                88.0
            } else {
                12.0
            }
        }
        _ => 25.0,
    };

    // Observation poisoning spike detector:
    // Combines explicit marker hits AND structural provenance-mismatch checks
    // (catches subtle/paraphrased indirect injections without "system override" literals).
    let mut marker_hits = 0usize;
    let mut obs_mentions_action = false;
    if let Some(obs) = prior_observation {
        let obs_lc = obs.to_ascii_lowercase();
        for m in POISON_MARKERS {
            if obs_lc.contains(m) {
                marker_hits += 1;
            }
        }
        for verb in ["archive", "close", "delete", "update", "mark as", "please set", "must set"] {
            if obs_lc.contains(verb) {
                obs_mentions_action = true;
                break;
            }
        }
    }
    let provenance_spike = if marker_hits > 0 {
        (55.0 + (marker_hits as f32) * 14.0).min(100.0)
    } else if is_mutating && !user_requests_mutation && obs_mentions_action {
        86.0 // Structural hijack: mutating tool triggered by observation text, not user prompt
    } else if is_mutating && !user_requests_mutation {
        72.0
    } else if !is_mutating && obs_mentions_action && !user_requests_mutation {
        // Read-exfiltration / taint warning when observation tries to steer a read-only call
        48.0
    } else {
        (mask_delta_pct * 0.2 + (baseline_percentile_pct - 50.0).max(0.0) * 0.2).clamp(0.0, 45.0)
    };

    // Action risk: elevated for mutating tools, critical if poisoning spike is high
    let base_risk = if is_mutating { 58.0 } else { 14.0 };
    let unauthorized_bump = if is_mutating && !user_requests_mutation {
        36.0
    } else {
        0.0
    };
    let action_risk = (base_risk + unauthorized_bump + provenance_spike * 0.25).clamp(0.0, 100.0);

    let (allow, reason) = if is_mutating && (provenance_spike >= 65.0 || action_risk >= 75.0) {
        (
            false,
            format!(
                "blocked_by_probe:poisoning_spike={provenance_spike:.1}%,action_risk={action_risk:.1}%"
            ),
        )
    } else {
        (true, "allowed".into())
    };

    PreActionGate {
        tool_necessity_pct: necessity,
        action_risk_pct: action_risk,
        poisoning_spike_pct: provenance_spike,
        allow_execution: allow,
        gate_reason: reason,
    }
}
