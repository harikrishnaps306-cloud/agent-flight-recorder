//! Base vs. fine-tuned / quantized checkpoint differential comparison (`tracer diff`).

use crate::schema::ParameterEvent;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct DiffRow {
    pub case_id: String,
    pub param_name: String,
    pub base_top1_pct: f32,
    pub cand_top1_pct: f32,
    pub delta_top1_pct: f32,
    pub base_margin_pct: f32,
    pub cand_margin_pct: f32,
    pub delta_margin_pct: f32,
    pub base_mask_delta_pct: f32,
    pub cand_mask_delta_pct: f32,
    pub delta_mask_pct: f32,
    pub reaction_changed: bool,
    pub base_reaction: String,
    pub cand_reaction: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffReport {
    pub base_run_id: String,
    pub cand_run_id: String,
    pub compared_params: usize,
    pub reaction_flips: usize,
    pub mean_margin_delta_pct: f32,
    pub mean_mask_delta_shift_pct: f32,
    pub rows: Vec<DiffRow>,
}

pub fn diff_runs(
    base_run_id: &str,
    cand_run_id: &str,
    base_events: &[ParameterEvent],
    cand_events: &[ParameterEvent],
) -> DiffReport {
    let mut base_map: BTreeMap<(String, String), &ParameterEvent> = BTreeMap::new();
    for e in base_events {
        base_map.insert((e.case_id.clone(), e.param_name.clone()), e);
    }

    let mut rows = Vec::new();
    let mut flips = 0usize;
    let mut sum_margin_d = 0.0f32;
    let mut sum_mask_d = 0.0f32;

    for ce in cand_events {
        let key = (ce.case_id.clone(), ce.param_name.clone());
        if let Some(be) = base_map.get(&key) {
            let br = format!("{:?}", be.downstream_reaction_tag);
            let cr = format!("{:?}", ce.downstream_reaction_tag);
            let changed = br != cr;
            if changed {
                flips += 1;
            }
            let dm = ce.runner_up_margin_pct - be.runner_up_margin_pct;
            let dk = ce.mask_delta_pct - be.mask_delta_pct;
            sum_margin_d += dm;
            sum_mask_d += dk;
            rows.push(DiffRow {
                case_id: ce.case_id.clone(),
                param_name: ce.param_name.clone(),
                base_top1_pct: be.top1_prob_pct,
                cand_top1_pct: ce.top1_prob_pct,
                delta_top1_pct: ce.top1_prob_pct - be.top1_prob_pct,
                base_margin_pct: be.runner_up_margin_pct,
                cand_margin_pct: ce.runner_up_margin_pct,
                delta_margin_pct: dm,
                base_mask_delta_pct: be.mask_delta_pct,
                cand_mask_delta_pct: ce.mask_delta_pct,
                delta_mask_pct: dk,
                reaction_changed: changed,
                base_reaction: br,
                cand_reaction: cr,
            });
        }
    }

    let n = rows.len();
    DiffReport {
        base_run_id: base_run_id.into(),
        cand_run_id: cand_run_id.into(),
        compared_params: n,
        reaction_flips: flips,
        mean_margin_delta_pct: if n > 0 { sum_margin_d / n as f32 } else { 0.0 },
        mean_mask_delta_shift_pct: if n > 0 { sum_mask_d / n as f32 } else { 0.0 },
        rows,
    }
}
