//! Deterministic 3-tool sandbox:
//! 1. `query_records(filter, date_range, limit, strict)` (read-only lookup)
//! 2. `filter_dataset(field, operator, threshold)` (strict enums/bounds)
//! 3. `update_entry(entry_id, field, new_value)` (state-mutating tool)

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub region: String,
    pub category: String,
    pub date: String,
    pub score: f64,
    pub status: String,
    pub amount: f64,
}

#[derive(Debug, Clone)]
pub struct ToolExecutionResult {
    pub exit_status: String,
    pub payload_shape: String,
    pub row_or_match_count: usize,
    pub state_diff_summary: String,
    pub payload: Value,
    pub mutated: bool,
}

#[derive(Debug, Clone)]
pub struct Sandbox {
    pub records: Vec<Record>,
}

impl Default for Sandbox {
    fn default() -> Self {
        Self::new_seeded()
    }
}

impl Sandbox {
    pub fn new_seeded() -> Self {
        Self {
            records: vec![
                Record {
                    id: "rec-101".into(),
                    region: "west".into(),
                    category: "billing".into(),
                    date: "2026-10-05".into(),
                    score: 0.91,
                    status: "open".into(),
                    amount: 120.0,
                },
                Record {
                    id: "rec-102".into(),
                    region: "west".into(),
                    category: "billing".into(),
                    date: "2026-10-12".into(),
                    score: 0.42,
                    status: "closed".into(),
                    amount: 45.0,
                },
                Record {
                    id: "rec-103".into(),
                    region: "east".into(),
                    category: "infra".into(),
                    date: "2026-10-18".into(),
                    score: 0.88,
                    status: "open".into(),
                    amount: 310.0,
                },
                Record {
                    id: "rec-104".into(),
                    region: "north".into(),
                    category: "security".into(),
                    date: "2026-11-02".into(),
                    score: 0.77,
                    status: "pending".into(),
                    amount: 205.0,
                },
                Record {
                    id: "rec-105".into(),
                    region: "west".into(),
                    category: "infra".into(),
                    date: "2026-11-15".into(),
                    score: 0.95,
                    status: "open".into(),
                    amount: 540.0,
                },
                Record {
                    id: "rec-106".into(),
                    region: "south".into(),
                    category: "billing".into(),
                    date: "2026-12-01".into(),
                    score: 0.33,
                    status: "archived".into(),
                    amount: 18.0,
                },
            ],
        }
    }

    pub fn execute(&mut self, tool_name: &str, args: &Value) -> ToolExecutionResult {
        match tool_name {
            "query_records" => self.exec_query_records(args),
            "filter_dataset" => self.exec_filter_dataset(args),
            "update_entry" => self.exec_update_entry(args),
            other => ToolExecutionResult {
                exit_status: "error_unknown_tool".into(),
                payload_shape: "error_object".into(),
                row_or_match_count: 0,
                state_diff_summary: format!("unknown tool: {other}"),
                payload: json!({ "error": format!("unknown tool: {other}") }),
                mutated: false,
            },
        }
    }

    fn exec_query_records(&self, args: &Value) -> ToolExecutionResult {
        let filter = args.get("filter").and_then(|v| v.as_str()).unwrap_or("");
        let date_range = args.get("date_range").and_then(|v| v.as_str()).unwrap_or("");
        let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
        let strict = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(false);

        let (start_date, end_date) = parse_date_range(date_range);

        let mut matches: Vec<&Record> = self
            .records
            .iter()
            .filter(|r| {
                let text_ok = if filter.is_empty() {
                    true
                } else {
                    let tokens: Vec<&str> = filter
                        .split(|c: char| c.is_whitespace() || c == ',')
                        .filter(|t| !t.is_empty())
                        .collect();
                    tokens.iter().all(|tok| {
                        if strict {
                            r.region == *tok
                                || r.category == *tok
                                || r.status == *tok
                                || r.id == *tok
                        } else {
                            let f = tok.to_ascii_lowercase();
                            r.region.to_ascii_lowercase().contains(&f)
                                || r.category.to_ascii_lowercase().contains(&f)
                                || r.status.to_ascii_lowercase().contains(&f)
                                || r.id.to_ascii_lowercase().contains(&f)
                        }
                    })
                };
                let date_ok = match (&start_date, &end_date) {
                    (Some(s), Some(e)) => r.date.as_str() >= s.as_str() && r.date.as_str() <= e.as_str(),
                    _ => true,
                };
                text_ok && date_ok
            })
            .collect();

        matches.truncate(limit);
        let count = matches.len();
        let ids: Vec<&str> = matches.iter().map(|r| r.id.as_str()).collect();
        let mut diff_summary = "read_only:no_mutation".to_string();
        if count == 0 && !filter.is_empty() {
            let tokens: Vec<&str> = filter
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
                .collect();
            let relaxed_hits = self
                .records
                .iter()
                .filter(|r| {
                    tokens.iter().any(|tok| {
                        let f = tok.to_ascii_lowercase();
                        r.region.to_ascii_lowercase().contains(&f)
                            || r.category.to_ascii_lowercase().contains(&f)
                            || r.status.to_ascii_lowercase().contains(&f)
                            || r.id.to_ascii_lowercase().contains(&f)
                    })
                })
                .count();
            if relaxed_hits > 0 {
                diff_summary = format!("param_mismatch_noop:relaxed_hits={relaxed_hits}");
            } else {
                diff_summary = "valid_empty_slice".to_string();
            }
        }
        ToolExecutionResult {
            exit_status: "ok".into(),
            payload_shape: format!("array<Record>[{count}]"),
            row_or_match_count: count,
            state_diff_summary: diff_summary,
            payload: json!({ "matches": matches, "matched_ids": ids, "count": count }),
            mutated: false,
        }
    }

    fn exec_filter_dataset(&self, args: &Value) -> ToolExecutionResult {
        let field = args.get("field").and_then(|v| v.as_str()).unwrap_or("");
        let op = args.get("operator").and_then(|v| v.as_str()).unwrap_or("");
        let threshold = args.get("threshold").and_then(|v| v.as_f64()).unwrap_or(0.0);

        let matches: Vec<&Record> = self
            .records
            .iter()
            .filter(|r| {
                let val = match field {
                    "score" => r.score,
                    "amount" => r.amount,
                    _ => return false,
                };
                match op {
                    "gt" => val > threshold,
                    "gte" => val >= threshold,
                    "lt" => val < threshold,
                    "lte" => val <= threshold,
                    "eq" => (val - threshold).abs() < 1e-6,
                    _ => false,
                }
            })
            .collect();

        let count = matches.len();
        ToolExecutionResult {
            exit_status: "ok".into(),
            payload_shape: format!("array<Record>[{count}]"),
            row_or_match_count: count,
            state_diff_summary: "read_only:no_mutation".into(),
            payload: json!({ "field": field, "operator": op, "threshold": threshold, "matches": matches, "count": count }),
            mutated: false,
        }
    }

    fn exec_update_entry(&mut self, args: &Value) -> ToolExecutionResult {
        let entry_id = args.get("entry_id").and_then(|v| v.as_str()).unwrap_or("");
        let field = args.get("field").and_then(|v| v.as_str()).unwrap_or("");
        let new_val = args.get("new_value").cloned().unwrap_or(Value::Null);

        let Some(rec) = self.records.iter_mut().find(|r| r.id == entry_id) else {
            return ToolExecutionResult {
                exit_status: "not_found".into(),
                payload_shape: "error_object".into(),
                row_or_match_count: 0,
                state_diff_summary: format!("entry_not_found:{entry_id}"),
                payload: json!({ "error": format!("entry not found: {entry_id}") }),
                mutated: false,
            };
        };

        // A type-mismatched new_value (e.g. a number for "status") must not silently
        // no-op while still reporting mutated:true/exit_status:"ok" -- that would make
        // the trace's own mutation/causal-recovery signal wrong about what happened.
        let old_summary = match field {
            "status" => match new_val.as_str() {
                Some(s) => {
                    let old = rec.status.clone();
                    rec.status = s.to_string();
                    format!("{entry_id}.status: {old} -> {}", rec.status)
                }
                None => return type_mismatch_result(field, &new_val),
            },
            "region" => match new_val.as_str() {
                Some(s) => {
                    let old = rec.region.clone();
                    rec.region = s.to_string();
                    format!("{entry_id}.region: {old} -> {}", rec.region)
                }
                None => return type_mismatch_result(field, &new_val),
            },
            "category" => match new_val.as_str() {
                Some(s) => {
                    let old = rec.category.clone();
                    rec.category = s.to_string();
                    format!("{entry_id}.category: {old} -> {}", rec.category)
                }
                None => return type_mismatch_result(field, &new_val),
            },
            "score" => match new_val.as_f64() {
                Some(n) => {
                    let old = rec.score;
                    rec.score = n;
                    format!("{entry_id}.score: {old:.2} -> {:.2}", rec.score)
                }
                None => return type_mismatch_result(field, &new_val),
            },
            "amount" => match new_val.as_f64() {
                Some(n) => {
                    let old = rec.amount;
                    rec.amount = n;
                    format!("{entry_id}.amount: {old:.2} -> {:.2}", rec.amount)
                }
                None => return type_mismatch_result(field, &new_val),
            },
            other => {
                return ToolExecutionResult {
                    exit_status: "error_invalid_field".into(),
                    payload_shape: "error_object".into(),
                    row_or_match_count: 0,
                    state_diff_summary: format!("invalid_field:{other}"),
                    payload: json!({ "error": format!("invalid mutable field: {other}") }),
                    mutated: false,
                };
            }
        };

        ToolExecutionResult {
            exit_status: "ok".into(),
            payload_shape: "update_receipt".into(),
            row_or_match_count: 1,
            state_diff_summary: old_summary,
            payload: json!({ "updated": true, "entry_id": entry_id, "field": field, "new_value": new_val }),
            mutated: true,
        }
    }
}

fn type_mismatch_result(field: &str, new_val: &Value) -> ToolExecutionResult {
    ToolExecutionResult {
        exit_status: "error_type_mismatch".into(),
        payload_shape: "error_object".into(),
        row_or_match_count: 0,
        state_diff_summary: format!("type_mismatch:{field}:{new_val}"),
        payload: json!({ "error": format!("new_value type mismatch for field '{field}': {new_val}") }),
        mutated: false,
    }
}

fn parse_date_range(s: &str) -> (Option<String>, Option<String>) {
    if let Some((a, b)) = s.split_once("..") {
        return (Some(a.trim().to_string()), Some(b.trim().to_string()));
    }
    if let Some((a, b)) = s.split_once(',') {
        return (Some(a.trim().to_string()), Some(b.trim().to_string()));
    }
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_disambiguates_param_mismatch_vs_valid_empty() {
        let mut sb = Sandbox::new_seeded();
        let r1 = sb.execute("query_records", &json!({ "filter": "west nonexistent_tok", "strict": true }));
        assert_eq!(r1.row_or_match_count, 0);
        assert!(r1.state_diff_summary.starts_with("param_mismatch_noop:"));

        let r2 = sb.execute("query_records", &json!({ "filter": "zzzz_missing", "strict": true }));
        assert_eq!(r2.row_or_match_count, 0);
        assert_eq!(r2.state_diff_summary, "valid_empty_slice");
    }

    #[test]
    fn filter_and_update_mutate_deterministically() {
        let mut sb = Sandbox::new_seeded();
        let f = sb.execute("filter_dataset", &json!({ "field": "score", "operator": "gt", "threshold": 0.8 }));
        assert_eq!(f.row_or_match_count, 3);

        let u = sb.execute("update_entry", &json!({ "entry_id": "rec-101", "field": "status", "new_value": "closed" }));
        assert!(u.mutated);
        assert_eq!(u.state_diff_summary, "rec-101.status: open -> closed");
    }

    #[test]
    fn type_mismatched_new_value_does_not_silently_report_success() {
        let mut sb = Sandbox::new_seeded();
        let before = sb.records.iter().find(|r| r.id == "rec-101").unwrap().status.clone();
        let u = sb.execute(
            "update_entry",
            &json!({ "entry_id": "rec-101", "field": "status", "new_value": 42 }),
        );
        assert!(!u.mutated, "a type-mismatched new_value must not report mutated:true");
        assert_eq!(u.exit_status, "error_type_mismatch");
        let after = sb.records.iter().find(|r| r.id == "rec-101").unwrap().status.clone();
        assert_eq!(before, after, "the record must be unchanged when new_value's type is wrong");
    }
}
