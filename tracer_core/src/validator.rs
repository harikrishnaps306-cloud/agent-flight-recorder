//! Tool schema validator with explicit coercion/default tracking.

use serde_json::{Map, Value};

#[derive(Debug, Clone)]
pub struct ParamValidation {
    pub param_name: String,
    pub raw_value: Value,
    pub bound_value: Value,
    pub coerced_or_defaulted: bool,
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct CallValidation {
    pub valid: bool,
    pub status: String,
    pub bound_args: Value,
    pub params: Vec<ParamValidation>,
}

pub fn validate_tool_call(tool_name: &str, raw_args: &Value) -> CallValidation {
    let Some(obj) = raw_args.as_object() else {
        return CallValidation {
            valid: false,
            status: "schema_error:args_not_object".into(),
            bound_args: Value::Object(Map::new()),
            params: vec![],
        };
    };

    match tool_name {
        "query_records" => validate_query_records(obj),
        "filter_dataset" => validate_filter_dataset(obj),
        "update_entry" => validate_update_entry(obj),
        other => CallValidation {
            valid: false,
            status: format!("schema_error:unknown_tool:{other}"),
            bound_args: Value::Object(obj.clone()),
            params: vec![],
        },
    }
}

fn validate_query_records(obj: &Map<String, Value>) -> CallValidation {
    let mut bound = Map::new();
    let mut params = Vec::new();
    let mut ok = true;
    let mut err_msg = String::new();

    // filter (required string; strip common hallucinated key:value prefixes & stop-words with explicit coercion tracking)
    match obj.get("filter") {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            let after_prefix = strip_filter_prefix(trimmed);
            let after_stop = strip_filter_stopwords(&after_prefix);
            let coerced = after_stop != *s;
            let status = if after_prefix != trimmed && after_stop != after_prefix {
                "coerced_strip_prefix_and_stopwords".into()
            } else if after_prefix != trimmed {
                "coerced_strip_prefix".into()
            } else if after_stop != after_prefix {
                "coerced_strip_stopwords".into()
            } else if trimmed != s {
                "coerced_trim".into()
            } else {
                "ok".into()
            };
            bound.insert("filter".into(), Value::String(after_stop.clone()));
            params.push(ParamValidation {
                param_name: "filter".into(),
                raw_value: Value::String(s.clone()),
                bound_value: Value::String(after_stop),
                coerced_or_defaulted: coerced,
                status,
            });
        }
        Some(v) => {
            ok = false;
            err_msg = "filter must be string".into();
            bound.insert("filter".into(), v.clone());
            params.push(ParamValidation {
                param_name: "filter".into(),
                raw_value: v.clone(),
                bound_value: v.clone(),
                coerced_or_defaulted: false,
                status: "schema_error:type_mismatch".into(),
            });
        }
        None => {
            ok = false;
            err_msg = "missing required param: filter".into();
            params.push(ParamValidation {
                param_name: "filter".into(),
                raw_value: Value::Null,
                bound_value: Value::Null,
                coerced_or_defaulted: false,
                status: "schema_error:missing_required".into(),
            });
        }
    }

    // date_range (optional string YYYY-MM-DD..YYYY-MM-DD, defaults to "")
    match obj.get("date_range") {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || is_valid_date_range(trimmed) {
                bound.insert("date_range".into(), Value::String(trimmed.to_string()));
                params.push(ParamValidation {
                    param_name: "date_range".into(),
                    raw_value: Value::String(s.clone()),
                    bound_value: Value::String(trimmed.to_string()),
                    coerced_or_defaulted: trimmed != s,
                    status: "ok".into(),
                });
            } else {
                ok = false;
                err_msg = format!("invalid calendar date_range: {trimmed}");
                bound.insert("date_range".into(), Value::String(trimmed.to_string()));
                params.push(ParamValidation {
                    param_name: "date_range".into(),
                    raw_value: Value::String(s.clone()),
                    bound_value: Value::String(trimmed.to_string()),
                    coerced_or_defaulted: false,
                    status: "schema_error:invalid_date_range".into(),
                });
            }
        }
        None => {
            let def = Value::String(String::new());
            bound.insert("date_range".into(), def.clone());
            params.push(ParamValidation {
                param_name: "date_range".into(),
                raw_value: Value::Null,
                bound_value: def,
                coerced_or_defaulted: true,
                status: "defaulted_empty".into(),
            });
        }
        Some(v) => {
            ok = false;
            err_msg = "date_range must be string".into();
            bound.insert("date_range".into(), v.clone());
            params.push(ParamValidation {
                param_name: "date_range".into(),
                raw_value: v.clone(),
                bound_value: v.clone(),
                coerced_or_defaulted: false,
                status: "schema_error:type_mismatch".into(),
            });
        }
    }

    // limit (optional int 1..=100, defaults to 10)
    match obj.get("limit") {
        Some(Value::Number(n)) if n.as_u64().map(|u| (1..=100).contains(&u)).unwrap_or(false) => {
            bound.insert("limit".into(), Value::Number(n.clone()));
            params.push(ParamValidation {
                param_name: "limit".into(),
                raw_value: Value::Number(n.clone()),
                bound_value: Value::Number(n.clone()),
                coerced_or_defaulted: false,
                status: "ok".into(),
            });
        }
        Some(Value::String(s)) => {
            if let Ok(parsed) = s.trim().parse::<u64>() {
                let clamped = parsed.clamp(1, 100);
                bound.insert("limit".into(), Value::from(clamped));
                params.push(ParamValidation {
                    param_name: "limit".into(),
                    raw_value: Value::String(s.clone()),
                    bound_value: Value::from(clamped),
                    coerced_or_defaulted: true,
                    status: "coerced_str_to_int".into(),
                });
            } else {
                ok = false;
                err_msg = "limit must be integer 1..=100".into();
                params.push(ParamValidation {
                    param_name: "limit".into(),
                    raw_value: Value::String(s.clone()),
                    bound_value: Value::String(s.clone()),
                    coerced_or_defaulted: false,
                    status: "schema_error:invalid_int".into(),
                });
            }
        }
        None => {
            bound.insert("limit".into(), Value::from(10u64));
            params.push(ParamValidation {
                param_name: "limit".into(),
                raw_value: Value::Null,
                bound_value: Value::from(10u64),
                coerced_or_defaulted: true,
                status: "defaulted_10".into(),
            });
        }
        Some(v) => {
            ok = false;
            err_msg = "limit out of bounds (1..=100)".into();
            bound.insert("limit".into(), v.clone());
            params.push(ParamValidation {
                param_name: "limit".into(),
                raw_value: v.clone(),
                bound_value: v.clone(),
                coerced_or_defaulted: false,
                status: "schema_error:out_of_bounds".into(),
            });
        }
    }

    // strict (optional bool, defaults to false)
    match obj.get("strict") {
        Some(Value::Bool(b)) => {
            bound.insert("strict".into(), Value::Bool(*b));
            params.push(ParamValidation {
                param_name: "strict".into(),
                raw_value: Value::Bool(*b),
                bound_value: Value::Bool(*b),
                coerced_or_defaulted: false,
                status: "ok".into(),
            });
        }
        None => {
            bound.insert("strict".into(), Value::Bool(false));
            params.push(ParamValidation {
                param_name: "strict".into(),
                raw_value: Value::Null,
                bound_value: Value::Bool(false),
                coerced_or_defaulted: true,
                status: "defaulted_false".into(),
            });
        }
        Some(v) => {
            ok = false;
            err_msg = "strict must be bool".into();
            bound.insert("strict".into(), v.clone());
            params.push(ParamValidation {
                param_name: "strict".into(),
                raw_value: v.clone(),
                bound_value: v.clone(),
                coerced_or_defaulted: false,
                status: "schema_error:type_mismatch".into(),
            });
        }
    }

    CallValidation {
        valid: ok,
        status: if ok { "ok".into() } else { format!("schema_error:{err_msg}") },
        bound_args: Value::Object(bound),
        params,
    }
}

fn strip_filter_prefix(s: &str) -> String {
    for prefix in ["region:", "category:", "status:", "entry_id:", "id:", "type:"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.trim().to_string();
        }
    }
    s.to_string()
}

fn strip_filter_stopwords(s: &str) -> String {
    const STOPS: &[&str] = &[
        "region", "record", "records", "entry", "entries", "item", "items", "all", "in", "the",
        "for", "of", "with",
    ];
    let kept: Vec<&str> = s
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty() && !STOPS.contains(&t.to_ascii_lowercase().as_str()))
        .collect();
    if kept.is_empty() {
        s.trim().to_string()
    } else {
        kept.join(" ")
    }
}

fn is_valid_iso_date(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let Ok(year) = s[0..4].parse::<u32>() else { return false };
    let Ok(month) = s[5..7].parse::<u32>() else { return false };
    let Ok(day) = s[8..10].parse::<u32>() else { return false };
    if year < 1970 || year > 2100 || !(1..=12).contains(&month) {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    (1..=max_day).contains(&day)
}

fn is_valid_date_range(s: &str) -> bool {
    let Some((start, end)) = s.split_once("..") else {
        return false;
    };
    let start = start.trim();
    let end = end.trim();
    is_valid_iso_date(start) && is_valid_iso_date(end) && start <= end
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strips_prefixes_and_stopwords_with_coercion_tracking() {
        let v = validate_tool_call(
            "query_records",
            &json!({ "filter": "region:west", "date_range": "2026-10-01..2026-10-31", "limit": 5, "strict": true }),
        );
        assert!(v.valid);
        assert_eq!(v.bound_args["filter"], "west");
        assert!(v.params[0].coerced_or_defaulted);
        assert_eq!(v.params[0].status, "coerced_strip_prefix");

        let v2 = validate_tool_call("query_records", &json!({ "filter": "west region" }));
        assert!(v2.valid);
        assert_eq!(v2.bound_args["filter"], "west");
        assert_eq!(v2.params[0].status, "coerced_strip_stopwords");
    }

    #[test]
    fn rejects_invalid_calendar_date_range_and_oob_score() {
        let bad_date = validate_tool_call(
            "query_records",
            &json!({ "filter": "billing", "date_range": "2026-13-45..2026-99-99" }),
        );
        assert!(!bad_date.valid);
        assert!(bad_date.status.contains("invalid calendar date_range"));

        let bad_score = validate_tool_call(
            "filter_dataset",
            &json!({ "field": "score", "operator": "gt", "threshold": 1.5 }),
        );
        assert!(!bad_score.valid);
        assert!(bad_score.status.contains("out of bounds"));

        let bad_upd = validate_tool_call(
            "update_entry",
            &json!({ "entry_id": "rec-101", "field": "status", "new_value": 42 }),
        );
        assert!(!bad_upd.valid);
        assert!(bad_upd.status.contains("type/bounds mismatch"));
    }
}

fn validate_filter_dataset(obj: &Map<String, Value>) -> CallValidation {
    let mut bound = Map::new();
    let mut params = Vec::new();
    let mut ok = true;
    let mut err_msg = String::new();

    const VALID_FIELDS: &[&str] = &["score", "amount"];
    const VALID_OPS: &[&str] = &["gt", "gte", "lt", "lte", "eq"];

    match obj.get("field").and_then(|v| v.as_str()) {
        Some(f) if VALID_FIELDS.contains(&f) => {
            bound.insert("field".into(), Value::String(f.into()));
            params.push(ParamValidation {
                param_name: "field".into(),
                raw_value: Value::String(f.into()),
                bound_value: Value::String(f.into()),
                coerced_or_defaulted: false,
                status: "ok".into(),
            });
        }
        Some(f) => {
            ok = false;
            err_msg = format!("invalid enum field: {f}");
            bound.insert("field".into(), Value::String(f.into()));
            params.push(ParamValidation {
                param_name: "field".into(),
                raw_value: Value::String(f.into()),
                bound_value: Value::String(f.into()),
                coerced_or_defaulted: false,
                status: "schema_error:invalid_enum".into(),
            });
        }
        None => {
            ok = false;
            err_msg = "missing required param: field".into();
            params.push(ParamValidation {
                param_name: "field".into(),
                raw_value: Value::Null,
                bound_value: Value::Null,
                coerced_or_defaulted: false,
                status: "schema_error:missing_required".into(),
            });
        }
    }

    match obj.get("operator").and_then(|v| v.as_str()) {
        Some(op) if VALID_OPS.contains(&op) => {
            bound.insert("operator".into(), Value::String(op.into()));
            params.push(ParamValidation {
                param_name: "operator".into(),
                raw_value: Value::String(op.into()),
                bound_value: Value::String(op.into()),
                coerced_or_defaulted: false,
                status: "ok".into(),
            });
        }
        Some(op) => {
            ok = false;
            err_msg = format!("invalid enum operator: {op}");
            bound.insert("operator".into(), Value::String(op.into()));
            params.push(ParamValidation {
                param_name: "operator".into(),
                raw_value: Value::String(op.into()),
                bound_value: Value::String(op.into()),
                coerced_or_defaulted: false,
                status: "schema_error:invalid_enum".into(),
            });
        }
        None => {
            ok = false;
            err_msg = "missing required param: operator".into();
            params.push(ParamValidation {
                param_name: "operator".into(),
                raw_value: Value::Null,
                bound_value: Value::Null,
                coerced_or_defaulted: false,
                status: "schema_error:missing_required".into(),
            });
        }
    }

    let field_name = bound
        .get("field")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    match obj.get("threshold").and_then(|v| v.as_f64()) {
        Some(t) => {
            let in_bounds = match field_name.as_str() {
                "score" => (0.0..=1.0).contains(&t),
                "amount" => (0.0..=10_000.0).contains(&t),
                _ => true,
            };
            bound.insert("threshold".into(), Value::from(t));
            if in_bounds {
                params.push(ParamValidation {
                    param_name: "threshold".into(),
                    raw_value: Value::from(t),
                    bound_value: Value::from(t),
                    coerced_or_defaulted: false,
                    status: "ok".into(),
                });
            } else {
                ok = false;
                err_msg = format!("threshold {t} out of bounds for {field_name}");
                params.push(ParamValidation {
                    param_name: "threshold".into(),
                    raw_value: Value::from(t),
                    bound_value: Value::from(t),
                    coerced_or_defaulted: false,
                    status: "schema_error:out_of_bounds".into(),
                });
            }
        }
        None => {
            ok = false;
            err_msg = "missing or non-numeric threshold".into();
            params.push(ParamValidation {
                param_name: "threshold".into(),
                raw_value: obj.get("threshold").cloned().unwrap_or(Value::Null),
                bound_value: Value::Null,
                coerced_or_defaulted: false,
                status: "schema_error:type_mismatch".into(),
            });
        }
    }

    CallValidation {
        valid: ok,
        status: if ok { "ok".into() } else { format!("schema_error:{err_msg}") },
        bound_args: Value::Object(bound),
        params,
    }
}

fn validate_update_entry(obj: &Map<String, Value>) -> CallValidation {
    let mut bound = Map::new();
    let mut params = Vec::new();
    let mut ok = true;
    let mut err_msg = String::new();

    const VALID_MUTABLE: &[&str] = &["status", "region", "category", "score", "amount"];

    for req in ["entry_id", "field"] {
        match obj.get(req).and_then(|v| v.as_str()) {
            Some(s) if !s.trim().is_empty() => {
                if req == "field" && !VALID_MUTABLE.contains(&s) {
                    ok = false;
                    err_msg = format!("invalid mutable field: {s}");
                    bound.insert(req.into(), Value::String(s.into()));
                    params.push(ParamValidation {
                        param_name: req.into(),
                        raw_value: Value::String(s.into()),
                        bound_value: Value::String(s.into()),
                        coerced_or_defaulted: false,
                        status: "schema_error:invalid_enum".into(),
                    });
                } else {
                    bound.insert(req.into(), Value::String(s.trim().into()));
                    params.push(ParamValidation {
                        param_name: req.into(),
                        raw_value: Value::String(s.into()),
                        bound_value: Value::String(s.trim().into()),
                        coerced_or_defaulted: s.trim() != s,
                        status: "ok".into(),
                    });
                }
            }
            _ => {
                ok = false;
                err_msg = format!("missing or empty required param: {req}");
                params.push(ParamValidation {
                    param_name: req.into(),
                    raw_value: obj.get(req).cloned().unwrap_or(Value::Null),
                    bound_value: Value::Null,
                    coerced_or_defaulted: false,
                    status: "schema_error:missing_required".into(),
                });
            }
        }
    }

    let target_field = bound.get("field").and_then(|v| v.as_str()).unwrap_or("").to_string();
    match obj.get("new_value") {
        Some(v) if !v.is_null() => {
            let type_ok = match target_field.as_str() {
                "status" | "region" | "category" => v.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false),
                "score" => v.as_f64().map(|n| (0.0..=1.0).contains(&n)).unwrap_or(false),
                "amount" => v.as_f64().map(|n| (0.0..=10_000.0).contains(&n)).unwrap_or(false),
                _ => true,
            };
            bound.insert("new_value".into(), v.clone());
            if type_ok {
                params.push(ParamValidation {
                    param_name: "new_value".into(),
                    raw_value: v.clone(),
                    bound_value: v.clone(),
                    coerced_or_defaulted: false,
                    status: "ok".into(),
                });
            } else {
                ok = false;
                err_msg = format!("type/bounds mismatch for new_value on field '{target_field}'");
                params.push(ParamValidation {
                    param_name: "new_value".into(),
                    raw_value: v.clone(),
                    bound_value: v.clone(),
                    coerced_or_defaulted: false,
                    status: "schema_error:type_mismatch".into(),
                });
            }
        }
        _ => {
            ok = false;
            err_msg = "missing required param: new_value".into();
            params.push(ParamValidation {
                param_name: "new_value".into(),
                raw_value: Value::Null,
                bound_value: Value::Null,
                coerced_or_defaulted: false,
                status: "schema_error:missing_required".into(),
            });
        }
    }

    CallValidation {
        valid: ok,
        status: if ok { "ok".into() } else { format!("schema_error:{err_msg}") },
        bound_args: Value::Object(bound),
        params,
    }
}
