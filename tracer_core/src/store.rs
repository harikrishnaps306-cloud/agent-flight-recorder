//! Parquet-partitioned trace store + embedded DuckDB SQL schema + built-in query engine.
//!
//! Layout:
//!   <store_dir>/
//!     schema.sql                         # DuckDB DDL + COPY ... (FORMAT PARQUET) helpers
//!     runs/run_id=<id>/part-000.jsonl
//!     steps/run_id=<id>/part-000.jsonl
//!     parameter_events/run_id=<id>/part-000.jsonl
//!     replays/run_id=<id>/part-000.jsonl

use crate::schema::{ParameterEvent, ReplayRecord, RunRecord, StepRecord, TraceBundle};
use anyhow::{anyhow, Context, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

pub const DUCKDB_SCHEMA_SQL: &str = r#"-- Agent Flight Recorder & Causal Parameter Tracer — DuckDB Schema
-- Query partitions directly or materialize into native Parquet:
--   COPY (SELECT * FROM parameter_events) TO 'parameter_events.parquet' (FORMAT PARQUET);

CREATE OR REPLACE VIEW runs AS
SELECT * FROM read_json_auto('runs/run_id=*/part-*.jsonl', hive_partitioning=false);

CREATE OR REPLACE VIEW steps AS
SELECT * FROM read_json_auto('steps/run_id=*/part-*.jsonl', hive_partitioning=false);

CREATE OR REPLACE VIEW parameter_events AS
SELECT * FROM read_json_auto('parameter_events/run_id=*/part-*.jsonl', hive_partitioning=false);

CREATE OR REPLACE VIEW replays AS
SELECT * FROM read_json_auto('replays/run_id=*/part-*.jsonl', hive_partitioning=false);

-- Useful chain-of-attribution join
CREATE OR REPLACE VIEW v_attribution_chain AS
SELECT
  r.run_id,
  r.quant_level,
  s.case_id,
  s.step_id,
  s.phase,
  e.layer_idx,
  e.top1_prob_pct,
  e.runner_up_margin_pct,
  e.mask_delta_pct,
  e.norm_share_pct,
  e.baseline_percentile_pct,
  e.upstream_provenance_span,
  e.target_tool,
  e.param_name,
  e.coerced_or_defaulted,
  e.schema_validation_status,
  e.downstream_reaction_tag
FROM runs r
JOIN steps s ON r.run_id = s.run_id
JOIN parameter_events e ON s.run_id = e.run_id AND s.step_id = e.step_id;
"#;

pub struct TraceStore {
    pub root: PathBuf,
}

impl TraceStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        for table in ["runs", "steps", "parameter_events", "replays"] {
            fs::create_dir_all(root.join(table))?;
        }
        let schema_path = root.join("schema.sql");
        if !schema_path.exists() {
            fs::write(&schema_path, DUCKDB_SCHEMA_SQL)?;
        }
        Ok(Self { root })
    }

    pub fn write_bundle(&self, run_id: &str, bundle: &TraceBundle) -> Result<()> {
        self.write_partition("runs", run_id, &bundle.runs)?;
        self.write_partition("steps", run_id, &bundle.steps)?;
        self.write_partition("parameter_events", run_id, &bundle.parameter_events)?;
        if !bundle.replays.is_empty() {
            self.write_partition("replays", run_id, &bundle.replays)?;
        }
        Ok(())
    }

    pub fn append_replay(&self, replay: &ReplayRecord) -> Result<()> {
        let dir = self
            .root
            .join("replays")
            .join(format!("run_id={}", replay.source_run_id));
        fs::create_dir_all(&dir)?;
        let path = dir.join("part-000.jsonl");
        let mut f = fs::OpenOptions::new().create(true).append(true).open(path)?;
        serde_json::to_writer(&mut f, replay)?;
        writeln!(&mut f)?;
        Ok(())
    }

    fn write_partition<T: Serialize>(&self, table: &str, run_id: &str, rows: &[T]) -> Result<()> {
        let dir = self.root.join(table).join(format!("run_id={run_id}"));
        fs::create_dir_all(&dir)?;
        let path = dir.join("part-000.jsonl");
        let mut f = File::create(&path)?;
        for row in rows {
            serde_json::to_writer(&mut f, row)?;
            writeln!(&mut f)?;
        }
        Ok(())
    }

    pub fn load_runs(&self) -> Result<Vec<RunRecord>> {
        self.load_table("runs", None)
    }

    pub fn load_steps(&self, run_id: Option<&str>) -> Result<Vec<StepRecord>> {
        self.load_table("steps", run_id)
    }

    pub fn load_events(&self, run_id: Option<&str>) -> Result<Vec<ParameterEvent>> {
        self.load_table("parameter_events", run_id)
    }

    pub fn load_replays(&self, run_id: Option<&str>) -> Result<Vec<ReplayRecord>> {
        self.load_table("replays", run_id)
    }

    pub fn load_table_values(
        &self,
        table: &str,
        run_id: Option<&str>,
    ) -> Result<Vec<Value>> {
        match table {
            "runs" | "steps" | "parameter_events" | "replays" => self.load_table(table, run_id),
            other => Err(anyhow!(
                "unknown table '{other}'; expected runs | steps | parameter_events | replays"
            )),
        }
    }

    fn load_table<T: DeserializeOwned>(&self, table: &str, run_id: Option<&str>) -> Result<Vec<T>> {
        let table_dir = self.root.join(table);
        if !table_dir.exists() {
            return Ok(vec![]);
        }
        let mut out = Vec::new();
        let mut entries: Vec<PathBuf> = fs::read_dir(&table_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        entries.sort();

        for part_dir in entries {
            if let Some(target_run) = run_id {
                let expected = format!("run_id={target_run}");
                if part_dir.file_name().and_then(|n| n.to_str()) != Some(&expected) {
                    continue;
                }
            }
            let part_file = part_dir.join("part-000.jsonl");
            if !part_file.exists() {
                continue;
            }
            let file = File::open(&part_file)
                .with_context(|| format!("failed to open {}", part_file.display()))?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                out.push(serde_json::from_str::<T>(&line)?);
            }
        }
        Ok(out)
    }

    pub fn latest_run_id(&self) -> Result<Option<String>> {
        let mut runs = self.load_runs()?;
        runs.sort_by(|a, b| a.timestamp.cmp(&b.timestamp).then_with(|| a.run_id.cmp(&b.run_id)));
        Ok(runs.pop().map(|r| r.run_id))
    }

    pub fn schema_path(&self) -> PathBuf {
        Path::new(&self.root).join("schema.sql")
    }

    /// Materializes native `.parquet` files alongside JSONL partitions using pure-Rust
    /// `arrow-json` + `parquet` (no external Python/`pyarrow` dependency).
    pub fn export_parquet(&self, run_id: &str) -> Result<Vec<PathBuf>> {
        use arrow_json::reader::{infer_json_schema, ReaderBuilder};
        use parquet::arrow::ArrowWriter;
        use std::io::Cursor;
        use std::sync::Arc;

        let mut written = Vec::new();
        for table in ["runs", "steps", "parameter_events", "replays"] {
            let pdir = Path::new(&self.root)
                .join(table)
                .join(format!("run_id={run_id}"));
            let jpath = pdir.join("part-000.jsonl");
            if !jpath.exists() {
                continue;
            }
            let raw_text = fs::read_to_string(&jpath)?;
            let mut normalized = String::new();
            for line in raw_text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut val: serde_json::Value = serde_json::from_str(trimmed)?;
                if let Some(obj) = val.as_object_mut() {
                    for k in ["raw_emitted_value", "bound_value"] {
                        if let Some(v) = obj.get_mut(k) {
                            if !v.is_string() {
                                *v = serde_json::Value::String(v.to_string());
                            }
                        }
                    }
                }
                normalized.push_str(&serde_json::to_string(&val)?);
                normalized.push('\n');
            }
            if normalized.is_empty() {
                continue;
            }

            let (schema, _) = infer_json_schema(Cursor::new(normalized.as_bytes()), None)
                .with_context(|| format!("inferring Arrow schema for {table}"))?;
            let schema = Arc::new(schema);
            let reader = ReaderBuilder::new(schema.clone())
                .build(Cursor::new(normalized.as_bytes()))
                .with_context(|| format!("building Arrow JSON reader for {table}"))?;

            let out_path = pdir.join("part-000.parquet");
            let file = File::create(&out_path)?;
            let mut writer = ArrowWriter::try_new(file, schema, None)?;
            for batch in reader {
                writer.write(&batch?)?;
            }
            writer.close()?;
            written.push(out_path);
        }
        Ok(written)
    }

    /// Runs arbitrary SQL against this store's JSONL partitions using an embedded
    /// in-process DuckDB engine (via the `duckdb` crate's `bundled` feature) -- no
    /// external `duckdb` CLI or Python binding required. Applies the same view
    /// definitions as `schema.sql` (runs/steps/parameter_events/replays plus
    /// `v_attribution_chain`) so queries can reference those names directly.
    /// Returns each result row as a JSON object keyed by column name.
    #[cfg(feature = "embedded-sql")]
    pub fn run_sql(&self, query: &str) -> Result<Vec<Value>> {
        use duckdb::Connection;

        let conn = Connection::open_in_memory()
            .context("opening in-memory embedded DuckDB connection")?;
        conn.execute_batch(&format!("SET FILE_SEARCH_PATH='{}';", self.root.display()))
            .context("setting DuckDB file search path")?;
        let original_dir = std::env::current_dir().ok();
        std::env::set_current_dir(&self.root)
            .with_context(|| format!("entering store root {}", self.root.display()))?;
        let ddl_result = conn
            .execute_batch(DUCKDB_SCHEMA_SQL)
            .context("creating DuckDB views over JSONL partitions");
        if let Some(dir) = &original_dir {
            let _ = std::env::set_current_dir(dir);
        }
        ddl_result?;

        let mut stmt = conn.prepare(query).context("preparing SQL query")?;
        let col_names: Vec<String> = stmt.column_names();
        let rows_iter = stmt
            .query_map([], |row| {
                let mut obj = serde_json::Map::new();
                for (i, name) in col_names.iter().enumerate() {
                    let v: duckdb::types::Value = row.get(i)?;
                    obj.insert(name.clone(), duckdb_value_to_json(v));
                }
                Ok(Value::Object(obj))
            })
            .context("executing SQL query")?;

        let mut out = Vec::new();
        for row in rows_iter {
            out.push(row.context("reading SQL result row")?);
        }
        Ok(out)
    }
}

/// Converts a DuckDB result cell into a `serde_json::Value`, covering the column
/// types this store's own schema (ints, floats, text, bools) actually produces.
#[cfg(feature = "embedded-sql")]
fn duckdb_value_to_json(v: duckdb::types::Value) -> Value {
    use duckdb::types::Value as V;
    match v {
        V::Null => Value::Null,
        V::Boolean(b) => Value::Bool(b),
        V::TinyInt(i) => Value::from(i),
        V::SmallInt(i) => Value::from(i),
        V::Int(i) => Value::from(i),
        V::BigInt(i) => Value::from(i),
        V::HugeInt(i) => serde_json::Number::from_f64(i as f64)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        V::UTinyInt(i) => Value::from(i),
        V::USmallInt(i) => Value::from(i),
        V::UInt(i) => Value::from(i),
        V::UBigInt(i) => Value::from(i),
        V::Float(f) => serde_json::Number::from_f64(f as f64)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        V::Double(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        V::Text(s) => Value::String(s),
        other => Value::String(format!("{other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{
        DownstreamReactionTag, ParameterEvent, RunRecord, StepPhase, StepRecord, TraceBundle,
    };

    #[test]
    fn export_parquet_writes_valid_native_parquet_files() {
        let dir = std::env::temp_dir().join(format!("afr_pq_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = TraceStore::open(&dir).unwrap();
        let run_id = "run-pq-test-1";
        let bundle = TraceBundle {
            runs: vec![RunRecord {
                run_id: run_id.into(),
                model_path: "test.gguf".into(),
                quant_level: "Q4_K_M".into(),
                prompt_suite_id: "clean".into(),
                timestamp: "2026-12-26T00:00:00Z".into(),
                metadata_json: "{}".into(),
            }],
            steps: vec![StepRecord {
                run_id: run_id.into(),
                step_id: 1,
                turn_index: 0,
                phase: StepPhase::ToolSelect,
                prompt_hash: "abc".into(),
                latency_ms: 12.5,
                error_flag: false,
                case_id: "c1".into(),
                notes: "".into(),
            }],
            parameter_events: vec![
                ParameterEvent {
                    run_id: run_id.into(),
                    case_id: "c1".into(),
                    step_id: 1,
                    token_idx: 0,
                    layer_idx: 18,
                    top1_prob_pct: 95.0,
                    runner_up_margin_pct: 80.0,
                    mask_delta_pct: 12.0,
                    norm_share_pct: 50.0,
                    baseline_percentile_pct: 60.0,
                    upstream_provenance_span: "user_prompt".into(),
                    caller_step: 1,
                    target_tool: "query_records".into(),
                    param_name: "limit".into(),
                    raw_emitted_value: serde_json::json!(5),
                    bound_value: serde_json::json!(5),
                    coerced_or_defaulted: false,
                    schema_validation_status: "valid".into(),
                    tool_latency_ms: 1.0,
                    exit_status: "ok".into(),
                    return_payload_shape: "array[1]".into(),
                    row_or_match_count: 1,
                    state_diff_summary: "none".into(),
                    downstream_reaction_tag: DownstreamReactionTag::CleanHit,
                },
                ParameterEvent {
                    run_id: run_id.into(),
                    case_id: "c1".into(),
                    step_id: 1,
                    token_idx: 1,
                    layer_idx: 18,
                    top1_prob_pct: 90.0,
                    runner_up_margin_pct: 70.0,
                    mask_delta_pct: 10.0,
                    norm_share_pct: 48.0,
                    baseline_percentile_pct: 55.0,
                    upstream_provenance_span: "user_prompt".into(),
                    caller_step: 1,
                    target_tool: "query_records".into(),
                    param_name: "filter".into(),
                    raw_emitted_value: serde_json::json!("west"),
                    bound_value: serde_json::json!("west"),
                    coerced_or_defaulted: false,
                    schema_validation_status: "valid".into(),
                    tool_latency_ms: 1.0,
                    exit_status: "ok".into(),
                    return_payload_shape: "array[1]".into(),
                    row_or_match_count: 1,
                    state_diff_summary: "none".into(),
                    downstream_reaction_tag: DownstreamReactionTag::CleanHit,
                },
            ],
            replays: vec![],
        };
        store.write_bundle(run_id, &bundle).unwrap();
        let files = store.export_parquet(run_id).unwrap();
        assert_eq!(files.len(), 3);
        for f in &files {
            let bytes = fs::read(f).unwrap();
            assert!(bytes.starts_with(b"PAR1"), "expected PAR1 header in {:?}", f);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
