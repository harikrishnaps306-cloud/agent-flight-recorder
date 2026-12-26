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

const ATTRIBUTION_VIEW_SQL: &str = r#"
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

const TABLES: [&str; 4] = ["runs", "steps", "parameter_events", "replays"];

/// Columns of `replays`, so it stays queryable before the first replay is recorded.
const REPLAY_COLUMNS: [(&str, &str); 12] = [
    ("replay_id", "VARCHAR"),
    ("source_run_id", "VARCHAR"),
    ("case_id", "VARCHAR"),
    ("pinned_step_id", "BIGINT"),
    ("intervention_type", "VARCHAR"),
    ("scale_factor", "DOUBLE"),
    ("intervention_detail", "VARCHAR"),
    ("causal_recovery_pct", "DOUBLE"),
    ("regression_suite_passed", "BOOLEAN"),
    ("baseline_reaction", "VARCHAR"),
    ("replayed_reaction", "VARCHAR"),
    ("kv_prefix_reused", "BOOLEAN"),
];

pub struct TraceStore {
    pub root: PathBuf,
}

impl TraceStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        for table in TABLES {
            fs::create_dir_all(root.join(table))?;
        }
        let store = Self { root };
        store.write_schema()?;
        Ok(store)
    }

    fn has_rows(&self, table: &str) -> bool {
        fs::read_dir(self.root.join(table)).is_ok_and(|mut entries| {
            entries.any(|e| e.is_ok_and(|e| e.path().join("part-000.jsonl").is_file()))
        })
    }

    /// DuckDB views over the JSONL partitions under `base` (empty for relative paths).
    /// DuckDB rejects a view whose glob matches no file, so `replays` falls back to a typed
    /// empty view until there is one.
    fn schema_sql(&self, base: &str) -> String {
        let base = base.replace('\'', "''");
        let mut sql = String::from(
            "-- Agent Flight Recorder & Causal Parameter Tracer: DuckDB schema (generated)\n\
             -- Run from this directory. To materialize Parquet:\n\
             --   COPY (SELECT * FROM parameter_events) TO 'parameter_events.parquet' (FORMAT PARQUET);\n",
        );
        for table in TABLES {
            let select = if table == "replays" && !self.has_rows(table) {
                let cols: Vec<String> = REPLAY_COLUMNS
                    .iter()
                    .map(|(name, ty)| format!("NULL::{ty} AS {name}"))
                    .collect();
                format!("SELECT {} WHERE false", cols.join(", "))
            } else {
                format!("SELECT * FROM read_json_auto('{base}{table}/run_id=*/part-*.jsonl', hive_partitioning=false)")
            };
            sql.push_str(&format!("\nCREATE OR REPLACE VIEW {table} AS\n{select};\n"));
        }
        sql.push_str(ATTRIBUTION_VIEW_SQL);
        sql
    }

    fn write_schema(&self) -> Result<()> {
        let sql = self.schema_sql("");
        let path = self.schema_path();
        if fs::read_to_string(&path).ok().as_deref() != Some(sql.as_str()) {
            fs::write(&path, sql)?;
        }
        Ok(())
    }

    pub fn write_bundle(&self, run_id: &str, bundle: &TraceBundle) -> Result<()> {
        self.write_partition("runs", run_id, &bundle.runs)?;
        self.write_partition("steps", run_id, &bundle.steps)?;
        self.write_partition("parameter_events", run_id, &bundle.parameter_events)?;
        if !bundle.replays.is_empty() {
            self.write_partition("replays", run_id, &bundle.replays)?;
        }
        self.write_schema()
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
        self.write_schema()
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
        for table in TABLES {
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

    /// Runs SQL against this store in an embedded, in-memory DuckDB, with the same views as
    /// `schema.sql`. Returns one JSON object per row, keyed by column name.
    #[cfg(feature = "embedded-sql")]
    pub fn run_sql(&self, query: &str) -> Result<Vec<Value>> {
        if !self.has_rows("runs") {
            return Err(anyhow!("no runs recorded in {} yet", self.root.display()));
        }
        let conn = duckdb::Connection::open_in_memory().context("opening embedded DuckDB")?;
        let root = std::path::absolute(&self.root)?;
        let base = format!("{}/", root.display()).replace('\\', "/");
        conn.execute_batch(&self.schema_sql(&base))
            .context("creating DuckDB views over JSONL partitions")?;

        let mut stmt = conn.prepare(query).context("preparing SQL query")?;
        let mut rows = stmt.query([]).context("executing SQL query")?;
        // Column names exist only once the statement has executed.
        let names = rows.as_ref().map(|s| s.column_names()).unwrap_or_default();
        let mut out = Vec::new();
        while let Some(row) = rows.next().context("reading SQL result row")? {
            let mut obj = serde_json::Map::new();
            for (i, name) in names.iter().enumerate() {
                obj.insert(name.clone(), duckdb_value_to_json(row.get(i)?));
            }
            out.push(Value::Object(obj));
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

    fn sample_bundle(run_id: &str) -> TraceBundle {
        TraceBundle {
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
        }
    }

    fn temp_store(tag: &str) -> (PathBuf, TraceStore) {
        let dir = std::env::temp_dir().join(format!("afr_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = TraceStore::open(&dir).unwrap();
        (dir, store)
    }

    fn sample_replay(run_id: &str) -> ReplayRecord {
        ReplayRecord {
            replay_id: "replay-1".into(),
            source_run_id: run_id.into(),
            case_id: "c1".into(),
            pinned_step_id: 1,
            intervention_type: crate::schema::InterventionType::ParamSwap,
            scale_factor: 1.0,
            intervention_detail: "test".into(),
            causal_recovery_pct: 100.0,
            regression_suite_passed: true,
            baseline_reaction: "SchemaError".into(),
            replayed_reaction: "CleanHit".into(),
            kv_prefix_reused: false,
        }
    }

    #[test]
    fn schema_views_only_glob_replays_once_one_exists() {
        let (dir, store) = temp_store("schema");
        let read = || fs::read_to_string(store.schema_path()).unwrap();
        assert!(!read().contains("replays/run_id=*"));
        store.append_replay(&sample_replay("r1")).unwrap();
        assert!(read().contains("replays/run_id=*"));
        let json = serde_json::to_value(sample_replay("r1")).unwrap();
        let mut fields: Vec<_> = json.as_object().unwrap().keys().map(String::as_str).collect();
        let mut columns: Vec<_> = REPLAY_COLUMNS.iter().map(|c| c.0).collect();
        fields.sort_unstable();
        columns.sort_unstable();
        assert_eq!(fields, columns, "REPLAY_COLUMNS must mirror ReplayRecord");
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "embedded-sql")]
    #[test]
    fn embedded_sql_queries_views_with_and_without_replays() {
        let (dir, store) = temp_store("sql");
        assert!(store.run_sql("SELECT 1").is_err(), "an empty store has nothing to query");
        store.write_bundle("r1", &sample_bundle("r1")).unwrap();

        let rows = store
            .run_sql("SELECT param_name, top1_prob_pct FROM v_attribution_chain ORDER BY param_name")
            .unwrap();
        assert_eq!(
            rows,
            vec![
                serde_json::json!({"param_name": "filter", "top1_prob_pct": 90.0}),
                serde_json::json!({"param_name": "limit", "top1_prob_pct": 95.0}),
            ]
        );
        let count = "SELECT count(*) AS n FROM replays";
        assert_eq!(store.run_sql(count).unwrap()[0]["n"], 0);
        store.append_replay(&sample_replay("r1")).unwrap();
        assert_eq!(store.run_sql(count).unwrap()[0]["n"], 1);
        assert!(store.run_sql("SELECT nope FROM runs").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_parquet_writes_valid_native_parquet_files() {
        let (dir, store) = temp_store("pq_test");
        let run_id = "run-pq-test-1";
        store.write_bundle(run_id, &sample_bundle(run_id)).unwrap();
        let files = store.export_parquet(run_id).unwrap();
        assert_eq!(files.len(), 3);
        for f in &files {
            let bytes = fs::read(f).unwrap();
            assert!(bytes.starts_with(b"PAR1"), "expected PAR1 header in {:?}", f);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
