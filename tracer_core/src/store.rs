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

    /// Materializes native `.parquet` files alongside JSONL partitions using local `pyarrow`
    /// when `--parquet` is requested on `tracer.exe trace`.
    pub fn export_parquet(&self, run_id: &str) -> Result<Vec<PathBuf>> {
        let py_script = r#"
import json, sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

root = Path(sys.argv[1])
run_id = sys.argv[2]
written = []
for table in ("runs", "steps", "parameter_events", "replays"):
    pdir = root / table / f"run_id={run_id}"
    jpath = pdir / "part-000.jsonl"
    if not jpath.exists():
        continue
    rows = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        continue
    for r in rows:
        for k in ("raw_emitted_value", "bound_value"):
            if k in r and not isinstance(r[k], str):
                r[k] = json.dumps(r[k])
    out = pdir / "part-000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), out)
    written.append(str(out))
print("\n".join(written))
"#;
        let out = std::process::Command::new("python")
            .arg("-c")
            .arg(py_script)
            .arg(&self.root)
            .arg(run_id)
            .output();

        let output = match out {
            Ok(o) if o.status.success() => o,
            _ => {
                // Fallback to explicit Python 3.11 path on Windows if `python` isn't on PATH
                let py311 = r"C:\Users\acer\AppData\Local\Programs\Python\Python311\python.exe";
                std::process::Command::new(py311)
                    .arg("-c")
                    .arg(py_script)
                    .arg(&self.root)
                    .arg(run_id)
                    .output()
                    .context("failed to run python pyarrow for Parquet export")?
            }
        };
        if !output.status.success() {
            return Err(anyhow!(
                "parquet export failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let paths = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(PathBuf::from)
            .collect();
        Ok(paths)
    }
}
