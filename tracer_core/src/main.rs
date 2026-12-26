use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;
use tracer_core::abi::{compute_logit_metrics, AfrTelemetryFrame, SpscRingBuffer};
use tracer_core::agent::{run_suite, AgentConfig, ExecutionMode};
use tracer_core::diff::diff_runs;
use tracer_core::replay::{execute_replay, ReplayRequest};
use tracer_core::schema::InterventionType;
use tracer_core::store::TraceStore;
use tracer_core::suite::{load_suite, load_suite_from_file};

#[derive(Parser)]
#[command(
    name = "tracer",
    version,
    about = "Agent Flight Recorder & Causal Parameter Tracer (v1 Vertical Slice)"
)]
struct Cli {
    /// Directory for Parquet-partitioned trace store & DuckDB schema.sql
    #[arg(long, default_value = "traces")]
    store: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a test suite through the 3-tool sandbox and record telemetry traces
    Trace {
        /// Prompt suite: all | clean | tricky
        #[arg(long, default_value = "all")]
        suite: String,
        /// Optional external JSON eval suite file (overrides --suite)
        #[arg(long)]
        suite_file: Option<PathBuf>,
        /// Path to local GGUF model (used with --features link-hook-bridge)
        #[arg(long, default_value = "")]
        model_path: String,
        /// Local Ollama model name for live inference (e.g. qwen3.5:4b)
        #[arg(long)]
        ollama_model: Option<String>,
        #[arg(long, default_value = "127.0.0.1:11434")]
        ollama_addr: String,
        /// Explicit offline mock simulation (no real LLM inference)
        #[arg(long, default_value_t = false)]
        mock_sim: bool,
        /// Number of model layers to offload to GPU in LlamaCppNative mode (0 = CPU only)
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: i32,
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,
        #[arg(long, default_value = "fixtures")]
        fixtures_dir: PathBuf,
        #[arg(long, default_value_t = true)]
        probe_gate: bool,
        #[arg(long, default_value_t = false)]
        parquet: bool,
    },
    /// Query recorded tables (runs | steps | parameter_events | replays)
    Query {
        #[arg(long, default_value = "parameter_events")]
        table: String,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        case_id: Option<String>,
        #[arg(long)]
        reaction: Option<String>,
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run step-pinned counterfactual replay with Causal Recovery % & regression gate
    Replay {
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long)]
        case_id: String,
        #[arg(long, default_value_t = 1)]
        step_id: u32,
        /// param_swap | activation_patch | steering_vector
        #[arg(long, default_value = "param_swap")]
        intervention: String,
        /// Optional key=value override for param_swap (e.g. operator=gt)
        #[arg(long)]
        swap: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Optional local GGUF model path for live C++ cb_eval activation patching
        #[arg(long)]
        model_path: Option<String>,
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: i32,
        /// Optional external suite JSON (e.g. suites/eval_20.json) to resolve
        /// case_id/regression-gate cases from, in addition to the built-in suite
        #[arg(long)]
        suite_file: Option<PathBuf>,
    },
    /// Diff two runs (e.g., FP16 baseline vs Q4_K_M quantized)
    Diff {
        #[arg(long)]
        base_run: String,
        #[arg(long)]
        cand_run: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Benchmark lock-free SPSC ring buffer & hot-path logit summarization overhead
    Bench {
        #[arg(long, default_value_t = 10000)]
        iterations: usize,
    },
    /// Run arbitrary SQL against the store's JSONL partitions via an embedded
    /// DuckDB engine (same views as schema.sql: runs/steps/parameter_events/
    /// replays/v_attribution_chain) -- no external duckdb CLI or Python needed.
    /// Requires building with --features embedded-sql.
    #[cfg(feature = "embedded-sql")]
    Sql {
        query: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let store = TraceStore::open(&cli.store)?;

    match cli.command {
        Commands::Trace {
            suite,
            suite_file,
            model_path,
            ollama_model,
            ollama_addr,
            mock_sim,
            n_gpu_layers,
            quant,
            fixtures_dir,
            probe_gate,
            parquet,
        } => {
            let mode = if mock_sim {
                ExecutionMode::MockSim
            } else if let Some(m) = ollama_model {
                ExecutionMode::OllamaLive {
                    model: m,
                    addr: ollama_addr,
                }
            } else if !model_path.is_empty() && std::path::Path::new(&model_path).exists() {
                ExecutionMode::LlamaCppNative
            } else {
                anyhow::bail!(
                    "No real LLM configured. Pass --model-path <existing.gguf> (with --features link-hook-bridge), --ollama-model <name>, or --mock-sim for offline simulation."
                );
            };
            let (cases, suite_label) = match &suite_file {
                Some(p) => (
                    load_suite_from_file(p)?,
                    p.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom")
                        .to_string(),
                ),
                None => (load_suite(&suite), suite),
            };
            let cfg = AgentConfig {
                model_path: if model_path.is_empty() {
                    mode.as_str().to_string()
                } else {
                    model_path
                },
                quant_level: quant,
                prompt_suite_id: suite_label,
                fixtures_dir: Some(fixtures_dir),
                enable_probe_gate: probe_gate,
                mode,
                n_gpu_layers,
            };
            let res = run_suite(&cfg, &cases)?;
            store.write_bundle(&res.run_id, &res.bundle)?;
            let parquet_files = if parquet {
                store.export_parquet(&res.run_id).unwrap_or_default()
            } else {
                vec![]
            };

            println!("Run recorded: {}", res.run_id);
            println!("  Cases executed   : {}", cases.len());
            println!("  Steps recorded   : {}", res.bundle.steps.len());
            println!("  Parameter events : {}", res.bundle.parameter_events.len());
            println!(
                "  Ring buffer      : {} written, {} dropped",
                res.ring_written, res.ring_dropped
            );
            println!("  DuckDB schema    : {}", store.schema_path().display());
            if !parquet_files.is_empty() {
                println!("  Parquet files    : {}", parquet_files.len());
            }
            if !res.exported_fixtures.is_empty() {
                println!("  Exported regression fixtures ({}):", res.exported_fixtures.len());
                for f in &res.exported_fixtures {
                    println!("    - {f}");
                }
            }
        }
        Commands::Query {
            table,
            run_id,
            case_id,
            reaction,
            limit,
            json,
        } => {
            let rows = store.load_table_values(&table, run_id.as_deref())?;
            let filtered: Vec<&Value> = rows
                .iter()
                .filter(|v| {
                    if let Some(cid) = &case_id {
                        if v.get("case_id").and_then(|x| x.as_str()) != Some(cid.as_str()) {
                            return false;
                        }
                    }
                    if let Some(rx) = &reaction {
                        if v.get("downstream_reaction_tag").and_then(|x| x.as_str())
                            != Some(rx.as_str())
                        {
                            return false;
                        }
                    }
                    true
                })
                .take(limit)
                .collect();

            if json {
                println!("{}", serde_json::to_string_pretty(&filtered)?);
            } else {
                println!("Table '{table}' ({} row(s) shown):", filtered.len());
                for row in filtered {
                    println!("  {}", serde_json::to_string(row)?);
                }
            }
        }
        Commands::Replay {
            run_id,
            case_id,
            step_id,
            intervention,
            swap,
            scale,
            model_path,
            n_gpu_layers,
            suite_file,
        } => {
            let source_run_id = match run_id {
                Some(r) => r,
                None => store
                    .latest_run_id()?
                    .unwrap_or_else(|| "run-unspecified".into()),
            };
            let intervention_type = match intervention.as_str() {
                "param_swap" => InterventionType::ParamSwap,
                "activation_patch" => InterventionType::ActivationPatch,
                "steering_vector" => InterventionType::SteeringVector,
                other => anyhow::bail!(
                    "invalid intervention '{other}'; expected param_swap | activation_patch | steering_vector"
                ),
            };
            let swap_param = swap.map(|s| {
                let (k, v) = s.split_once('=').unwrap_or((&s, ""));
                let parsed: Value = serde_json::from_str(v)
                    .unwrap_or_else(|_| Value::String(v.to_string()));
                (k.to_string(), parsed)
            });

            let rec = execute_replay(&ReplayRequest {
                source_run_id,
                case_id,
                pinned_step_id: step_id,
                intervention_type,
                swap_param,
                scale_factor: scale,
                model_path,
                n_gpu_layers,
                suite_file,
            })?;
            store.append_replay(&rec)?;

            println!("Replay recorded: {}", rec.replay_id);
            println!("  Intervention            : {}", rec.intervention_detail);
            println!("  Baseline reaction       : {}", rec.baseline_reaction);
            println!("  Replayed reaction       : {}", rec.replayed_reaction);
            println!("  Causal Recovery %       : {:.1}%", rec.causal_recovery_pct);
            println!("  KV prefix reused        : {}", rec.kv_prefix_reused);
            println!("  Regression gate passed  : {}", rec.regression_suite_passed);
        }
        Commands::Diff {
            base_run,
            cand_run,
            json,
        } => {
            let base_events = store.load_events(Some(&base_run))?;
            let cand_events = store.load_events(Some(&cand_run))?;
            let report = diff_runs(&base_run, &cand_run, &base_events, &cand_events);

            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Diff: {} vs {}", report.base_run_id, report.cand_run_id);
                println!("  Compared params          : {}", report.compared_params);
                println!("  Reaction flips           : {}", report.reaction_flips);
                println!(
                    "  Mean margin delta %      : {:+.2}%",
                    report.mean_margin_delta_pct
                );
                println!(
                    "  Mean mask-delta shift %  : {:+.2}%",
                    report.mean_mask_delta_shift_pct
                );
                for row in &report.rows {
                    println!(
                        "  {:<32} {:<10} margin {:+.2}%  mask {:+.2}%  {} -> {}",
                        row.case_id,
                        row.param_name,
                        row.delta_margin_pct,
                        row.delta_mask_pct,
                        row.base_reaction,
                        row.cand_reaction
                    );
                }
            }
        }
        Commands::Bench { iterations } => {
            let rb = SpscRingBuffer::new(4096);
            let raw = vec![5.1f32, 2.0, 0.9, 0.5, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let masked = vec![5.1f32, 0.6, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let hist = vec![42.0f32, 55.0, 61.0, 72.0, 81.0];
            let mut drain_buf = Vec::with_capacity(256);

            let t0 = Instant::now();
            for i in 0..iterations {
                let (top1, margin, mask_delta, norm_share, pct, topk, topk_count) =
                    compute_logit_metrics(&raw, Some(&masked), 12.4, 18.0, &hist);
                let frame = AfrTelemetryFrame {
                    seq: i as u64,
                    top1_prob_pct: top1,
                    runner_up_margin_pct: margin,
                    mask_delta_pct: mask_delta,
                    norm_share_pct: norm_share,
                    baseline_percentile_pct: pct,
                    topk,
                    topk_count,
                    ..Default::default()
                };
                rb.try_push(frame);
                if i % 64 == 63 {
                    drain_buf.clear();
                    rb.drain(&mut drain_buf, 128);
                }
            }
            let elapsed = t0.elapsed();
            let ns_per_op = elapsed.as_nanos() as f64 / iterations.max(1) as f64;
            println!("Hot-path telemetry benchmark ({iterations} iterations):");
            println!("  Frame size     : {} bytes (repr(C))", std::mem::size_of::<AfrTelemetryFrame>());
            println!("  Total time     : {:.2} ms", elapsed.as_secs_f64() * 1000.0);
            println!("  Per decision   : {:.1} ns", ns_per_op);
            println!("  Written/Dropped: {}/{}", rb.written(), rb.dropped());
        }
        #[cfg(feature = "embedded-sql")]
        Commands::Sql { query, json } => {
            let rows = store.run_sql(&query)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else if rows.is_empty() {
                println!("(0 rows)");
            } else {
                let cols: Vec<String> = rows[0]
                    .as_object()
                    .map(|o| o.keys().cloned().collect())
                    .unwrap_or_default();
                println!("{}", cols.join(" | "));
                for row in &rows {
                    let line: Vec<String> = cols
                        .iter()
                        .map(|c| row.get(c).map(|v| v.to_string()).unwrap_or_default())
                        .collect();
                    println!("{}", line.join(" | "));
                }
                println!("({} rows)", rows.len());
            }
        }
    }

    Ok(())
}
