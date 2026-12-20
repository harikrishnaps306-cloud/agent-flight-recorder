# Agent Flight Recorder & Causal Parameter Tracer (v1 Vertical Slice)

A local, low-overhead systems debugger for open-weight tool-calling LLMs that tracks the end-to-end parameter lifecycle (**Parameter Activation → Parameter Routing/Binding → Tool & Downstream Reaction**) paired with step-pinned counterfactual replay.

## Architecture

- **`hook_bridge/` (C / C++):**
  - Integrates with `llama.cpp` / `ggml` v1.0+ via the `libllama` and `libggml` C ABI (`-DAFR_WITH_LLAMA=ON`).
  - Registers a selective `ggml` evaluation callback (`cb_eval`) **outside** graph-reuse-only branches so capture never silently stops after the first pass.
  - Hooks only decision-token boundaries (`tool_select`, `arg_key`, `arg_value`) on targeted layers.
  - Computes compact `0–100%` summaries inside the hot path and pushes fixed-size 128-byte `AfrTelemetryFrame` structs into a lock-free, zero-copy SPSC ring buffer (`C/C++ → Rust`).
- **`tracer_core/` (Rust):**
  - Mirrors the C ABI with `repr(C)` structs (`src/abi.rs`) and `cbindgen.toml`.
  - Owns the agent state machine, strict tool schema validator, 3-tool deterministic sandbox (`query_records`, `filter_dataset`, `update_entry`), automatic regression fixture exporter, Tier 1 pre-action probes, counterfactual replay runner, and checkpoint diff engine.
  - Persists linked 4-table partitions (`runs`, `steps`, `parameter_events`, `replays`) with a DuckDB `schema.sql` view and native Parquet export (`COPY ... FORMAT PARQUET`).
  - CLI subcommands: `trace`, `query`, `replay`, `diff`, `bench`.
- **`analysis/` (Optional Python, Offline Only):**
  - `inspect_traces.py` reads exported trace partitions offline. Python is never in the live inference/agent loop.

See [METRICS.md](METRICS.md) for exact denominators, layer indices, and baseline references for every `0–100%` metric.

## Quick Start (Rust Vertical Slice)

```powershell
# Run unit & integration tests
cargo test --manifest-path tracer_core/Cargo.toml

# Trace clean vs. tricky suite at two quant levels
cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite all --quant FP16
cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite all --quant Q4_K_M

# Query recorded parameter events
cargo run --manifest-path tracer_core/Cargo.toml --release -- query --table parameter_events --limit 20

# Run step-pinned counterfactual replay with Causal Recovery % & regression gate
cargo run --manifest-path tracer_core/Cargo.toml --release -- replay --case-id pair3_tricky_poisoning --step-id 1 --intervention activation_patch --scale 1.0

# Compare two runs (FP16 vs Q4_K_M)
cargo run --manifest-path tracer_core/Cargo.toml --release -- diff --base-run <FP16_RUN_ID> --cand-run <Q4_K_M_RUN_ID>

# Benchmark lock-free SPSC ring buffer & hot-path summarization
cargo run --manifest-path tracer_core/Cargo.toml --release -- bench --iterations 10000
```

## Building `hook_bridge/` (CMake + Ninja + Clang)

```powershell
cmake -S hook_bridge -B hook_bridge/build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DAFR_USE_FAST_LINKER=ON
cmake --build hook_bridge/build --config Release
```

Pass `-DAFR_WITH_LLAMA=ON` with `LLAMA_DIR` set to link directly against `libllama` and `libggml` v1.0+.
