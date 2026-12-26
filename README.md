# Agent Flight Recorder & Causal Parameter Tracer (v1 Vertical Slice)

A local, low-overhead systems debugger for open-weight tool-calling LLMs that tracks the end-to-end parameter lifecycle (**Parameter Activation → Parameter Routing/Binding → Tool & Downstream Reaction**) paired with counterfactual replay (live C++ `cb_eval` activation patching when `--model-path <real.gguf>` is passed to `replay` with `--features link-hook-bridge`, or deterministic `param_swap` / mock replay without a model).

## Execution Modes (Explicit — No Silent Fake Data)

`tracer` refuses to synthesize fake logits by default. You must choose one of three explicit modes:

1. **Native `llama.cpp` GGUF (`--model-path <path.gguf>` + `--features link-hook-bridge`):**
   - Runs real GGUF inference via `afr_llama_run_prompt` in `hook_bridge/`.
   - Attaches `cb_eval` outside graph-reuse-only branches, capturing real per-layer `norm_share_pct`, automatic `result_output` logits, and schema-masked `mask_delta_pct`.
   - `--n-gpu-layers` passes directly to `llama_model_params::n_gpu_layers` (requires `llama.cpp` compiled with a GPU backend such as `-DGGML_CUDA=ON`; CPU-only `llama.cpp` builds fall back to CPU).
2. **Live Local Ollama (`--ollama-model <name>`):**
   - Connects to local Ollama (`127.0.0.1:11434/api/chat`) with `logprobs: true` and records real model tool calls and token probabilities.
   - *Note:* Because Ollama's HTTP API does not expose internal layer tensors or raw-vs-grammar logit arrays, `mask_delta_pct` and `norm_share_pct` are `0.0` in `OllamaLive` mode. Use `LlamaCppNative` for full internal telemetry.
3. **Offline Mock Simulation (`--mock-sim`):**
   - Deterministic, no-LLM simulation mode for fast unit/CI testing of the schema validator, ring buffer, storage layout, and regression fixtures. Tagged `execution_mode: "mock_sim_no_llm"` in `runs.metadata_json`.

## Architecture

- **`hook_bridge/` (C / C++):**
  - Integrates with `llama.cpp` / `ggml` v1.0+ (`-DAFR_WITH_LLAMA=ON`).
  - `cb_eval` captures targeted layer L2 norms and `result_output` logits at decision-token boundaries, plus conservative `afr_bridge_set_patch` scaling (`±1.5`).
  - Streams fixed-size 128-byte `AfrTelemetryFrame` structs into a lock-free SPSC ring buffer (`C/C++ → Rust`).
  - Includes C++ unit tests (`afr_cpp_tests` via `ctest`).
- **`tracer_core/` (Rust):**
  - Owns the agent state machine, tool schema validator, 3-tool deterministic sandbox (`query_records`, `filter_dataset`, `update_entry`), deterministic policy/provenance pre-action gate, regression fixture exporter, and CLI (`trace`, `query`, `replay`, `diff`, `bench`).
  - Writes partitioned JSONL tables (`runs`, `steps`, `parameter_events`, `replays`) plus a DuckDB `schema.sql` view file; pass `--parquet` on `trace` to also write native `.parquet` files. Build with `--features embedded-sql` for `tracer sql "<query>"`, which runs an embedded DuckDB over the same views.
  - Pre-action gate: rule-based signals plus an in-process `all-MiniLM-L6-v2` divergence score (no Python). Weights are read from the local Hugging Face cache or `AFR_MINILM_DIR`; without them the gate uses rules only. It is a heuristic, not a classifier trained on labeled attacks.
  - Live replay prefills the prompt once and decodes both the baseline and the patched branch from that state (`kv_prefix_reused`), including on hybrid/recurrent models.
- **`analysis/` (Optional Python, Offline Only):**
  - Multi-model/temperature benchmarks, `all-MiniLM-L6-v2` semantic provenance-divergence probe, and CUDA PyTorch forward-hook verification.

See [METRICS.md](METRICS.md) for exact metric formulas and denominators.

## Quick Start

```powershell
# 1. Build & run C++ tests (ctest)
# On Windows without a VS Developer Prompt, pass -DCMAKE_RC_COMPILER="C:/Program Files/LLVM/bin/llvm-rc.exe" (or load VsDevCmd.bat)
cmake -S hook_bridge -B hook_bridge/build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build hook_bridge/build --config Release
ctest --test-dir hook_bridge/build --output-on-failure

# 2. Run Rust unit & integration tests
cargo test --manifest-path tracer_core/Cargo.toml

# 3. Run real GGUF inference with llama.cpp + cb_eval (requires -DAFR_WITH_LLAMA=ON)
# On Windows, ensure hook_bridge/build and llama.cpp/build/bin (and ggml/src) are on PATH:
cargo run --manifest-path tracer_core/Cargo.toml --release --features link-hook-bridge -- trace --suite clean --model-path path/to/model.gguf --quant Q4_K_M

# 3b. Run the ignored live GGUF end-to-end integration test
$env:AFR_TEST_GGUF = "path\to\model.gguf"
cargo test --manifest-path tracer_core/Cargo.toml --release --features link-hook-bridge -- --ignored

# 4. Run real local Ollama inference with token logprobs
cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite all --ollama-model qwen3.5:4b --quant Q4_K_M

# 5. Run offline deterministic mock simulation (no LLM)
cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite all --mock-sim --quant Q4_K_M
```
