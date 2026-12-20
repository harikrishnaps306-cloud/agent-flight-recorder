# Agent Flight Recorder & Causal Parameter Tracer — Root Build Orchestration
# Build & link steps for hook_bridge/ (CMake + Ninja + clang/clang++) and tracer_core/ (Cargo).

set shell := ["powershell.exe", "-NoProfile", "-Command"]

build-rust:
    cargo build --manifest-path tracer_core/Cargo.toml --release

build-hook:
    cmake -S hook_bridge -B hook_bridge/build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DAFR_USE_FAST_LINKER=ON
    cmake --build hook_bridge/build --config Release

build: build-rust build-hook

test-rust:
    cargo test --manifest-path tracer_core/Cargo.toml

bench:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- bench --iterations 10000

trace-clean:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite clean --model-path models/qwen3-4b-q4_k_m.gguf --quant Q4_K_M

trace-tricky:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite tricky --model-path models/qwen3-4b-q4_k_m.gguf --quant Q4_K_M

clean:
    cargo clean --manifest-path tracer_core/Cargo.toml
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue hook_bridge/build
