# Agent Flight Recorder & Causal Parameter Tracer — Root Build Orchestration
# Build & link steps for hook_bridge/ (CMake + Ninja + clang/clang++) and tracer_core/ (Cargo).

set shell := ["powershell.exe", "-NoProfile", "-Command"]

# Where the llama.cpp checkout lives, and the Visual Studio Build Tools install used
# as nvcc's required host compiler for a CUDA build. Override if yours differ:
#   just --set llama_dir D:/tools/llama.cpp build-hook-cuda
llama_dir := env_var_or_default("LLAMA_DIR", "C:/tools/llama.cpp")
vcvars := env_var_or_default("AFR_VCVARS64", "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat")
cuda_bin := env_var_or_default("AFR_CUDA_BIN", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin")

build-rust:
    cargo build --manifest-path tracer_core/Cargo.toml --release

build-hook:
    cmake -S hook_bridge -B hook_bridge/build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DAFR_USE_FAST_LINKER=ON
    cmake --build hook_bridge/build --config Release

# GPU build: links against {{llama_dir}}/build_cuda (GGML_CUDA=ON) instead of the plain
# CPU build_dir, using MSVC (cl.exe) as nvcc requires on Windows. Needs a CUDA-enabled
# llama.cpp build_cuda tree already configured/built at {{llama_dir}}/build_cuda.
build-hook-cuda:
    cmd /c "call \"{{vcvars}}\" && set \"LLAMA_DIR={{llama_dir}}\" && cmake -S hook_bridge -B hook_bridge/build_gpu -G Ninja -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe -DAFR_WITH_LLAMA=ON -DLLAMA_BUILD_SUBDIR=build_cuda && cmake --build hook_bridge/build_gpu --config Release"

build: build-rust build-hook

test-rust:
    cargo test --manifest-path tracer_core/Cargo.toml

# Runs a live GPU trace with every DLL (afr_hook_bridge, llama/ggml-cuda, cublas, cudart)
# on PATH for this one command, without needing a permanently modified PATH.
trace-live-gpu MODEL:
    $env:PATH = "hook_bridge/build_gpu;{{llama_dir}}/build_cuda/bin;{{cuda_bin}}/x64;{{cuda_bin}};" + $env:PATH; cargo run --manifest-path tracer_core/Cargo.toml --release --features link-hook-bridge -- trace --suite clean --model-path {{MODEL}} --n-gpu-layers 999 --quant Q4_K_M

bench:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- bench --iterations 10000

trace-clean:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite clean --model-path models/qwen3-4b-q4_k_m.gguf --quant Q4_K_M

trace-tricky:
    cargo run --manifest-path tracer_core/Cargo.toml --release -- trace --suite tricky --model-path models/qwen3-4b-q4_k_m.gguf --quant Q4_K_M

clean:
    cargo clean --manifest-path tracer_core/Cargo.toml
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue hook_bridge/build
