# Alternative Make entry point for POSIX/MinGW environments

CMAKE ?= cmake
NINJA ?= ninja
CARGO ?= cargo
HOOK_BUILD := hook_bridge/build

.PHONY: all build-rust build-hook test bench clean

all: build-rust build-hook

build-rust:
	$(CARGO) build --manifest-path tracer_core/Cargo.toml --release

build-hook:
	$(CMAKE) -S hook_bridge -B $(HOOK_BUILD) -G Ninja \
		-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
		-DAFR_USE_FAST_LINKER=ON
	$(CMAKE) --build $(HOOK_BUILD) --config Release

test:
	$(CARGO) test --manifest-path tracer_core/Cargo.toml

bench:
	$(CARGO) run --manifest-path tracer_core/Cargo.toml --release -- bench --iterations 10000

clean:
	$(CARGO) clean --manifest-path tracer_core/Cargo.toml
	rm -rf $(HOOK_BUILD)
