DC = ldc2
DFLAGS = -O2
PYTHON = python3
CARGO = cargo
GRIDSYNTH ?= $(if $(wildcard vendor/rsgridsynth/Cargo.toml),1,0)
SOURCES = $(sort $(wildcard source/*.d))
PROGRAM = build/qasmviz
BINARY = build/qasmviz-grid$(GRIDSYNTH)

ifeq ($(GRIDSYNTH),1)
GRID_LIBRARY = build/cargo/release/libqasmviz_gridsynth.a
GRID_FLAGS = -d-version=GridSynth $(GRID_LIBRARY) -L-ldl -L-lpthread -L-lm
endif

.PHONY: all test test-oracle clean $(PROGRAM)
all: $(PROGRAM)

$(PROGRAM): $(BINARY)
	ln -sf $(notdir $(BINARY)) $@

$(BINARY): $(SOURCES) Makefile $(GRID_LIBRARY)
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ $(SOURCES) $(GRID_FLAGS)

$(GRID_LIBRARY): gridsynth/Cargo.toml gridsynth/Cargo.lock gridsynth/src/lib.rs $(wildcard vendor/rsgridsynth/Cargo.toml vendor/rsgridsynth/src/*.rs)
	@test -f vendor/rsgridsynth/Cargo.toml || { echo 'Run git submodule update --init before building with GRIDSYNTH=1' >&2; exit 1; }
	$(CARGO) build --locked --release --manifest-path gridsynth/Cargo.toml --target-dir build/cargo

test: $(PROGRAM)
	$(PYTHON) tests/test_native.py $(PROGRAM)

test-oracle: $(PROGRAM)
	$(PYTHON) tests/test_oracle.py $(PROGRAM)

clean:
	rm -rf build
