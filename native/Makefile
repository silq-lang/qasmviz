DC = ldc2
DFLAGS = -O2
PYTHON = python3
CARGO = cargo
INSTALL = install
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
INCLUDEDIR ?= $(PREFIX)/include
GRIDSYNTH ?= $(if $(wildcard vendor/rsgridsynth/Cargo.toml),1,0)
FEZ_DATA_DIR = vendor/qiskit-ibm-runtime/qiskit_ibm_runtime/fake_provider/backends/fez
FEZ ?= $(if $(wildcard $(FEZ_DATA_DIR)/conf_fez.json),1,0)
SOURCES = $(sort $(wildcard source/*.d))
PROGRAM = build/qasmviz
BINARY = build/qasmviz-grid$(GRIDSYNTH)-fez$(FEZ)
REFERENCE = vendor/openqasm
REFERENCE_PARSER = build/reference-parser

ifeq ($(GRIDSYNTH),1)
GRID_LIBRARY = build/cargo/release/libqasmviz_gridsynth.a
GRID_FLAGS = -d-version=GridSynth $(GRID_LIBRARY) -L-ldl -L-lpthread -L-lm
endif
ifeq ($(FEZ),1)
FEZ_DATA = $(FEZ_DATA_DIR)/conf_fez.json $(FEZ_DATA_DIR)/props_fez.json
FEZ_FLAGS = -d-version=FakeFez -J$(FEZ_DATA_DIR)
endif

.PHONY: all install test test-oracle test-reference clean $(PROGRAM)
all: $(PROGRAM)

$(PROGRAM): $(BINARY)
	ln -sf $(notdir $(BINARY)) $@

$(BINARY): $(SOURCES) Makefile $(GRID_LIBRARY) $(FEZ_DATA)
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ $(SOURCES) $(GRID_FLAGS) $(FEZ_FLAGS)

$(GRID_LIBRARY): gridsynth/Cargo.toml gridsynth/Cargo.lock gridsynth/src/lib.rs $(wildcard vendor/rsgridsynth/Cargo.toml vendor/rsgridsynth/src/*.rs)
	@test -f vendor/rsgridsynth/Cargo.toml || { echo 'Run git submodule update --init before building with GRIDSYNTH=1' >&2; exit 1; }
	$(CARGO) build --locked --release --manifest-path gridsynth/Cargo.toml --target-dir build/cargo

install: $(BINARY)
	$(INSTALL) -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(INCLUDEDIR)"
	$(INSTALL) -m 0755 $(BINARY) "$(DESTDIR)$(BINDIR)/qasmviz"
	$(INSTALL) -m 0644 include/qasmviz_host.h "$(DESTDIR)$(INCLUDEDIR)/qasmviz_host.h"

test: $(PROGRAM)
	$(PYTHON) tests/test_native.py $(PROGRAM)

test-oracle: $(PROGRAM)
	$(PYTHON) tests/test_oracle.py $(PROGRAM)

$(REFERENCE_PARSER): tests/reference_parser.d source/syntax.d Makefile
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ tests/reference_parser.d source/syntax.d

test-reference: $(REFERENCE_PARSER)
	@test -d $(REFERENCE)/source/grammar/tests || { echo 'Run git submodule update --init native/vendor/openqasm from the repository root' >&2; exit 1; }
	$(PYTHON) tests/test_reference.py $(REFERENCE_PARSER) $(REFERENCE)

clean:
	rm -rf build
