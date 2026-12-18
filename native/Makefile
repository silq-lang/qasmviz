DC = ldc2
DFLAGS = -O2
PYTHON = python3
CARGO = cargo
INSTALL = install
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
INCLUDEDIR ?= $(PREFIX)/include
DOCDIR ?= $(PREFIX)/share/doc/qasmviz
# An explicit GRIDSYNTH setting preserves the legacy build interface.
ifeq ($(origin GRIDSYNTH),undefined)
CYCLOSYNTH ?= $(if $(wildcard vendor/cyclosynth/Cargo.toml),1,0)
else
CYCLOSYNTH ?= 0
endif
GRIDSYNTH ?= $(if $(filter 1,$(CYCLOSYNTH)),0,$(if $(wildcard vendor/rsgridsynth/Cargo.toml),1,0))
SYSTEM_LIBS ?= 0
FEZ_DATA_DIR = vendor/qiskit-ibm-runtime/qiskit_ibm_runtime/fake_provider/backends/fez
FEZ ?= $(if $(wildcard $(FEZ_DATA_DIR)/conf_fez.json),1,0)
SOURCES = $(sort $(wildcard source/*.d))
PROGRAM = build/qasmviz
BINARY = build/qasmviz-grid$(GRIDSYNTH)-fez$(FEZ)
ifeq ($(CYCLOSYNTH),1)
ifeq ($(GRIDSYNTH),1)
$(error Select only one of CYCLOSYNTH=1 and GRIDSYNTH=1)
endif
BINARY = build/qasmviz-cyclo$(SYSTEM_LIBS)-fez$(FEZ)
CYCLO_DIR = build/cyclo$(SYSTEM_LIBS)
CYCLO_LIBRARY = $(CYCLO_DIR)/release/libqasmviz_cyclosynth.a
CYCLO_FLAGS = -d-version=CycloSynth $(CYCLO_LIBRARY) -L-ldl -L-lpthread -L-lm
ifeq ($(SYSTEM_LIBS),1)
CYCLO_FEATURES = --features system-libs
CYCLO_FLAGS += -L-lmpc -L-lmpfr -L-lgmp
endif
endif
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

$(BINARY): $(SOURCES) Makefile $(CYCLO_LIBRARY) $(GRID_LIBRARY) $(FEZ_DATA)
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ $(SOURCES) $(CYCLO_FLAGS) $(GRID_FLAGS) $(FEZ_FLAGS)

ifeq ($(CYCLOSYNTH),1)
$(CYCLO_LIBRARY): cyclosynth/Cargo.toml cyclosynth/Cargo.lock cyclosynth/src/lib.rs $(wildcard vendor/cyclosynth/Cargo.toml) $(shell find vendor/cyclosynth/src -name '*.rs' 2>/dev/null)
	@test -f vendor/cyclosynth/Cargo.toml || { echo 'Run git submodule update --init native/vendor/cyclosynth'; exit 1; }
	$(CARGO) build --locked --release --manifest-path cyclosynth/Cargo.toml --target-dir $(CYCLO_DIR) $(CYCLO_FEATURES)
endif

$(GRID_LIBRARY): gridsynth/Cargo.toml gridsynth/Cargo.lock gridsynth/src/lib.rs $(wildcard vendor/rsgridsynth/Cargo.toml vendor/rsgridsynth/src/*.rs)
	@test -f vendor/rsgridsynth/Cargo.toml || { echo 'Run git submodule update --init before building with GRIDSYNTH=1' >&2; exit 1; }
	$(CARGO) build --locked --release --manifest-path gridsynth/Cargo.toml --target-dir build/cargo

install: $(BINARY)
	$(INSTALL) -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(INCLUDEDIR)"
	$(INSTALL) -m 0755 $(BINARY) "$(DESTDIR)$(BINDIR)/qasmviz"
	$(INSTALL) -m 0644 include/qasmviz_host.h "$(DESTDIR)$(INCLUDEDIR)/qasmviz_host.h"
ifeq ($(CYCLOSYNTH),1)
	$(INSTALL) -d "$(DESTDIR)$(DOCDIR)/cyclosynth"
	$(INSTALL) -m 0644 vendor/cyclosynth/LICENSE vendor/cyclosynth/THIRD_PARTY.md "$(DESTDIR)$(DOCDIR)/cyclosynth/"
endif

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
