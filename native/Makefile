DC = ldc2
DFLAGS = -O2
PYTHON = python3
CARGO = cargo
INSTALL = install
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
INCLUDEDIR ?= $(PREFIX)/include
DOCDIR ?= $(PREFIX)/share/doc/qasmviz
# Preserve explicit GRIDSYNTH=0/1 builds unless both backends are requested.
ifeq ($(origin GRIDSYNTH),undefined)
CYCLOSYNTH ?= $(if $(wildcard vendor/cyclosynth/Cargo.toml),1,0)
else
CYCLOSYNTH ?= 0
endif
GRIDSYNTH ?= $(if $(wildcard vendor/rsgridsynth/Cargo.toml),1,0)
SYSTEM_LIBS ?= 0
QBLAZE ?= $(if $(wildcard vendor/qblaze/Cargo.toml),1,0)
FEZ_DATA_DIR = vendor/qiskit-ibm-runtime/qiskit_ibm_runtime/fake_provider/backends/fez
FEZ ?= $(if $(wildcard $(FEZ_DATA_DIR)/conf_fez.json),1,0)
SOURCES = $(sort $(wildcard source/*.d))
PROGRAM = build/qasmviz
BINARY = build/qasmviz-grid$(GRIDSYNTH)-fez$(FEZ)
REFERENCE = vendor/openqasm
REFERENCE_PARSER = build/reference-parser

ifeq ($(GRIDSYNTH),1)
SYNTH = gridsynth
SYNTH_DIR = build/cargo
SYNTH_FLAGS += -d-version=GridSynth
SYNTH_INPUTS += gridsynth/src/lib.rs $(wildcard vendor/rsgridsynth/Cargo.toml vendor/rsgridsynth/src/*.rs)
endif
ifeq ($(CYCLOSYNTH),1)
SYNTH = $(if $(filter 1,$(GRIDSYNTH)),synthesis,cyclosynth)
SYNTH_DIR = build/cyclo$(SYSTEM_LIBS)
BINARY = build/qasmviz-grid$(GRIDSYNTH)-cyclo$(SYSTEM_LIBS)-fez$(FEZ)
SYNTH_FLAGS += -d-version=CycloSynth
SYNTH_INPUTS += cyclosynth/src/lib.rs $(wildcard vendor/cyclosynth/Cargo.toml) $(shell find vendor/cyclosynth/src -name '*.rs' 2>/dev/null)
ifeq ($(SYSTEM_LIBS),1)
SYNTH_FEATURES = --features system-libs
SYNTH_LIBS = -L-lmpc -L-lmpfr -L-lgmp
endif
endif
ifdef SYNTH
SYNTH_LIBRARY = $(SYNTH_DIR)/release/libqasmviz_$(SYNTH).a
SYNTH_FLAGS += $(SYNTH_LIBRARY) $(SYNTH_LIBS) -L-ldl -L-lpthread -L-lm
endif
ifeq ($(QBLAZE),1)
BINARY := $(BINARY)-qblaze
QBLAZE_DIR = build/qblaze
QBLAZE_ARCHIVE = $(QBLAZE_DIR)/release/libqblaze.a
QBLAZE_LIB = $(QBLAZE_ARCHIVE)
ifdef SYNTH
# Two independent Rust staticlibs export conflicting runtime symbols.
# Give qblaze a private runtime and expose just its C ABI to the linker.
QBLAZE_LIB = $(QBLAZE_DIR)/qblaze.o
endif
QBLAZE_FLAGS = -d-version=QBlaze $(QBLAZE_LIB) -L-ldl -L-lpthread -L-lm
endif
ifeq ($(FEZ),1)
FEZ_DATA = $(FEZ_DATA_DIR)/conf_fez.json $(FEZ_DATA_DIR)/props_fez.json
FEZ_FLAGS = -d-version=FakeFez -J$(FEZ_DATA_DIR)
endif

.PHONY: all install test test-oracle test-reference clean $(PROGRAM)
all: $(PROGRAM)

$(PROGRAM): $(BINARY)
	ln -sf $(notdir $(BINARY)) $@

$(BINARY): $(SOURCES) Makefile $(SYNTH_LIBRARY) $(FEZ_DATA) $(QBLAZE_LIB)
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ $(SOURCES) $(SYNTH_FLAGS) $(FEZ_FLAGS) $(QBLAZE_FLAGS)

ifeq ($(QBLAZE),1)
$(QBLAZE_ARCHIVE): $(wildcard vendor/qblaze/Cargo.*) $(shell find vendor/qblaze/src -name '*.rs' 2>/dev/null)
	@test -f vendor/qblaze/Cargo.toml || { echo 'Run git submodule update --init native/vendor/qblaze'; exit 1; }
	$(CARGO) rustc --locked --manifest-path vendor/qblaze/Cargo.toml --target-dir $(QBLAZE_DIR) --release --lib --crate-type staticlib

ifdef SYNTH
OBJCOPY ?= objcopy
$(QBLAZE_LIB): $(QBLAZE_ARCHIVE)
	$(LD) -r --whole-archive $< --no-whole-archive -o $@.tmp
	$(OBJCOPY) --wildcard --keep-global-symbol='qblaze_*' $@.tmp $@
	rm -f $@.tmp
endif
endif

ifdef SYNTH
$(SYNTH_LIBRARY): $(SYNTH)/Cargo.toml $(SYNTH)/Cargo.lock $(SYNTH)/src/lib.rs $(SYNTH_INPUTS)
ifeq ($(GRIDSYNTH),1)
	@test -f vendor/rsgridsynth/Cargo.toml || { echo 'Run git submodule update --init native/vendor/rsgridsynth'; exit 1; }
endif
ifeq ($(CYCLOSYNTH),1)
	@test -f vendor/cyclosynth/Cargo.toml || { echo 'Run git submodule update --init native/vendor/cyclosynth'; exit 1; }
endif
	$(CARGO) build --locked --release --manifest-path $(SYNTH)/Cargo.toml --target-dir $(SYNTH_DIR) $(SYNTH_FEATURES)
endif

install: $(BINARY)
	$(INSTALL) -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(INCLUDEDIR)"
	$(INSTALL) -m 0755 $(BINARY) "$(DESTDIR)$(BINDIR)/qasmviz"
	$(INSTALL) -m 0644 include/qasmviz_host.h "$(DESTDIR)$(INCLUDEDIR)/qasmviz_host.h"
ifeq ($(QBLAZE),1)
	$(INSTALL) -d "$(DESTDIR)$(DOCDIR)/qblaze"
	$(INSTALL) -m 0644 vendor/qblaze/LICENSE "$(DESTDIR)$(DOCDIR)/qblaze/"
endif
ifeq ($(GRIDSYNTH),1)
	$(INSTALL) -d "$(DESTDIR)$(DOCDIR)/rsgridsynth"
	$(INSTALL) -m 0644 vendor/rsgridsynth/LICENSE "$(DESTDIR)$(DOCDIR)/rsgridsynth/"
endif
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
