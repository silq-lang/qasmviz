DC = ldc2
DFLAGS = -O2
PYTHON = python3
SOURCES = $(sort $(wildcard source/*.d))
PROGRAM = build/qasmviz

.PHONY: all test test-oracle clean
all: $(PROGRAM)

$(PROGRAM): $(SOURCES) Makefile
	mkdir -p build
	$(DC) $(DFLAGS) -Isource -of=$@ $(SOURCES)

test: $(PROGRAM)
	$(PYTHON) tests/test_native.py $(PROGRAM)

test-oracle: $(PROGRAM)
	$(PYTHON) tests/test_oracle.py $(PROGRAM)

clean:
	rm -rf build
