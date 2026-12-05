# Native qasmviz

The D executable reads OpenQASM 2 and OpenQASM 3, lowers circuits to Clifford+T
or hardware gate sets, draws circuits, estimates resource costs, and simulates
classical feedback. The executable runs independently of Python.

## Build and install

The minimal build uses LDC and GNU Make. It includes exact Clifford+T synthesis
and the portable and hardware-family gate sets.

```sh
make -C native GRIDSYNTH=0 FEZ=0
native/build/qasmviz --help
```

The full build adds approximate synthesis through GridSynth and routing and
timing for the pinned FakeFez device. It also requires Cargo and Rust. CI uses
LDC 1.41.0 and Rust 1.100.1.

```sh
git submodule update --init native/vendor/rsgridsynth native/vendor/qiskit-ibm-runtime
make -C native GRIDSYNTH=1 FEZ=1
make -C native GRIDSYNTH=1 FEZ=1 install PREFIX="$HOME/.local"
```

The install target copies the executable and C host header into `PREFIX`.
Use `DESTDIR` to stage installation for packaging. `GRIDSYNTH` and `FEZ`
default to enabled when their respective submodules are available.

## Compile, inspect, and simulate

```sh
qasmviz --clifford-t --dump circuit.qasm
qasmviz --fez --show --fold=100 --cost circuit.qasm
qasmviz --run --seed=7 --json circuit.qasm
qasmviz --shots=1000 --seed=7 --json circuit.qasm
```

- Omit the filename or use `-` to read from standard input. Repeat
  `--include-dir DIR` or `-I DIR` to search include directories in order
  after the directory of the including file.
- Use `--input NAME=VALUE` to bind an OpenQASM input. `--eps` sets the
  approximation budget per synthesized rotation. `--legacy-u` selects
  the OpenQASM 2 phase convention for uppercase `U` in OpenQASM 3 input.
- `--show` draws gates and measurement wires in the Python CLI's text layout.
  Use `--compact` for the single-line-per-qubit layout. `--fold` sets the
  display width.
- `--run` reports one trajectory with its final statevector. `--shots N`
  restarts the circuit for each trajectory and counts classical bit strings.
  It also groups typed `output` values when present. `--seed` accepts
  unsigned 32-bit integers and makes ideal sampling reproducible.
- `--cost --json` includes conservative bounds and any exact expectations
  established from the all-zero initial state. `--dump2` emits strict
  OpenQASM 2 for circuits expressible in that language.
- `--host-library FILE` loads a POSIX shared library for typed extern calls
  and ideal calibration models. The request and reply formats are documented
  in [qasmviz_host.h](include/qasmviz_host.h).

## Test

```sh
make -C native test
python3 -m pip install -c constraints.txt qiskit qiskit-qasm3-import
make -C native test-oracle
git submodule update --init native/vendor/openqasm
make -C native test-reference
```

The native suite uses Python 3 and a C compiler for its host-library fixtures.
The oracle suite also compares circuits against Qiskit, including global
phase. The reference suite checks syntax against the pinned OpenQASM sources.
