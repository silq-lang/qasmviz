# Native qasmviz

The D executable reads OpenQASM 2 and OpenQASM 3, lowers circuits to Clifford+T,
Clifford+√T, or hardware gate sets, draws circuits, estimates resource costs, and simulates
classical feedback. The executable runs independently of Python.

## Build and install

The minimal build uses LDC and GNU Make. It includes exact Clifford+T and
Clifford+√T synthesis and the portable and hardware-family gate sets.

```sh
make -C native GRIDSYNTH=0 FEZ=0
native/build/qasmviz --help
```

The full build includes [GridSynth](https://github.com/qiskit-community/rsgridsynth)
and [cyclosynth](https://github.com/mtweiden/cyclosynth) in one executable,
plus the pinned FakeFez data for device routing and timing. It requires Rust,
Cargo, a C toolchain and m4. Cargo builds the multiprecision libraries for
cyclosynth from source by default. To link compatible installed GMP, MPFR
and MPC development libraries, pass `SYSTEM_LIBS=1`.

```sh
git submodule update --init native/vendor/rsgridsynth native/vendor/cyclosynth native/vendor/qiskit-ibm-runtime
make -C native
make -C native install PREFIX="$HOME/.local"
```

Make includes each initialized backend automatically. To require both,
pass `GRIDSYNTH=1 CYCLOSYNTH=1`. For GridSynth alone, pass `GRIDSYNTH=1`.
For cyclosynth alone, pass `GRIDSYNTH=0 CYCLOSYNTH=1`. An explicit
`GRIDSYNTH=0` or `GRIDSYNTH=1` disables automatic detection of cyclosynth
for compatibility with existing builds. Check availability with
`qasmviz --help`. You can set `FEZ=0` independently.

The install target copies the executable, C host header and notices for
the included backends into `PREFIX`. Use `DESTDIR` for staging.

## Compile, inspect, and simulate

```sh
qasmviz --clifford-t --dump circuit.qasm
qasmviz --clifford-t --use-cyclosynth --eps=1e-4 --dump circuit.qasm
qasmviz --clifford-st --dump --cost --json circuit.qasm
qasmviz --clifford-st-ext=[s,sx,ecr] --eps=1e-6 --dump circuit.qasm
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

## Clifford synthesis and costs

`--clifford-t` and `--clifford-st` use H, S, S† and CX for the Clifford
part. The corresponding `-ext` flags accept the same optional Clifford
generator list. Both families allow T and T†. The second family also allows
√T and √T†, reported as `st` and `stdg`. They are emitted as `p(±pi / 8)`
in OpenQASM 3 and as `u1` in OpenQASM 2. Exact eighth turns work without Rust.

For inexact rotations, `--clifford-t` and `--clifford-t-ext` use GridSynth
by default. Add `--use-cyclosynth` to select cyclosynth for that invocation.
This opt-in is required even in a cyclosynth-only build. The two √T modes
select cyclosynth automatically. If the requested backend is missing, the
CLI reports it when approximation is needed. An explicit `--use-cyclosynth`
requires a build with cyclosynth even for an exact circuit.

GridSynth synthesizes each Euler component separately. For an approximate
U, u2 or u3 with multiple inexact Euler angles, cyclosynth tries joint
synthesis at `--eps` ≥ 1e-10 for Clifford+T and ≥ 1e-8 for Clifford+√T.
For tighter budgets or a failed joint search,
qasmviz synthesizes the Euler components separately. The default remains
1e-10 per synthesized rotation. This is a local tolerance and errors may
accumulate across a circuit. Joint searches can be much slower than axial
synthesis at tight tolerances. Single-axis cyclosynth calls pass rational
multiples of π as exact ratios when they fit signed 64-bit integers.
Other angles use double precision.
The bridge checks the returned distance, reverses the matrix-product
word for execution and recovers its phase against the requested unitary.

In both √T modes, `t-count` and `t-depth` still refer to T and T†.
The extra metrics are

- `st-count` and `st-depth` for √T and √T†.
- `weighted-t-count` for T-count plus three times √T-count, using
  cyclosynth's default relative cost.
- `weighted-t-depth` for the critical path with T weight 1 and √T
  weight 3. For example, a T and a √T on independent wires cost 4 in
  total and have weighted depth 3.

These metrics also participate in dynamic bounds and expectations.
The exact statevector proof uses the Clifford+T number field, so feedback
probabilities requiring more general algebraic values may remain unknown.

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
