# Native qasmviz

The D executable reads OpenQASM 2 and OpenQASM 3, lowers circuits to Clifford+T,
Clifford+√T, or hardware gate sets, draws circuits, estimates resource costs, and simulates
classical feedback. The executable runs independently of Python.

## Build and install

The minimal build uses LDC and GNU Make. It includes exact Clifford+T and
Clifford+√T synthesis and the portable and hardware-family gate sets.

```sh
make -C native GRIDSYNTH=0 FEZ=0 QBLAZE=0
native/build/qasmviz --help
```

The full build includes [GridSynth](https://github.com/qiskit-community/rsgridsynth)
and [cyclosynth](https://github.com/mtweiden/cyclosynth) in one executable,
plus qblaze for sparse simulation and the pinned FakeFez data for device
routing and timing. It requires Rust,
Cargo, a C toolchain and m4. Cargo builds the multiprecision libraries for
cyclosynth from source by default. To link compatible installed GMP, MPFR
and MPC development libraries, pass `SYSTEM_LIBS=1`.

```sh
git submodule update --init native/vendor/rsgridsynth native/vendor/cyclosynth native/vendor/qiskit-ibm-runtime native/vendor/qblaze
make -C native
make -C native install PREFIX="$HOME/.local"
```

Make includes each initialized backend automatically. To require both,
pass `GRIDSYNTH=1 CYCLOSYNTH=1`. For GridSynth alone, pass `GRIDSYNTH=1`.
For cyclosynth alone, pass `GRIDSYNTH=0 CYCLOSYNTH=1`. An explicit
`GRIDSYNTH=0` or `GRIDSYNTH=1` disables automatic detection of cyclosynth
for compatibility with existing builds. Check availability with
`qasmviz --help`. Set `FEZ=0` and `QBLAZE=0` independently to omit those
backends. Combining qblaze with a Rust synthesis backend also uses GNU
`ld` and `objcopy` to isolate each static library's runtime symbols.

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

### Simulation engines and output

When built in, [qblaze](https://github.com/insait-institute/qblaze) runs
`--run` and `--shots` by default. The native interpreter handles classical
control flow, externs, measurements and resets through qblaze's C API.
It reads sparse amplitudes directly from the iterator. No Python installation
is needed for either engine.

```sh
git submodule update --init native/vendor/qblaze
make -C native QBLAZE=1
native/build/qasmviz --run circuit.qasm
native/build/qasmviz --shots=1000 --qblaze-threads=4 --seed=7 circuit.qasm
native/build/qasmviz --no-qblaze --run circuit.qasm
```

- `--use-qblaze` requires qblaze. `--qblaze-threads N` also requires it and
  sets the worker count, between one and the host CPU count. Omit the
  option to use qblaze's own configuration.
- `--no-qblaze` selects the built-in sparse/dense simulator. Automatic
  selection falls back to it when qblaze was omitted at build time or
  the circuit exceeds the linked library's qubit limit (3,968 in this
  revision). An explicit request for qblaze reports an error instead.
- `--run` preserves the global phase, including the scalar from matrix
  decomposition. It flushes individual single-qubit gates to avoid
  dropping that phase during composition. `--shots` lets qblaze combine
  pending gates since only measurement probabilities matter. Numerical
  rounding and global phase conventions can affect raw amplitudes across
  simulators. Use the same backend and seed to reproduce a sample.
- Both engines follow the Python CLI's sparse state display. Rows are
  sorted by the displayed basis, with wire zero on the left. Signed
  square roots give the probabilities, with phase angles in radians
  when needed. `--run --json` supplies the real and imaginary components.
- **Readout order has changed.** The `clbits` string and `--shots` count
  keys follow declaration order, index zero first within each register.
  Typed `output bit[n]` values keep their numeric high-bit-first display.
  The two engines share this formatting. Resource estimation and exact
  expectation proofs are independent of the chosen simulation engine.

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

### Logical input, output and workspace

The four Clifford targets, `--lower-mcx` and `--use-mbu` accept three
independent width options. Wire numbers follow global declaration order,
with array elements in increasing index order. Widths count qubits across
all registers.

| Option | Meaning |
| --- | --- |
| `--input-width N` | The first N wires can carry arbitrary input. The rest start in the zero state. |
| `--output-width M` | The first M wires can carry arbitrary output. The source circuit returns the rest to the zero state. |
| `--width W` | Cap total width, including any new clean workspace. |

The first two options are **promises about the original circuit**. Each
defaults independently to the full declared width. Zero is allowed. A
smaller output width requires the suffix to be clean on every reachable
exit. The compiler trusts this promise and keeps the original wire
numbering. A false promise can change the result. These options affect
synthesis only. Ideal simulation and expected costs still use zero inputs.
The usual swap pre-pass on Clifford targets now preserves arbitrary inputs
unless a permutation affects only a promised zero input suffix.

For example, given

```qasm
include "stdgates.inc";
qubit[5] data;
qubit work;
ctrl(4) @ x data[0],data[1],data[2],data[3],data[4];
```

`--clifford-t` can borrow `work` in an arbitrary state and restore it,
using 38 T gates. With `--input-width=5`, the clean construction uses
23 T gates. Both circuits have width six. If the source has no `work`
declaration, `--width=6` permits adding one clean wire. With neither explicit
lowering option below, omitting `--width` keeps the declared width.

The compiler borrows a promised clean wire before its first use or after
its last use. It also uses a clean target directly for supported top-level
controlled X gates. For example, computing a Toffoli into a zero wire or
erasing it unitarily at a promised clean exit costs four T gates. Top-level
statements define conservative use intervals, so a loop or branch counts
as a single region. Dynamic indexing can extend the interval to the whole
register. Aliased registers are excluded from borrowing. Logical width
options require statically sized, declared qubits.

### Controlled gates

By default, control lowering is unitary. At optimization levels 1 through
3, each Clifford target uses seven T gates in three T layers and seven CX
gates for a full Toffoli. For k ≥ 3 controls the compiler prefers a balanced
tree with k−2 clean wires, then a one-clean-wire construction using
[conditionally clean controls](https://arxiv.org/abs/2407.17966).
Both use 8k−9 T gates for an arbitrary X target before further
simplification. With only a spectator of unknown state, a pair of
conditional toggles cancels its initial value.

Without workspace, general controlled phases split into a rotation
and a phase on the controls. Pairs of relative-phase flips preserve
the conditional phase. A multiply controlled X on an arbitrary target
can still require approximation, subject to the local `--eps` budget.
For the original control decompositions, use `--opt=0` with neither
of the following explicit lowering options.

#### Independent lowering options

- `--lower-mcx` reduces X gates with more than two controls to a
  Toffoli-based circuit. Use it alone for a CCX-level dump, or combine
  it with a target to continue lowering. It accepts `ctrl(3) @ x`,
  `ctrl(2) @ cx`, `ctrl @ ccx`, negative controls and the variadic
  shorthand `mcx a,b,c,t`. A user definition of `mcx` takes precedence.
  Under a tight cap it can borrow an arbitrary spectator, including a
  live wire for a direct scalar gate, and restore its state. If no
  suitable wire exists, the command reports a width error.
- `--use-mbu` permits measurement-based uncomputation. On a clean
  temporary wire, compute the AND, use it, then apply H, measure,
  reset and apply CZ to its two inputs if the outcome is one. This
  cancels the projection phase on either outcome. Dirty spectators
  and conditionally clean data are always restored coherently. Without
  suitable clean space a Toffoli stays unitary. With both options and
  no Clifford target, the forward AND remains a literal CCX.
- Either option permits **one** extra reusable clean qubit by default.
  Set `--width` to the declared width to prevent growth, or raise it
  to permit a wider tree. The compiler prefers available clean input
  or output suffix wires. It declares scratch only when used.

For the four-control example above, omit the `work` declaration and
save the five-wire circuit as `example.qasm`.

```sh
qasmviz --lower-mcx --dump example.qasm
qasmviz --lower-mcx --use-mbu --dump example.qasm
qasmviz --clifford-t --use-mbu --width=8 --cost example.qasm
```

| Clifford+T options | Width | T gates | Added measurements |
| --- | ---: | ---: | ---: |
| `--lower-mcx` | 6 | 23 | 0 |
| `--use-mbu` | 6 | 19 | 1 |
| `--use-mbu --width=7` | 7 | 15 | 2 |
| `--use-mbu --width=8` | 8 | 12 | 3 |

With k−1 clean wires, a full measured tree uses 4(k−1) T gates and
k−1 measurements. Feedback and reset contribute to the depth. One
fresh classical bit is reused for corrections. It appears in the
resource count and exported QASM. In the same invocation, `--run`
and `--shots` omit it from user bit strings. Reading the dump as a
new input treats that declaration as an ordinary classical bit.

#### Controlled phases

For a phase that would require expensive half-angle synthesis, a clean
wire can hold the conjunction of the two inputs. Applying one phase
there and erasing the conjunction preserves all four input amplitudes.
Literal arithmetic, gate arguments and serialized quarter turns like
`0.7853981633974483` use the same cost decision as `pi/4`. Nearby values
are never rounded to a quarter turn by a tolerance. A register broadcast
reuses the same workspace across lanes.

For `qubit[2] q; cp(0.7853981633974483) q[0], q[1];` with `--clifford-t`,
the optimized paths have these costs.

| Options | T count | T depth | CX upper bound | Measurements |
| --- | ---: | ---: | ---: | ---: |
| `--width=3` | 9 | 5 | 8 | 0 |
| `--width=4` | 9 | 3 | 14 | 0 |
| `--use-mbu` | 5 | 3 | 5 | 1 |
| `--use-mbu --width=4` | 5 | 2 | 9 | 1 |

The wider construction trades extra CX gates for fewer T layers.
Without clean workspace the two-wire decomposition can still require
approximation. On Clifford+√T targets the unitary two-wire construction
already uses just three √T gates. With MBU and clean space, five T gates
have a lower weighted cost.

The optimizer also combines exact phases on the same unordered pair
within a run of up to 64 supported diagonal operations. Two controlled
π/4 phases then require just three T gates without extra space, while
opposite phases cancel. A proven zero operand at either boundary can
also remove a positive controlled phase.

#### Sharing controls

The compiler recognizes top-level gates on distinct literal scalar
operands, including reordered controls and matching negative controls.
It can fan out a single controlled Pauli to multiple targets, move it
past independent gates and combine two predicates on the same target
using XOR. For example, `ccx a,b,t` followed by `ccx a,c,t` needs just
one Toffoli and two CX gates to form and undo the parity of b and c.

Within a lookahead of 64 statements it can also share part of a control
set across X, Y and Z operations. For example,

```qasm
ctrl(3) @ x a,b,c,t;
h c;
ctrl(3) @ x d,b,a,u;
```

can compute `a AND b` once, keep the order of both actions and the H,
and erase the shared result once. A matching pair of Toffolis around
read-only uses can use inverse relative phases even on an arbitrary
target. Measuring that target requires a proof of cleanliness, such as
a boundary promise or an immediately preceding reset. Barriers, unknown
operations and nonliteral operands stop the search.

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
