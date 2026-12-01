import warnings

warnings.filterwarnings(
    "ignore",
    message=r"(?s).*You have imported samplomatic==.*beta development.*",
    category=UserWarning,
    module=r"samplomatic(\..*)?",
)

import sys
import re
import math
import cmath
import argparse

from qiskit_qasm3_import import convert, parse
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qasmviz_clifford_t import CLIFFORD_T_BASIS, clifford_t_pass_manager, validate_epsilon
from qasmviz_basis import parse_extended_basis
from qasmviz_layout import restore_layout
from qasmviz_phases import normalize_controlled_phases
from qasmviz_qasm2 import dumps_qasm2, flat_registers


CX_U_BASIS = ["cx", "u"]
CX_SX_BASIS = ["rz", "sx", "cx"]
ECR_SX_BASIS = ["rz", "sx", "ecr"]
CZ_SX_BASIS = ["rz", "sx", "cz"]
ISWAP_RX_BASIS = ["rz", "rx", "iswap"]
RZZ_RX_BASIS = ["rz", "rx", "rzz"]
RXX_RX_BASIS = ["rz", "rx", "rxx"]
CX_RX_BASIS = ["rz", "rx", "cx"]
CZ_RX_BASIS = ["rz", "rx", "cz"]

# Vendor-exact bases
IBM_EAGLE_BASIS = ["ecr", "id", "rz", "sx", "x"]
IBM_HERON_BASIS = ["cz", "id", "rz", "sx", "x"]
IBM_HERON_FRAC_BASIS = ["cz", "id", "rz", "sx", "x", "rx", "rzz"]
RIGETTI_BASIS = ["rx", "rz", "iswap"]

def arg_norm(x: float) -> float:
    while x <= -math.pi:
        x += 2 * math.pi
    while x > math.pi:
        x -= 2 * math.pi
    return x


def arg_close(a: float, b: float, tol: float = 1e-5) -> bool:
    return abs(arg_norm(a - b)) < tol


def print_table(rows: list[tuple[str, str, str]]) -> None:
    if not rows:
        return
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for a, b, c in rows:
        print(f"{a.rjust(widths[0])} {b.ljust(widths[1])}{c}")


def print_pretty_state(
    values: list[tuple[str, complex]],
    max_abs: float,
    error_prob: float = 0.0,
    show_error_prob: bool = False,
) -> None:
    if not values:
        print("0")
        if show_error_prob:
            print(f"Error probability: {error_prob}")
        return

    arg0 = cmath.phase(values[0][1])
    arg1 = arg_norm(arg0 + math.pi)
    if all(
        arg_close(arg0, cmath.phase(v)) or arg_close(arg1, cmath.phase(v))
        for _, v in values
    ):
        any_arg = False
    else:
        arg0 = 0.0
        any_arg = True

    exp = math.floor(-math.log10(max_abs**2)) if max_abs > 0 else 0
    if exp > 0:
        exp_suffix = f"e-{exp}"
        exp_scale = 10**exp
    else:
        exp_suffix = ""
        exp_scale = 1

    rows: list[tuple[str, str, str]] = []
    is_first = True

    for basis, val in values:
        val_abs, val_arg = cmath.polar(val)
        val_arg = arg_norm(val_arg - arg0)

        if val_arg > math.pi / 2:
            val_sign = True
            val_arg -= math.pi
        elif val_arg <= -math.pi / 2:
            val_sign = True
            val_arg += math.pi
        else:
            val_sign = False

        if not any_arg:
            assert abs(val_arg) < 1e-5

        rows.append((
            f'{"-" if val_sign else " " if is_first else "+"}√{val_abs**2 * exp_scale:.07f}{exp_suffix}',
            f"∠{val_arg:.7f}" if any_arg else "",
            f" · |{basis}⟩",
        ))
        is_first = False

    print_table(rows)
    if show_error_prob:
        print(f"Error probability: {error_prob}")


def cancel_swaps(circuit):
    """
    Eliminate SWAP gates by propagating them backwards to the initialisation.

    All qubits are initialised to |0⟩, so any permutation of qubit indices at
    the start of the circuit is a no-op.  This function scans the circuit in
    reverse, accumulating each SWAP into a running permutation π instead of
    emitting it, and relabelling every other gate's qubits through π.  Because
    every SWAP is absorbed into π and π is discarded at the end (all-|0⟩ init),
    the result contains no SWAP gates.

    Works correctly with measurements, barriers, and all other gate types.
    """

    qubits = list(circuit.qubits)
    n = len(qubits)
    qubit_to_idx = {q: i for i, q in enumerate(qubits)}

    perm = list(range(n))  # perm[logical] = physical index
    new_data = []

    for instr in reversed(list(circuit.data)):
        if instr.operation.name == "swap" and len(instr.qubits) == 2:
            i = qubit_to_idx[instr.qubits[0]]
            j = qubit_to_idx[instr.qubits[1]]
            perm[i], perm[j] = perm[j], perm[i]
        else:
            new_qubits = tuple(qubits[perm[qubit_to_idx[q]]] for q in instr.qubits)
            new_data.append(instr.replace(qubits=new_qubits))

    new_data.reverse()
    qc2 = circuit.copy_empty_like()
    for instr in new_data:
        qc2.append(instr.operation, instr.qubits, instr.clbits)
    return qc2


def format_clbits(clbits) -> str:
    def clbit_sort_key(bit) -> tuple[int, str]:
        idx = getattr(bit, "_index", None)
        if idx is None:
            idx = 0
        return (idx, repr(bit))

    if clbits is None:
        return ""

    if hasattr(clbits, "items"):
        items = sorted(
            clbits.items(),
            key=lambda kv: clbit_sort_key(kv[0]),
        )
        return "".join("1" if int(v) else "0" for _, v in items)

    items = list(clbits)
    if items and isinstance(items[0], tuple) and len(items[0]) == 2:
        items = sorted(items, key=lambda kv: clbit_sort_key(kv[0]))
        return "".join("1" if int(v) else "0" for _, v in items)

    return "".join("1" if int(v) else "0" for v in items)


def sparse_statevector_from_sim(sim, nqubits: int) -> list[tuple[str, complex]]:
    values: list[tuple[int, complex]] = []

    for index, amp in sim:
        amp = complex(amp)
        if abs(amp) > 1e-15:
            values.append((format(index, f"0{nqubits}b")[::-1], amp))

    values.sort(key=lambda kv: kv[0])

    return values

def run_circuit_and_capture(circuit) -> tuple[object, list[tuple[str, complex]]]:
    import qblaze

    sim = qblaze.Simulator()
    clbits = _run_control_flow(sim, circuit)
    values = sparse_statevector_from_sim(sim, circuit.num_qubits)
    return clbits, values


def _run_control_flow(sim, circuit) -> list:
    """Simulate one shot of a circuit with classical control flow.

    qblaze executes straight-line circuits. Conditions, loops and switches are
    interpreted here on the measured bits, and every maximal run of ordinary
    instructions between two decisions is handed to the simulator. Gates that
    only have a definition, such as those declared in the program, are expanded.
    """
    import operator
    import random
    import qblaze.qiskit
    from qiskit import QuantumCircuit
    from qiskit.circuit import (
        BoxOp, BreakLoopOp, CASE_DEFAULT, Clbit, ContinueLoopOp, ControlFlowOp,
        ForLoopOp, Gate, IfElseOp, Instruction, SwitchCaseOp, WhileLoopOp,
    )
    from qiskit.circuit.classical import expr, types

    class Break(Exception):
        pass

    class Continue(Exception):
        pass

    def unsupported(what):
        raise SystemExit(f"--run does not support {what}.")

    rng = random.Random()
    bits = {bit: False for bit in circuit.clbits}
    binary = {
        'BIT_AND': operator.and_, 'BIT_OR': operator.or_, 'BIT_XOR': operator.xor,
        'LOGIC_AND': lambda a, b: bool(a) and bool(b), 'LOGIC_OR': lambda a, b: bool(a) or bool(b),
        'EQUAL': operator.eq, 'NOT_EQUAL': operator.ne, 'LESS': operator.lt, 'LESS_EQUAL': operator.le,
        'GREATER': operator.gt, 'GREATER_EQUAL': operator.ge,
        'SHIFT_LEFT': operator.lshift, 'SHIFT_RIGHT': operator.rshift,
        'ADD': operator.add, 'SUB': operator.sub, 'MUL': operator.mul,
    }

    def read(target, cmap):
        if isinstance(target, Clbit):
            return bits[cmap[target]]
        return sum(int(bits[cmap[bit]]) << index for index, bit in enumerate(target))

    def typed(value, kind):
        if kind.kind is types.Bool:
            return bool(value)
        if kind.kind is types.Uint:
            return int(value) & ((1 << kind.width) - 1)
        return value

    def evaluate(node, cmap):
        if isinstance(node, expr.Value):
            return node.value
        if isinstance(node, expr.Var):
            if node.standalone:
                unsupported("classical variables other than bits and bit registers")
            return read(node.var, cmap)
        if isinstance(node, expr.Cast):
            return typed(evaluate(node.operand, cmap), node.type)
        if isinstance(node, expr.Unary):
            value = evaluate(node.operand, cmap)
            if node.op.name == 'LOGIC_NOT' or node.type.kind is types.Bool:
                return not value
            return typed(~int(value), node.type)
        if isinstance(node, expr.Binary) and node.op.name in binary:
            return typed(binary[node.op.name](evaluate(node.left, cmap), evaluate(node.right, cmap)), node.type)
        if isinstance(node, expr.Index):
            return bool(int(evaluate(node.target, cmap)) >> int(evaluate(node.index, cmap)) & 1)
        unsupported(f"the classical expression {node!r}")

    def test(condition, cmap):
        if isinstance(condition, expr.Expr):
            return bool(evaluate(condition, cmap))
        target, wanted = condition
        return read(target, cmap) == wanted

    def flush(pending):
        if not pending:
            return
        segment = QuantumCircuit(list(circuit.qubits), list(circuit.clbits))
        for operation, qubits, clbits in pending:
            segment.append(operation, qubits, clbits)
        measured, _statevectors = qblaze.qiskit.run_circuit(sim, segment, rng)
        for _operation, _qubits, clbits in pending:
            for bit in clbits:
                bits[bit] = measured[bit]
        pending.clear()

    def run(body, qmap, cmap):
        # The maps translate the bits of a nested block to the circuit's own.
        pending = []
        for instruction in body.data:
            operation = instruction.operation
            qubits = [qmap[qubit] for qubit in instruction.qubits]
            clbits = [cmap[bit] for bit in instruction.clbits]
            if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
                flush(pending)
                raise Break if isinstance(operation, BreakLoopOp) else Continue
            if not isinstance(operation, ControlFlowOp):
                if operation.name == 'store':
                    unsupported("assignments to classical variables")
                # Qiskit's own gates are native to the simulator; other gates run by definition.
                kind = type(operation)
                native = kind not in (Gate, Instruction) and (kind.__module__ or 'qiskit.').startswith('qiskit.')
                definition = None if native else operation.definition
                if definition is None:
                    pending.append((operation, qubits, clbits))
                else:
                    flush(pending)
                    run(definition, dict(zip(definition.qubits, qubits)), dict(zip(definition.clbits, clbits)))
                continue
            flush(pending)

            def nested(block):
                run(block, dict(zip(block.qubits, qubits)), dict(zip(block.clbits, clbits)))

            def loop(block):
                try:
                    nested(block)
                except Continue:
                    pass

            if isinstance(operation, IfElseOp):
                index = 0 if test(operation.condition, cmap) else 1
                if index < len(operation.blocks):
                    nested(operation.blocks[index])
            elif isinstance(operation, WhileLoopOp):
                try:
                    while test(operation.condition, cmap):
                        loop(operation.blocks[0])
                except Break:
                    pass
            elif isinstance(operation, ForLoopOp):
                indexset, parameter, block = operation.params
                try:
                    for value in indexset:
                        loop(block.assign_parameters({parameter: value})
                             if parameter is not None and parameter in block.parameters else block)
                except Break:
                    pass
            elif isinstance(operation, SwitchCaseOp):
                target = operation.target
                value = evaluate(target, cmap) if isinstance(target, expr.Expr) else read(target, cmap)
                chosen = None
                for labels, block in operation.cases_specifier():
                    if any(label is not CASE_DEFAULT and label == value for label in labels):
                        chosen = block
                        break
                    if CASE_DEFAULT in labels:
                        chosen = block
                if chosen is not None:
                    nested(chosen)
            elif isinstance(operation, BoxOp):
                nested(operation.blocks[0])
            else:
                unsupported(f"the control-flow operation '{operation.name}'")
        flush(pending)

    run(circuit, {qubit: qubit for qubit in circuit.qubits}, {bit: bit for bit in circuit.clbits})
    # In declaration order: bits have no stable sort key of their own.
    return [bits[bit] for bit in circuit.clbits]


from collections.abc import Callable

from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode


def metric_depth_and_count(
    circuit,
    *,
    is_interesting: Callable[[DAGOpNode], bool],
    node_weight: Callable[[DAGOpNode], int] | None = None,
    dag=None,
) -> tuple[int, int]:
    """
    Dependency-aware metric depth/count on the circuit DAG.

    The metric depth is the length of the longest dependency-respecting path,
    counting ``node_weight(node)`` for each interesting node (default: 1).
    Barriers synchronize the metric layers of their operands through the DAG
    dependencies, but do not add a layer. Other non-interesting nodes likewise
    propagate the current metric layer without increasing it.

    An already-built DAG may be supplied via ``dag`` to avoid rebuilding it.
    """
    if dag is None:
        dag = circuit_to_dag(circuit)

    level: dict[int, int] = {}
    count = 0
    depth = 0

    for node in dag.topological_op_nodes():
        preds = [
            pred
            for pred in dag.predecessors(node)
            if isinstance(pred, DAGOpNode)
        ]
        base = max((level[pred._node_id] for pred in preds), default=0)

        interesting = node.op.name != "barrier" and is_interesting(node)

        weight = (node_weight(node) if node_weight else 1) if interesting else 0
        here = base + weight
        level[node._node_id] = here

        if interesting:
            count += 1
            if here > depth:
                depth = here

    return depth, count

def t_metrics(circuit) -> tuple[int, int]:
    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=lambda node: node.op.name in {"t", "tdg"},
    )
    return count, depth


def cx_metrics(circuit) -> tuple[int, int]:
    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=lambda node: node.op.name == "cx",
    )
    return count, depth


# Gates that are not themselves interesting as "two-qubit entangling" ops for
# cost purposes: classical bookkeeping, barriers, and measurements.
_NON_GATE_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}


def two_qubit_gate_names(circuit) -> set[str]:
    """Return the set of distinct two-qubit gate names present in the circuit."""
    names: set[str] = set()
    for instr in circuit.data:
        op = instr.operation
        if op.name not in _NON_GATE_OPS and op.num_qubits == 2:
            names.add(op.name)
    return names


def has_many_qubit_gates(circuit) -> bool:
    """Return True if the circuit contains any gate acting on 3 or more qubits."""
    return any(
        instr.operation.num_qubits >= 3
        for instr in circuit.data
        if instr.operation.name not in _NON_GATE_OPS
    )


def ecr_metrics(circuit) -> tuple[int, int]:
    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=lambda node: node.op.name == "ecr",
    )
    return count, depth


def sx_metrics(circuit) -> tuple[int, int]:
    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=lambda node: node.op.name in {"sx", "sxdg"},
    )
    return count, depth


def two_qubit_metrics(circuit) -> tuple[int, int]:
    """Return (count, depth) for all two-qubit gates."""
    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=lambda node: (
            node.op.name not in _NON_GATE_OPS and node.op.num_qubits == 2
        ),
    )
    return count, depth


# Gates tracked for rotation cost analysis: parameterized rotation gates plus
# fixed-angle single-qubit non-Clifford/Clifford gates whose T-cost is known.
_ROTATION_GATES = {"rx", "ry", "rz", "p", "u1", "u2", "u3", "u", "s", "sdg", "t", "tdg"}

# Fixed T-costs for named gates that have no angle parameters.
_FIXED_T_COST: dict[str, int] = {
    "t": 1, "tdg": 1,
    "s": 0, "sdg": 0,
}

# Standard named gates with known zero T-cost.  Does not include rotation
# gates (whose T-cost depends on the angle) or T/Tdg (T-cost 1).
_CLIFFORD_GATES = {
    # Single-qubit
    "h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "id",
    # Two-qubit
    "cx", "cy", "cz", "swap", "iswap", "dcx", "ecr",
}


def _dyadic_t_cost(angle: float) -> int | None:
    """T cost of a canonical multiple of pi/4, up to a global phase."""
    from qasmviz_expected import quarter_turns
    quarter = quarter_turns(angle)
    return None if quarter is None else quarter % 2


def _gate_t_cost(op) -> int | None:
    """Count the T rotations in the standard single-qubit decomposition."""
    from qasmviz_expected_circuit import standard_gate_name
    name = standard_gate_name(op)
    if name in _FIXED_T_COST:
        return _FIXED_T_COST[name]
    if name not in _ROTATION_GATES:
        return None
    total = 0
    for param in op.params:
        try:
            angle = float(param)
        except (TypeError, ValueError, OverflowError):
            return None
        cost = _dyadic_t_cost(angle)
        if cost is None:
            return None
        total += cost
    return total


def rotation_metrics(circuit) -> tuple[int, int, int, int, dict[int | None, int]]:
    """
    Return (count, depth, t_depth, n_approx, breakdown) for arbitrary-angle
    single-qubit rotation gates.

    ``t_depth`` is the weighted depth counting only the dyadic-rotation
    contribution (each gate weighted by its exact T-cost).  Approximate
    rotations contribute 0 to this number.

    ``n_approx`` is the number of approximate rotations (non-dyadic angles).
    The full T-depth is ``t_depth + n_approx·(synthesis cost per gate)``;
    since the per-gate cost depends on the target precision, we report the
    two parts separately.

    ``breakdown`` maps T-cost → number of rotation gates with that cost:
      - 0      : Clifford rotations (angle is a multiple of π/2)
      - 1      : T-gates (π/4)
      - n > 1  : dyadic rotations requiring n T-gates (angle kπ/2^n)
      - None   : approximate rotations (non-dyadic angle)
    """
    breakdown: dict[int | None, int] = {}
    t_costs: dict[int, int] = {}   # node_id -> T-cost (approx nodes absent)

    def is_rotation_collect(node: DAGOpNode) -> bool:
        if node.op.name not in _ROTATION_GATES:
            return False
        cost = _gate_t_cost(node.op)
        breakdown[cost] = breakdown.get(cost, 0) + 1
        if cost is not None:
            t_costs[node._node_id] = cost
        return True

    def is_rotation(node: DAGOpNode) -> bool:
        return node.op.name in _ROTATION_GATES

    dag = circuit_to_dag(circuit)

    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=is_rotation_collect,
        dag=dag,
    )

    n_approx = breakdown.get(None, 0)

    if n_approx == 0:
        def t_weight(node: DAGOpNode) -> int:
            return t_costs.get(node._node_id, 0)

        t_depth_val, _ = metric_depth_and_count(
            circuit,
            is_interesting=is_rotation,
            node_weight=t_weight,
            dag=dag,
        )
    else:
        t_depth_val = 0  # not meaningful; caller checks n_approx

    return count, depth, t_depth_val, n_approx, breakdown



def t_cost_fully_known(circuit) -> bool:
    """
    Return True if every gate in the circuit has a known T-cost, meaning
    T-depth can be computed exactly from the rotation gate analysis.

    A gate has known T-cost if it is:
      - in _CLIFFORD_GATES (cost 0)
      - t or tdg (cost 1)
      - in _ROTATION_GATES (cost determined by angle — may still be approx)
      - in _NON_GATE_OPS (measurements, barriers, resets — not gate costs)

    Any other gate name is conservatively assumed to have unknown T-cost
    (e.g. CCX, custom gates not in the standard sets).
    """
    _known = _CLIFFORD_GATES | {"t", "tdg"} | _ROTATION_GATES | _NON_GATE_OPS
    return all(
        instr.operation.name in _known
        for instr in circuit.data
    )


def _dynamic_t_cost(operation):
    from qasmviz_expected import quarter_turns
    from qasmviz_expected_circuit import standard_gate_name

    name = standard_gate_name(operation)
    if name in _FIXED_T_COST:
        return _FIXED_T_COST[name]
    if name in _CLIFFORD_GATES:
        return 0
    if name in ('cp', 'cu1'):
        quarter = quarter_turns(operation.params[0])
        return {0: 0, 2: 3, 4: 0, 6: 3}.get(quarter)
    if name in ('cs', 'csdg'):
        return 3
    if name in ('ccx', 'ccz'):
        return 7
    if name in _ROTATION_GATES or name in ('rxx', 'ryy', 'rzz', 'rzx'):
        # Use the same serialized-angle convention as the probability proof.
        # For U gates this counts the rotations in their Euler decomposition.
        quarters = [quarter_turns(angle) for angle in operation.params]
        if all(q is not None for q in quarters):
            return sum(q % 2 for q in quarters)
    return None


def _iter_condition_clbits(cond):
    """
    Yield Clbit objects referenced by a Qiskit control-flow condition/target.

    Supports the common forms:
      - (Clbit, int)
      - (ClassicalRegister, int)
      - Clbit
      - ClassicalRegister
      - expr.Expr (via conservative recursive introspection)
    """
    from qiskit.circuit import Clbit, ClassicalRegister

    seen = set()

    def visit(obj):
        if obj is None:
            return

        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)

        if isinstance(obj, Clbit):
            yield obj
            return

        if isinstance(obj, ClassicalRegister):
            for bit in obj:
                yield bit
            return

        if isinstance(obj, tuple) and len(obj) == 2:
            lhs, _rhs = obj
            yield from visit(lhs)
            return

        if isinstance(obj, (list, tuple, set, frozenset)):
            for item in obj:
                yield from visit(item)
            return

        # Conservative expr-like traversal. Qiskit's runtime classical
        # expressions are tree-structured; these names cover the common cases.
        for attr in ("left", "right", "operand", "operands", "children", "target"):
            if hasattr(obj, attr):
                try:
                    child = getattr(obj, attr)
                except Exception:
                    continue
                yield from visit(child)

    yield from visit(cond)


def _block_has_quantum_effects(block) -> bool:
    """
    Return True if the block contains any quantum-affecting operation, including
    nested control flow whose blocks have quantum effects.
    """
    from qiskit.circuit import ControlFlowOp

    for instruction in block.data:
        op = instruction.operation

        # Ignore purely classical terminal-ish work.
        if op.name in {"measure", "barrier"}:
            continue

        # Any op touching qubits is quantum-relevant.
        if instruction.qubits:
            return True

        # Recurse into nested control flow.
        if isinstance(op, ControlFlowOp):
            for inner in op.blocks:
                if _block_has_quantum_effects(inner):
                    return True

    return False


def active_measurement_indices(circuit) -> set[int]:
    """
    Return top-level instruction indices of measurements whose results
    influence later quantum execution through control flow.

    Semantics:
      - only measurements that write clbits later consumed by If/While/Switch
        conditions that gate quantum-affecting blocks are considered
      - a later overwrite of a clbit kills the earlier measurement's activity
      - nested measurements are not returned (only top-level indices)
    """
    from qiskit.circuit import ControlFlowOp, IfElseOp, WhileLoopOp, SwitchCaseOp

    data = list(circuit.data)
    active: set[int] = set()
    # clbit -> index of last top-level measure writing it, or -1 if overwritten
    # by a nested measure (so no longer attributable to a top-level instruction)
    current_defs: dict[object, int] = {}

    def process_block(block, reaching_defs: dict) -> None:
        local = dict(reaching_defs)
        for instr in block.data:
            op = instr.operation
            if op.name == "measure":
                for cbit in instr.clbits:
                    local[cbit] = -1
                continue
            if isinstance(op, (IfElseOp, WhileLoopOp)):
                used = set(_iter_condition_clbits(op.condition))
                if _block_has_quantum_effects(block) and used:
                    for cbit in used:
                        src = local.get(cbit)
                        if src is not None and src >= 0:
                            active.add(src)
                for inner in op.blocks:
                    process_block(inner, local)
                continue
            if isinstance(op, SwitchCaseOp):
                used = set(_iter_condition_clbits(op.target))
                if _block_has_quantum_effects(block) and used:
                    for cbit in used:
                        src = local.get(cbit)
                        if src is not None and src >= 0:
                            active.add(src)
                for inner in op.blocks:
                    process_block(inner, local)
                continue
            if isinstance(op, ControlFlowOp):
                for inner in op.blocks:
                    process_block(inner, local)

    for i, instr in enumerate(data):
        op = instr.operation
        if op.name == "measure":
            for cbit in instr.clbits:
                current_defs[cbit] = i
            continue
        if isinstance(op, (IfElseOp, WhileLoopOp)):
            used = set(_iter_condition_clbits(op.condition))
            if any(_block_has_quantum_effects(inner) for inner in op.blocks):
                for cbit in used:
                    src = current_defs.get(cbit)
                    if src is not None and src >= 0:
                        active.add(src)
            for inner in op.blocks:
                process_block(inner, current_defs)
            continue
        if isinstance(op, SwitchCaseOp):
            used = set(_iter_condition_clbits(op.target))
            if any(_block_has_quantum_effects(inner) for inner in op.blocks):
                for cbit in used:
                    src = current_defs.get(cbit)
                    if src is not None and src >= 0:
                        active.add(src)
            for inner in op.blocks:
                process_block(inner, current_defs)
            continue
        if isinstance(op, ControlFlowOp):
            for inner in op.blocks:
                process_block(inner, current_defs)

    return active


def mcm_metrics(circuit) -> tuple[int, int]:
    """
    Return (count, depth) for active mid-circuit measurements.

    Uses the same DAG-based dependency tracking as t_metrics and cx_metrics:
    metric_depth_and_count walks the circuit DAG in topological order, so both
    qubit-wire and clbit-wire data dependencies are automatically respected.

    Active measurements are identified by the clbit-flow analysis in
    active_measurement_indices.  Each active instruction index is mapped to its
    corresponding DAGOpNode by pairing circuit.data and dag.topological_op_nodes()
    in order, filtering both to measure ops.  This is correct because
    circuit_to_dag processes circuit.data sequentially, so measure nodes appear
    in the same relative order in both sequences.
    """
    active_instr_indices = active_measurement_indices(circuit)
    if not active_instr_indices:
        return 0, 0

    # Map circuit instruction indices → DAG node IDs by walking the DAG in
    # topological order and matching measure ops in the order they appear.
    # circuit_to_dag processes circuit.data in order, so measure nodes appear
    # in the same relative order in both circuit.data and the DAG's topological
    # traversal.  We pair them up by counting measure ops seen so far.
    dag = circuit_to_dag(circuit)
    measure_instr_indices = [
        i for i, instr in enumerate(circuit.data)
        if instr.operation.name == "measure"
    ]
    active_node_ids: set[int] = set()
    measure_dag_nodes = [
        node for node in dag.topological_op_nodes()
        if node.op.name == "measure"
    ]
    assert len(measure_dag_nodes) == len(measure_instr_indices), (
        "DAG measure node count doesn't match circuit.data measure count"
    )
    for instr_idx, dag_node in zip(measure_instr_indices, measure_dag_nodes):
        if instr_idx in active_instr_indices:
            active_node_ids.add(dag_node._node_id)

    def is_active_measure(node: DAGOpNode) -> bool:
        return node._node_id in active_node_ids

    depth, count = metric_depth_and_count(
        circuit,
        is_interesting=is_active_measure,
        dag=dag,
    )
    return count, depth


def mcm_count(circuit) -> int:
    count, _depth = mcm_metrics(circuit)
    return count


def mcm_depth(circuit) -> int:
    """
    Dependency-aware MCM depth: the number of layers of active mid-circuit
    measurements accounting for data dependencies, computed over the circuit
    DAG exactly as T-depth and CX-depth are.
    """
    _count, depth = mcm_metrics(circuit)
    return depth

def format_gate_counts(circuit, *, physical: bool = False) -> tuple[int, str]:
    """
    Return (display_total, breakdown_str).

    In normal mode: total is all gates, breakdown groups ops/measures/barriers
    at the back separated by ';'.

    In physical mode: display_total is physical-only count shown as 'N[+V]'
    where V is virtual gate count, and breakdown has three sections:
    'physical; reset/measure; virtual'.
    """
    counts = dict(circuit.count_ops())

    _MEASURE_OPS = {"reset", "measure", "barrier"}
    _VIRTUAL_GATE_NAMES = {"rz", "p", "u1", "id"} if physical else set()

    from qasmviz_dynamic_costs import gate_sort_key

    def fmt(items):
        return ", ".join(f"{name}={count}" for name, count in items)

    def sort_key(kv):
        return gate_sort_key(kv[0])

    gate_items = sorted(
        [(k, v) for k, v in counts.items()
         if k not in _MEASURE_OPS and k not in _VIRTUAL_GATE_NAMES],
        key=sort_key,
    )
    measure_items = sorted(
        [(k, v) for k, v in counts.items() if k in _MEASURE_OPS],
        key=sort_key,
    )
    virtual_items = sorted(
        [(k, v) for k, v in counts.items() if k in _VIRTUAL_GATE_NAMES],
        key=sort_key,
    )

    sections = [fmt(gate_items)]
    if measure_items:
        sections.append(fmt(measure_items))
    if virtual_items:
        sections.append(fmt(virtual_items))
    breakdown = "; ".join(s for s in sections if s)

    physical_count = sum(v for k, v in counts.items()
                         if k not in _MEASURE_OPS and k not in _VIRTUAL_GATE_NAMES)
    virtual_count = sum(v for k, v in virtual_items)
    total = sum(counts.values())

    if physical and virtual_count:
        display_total = f"{physical_count}[+{virtual_count}]"
    else:
        display_total = str(total)

    return display_total, breakdown

def collect_costs(circuit, *, clifford_t: bool, cx_u: bool, cx_sx: bool, ecr_sx: bool, cz_sx: bool, iswap_rx: bool, rzz_rx: bool, rxx_rx: bool, cx_rx: bool, cz_rx: bool, xxphase_rx: bool, quantinuum_h: bool, aqt: bool, tk2: bool, ionq_aria: bool, ionq_forte: bool, syc_phxz: bool, sqrtiswap_phxz: bool, quera_gemini: bool, fez: bool, ibm_eagle: bool, ibm_heron: bool, ibm_heron_frac: bool, rigetti: bool, iqm: bool) -> dict:
    """
    Compute all cost metrics for the circuit and return them as a plain dict.
    This is the single source of truth consumed by both print_costs and
    print_costs_json.

    Keys present depend on the circuit; absent metrics are not included.
    Structured sub-fields (e.g. rotation breakdown) are nested dicts.
    """
    from qiskit.circuit import ControlFlowOp
    if any(isinstance(i.operation, ControlFlowOp) for i in circuit.data):
        from qasmviz_circuit_costs import collect_circuit_dynamic_costs
        return collect_circuit_dynamic_costs(circuit, _dynamic_t_cost)

    # rz is a virtual gate (frame change) on both superconducting and trapped-ion
    # hardware — it maps to a classical phase update with no pulse cost.
    virtual_rz = cx_sx or ecr_sx or cz_sx or iswap_rx or rzz_rx or rxx_rx or cx_rx or cz_rx or xxphase_rx or quantinuum_h or aqt or iqm or ionq_aria or ionq_forte or syc_phxz or sqrtiswap_phxz or quera_gemini or fez or ibm_eagle or ibm_heron or ibm_heron_frac or rigetti
    primitive_1q = "sx" if (cx_sx or ecr_sx or cz_sx or ibm_eagle or ibm_heron) else "rx" if (iswap_rx or rzz_rx or rxx_rx or cx_rx or cz_rx or xxphase_rx or rigetti or ibm_heron_frac) else "phxz" if (syc_phxz or sqrtiswap_phxz or quera_gemini) else "phasedx" if quantinuum_h else "prx" if iqm else "r" if aqt else "u3" if tk2 else "gpi2" if (ionq_aria or ionq_forte) else None

    data: dict = {}

    data["width"] = circuit.num_qubits

    if virtual_rz:
        # rz is a virtual gate (frame change, zero pulse cost) and should
        # not contribute to circuit depth.
        _VIRTUAL_GATES = {"rz", "p", "u1", "id"}
        data["depth"] = circuit.depth(
            filter_function=lambda instr: instr.operation.name not in _VIRTUAL_GATES
        )
    else:
        data["depth"] = circuit.depth()

    gate_display_total, gate_breakdown = format_gate_counts(circuit, physical=virtual_rz)
    gate_counts = dict(circuit.count_ops())
    _MEASURE_OPS_SET = {"reset", "measure", "barrier"}
    _VIRTUAL_SET = {"rz", "p", "u1", "id"} if virtual_rz else set()

    def _sorted_gate_dict(predicate):
        preferred = [
            "cx", "ecr", "cz", "swap", "h", "s", "sdg", "t", "tdg",
            "x", "y", "z", "sx", "sxdg", "rx", "ry", "rz", "p",
            "u", "u1", "u2", "u3", "id",
        ]
        rank = {name: i for i, name in enumerate(preferred)}
        items = sorted(
            [(k, v) for k, v in gate_counts.items() if predicate(k)],
            key=lambda kv: (rank.get(kv[0], len(preferred)), kv[0]),
        )
        return dict(items)

    gates_dict = _sorted_gate_dict(
        lambda k: k not in _MEASURE_OPS_SET and k not in _VIRTUAL_SET
    )
    measure_dict = _sorted_gate_dict(lambda k: k in _MEASURE_OPS_SET)
    virtual_dict = _sorted_gate_dict(lambda k: k in _VIRTUAL_SET)

    total_count = sum(gate_counts.values())
    physical_count = sum(gates_dict.values())
    virtual_count = sum(virtual_dict.values())

    data["gates"] = {
        "display_count": gate_display_total,
        "total_count": total_count,
        "breakdown": gate_breakdown,
        "gates": gates_dict,
        "ops": measure_dict,
    }
    if virtual_rz:
        data["gates"]["physical_count"] = physical_count
        data["gates"]["virtual_count"] = virtual_count
        data["gates"]["virtual"] = virtual_dict

    if circuit.num_clbits:
        data["clbits"] = circuit.num_clbits

    twoq_names = two_qubit_gate_names(circuit)
    if clifford_t or cx_u or cx_sx:
        cxc, cxd = cx_metrics(circuit)
        if cxc:
            data["cx-count"] = cxc
            data["cx-depth"] = cxd
    elif ecr_sx:
        ecrc, ecrd = ecr_metrics(circuit)
        if ecrc:
            data["ecr-count"] = ecrc
            data["ecr-depth"] = ecrd
    elif cz_sx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "cz",
        )
        if count:
            data["cz-count"] = count
            data["cz-depth"] = depth
    elif iswap_rx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "iswap",
        )
        if count:
            data["iswap-count"] = count
            data["iswap-depth"] = depth
    elif rzz_rx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "rzz",
        )
        if count:
            data["rzz-count"] = count
            data["rzz-depth"] = depth
    elif rxx_rx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "rxx",
        )
        if count:
            data["rxx-count"] = count
            data["rxx-depth"] = depth
    elif cx_rx:
        cxc, cxd = cx_metrics(circuit)
        if cxc:
            data["cx-count"] = cxc
            data["cx-depth"] = cxd
    elif cz_rx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "cz",
        )
        if count:
            data["cz-count"] = count
            data["cz-depth"] = depth
    elif iqm:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "cz",
        )
        if count:
            data["cz-count"] = count
            data["cz-depth"] = depth
    elif aqt:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "rxx",
        )
        if count:
            data["rxx-count"] = count
            data["rxx-depth"] = depth
    elif tk2:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "tk2",
        )
        if count:
            data["tk2-count"] = count
            data["tk2-depth"] = depth
    elif xxphase_rx:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "xxphase",
        )
        if count:
            data["xxphase-count"] = count
            data["xxphase-depth"] = depth
    elif quantinuum_h:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "zzphase",
        )
        if count:
            data["zzphase-count"] = count
            data["zzphase-depth"] = depth
    elif ionq_aria:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "ms",
        )
        if count:
            data["ms-count"] = count
            data["ms-depth"] = depth
    elif ionq_forte:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "zz",
        )
        if count:
            data["zz-count"] = count
            data["zz-depth"] = depth
    elif syc_phxz:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "syc",
        )
        if count:
            data["syc-count"] = count
            data["syc-depth"] = depth
    elif sqrtiswap_phxz:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name in {"sqrt_iswap", "sqrt_iswap_inv"},
        )
        if count:
            data["sqrt_iswap-count"] = count
            data["sqrt_iswap-depth"] = depth
    elif quera_gemini:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "cz",
        )
        if count:
            data["cz-count"] = count
            data["cz-depth"] = depth
    elif ibm_eagle:
        ecrc, ecrd = ecr_metrics(circuit)
        if ecrc:
            data["ecr-count"] = ecrc
            data["ecr-depth"] = ecrd
    elif ibm_heron or ibm_heron_frac:
        if ibm_heron_frac:
            depth, count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name in {"cz", "rzz"},
            )
            if count:
                data["2q-count"] = count
                data["2q-depth"] = depth
        else:
            depth, count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == "cz",
            )
            if count:
                data["cz-count"] = count
                data["cz-depth"] = depth
    elif rigetti:
        depth, count = metric_depth_and_count(
            circuit,
            is_interesting=lambda node: node.op.name == "iswap",
        )
        if count:
            data["iswap-count"] = count
            data["iswap-depth"] = depth
    elif has_many_qubit_gates(circuit):
        pass
    elif len(twoq_names) == 1:
        name = next(iter(twoq_names))
        if name == "cx":
            tqc, tqd = cx_metrics(circuit)
            key = "cx"
        elif name == "ecr":
            tqc, tqd = ecr_metrics(circuit)
            key = "ecr"
        else:
            depth, count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == name,
            )
            tqc, tqd = count, depth
            key = name
        if tqc:
            data[f"{key}-count"] = tqc
            data[f"{key}-depth"] = tqd
    elif twoq_names:
        tqc, tqd = two_qubit_metrics(circuit)
        if tqc:
            data["2q-count"] = tqc
            data["2q-depth"] = tqd

    rc, rd, rt, rn_approx, rbreakdown = rotation_metrics(circuit)
    _NAMED_ONLY = {"s", "sdg", "t", "tdg"}
    has_parametric = any(
        instr.operation.name in _ROTATION_GATES and instr.operation.name not in _NAMED_ONLY
        for instr in circuit.data
    )

    if primitive_1q is not None:
        if primitive_1q == "gpi2":
            # IonQ native: count both GPI2 (π/2 pulse) and GPI (π pulse) as 1Q primitives,
            # but report them together under "gpi2" to distinguish from the 2Q entangling gates.
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name in {"gpi2", "gpi"},
            )
        elif primitive_1q == "prx":
            # IQM Garnet: PRx has no dagger variant; just match "prx".
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == "prx",
            )
        elif primitive_1q == "r":
            # AQT: R gate has no dagger variant; just match "r".
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == "r",
            )
        elif primitive_1q == "u3":
            # TK2: u3 has no dagger variant; just match "u3".
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == "u3",
            )
        else:
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node, _g=primitive_1q: node.op.name in {_g, _g + "dg"},
            )
        # For IBM Eagle/Heron: x costs 2 sx pulses; fold into sx-count (weighted), sx-depth (unified).
        # For IBM Heron frac: report all physical 1Q gates together as 1q-count/1q-depth.
        if ibm_eagle or ibm_heron:
            xd, xc = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name == "x",
            )
            p1_depth_combined, _ = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name in {"sx", "sxdg", "x"},
            )
            p1_count_combined = p1_count + 2 * xc
            if p1_count_combined:
                data["sx-count"] = p1_count_combined
                data["sx-depth"] = p1_depth_combined
        elif ibm_heron_frac:
            oneq_depth, oneq_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node: node.op.name in {"rx", "sx", "sxdg", "x"} and node.op.num_qubits == 1,
            )
            if oneq_count:
                data["1q-count"] = oneq_count
                data["1q-depth"] = oneq_depth
        elif p1_count:
            data[f"{primitive_1q}-count"] = p1_count
            data[f"{primitive_1q}-depth"] = p1_depth
    else:
        # Generic: if there is exactly one distinct 1Q gate type that isn't a
        # known Clifford/rotation/measurement gate, report its count/depth.
        # This handles re-imported circuits with custom gates like phxz.
        _known_1q = _CLIFFORD_GATES | set(_ROTATION_GATES) | _NON_GATE_OPS | {"u", "u1", "u2", "u3"}
        unknown_1q = {
            instr.operation.name
            for instr in circuit.data
            if instr.operation.num_qubits == 1
            and instr.operation.name not in _known_1q
        }
        if len(unknown_1q) == 1:
            name_1q = next(iter(unknown_1q))
            p1_depth, p1_count = metric_depth_and_count(
                circuit,
                is_interesting=lambda node, _g=name_1q: node.op.name == _g,
            )
            if p1_count:
                data[f"{name_1q}-count"] = p1_count
                data[f"{name_1q}-depth"] = p1_depth

    has_t = any(instr.operation.name in {"t", "tdg"} for instr in circuit.data)
    will_show_rot = not virtual_rz and not clifford_t and rc and has_parametric
    if (clifford_t or has_t) and not will_show_rot:
        tc, td = t_metrics(circuit)
        if tc:
            data["t-count"] = tc
            data["t-depth"] = td

    if will_show_rot:
        rot: dict = {
            "count": rc,
            "depth": rd,
            "breakdown": {
                (str(k) if k is not None else "approx"): v
                for k, v in rbreakdown.items()
            },
        }
        rot_t_count = sum(
            n * cnt for n, cnt in rbreakdown.items()
            if isinstance(n, int)
        )
        rot["t-count"] = rot_t_count
        if t_cost_fully_known(circuit):
            rot["t-depth"] = rt if rn_approx == 0 else None
        data["rotations"] = rot

    mcmc, mcmd = mcm_metrics(circuit)

    reset_dag = circuit_to_dag(circuit)
    resets = sum(
        1 for node in reset_dag.topological_op_nodes()
        if node.op.name == "reset"
        and any(
            isinstance(s, DAGOpNode) and s.op.name != "reset"
            for s in reset_dag.successors(node)
        )
    )

    if mcmc:
        data["mcm-count"] = mcmc
        data["mcm-depth"] = mcmd
    if resets:
        data["resets"] = resets

    return data


def print_costs(circuit, *, clifford_t: bool, cx_u: bool, cx_sx: bool, ecr_sx: bool, cz_sx: bool, iswap_rx: bool, rzz_rx: bool, rxx_rx: bool, cx_rx: bool, cz_rx: bool, xxphase_rx: bool, quantinuum_h: bool, aqt: bool, tk2: bool, ionq_aria: bool, ionq_forte: bool, syc_phxz: bool, sqrtiswap_phxz: bool, quera_gemini: bool, fez: bool, ibm_eagle: bool, ibm_heron: bool, ibm_heron_frac: bool, rigetti: bool, iqm: bool) -> None:
    data = collect_costs(circuit, clifford_t=clifford_t, cx_u=cx_u, cx_sx=cx_sx, ecr_sx=ecr_sx, cz_sx=cz_sx, iswap_rx=iswap_rx, rzz_rx=rzz_rx, rxx_rx=rxx_rx, cx_rx=cx_rx, cz_rx=cz_rx, xxphase_rx=xxphase_rx, quantinuum_h=quantinuum_h, aqt=aqt, tk2=tk2, ionq_aria=ionq_aria, ionq_forte=ionq_forte, syc_phxz=syc_phxz, sqrtiswap_phxz=sqrtiswap_phxz, quera_gemini=quera_gemini, fez=fez, ibm_eagle=ibm_eagle, ibm_heron=ibm_heron, ibm_heron_frac=ibm_heron_frac, rigetti=rigetti, iqm=iqm)

    print_cost_data(data)


def print_cost_data(data: dict) -> None:
    """Print one aligned ``metric: value`` block for static and dynamic reports alike."""
    from qasmviz_dynamic_costs import print_dynamic_costs, print_rows
    if data.get('analysis') == 'dynamic':
        print_dynamic_costs(data)
        return

    rows: list[tuple[str, object]] = [("width", data["width"])]
    if "clbits" in data:
        rows.append(("clbits", data["clbits"]))
    rows.append(("gates", f"{data['gates']['display_count']}  ({data['gates']['breakdown']})"))
    rows.append(("depth", data["depth"]))

    metric_rows = rows
    if "2q-count" in data:
        metric_rows.append(("2q-count", data["2q-count"]))
        metric_rows.append(("2q-depth", data["2q-depth"]))
    # Named 2q gate type (e.g. cx-count, ecr-count, cz-count, ...)
    _known_non_gate_keys = {"2q-count", "sx-count", "t-count", "mcm-count"}
    for key in data:
        if key.endswith("-count") and key not in _known_non_gate_keys and key not in ("resets",):
            gate = key[:-len("-count")]
            metric_rows.append((f"{gate}-count", data[key]))
            metric_rows.append((f"{gate}-depth", data[f"{gate}-depth"]))
    if "sx-count" in data:
        metric_rows.append(("sx-count", data["sx-count"]))
        metric_rows.append(("sx-depth", data["sx-depth"]))
    if "t-count" in data:
        metric_rows.append(("t-count", data["t-count"]))
        metric_rows.append(("t-depth", data["t-depth"]))

    if "rotations" in data:
        rot = data["rotations"]
        clifford_count = rot["breakdown"].get("0", 0)
        non_clifford_count = rot["count"] - clifford_count
        count_str = f"{non_clifford_count}[+{clifford_count}]" if clifford_count else str(rot["count"])
        if "t-count" in rot:
            n_approx = rot["breakdown"].get("approx", 0)
            all_approx = n_approx == rot["count"] - clifford_count
            if all_approx:
                rot_count_str = count_str
            else:
                breakdown_str = format_rotation_breakdown(rot['breakdown'])
                rot_count_str = f"{count_str}  ({breakdown_str.lstrip('; ')})" if breakdown_str else count_str
        else:
            rot_count_str = count_str
        metric_rows.append(("rot-count", rot_count_str))
        if "t-depth" in rot and not all_approx:
            if rot["t-depth"] is None:
                t_depth_annotation = ""
            elif rot["t-depth"] > 0:
                t_depth_annotation = f"  (T-depth: {rot['t-depth']})"
            else:
                t_depth_annotation = ""
        else:
            t_depth_annotation = ""
        metric_rows.append(("rot-depth", f"{rot['depth']}{t_depth_annotation}"))

    if "mcm-count" in data:
        rows.append(("mcm-count", data["mcm-count"]))
        rows.append(("mcm-depth", data["mcm-depth"]))
    if "resets" in data:
        rows.append(("resets", data["resets"]))
    print_rows(rows)


def format_rotation_breakdown(breakdown: dict) -> str:
    """
    Format the rotation breakdown as a compact annotation string, e.g.
    ``clifford=2, T=3, T²=1, approx=1``.

    Accepts either int|None keys (from rotation_metrics) or str keys
    (from collect_costs JSON-safe form).

    Dyadic orders > 1 are written using Unicode superscripts.
    """
    _super = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

    def superscript(n: int) -> str:
        return str(n).translate(_super)

    # Normalise keys to int|None.
    def normalise_key(k):
        if k == "approx" or k is None:
            return None
        return int(k)

    norm = {normalise_key(k): v for k, v in breakdown.items()}
    non_clifford = []
    for n in sorted(k for k in norm if isinstance(k, int) and k >= 1):
        label = "T" if n == 1 else f"T{superscript(n)}"
        non_clifford.append(f"{label}={norm[n]}")
    if norm.get(None, 0):
        non_clifford.append(f"approx={norm[None]}")

    clifford = []
    if norm.get(0, 0):
        clifford.append(f"clifford={norm[0]}")

    sections = [", ".join(non_clifford)] if non_clifford else []
    if clifford:
        sections.append(", ".join(clifford))
    return "; " + "; ".join(sections) if sections else ""

def _cirq_measurement_bit(key, size, width):
    match = re.fullmatch(r'c_(\d+)', str(key))
    if size != 1 or match is None or int(match[1]) >= width:
        raise ValueError('Cirq changed a classical output bit during compilation')
    return int(match[1])


def _cirq_op_to_qasm_line(op, qubit_to_name: dict, precision: int = 17) -> str:
    """
    Emit a single QASM 2 instruction for a Cirq operation.
    ``qubit_to_name`` maps each Cirq qubit to its QASM string name,
    e.g. ``"q[0]"`` for circuit body or ``"q0"`` for gate definitions.
    """
    import cirq
    import math as _math

    gate = op.gate
    qs = [qubit_to_name[q] for q in op.qubits]

    def fmt(v):
        # Format a float as a compact QASM number
        return f"{v:.{precision}g}"

    if isinstance(gate, cirq.PhasedXZGate):
        x = gate.x_exponent
        z = gate.z_exponent
        a = gate.axis_phase_exponent
        # PhasedXZGate = Z^{-a} X^x Z^{a} Z^z = rz(-a*pi) rx(x*pi) rz((a+z)*pi)
        # In u3 form: u3(theta, phi, lam) = rz(phi+pi/2) ry(theta) rz(lam-pi/2)  -- not quite
        # Emit as a named phxz gate call with parameters
        a_val = fmt(float(a))
        x_val = fmt(float(x))
        z_val = fmt(float(z))
        return f"phxz({a_val},{x_val},{z_val}) {qs[0]};"

    if isinstance(gate, cirq.MeasurementGate):
        key = gate.key
        return "\n".join(f"measure {qs[i]} -> m_{key}[{i}];" for i in range(len(qs)))

    # Named gate fallback: use gate's own _qasm_ if available, else error
    name_map = {
        cirq.XPowGate: lambda g: (f"rx({fmt(float(g.exponent)*_math.pi)})", 1),
        cirq.YPowGate: lambda g: (f"ry({fmt(float(g.exponent)*_math.pi)})", 1),
        cirq.ZPowGate: lambda g: (f"rz({fmt(float(g.exponent)*_math.pi)})", 1),
        cirq.CZPowGate: lambda g: ("cz", 2) if float(g.exponent) == 1.0 else None,
    }
    for cls, fn in name_map.items():
        if isinstance(gate, cls):
            result = fn(gate)
            if result is not None:
                instr, _ = result
                return f"{instr} {', '.join(qs)};"

    # Try cirq's own _qasm_ protocol
    args = cirq.QasmArgs(
        precision=precision,
        qubit_id_map={q: qs[i] for i, q in enumerate(op.qubits)},
        version="2.0",
    )
    qasm_str = cirq.qasm(op, args=args, default=None)
    if qasm_str is not None:
        return qasm_str.strip()

    raise ValueError(f"Don't know how to emit QASM for {op}")


def _make_gate_definition(gate_name: str, body_ops_qasm: list[str], n_qubits: int) -> str:
    """Emit an OpenQASM 2 gate definition block."""
    qubit_names = [f"q{i}" for i in range(n_qubits)]
    qubit_list = ", ".join(qubit_names)
    body = "\n  ".join(body_ops_qasm)
    return f"gate {gate_name} {qubit_list} {{\n  {body}\n}}"


PHXZ_GATE_DEF = (
    "gate phxz(a,x,z) q0 {\n"
    "  rz(-a*pi) q0;\n"
    "  rx(x*pi) q0;\n"
    "  rz((a+z)*pi) q0;\n"
    "}"
)


def _blockwise(compile_static):
    """Let a compiler for static circuits accept classical control flow and resets.

    The external compilers work on straight-line OpenQASM 2. Every maximal run
    of ordinary instructions, at the top level and in each control-flow body,
    is compiled on its own and put back in place. Nothing is optimized across
    a classical decision or a reset.
    """
    import functools

    @functools.wraps(compile_static)
    def compile_dynamic(qc, **options):
        from qiskit import QuantumCircuit, qasm2
        from qiskit.circuit import BreakLoopOp, ContinueLoopOp, ControlFlowOp, ForLoopOp

        if not any(isinstance(instruction.operation, ControlFlowOp) or instruction.operation.name == 'reset'
                   for instruction in qc.data):
            return compile_static(qc, **options)

        def block(circuit):
            result = circuit.copy_empty_like()
            pending = []

            def flush():
                if not pending:
                    return
                segment = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
                for operation, wires, bits in pending:
                    segment.append(operation,
                                   [circuit.find_bit(qubit).index for qubit in wires],
                                   [circuit.find_bit(bit).index for bit in bits])
                pending.clear()
                try:
                    compiled = compile_static(segment, **options)[1]
                except qasm2.QASM2ExportError as exc:
                    raise SystemExit(f"this target cannot compile the circuit: {exc.message}.") from exc
                if compiled.num_qubits > circuit.num_qubits or compiled.num_clbits > circuit.num_clbits:
                    raise SystemExit("this target cannot compile circuits with classical control flow.")
                result.global_phase += compiled.global_phase
                for instruction in compiled.data:
                    result.append(instruction.operation,
                                  [result.qubits[compiled.find_bit(qubit).index] for qubit in instruction.qubits],
                                  [result.clbits[compiled.find_bit(bit).index] for bit in instruction.clbits])

            def steps(body, qubits, clbits):
                # A loop index used as a gate angle has no OpenQASM 2 form: repeat that body.
                qmap, cmap = dict(zip(body.qubits, qubits)), dict(zip(body.clbits, clbits))
                for instruction in body.data:
                    operation = instruction.operation
                    wires = [qmap[qubit] for qubit in instruction.qubits]
                    bits = [cmap[bit] for bit in instruction.clbits]
                    if isinstance(operation, ForLoopOp) and operation.params[1] in operation.params[2].parameters:
                        values, parameter, inner = operation.params
                        pending_blocks = [inner]
                        while pending_blocks:
                            for nested in pending_blocks.pop().data:
                                if isinstance(nested.operation, (BreakLoopOp, ContinueLoopOp)):
                                    raise SystemExit("this target cannot compile a loop that uses its index "
                                                     "as a gate angle together with break or continue.")
                                pending_blocks.extend(getattr(nested.operation, 'blocks', ()))
                        for value in values:
                            yield from steps(inner.assign_parameters({parameter: value}), wires, bits)
                    else:
                        yield operation, wires, bits

            for operation, wires, bits in steps(circuit, circuit.qubits, circuit.clbits):
                if isinstance(operation, ControlFlowOp):
                    flush()
                    operation = operation.replace_blocks([block(body) for body in operation.blocks])
                    result.append(operation, wires, bits)
                elif isinstance(operation, (BreakLoopOp, ContinueLoopOp)) or operation.name == 'reset':
                    # A reset has no OpenQASM 2 gate form for these compilers: it stays as it is.
                    flush()
                    result.append(operation, wires, bits)
                else:
                    pending.append((operation, wires, bits))
            flush()
            return result

        # Only the circuit is used downstream; the empty text marks native gate names.
        return None, block(qc), ""

    return compile_dynamic


@_blockwise
def _compile_cirq(qc, *, gateset_name: str):
    """
    Compile a Qiskit QuantumCircuit to a Google native gateset using Cirq,
    returning (compiled_cirq_circuit, qiskit_circuit).

    ``gateset_name`` is ``"syc"``, ``"sqrtiswap"``, or ``"cz"``.

    The compiled Cirq circuit is returned for cost analysis (counting
    PhasedXZGate / SycamoreGate / SQRT_ISWAP / CZPowGate).  The Qiskit circuit is
    re-parsed from hand-crafted QASM that keeps the native gate names
    (syc / sqrt_iswap / phxz / cz) with gate definitions at the top, exactly
    like Qiskit does for the ecr gate.

    Raises ``SystemExit`` with a friendly message if cirq is not installed.
    """
    try:
        import cirq
    except ImportError:
        raise SystemExit("--syc-phxz/--sqrtiswap-phxz/--quera-gemini require cirq: pip install cirq")
    if gateset_name == "syc":
        try:
            import cirq_google
        except ImportError:
            raise SystemExit("--syc-phxz requires cirq-google: pip install cirq-google")

    import math as _math
    import numpy as _np
    from qiskit import qasm2 as qiskit_qasm2

    from cirq.contrib.qasm_import import circuit_from_qasm as cirq_circuit_from_qasm

    # Cirq keeps a controlled phase of exactly pi as an opaque controlled gate that the
    # CZ gateset then cannot emit. That gate is CZ, which every gateset here handles.
    from qiskit.circuit.library import CPhaseGate, CZGate
    exact_cz = qc.copy_empty_like()
    for instruction in qc.data:
        operation = instruction.operation
        if (isinstance(operation, CPhaseGate) and not operation.is_parameterized()
                and _math.isclose(abs(_math.remainder(float(operation.params[0]), _math.tau)), _math.pi, abs_tol=1e-12)):
            operation = CZGate()
        exact_cz.append(operation, instruction.qubits, instruction.clbits)
    qc = exact_cz

    # Qiskit → strict, phase-preserving QASM 2 → Cirq.
    qasm2_str = dumps_qasm2(flat_registers(qc))
    cirq_circuit = cirq_circuit_from_qasm(qasm2_str)

    # Compile to target gateset. Suppress a Cirq-internal FutureWarning
    # about use_repetition_ids that is triggered inside optimize_for_target_gateset.
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.filterwarnings(
            "ignore",
            message=r".*use_repetition_ids.*",
            category=FutureWarning,
            module=r"cirq.*",
        )
        if gateset_name == "syc":
            gateset = cirq_google.SycamoreTargetGateset()
            twoq_gate_name = "syc"
        elif gateset_name == "cz":
            gateset = cirq.CZTargetGateset()
            twoq_gate_name = "cz"
        else:
            gateset = cirq.SqrtIswapTargetGateset()
            twoq_gate_name = "sqrt_iswap"
        compiled_cirq = cirq.optimize_for_target_gateset(cirq_circuit, gateset=gateset)

    # --- Step 3: build QASM manually, keeping native gate names ---
    # Preserve numeric source order and idle wires; lexical sorting puts q_10
    # before q_2, and all_qubits() omits wires without remaining operations.
    all_qubits = [cirq.NamedQubit(f'q_{i}') for i in range(qc.num_qubits)]
    n = len(all_qubits)
    qubit_to_name = {q: f"q[{i}]" for i, q in enumerate(all_qubits)}

    # Compute gate definition bodies using Cirq's own KAK decomposition
    # by decomposing onto two fresh LineQubits and emitting the sub-ops.
    def _gate_def_body(gate, n_qubits):
        """Decompose gate to CZ+PhasedXZ and emit as rz/rx/cz QASM lines."""
        lq = cirq.LineQubit.range(n_qubits)
        dummy_op = gate(*lq)
        import warnings as _w
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message=r".*use_repetition_ids.*", category=FutureWarning)
            decomposed = cirq.Circuit(
                cirq.optimize_for_target_gateset(
                    cirq.Circuit(dummy_op),
                    gateset=cirq.CZTargetGateset(),
                )
            )
        body_lines = []
        # Gate definition bodies use bare parameter names q0, q1, ...
        def_qubit_to_name = {q: f"q{i}" for i, q in enumerate(lq)}
        for moment in decomposed:
            for op in moment.operations:
                body_lines.append(_cirq_op_to_qasm_line(op, def_qubit_to_name))
        return body_lines

    # Collect which special gates actually appear
    needs_syc = any(
        isinstance(op.gate, cirq_google.SycamoreGate)
        for moment in compiled_cirq for op in moment.operations
    ) if gateset_name == "syc" else False
    needs_sqrtiswap = any(
        isinstance(op.gate, (cirq.SQRT_ISWAP_INV.__class__, cirq.ISwapPowGate))
        and abs(abs(float(op.gate.exponent)) - 0.5) < 1e-6
        for moment in compiled_cirq for op in moment.operations
    ) if gateset_name == "sqrtiswap" else False

    # Build gate definitions — phxz is always needed for PhasedXZGate
    gate_defs = [PHXZ_GATE_DEF]
    if needs_syc:
        body = _gate_def_body(cirq_google.SYC, 2)
        gate_defs.append(_make_gate_definition("syc", body, 2))
    if needs_sqrtiswap:
        body = _gate_def_body(cirq.SQRT_ISWAP, 2)
        gate_defs.append(_make_gate_definition("sqrt_iswap", body, 2))

    # Emit QASM
    lines = [
        'OPENQASM 2.0;',
        'include "qelib1.inc";',
    ]
    if gate_defs:
        lines.append("")
        lines.extend(gate_defs)
    lines.append("")
    lines.append(f"qreg q[{n}];")
    if qc.num_clbits:
        lines.append(f"creg c[{qc.num_clbits}];")
    lines.append("")

    for moment in compiled_cirq:
        for op in moment.operations:
            gate = op.gate
            qs = [qubit_to_name[q] for q in op.qubits]

            if isinstance(gate, cirq.MeasurementGate):
                bit = _cirq_measurement_bit(gate.key, len(op.qubits), qc.num_clbits)
                lines.append(f"measure {qs[0]} -> c[{bit}];")
            elif gateset_name == "syc" and isinstance(gate, cirq_google.SycamoreGate):
                lines.append(f"syc {qs[0]}, {qs[1]};")
            elif gateset_name == "sqrtiswap" and isinstance(gate, cirq.ISwapPowGate) and abs(float(gate.exponent) - 0.5) < 1e-6:
                lines.append(f"sqrt_iswap {qs[0]}, {qs[1]};")
            elif gateset_name == "sqrtiswap" and isinstance(gate, cirq.ISwapPowGate) and abs(float(gate.exponent) + 0.5) < 1e-6:
                lines.append(f"sqrt_iswap_inv {qs[0]}, {qs[1]};")
            else:
                lines.append(_cirq_op_to_qasm_line(op, qubit_to_name))

    qasm2_out = "\n".join(lines)

    # --- Step 4: parse back to Qiskit ---
    # Teach the parser about 'phxz(a,x,z)' which is our custom 1Q gate.
    from qiskit.qasm2 import CustomInstruction
    from qiskit.circuit.library import RZGate, RXGate
    from qiskit.circuit import QuantumCircuit as _QC, Gate as _Gate
    import numpy as _np2

    class PhXZGate(_Gate):
        def __init__(self, a, x, z):
            super().__init__("phxz", 1, [a, x, z])
        def _define(self):
            qc = _QC(1)
            a, x, z = self.params
            qc.rz(-a * _np2.pi, 0)
            qc.rx(x * _np2.pi, 0)
            qc.rz((a + z) * _np2.pi, 0)
            self.definition = qc
        def to_matrix(self):
            a, x, z = (float(p) for p in self.params)
            # PhasedXZGate = rz(-a*pi) rx(x*pi) rz((a+z)*pi)  (left = last applied)
            cx, sx = _np2.cos(x * _np2.pi / 2), _np2.sin(x * _np2.pi / 2)
            rz1 = _np2.array([[_np2.exp(1j * a * _np2.pi / 2), 0],
                               [0, _np2.exp(-1j * a * _np2.pi / 2)]])
            rx  = _np2.array([[cx, -1j * sx], [-1j * sx, cx]])
            az = (a + z) * _np2.pi
            rz2 = _np2.array([[_np2.exp(-1j * az / 2), 0],
                               [0, _np2.exp(1j * az / 2)]])
            return rz2 @ rx @ rz1

    phxz_instruction = CustomInstruction("phxz", 3, 1, PhXZGate)
    qiskit_circuit = qiskit_qasm2.loads(qasm2_out, custom_instructions=[phxz_instruction])

    return compiled_cirq, qiskit_circuit, dumps_qasm2(qiskit_circuit)


# ---------------------------------------------------------------------------
# pytket-based compilation
# ---------------------------------------------------------------------------

# Gate definitions for non-qelib1 gates that pytket may produce.
# Parameters are in half-turns (multiples of pi) as pytket uses.
_PYTKET_GATE_DEFS = {
    # PhasedX(alpha, beta) = Rz(beta*pi) Rx(alpha*pi) Rz(-beta*pi)
    "phasedx": (
        "gate phasedx(alpha, beta) q0 {\n"
        "  rz(-beta*pi) q0;\n"
        "  rx(alpha*pi) q0;\n"
        "  rz(beta*pi) q0;\n"
        "}"
    ),
    # PRx(angle_t, phase_t) — IQM native gate, identical to PhasedX with same param convention
    "prx": (
        "gate prx(angle_t, phase_t) q0 {\n"
        "  rz(-phase_t*pi) q0;\n"
        "  rx(angle_t*pi) q0;\n"
        "  rz(phase_t*pi) q0;\n"
        "}"
    ),
    # R(angle_t, phase_t) — AQT native single-qubit gate, same as PhasedX
    "r": (
        "gate r(angle_t, phase_t) q0 {\n"
        "  rz(-phase_t*pi) q0;\n"
        "  rx(angle_t*pi) q0;\n"
        "  rz(phase_t*pi) q0;\n"
        "}"
    ),
    # rxx(theta) = exp(-i*theta/2 * XX) — AQT native two-qubit gate
    "rxx": (
        "gate rxx(theta) q0,q1 {\n"
        "  cx q0,q1;\n"
        "  rx(theta) q0;\n"
        "  cx q0,q1;\n"
        "}"
    ),
    # ZZPhase(alpha) = exp(-i * alpha*pi/2 * ZZ)
    "zzphase": (
        "gate zzphase(alpha) q0, q1 {\n"
        "  cx q0, q1;\n"
        "  rz(alpha*pi) q1;\n"
        "  cx q0, q1;\n"
        "}"
    ),
    # ZZMax = ZZPhase(0.5) = exp(-i*pi/4 * ZZ)
    "zzmax": (
        "gate zzmax q0, q1 {\n"
        "  cx q0, q1;\n"
        "  rz(pi/2) q1;\n"
        "  cx q0, q1;\n"
        "}"
    ),
    # XXPhase(alpha) = exp(-i * alpha*pi/2 * XX)
    "xxphase": (
        "gate xxphase(alpha) q0, q1 {\n"
        "  h q0;\n"
        "  h q1;\n"
        "  cx q0, q1;\n"
        "  rz(alpha*pi) q1;\n"
        "  cx q0, q1;\n"
        "  h q0;\n"
        "  h q1;\n"
        "}"
    ),
}


def _pytket_op_to_qasm_line(cmd, qubit_to_name: dict, precision: int = 17, phasedx_gate_name: str = "phasedx", xxphase_gate_name: str = "xxphase") -> str | None:
    """
    Emit a single QASM 2 instruction for a pytket Command.
    Returns None for barrier/phase/noop operations that should be skipped.
    All pytket angles are in half-turns; we multiply by pi for QASM radian args.
    ``phasedx_gate_name`` controls the QASM gate name used for OpType.PhasedX
    (e.g. ``"prx"`` for IQM, ``"r"`` for AQT).
    ``xxphase_gate_name`` controls the QASM gate name used for OpType.XXPhase
    (e.g. ``"rxx"`` for AQT, which is already in qelib1 and needs no gate def).
    """
    import math as _math
    from pytket import OpType

    op = cmd.op
    optype = op.type
    qs = [qubit_to_name[q] for q in cmd.qubits]

    def fmt(v):
        # Format a float as a compact QASM number (already in radians)
        return f"{v:.{precision}g}"

    def ht_to_rad(v):
        # Half-turn to radian
        return float(v) * _math.pi

    params = op.params  # half-turns

    # Standard qelib1 single-qubit gates
    if optype == OpType.Rz:
        return f"rz({fmt(ht_to_rad(params[0]))}) {qs[0]};"
    if optype == OpType.Rx:
        return f"rx({fmt(ht_to_rad(params[0]))}) {qs[0]};"
    if optype == OpType.Ry:
        return f"ry({fmt(ht_to_rad(params[0]))}) {qs[0]};"
    if optype == OpType.H:
        return f"h {qs[0]};"
    if optype == OpType.X:
        return f"x {qs[0]};"
    if optype == OpType.Y:
        return f"y {qs[0]};"
    if optype == OpType.Z:
        return f"z {qs[0]};"
    if optype == OpType.S:
        return f"s {qs[0]};"
    if optype == OpType.Sdg:
        return f"sdg {qs[0]};"
    if optype == OpType.T:
        return f"t {qs[0]};"
    if optype == OpType.Tdg:
        return f"tdg {qs[0]};"
    if optype == OpType.SX:
        return f"sx {qs[0]};"
    if optype == OpType.SXdg:
        return f"sxdg {qs[0]};"
    if optype == OpType.U1:
        return f"u1({fmt(ht_to_rad(params[0]))}) {qs[0]};"
    if optype == OpType.U2:
        return f"u2({fmt(ht_to_rad(params[0]))},{fmt(ht_to_rad(params[1]))}) {qs[0]};"
    if optype == OpType.U3:
        return f"u3({fmt(ht_to_rad(params[0]))},{fmt(ht_to_rad(params[1]))},{fmt(ht_to_rad(params[2]))}) {qs[0]};"

    # Non-qelib1 single-qubit gates
    if optype == OpType.PhasedX:
        return f"{phasedx_gate_name}({fmt(params[0])},{fmt(params[1])}) {qs[0]};"

    # Standard 2Q gates
    if optype == OpType.CX:
        return f"cx {qs[0]}, {qs[1]};"
    if optype == OpType.CZ:
        return f"cz {qs[0]}, {qs[1]};"
    if optype == OpType.ECR:
        return f"ecr {qs[0]}, {qs[1]};"
    if optype == OpType.ISWAPMax:
        return f"iswap {qs[0]}, {qs[1]};"
    if optype == OpType.ZZMax:
        return f"zzmax {qs[0]}, {qs[1]};"

    # Non-qelib1 2Q gates — use our custom gate names
    if optype == OpType.ZZPhase:
        return f"zzphase({fmt(params[0])}) {qs[0]}, {qs[1]};"
    if optype == OpType.XXPhase:
        if xxphase_gate_name == "rxx":
            # rxx is in qelib1 with angle in radians
            return f"rxx({fmt(ht_to_rad(params[0]))}) {qs[0]}, {qs[1]};"
        return f"{xxphase_gate_name}({fmt(params[0])}) {qs[0]}, {qs[1]};"

    # Measurements
    if optype == OpType.Measure:
        bit = cmd.bits[0]
        bit_name = f"m_{bit.reg_name}[{bit.index[0]}]"
        return f"measure {qs[0]} -> {bit_name};"

    # Barriers, noop, global phase — skip
    if optype in (OpType.Barrier, OpType.noop, OpType.Phase):
        return None

    raise ValueError(f"_compile_pytket: don't know how to emit QASM for {cmd}")


@_blockwise
def _compile_pytket(qc, *, rebase_pass, gateset_name: str, phasedx_gate_name: str = "phasedx", xxphase_gate_name: str = "xxphase"):
    """
    Compile a Qiskit QuantumCircuit using pytket, returning
    (pytket_circuit, qiskit_circuit, qasm2_out).

    ``rebase_pass`` is a callable pytket pass (e.g. AutoRebase instance)
    that accepts a pytket Circuit and rebases it to the target gate set.

    ``gateset_name`` is a short string used in error messages.

    ``phasedx_gate_name`` is the QASM gate name to use for OpType.PhasedX
    (default ``"phasedx"``; use ``"prx"`` for IQM, ``"r"`` for AQT).

    ``xxphase_gate_name`` is the QASM gate name to use for OpType.XXPhase
    (default ``"xxphase"``; use ``"rxx"`` for AQT, which is already in qelib1).

    The QASM2 output uses hand-crafted gate definitions for any non-qelib1
    gates in the compiled circuit (PhasedX, ZZPhase, XXPhase, etc.).

    Raises SystemExit if pytket is not installed.
    """
    try:
        from pytket.qasm import circuit_from_qasm_str
        from pytket import OpType
    except ImportError:
        raise SystemExit(
            f"--{gateset_name} requires pytket: pip install pytket"
        )

    from qiskit import qasm2 as qiskit_qasm2

    # --- Step 1: Qiskit → QASM2 → pytket ---
    qasm2_str = dumps_qasm2(flat_registers(qc))
    tk_circuit = circuit_from_qasm_str(qasm2_str)
    from pytket.passes import DecomposeBoxes
    DecomposeBoxes().apply(tk_circuit)

    # --- Step 2: rebase ---
    rebase_pass.apply(tk_circuit)
    if tk_circuit.has_implicit_wireswaps:
        tk_circuit.replace_implicit_wire_swaps()
        rebase_pass.apply(tk_circuit)

    # --- Step 3: emit QASM2 with gate definitions ---
    # Determine which non-qelib1 gates appear
    needed_defs = set()
    _PHASEDX_TYPES = {OpType.PhasedX}
    _ZZPHASE_TYPES = {OpType.ZZPhase}
    _ZZMAX_TYPES = {OpType.ZZMax}
    _XXPHASE_TYPES = {OpType.XXPhase}
    for cmd in tk_circuit.get_commands():
        if cmd.op.type in _PHASEDX_TYPES:
            needed_defs.add(phasedx_gate_name)
        elif cmd.op.type in _ZZPHASE_TYPES:
            needed_defs.add("zzphase")
        elif cmd.op.type in _ZZMAX_TYPES:
            needed_defs.add("zzmax")
        elif cmd.op.type in _XXPHASE_TYPES:
            needed_defs.add(xxphase_gate_name)

    # Build qubit name map
    all_qubits = tk_circuit.qubits
    qubit_to_name = {q: f"q[{i}]" for i, q in enumerate(all_qubits)}

    # Collect classical registers for measurements
    creg_sizes: dict[str, int] = {'c': qc.num_clbits} if qc.num_clbits else {}
    for cmd in tk_circuit.get_commands():
        from pytket import OpType as _OT
        if cmd.op.type == _OT.Measure:
            bit = cmd.bits[0]
            reg = bit.reg_name
            idx = bit.index[0]
            creg_sizes[reg] = max(creg_sizes.get(reg, 0), idx + 1)

    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";']
    if needed_defs:
        lines.append("")
        for gate_name in sorted(needed_defs):
            lines.append(_PYTKET_GATE_DEFS[gate_name])
    lines.append("")
    lines.append(f"qreg q[{len(all_qubits)}];")
    for reg, size in creg_sizes.items():
        lines.append(f"creg m_{reg}[{size}];")
    lines.append("")

    for cmd in tk_circuit.get_commands():
        line = _pytket_op_to_qasm_line(cmd, qubit_to_name, phasedx_gate_name=phasedx_gate_name, xxphase_gate_name=xxphase_gate_name)
        if line is not None:
            lines.append(line)

    qasm2_out = "\n".join(lines)

    # --- Step 4: QASM2 → Qiskit ---
    from qiskit.qasm2 import CustomInstruction as _CI
    from qiskit.circuit import Gate as _Gate, QuantumCircuit as _QC
    import numpy as _np

    _custom = []

    if phasedx_gate_name in ("phasedx", "prx", "r"):
        _name = phasedx_gate_name
        class _PhasedXGate(_Gate):
            _gname = _name
            def __init__(self, a, b):
                super().__init__(self._gname, 1, [a, b])
            def _define(self):
                qc = _QC(1); a, b = float(self.params[0]), float(self.params[1])
                qc.rz(-b * _np.pi, 0); qc.rx(a * _np.pi, 0); qc.rz(b * _np.pi, 0)
                self.definition = qc
        _custom.append(_CI(_name, 2, 1, _PhasedXGate))

    if xxphase_gate_name == "rxx":
        pass  # rxx is defined via gate def in the QASM output

    qiskit_circuit = qiskit_qasm2.loads(qasm2_out, custom_instructions=_custom if _custom else None)
    qiskit_circuit.global_phase += float(tk_circuit.phase) * math.pi

    return tk_circuit, qiskit_circuit, dumps_qasm2(qiskit_circuit)


# QASM 2 gate definitions for IonQ native gates.
# GPI(phi)  = a phased π pulse:   rz(-phi*2π) rx(π) rz(phi*2π)
# GPI2(phi) = a phased π/2 pulse: rz(-phi*2π) rx(π/2) rz(phi*2π)
# MS(phi0,phi1) = Mølmer–Sørensen: a fixed-angle entangling gate with per-qubit phases
# ZZ(theta) = ZZ rotation: a fixed-angle ZZ entangling gate (Forte native)
_GPI_GATE_DEF = (
    "gate gpi(phi) q0 {\n"
    "  rz(-phi*2*pi) q0;\n"
    "  rx(pi) q0;\n"
    "  rz(phi*2*pi) q0;\n"
    "}"
)
_GPI2_GATE_DEF = (
    "gate gpi2(phi) q0 {\n"
    "  rz(-phi*2*pi) q0;\n"
    "  rx(pi/2) q0;\n"
    "  rz(phi*2*pi) q0;\n"
    "}"
)
# MS(phi0,phi1) decomposes entirely into qelib1 gates:
#   MS(phi0,phi1) = rz(phi0*2π)⊗rz(phi1*2π) · H⊗H · CX · rz(π/2) · CX · H⊗H · rz(-phi0*2π)⊗rz(-phi1*2π)
_MS_GATE_DEF = (
    "gate ms(phi0,phi1) q0,q1 {\n"
    "  rz(-phi0*2*pi) q0;\n"
    "  rz(-phi1*2*pi) q1;\n"
    "  h q0;\n"
    "  h q1;\n"
    "  cx q0,q1;\n"
    "  rz(pi/2) q1;\n"
    "  cx q0,q1;\n"
    "  h q0;\n"
    "  h q1;\n"
    "  rz(phi0*2*pi) q0;\n"
    "  rz(phi1*2*pi) q1;\n"
    "}"
)
# ZZ(theta) = exp(-i*theta*π * Z⊗Z), theta in turns.
# Decomposes into qelib1 as: cx q0,q1; rz(theta*2π) q1; cx q0,q1
_ZZ_GATE_DEF = (
    "gate zz(theta) q0,q1 {\n"
    "  cx q0,q1;\n"
    "  rz(theta*2*pi) q1;\n"
    "  cx q0,q1;\n"
    "}"
)


@_blockwise
def _compile_ionq(qc, *, gateset_name: str):
    """
    Compile a Qiskit QuantumCircuit to an IonQ hardware-native gateset using
    cirq-ionq, returning (compiled_cirq_circuit, qiskit_circuit, qasm2_out).

    ``gateset_name`` is either ``"aria"`` (GPI, GPI2, MS) or ``"forte"`` (GPI, GPI2, ZZ).

    The compiled Cirq circuit is returned for cost analysis.  The Qiskit circuit
    is re-parsed from hand-crafted QASM 2 that keeps the native gate names with
    definitions at the top, exactly as _compile_cirq does for syc/sqrt_iswap.

    Raises ``SystemExit`` with a friendly message if cirq or cirq-ionq are not
    installed, or if cirq-ionq does not yet ship AriaNativeGateset/ForteNativeGateset.
    """
    try:
        import cirq
    except ImportError:
        raise SystemExit("--ionq-aria/--ionq-forte require cirq: pip install cirq")
    try:
        import cirq_ionq
        from cirq_ionq.ionq_native_target_gateset import AriaNativeGateset, ForteNativeGateset
        from cirq_ionq.ionq_native_gates import GPIGate, GPI2Gate, MSGate, ZZGate
    except ImportError:
        raise SystemExit("--ionq-aria/--ionq-forte require cirq-ionq: pip install cirq-ionq")
    except AttributeError:
        raise SystemExit(
            "--ionq-aria/--ionq-forte require cirq-ionq >= 1.5 with AriaNativeGateset. "
            "Install a recent version: pip install --upgrade cirq-ionq"
        )

    from qiskit import qasm2 as qiskit_qasm2
    from cirq.contrib.qasm_import import circuit_from_qasm as cirq_circuit_from_qasm

    # Qiskit → QASM 2 → Cirq.
    qasm2_str = dumps_qasm2(flat_registers(qc))
    cirq_circuit = cirq_circuit_from_qasm(qasm2_str)

    # Compile to IonQ native gateset.
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.filterwarnings(
            "ignore",
            message=r".*use_repetition_ids.*",
            category=FutureWarning,
            module=r"cirq.*",
        )
        if gateset_name == "aria":
            gateset = AriaNativeGateset()
        else:
            gateset = ForteNativeGateset()
        compiled_cirq = cirq.optimize_for_target_gateset(cirq_circuit, gateset=gateset)

    # Build hand-crafted QASM 2, keeping native gate names.
    all_qubits = [cirq.NamedQubit(f'q_{i}') for i in range(qc.num_qubits)]
    n = len(all_qubits)
    qubit_to_name = {q: f"q[{i}]" for i, q in enumerate(all_qubits)}

    def _fmt(v: float, precision: int = 17) -> str:
        return f"{v:.{precision}g}"

    lines = [
        'OPENQASM 2.0;',
        'include "qelib1.inc";',
        '',
        _GPI_GATE_DEF,
        _GPI2_GATE_DEF,
    ]
    if gateset_name == "aria":
        lines.append(_MS_GATE_DEF)
    else:
        lines.append(_ZZ_GATE_DEF)
    lines.append('')
    lines.append(f"qreg q[{n}];")
    if qc.num_clbits:
        lines.append(f"creg c[{qc.num_clbits}];")
    lines.append('')

    for moment in compiled_cirq:
        for op in moment.operations:
            gate = op.gate
            qs = [qubit_to_name[q] for q in op.qubits]

            if isinstance(gate, cirq.MeasurementGate):
                bit = _cirq_measurement_bit(gate.key, len(op.qubits), qc.num_clbits)
                lines.append(f"measure {qs[0]} -> c[{bit}];")
            elif isinstance(gate, GPIGate):
                lines.append(f"gpi({_fmt(float(gate.phi))}) {qs[0]};")
            elif isinstance(gate, GPI2Gate):
                lines.append(f"gpi2({_fmt(float(gate.phi))}) {qs[0]};")
            elif isinstance(gate, MSGate):
                lines.append(
                    f"ms({_fmt(float(gate.phi0))},{_fmt(float(gate.phi1))}) {qs[0]},{qs[1]};"
                )
            elif isinstance(gate, ZZGate):
                lines.append(f"zz({_fmt(float(gate.theta))}) {qs[0]},{qs[1]};")
            else:
                lines.append(_cirq_op_to_qasm_line(op, qubit_to_name))

    qasm2_out = "\n".join(lines)

    # Parse back to Qiskit for visualisation / simulation.
    from qiskit.qasm2 import CustomInstruction
    from qiskit.circuit import QuantumCircuit as _QC, Gate as _Gate
    import numpy as _np2

    class GPIQiskitGate(_Gate):
        def __init__(self, phi):
            super().__init__("gpi", 1, [phi])
        def _define(self):
            qc = _QC(1)
            phi = float(self.params[0])
            qc.rz(-phi * 2 * _np2.pi, 0)
            qc.rx(_np2.pi, 0)
            qc.rz(phi * 2 * _np2.pi, 0)
            self.definition = qc

    class GPI2QiskitGate(_Gate):
        def __init__(self, phi):
            super().__init__("gpi2", 1, [phi])
        def _define(self):
            qc = _QC(1)
            phi = float(self.params[0])
            qc.rz(-phi * 2 * _np2.pi, 0)
            qc.rx(_np2.pi / 2, 0)
            qc.rz(phi * 2 * _np2.pi, 0)
            self.definition = qc

    class MSQiskitGate(_Gate):
        def __init__(self, phi0, phi1):
            super().__init__("ms", 2, [phi0, phi1])
        def _define(self):
            qc = _QC(2)
            phi0, phi1 = float(self.params[0]), float(self.params[1])
            qc.rz(-phi0 * 2 * _np2.pi, 0)
            qc.rz(-phi1 * 2 * _np2.pi, 1)
            qc.h(0)
            qc.h(1)
            qc.cx(0, 1)
            qc.rz(_np2.pi / 2, 1)
            qc.cx(0, 1)
            qc.h(0)
            qc.h(1)
            qc.rz(phi0 * 2 * _np2.pi, 0)
            qc.rz(phi1 * 2 * _np2.pi, 1)
            self.definition = qc

    class ZZQiskitGate(_Gate):
        def __init__(self, theta):
            super().__init__("zz", 2, [theta])
        def _define(self):
            qc = _QC(2)
            theta = float(self.params[0])
            qc.cx(0, 1)
            qc.rz(theta * 2 * _np2.pi, 1)
            qc.cx(0, 1)
            self.definition = qc

    custom_instructions = [
        CustomInstruction("gpi", 1, 1, GPIQiskitGate),
        CustomInstruction("gpi2", 1, 1, GPI2QiskitGate),
    ]
    if gateset_name == "aria":
        custom_instructions.append(CustomInstruction("ms", 2, 2, MSQiskitGate))
    else:
        custom_instructions.append(CustomInstruction("zz", 1, 2, ZZQiskitGate))

    qiskit_circuit = qiskit_qasm2.loads(qasm2_out, custom_instructions=custom_instructions)

    return compiled_cirq, qiskit_circuit, dumps_qasm2(qiskit_circuit)


@_blockwise
def _compile_pytket_tk2(qc):
    """
    Compile a Qiskit QuantumCircuit to the pytket TK2+TK1 gateset, returning
    (pytket_circuit, qiskit_circuit, qasm2_out).

    TK2(a,b,c) = XXPhase(a) YYPhase(b) ZZPhase(c) is pytket's canonical
    hardware-agnostic 2Q gate (the KAK / Weyl-chamber decomposition).
    TK1(a,b,c) = Rz(a) Rx(b) Rz(c) is the companion 1Q gate.

    TK1 and TK2 are converted with their exact phases before QASM emission.

    Raises SystemExit if pytket is not installed.
    """
    try:
        from pytket import OpType
        from pytket.passes import KAKDecomposition, AutoRebase, SequencePass
        from pytket.qasm import circuit_from_qasm_str
    except ImportError:
        raise SystemExit("--tk2 requires pytket: pip install pytket")

    from qiskit import qasm2 as qiskit_qasm2

    # Qiskit → QASM 2 → pytket
    qasm2_str = dumps_qasm2(flat_registers(qc))
    tk_circuit = circuit_from_qasm_str(qasm2_str)
    from pytket.passes import DecomposeBoxes
    DecomposeBoxes().apply(tk_circuit)

    # Compile: KAK decomposition to TK2, then rebase 1Q gates to TK1
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.filterwarnings("ignore", category=DeprecationWarning)
        SequencePass([
            KAKDecomposition(target_2qb_gate=OpType.TK2),
            AutoRebase({OpType.TK2, OpType.TK1}),
        ]).apply(tk_circuit)
        if tk_circuit.has_implicit_wireswaps:
            tk_circuit.replace_implicit_wire_swaps()
            AutoRebase({OpType.TK2, OpType.TK1}).apply(tk_circuit)

    # pytket's QASM emitter drops phases when lowering TK1 and defining TK2.
    # Construct their exact operations before exporting to either QASM version.
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate
    from qiskit.circuit.library import U3Gate

    class TK2Gate(Gate):
        def __init__(self, a, b, c):
            super().__init__('tk2', 2, [a, b, c])  # radians, as in pytket's QASM

        def _define(self):
            circuit = QuantumCircuit(2)
            circuit.rxx(self.params[0], 0, 1)
            circuit.ryy(self.params[1], 0, 1)
            circuit.rzz(self.params[2], 0, 1)
            self.definition = circuit

    qiskit_circuit = QuantumCircuit(tk_circuit.n_qubits, tk_circuit.n_bits,
                                    global_phase=float(tk_circuit.phase) * math.pi)
    qubits = {q: i for i, q in enumerate(tk_circuit.qubits)}
    bits = {b: i for i, b in enumerate(tk_circuit.bits)}
    for command in tk_circuit.get_commands():
        wires = [qubits[q] for q in command.qubits]
        kind = command.op.type
        if kind == OpType.TK1:
            a, b, c = [float(p) * math.pi for p in command.op.params]
            qiskit_circuit.append(U3Gate(b, a - math.pi / 2, c + math.pi / 2), wires)
            qiskit_circuit.global_phase -= (a + c) / 2
        elif kind == OpType.TK2:
            qiskit_circuit.append(TK2Gate(*[float(p) * math.pi for p in command.op.params]), wires)
        elif kind == OpType.Measure:
            qiskit_circuit.measure(wires[0], bits[command.bits[0]])
        elif kind == OpType.Reset:
            qiskit_circuit.reset(wires[0])
        elif kind == OpType.Barrier:
            qiskit_circuit.barrier(*wires)
        else:
            raise ValueError(f'unexpected operation after TK2 rebasing: {kind}')

    return tk_circuit, qiskit_circuit, dumps_qasm2(qiskit_circuit)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read OpenQASM 3 from files or stdin, optionally transpile each "
            "input circuit, then visualize, print costs, dump, and/or simulate "
            "the selected circuit. The selected circuit is the original input "
            "by default. If a target flag is given, the selected circuit is the "
            "transpiled result instead."
        )
    )
    parser.add_argument(
        "qasm_files",
        nargs="*",
        metavar="qasm_file",
        help="`.qasm` files to read. Each input is processed independently. Reads from `stdin` if omitted.",
    )

    parser.add_argument_group("target selection (choose at most one)")

    target_portable = parser.add_argument_group("portable / logical targets")
    target_portable.add_argument(
        "--cx-u",
        action="store_true",
        dest="cx_u",
        help="transpile into the basis {cx, u}.",
    )
    target_portable.add_argument(
        "--tk2",
        action="store_true",
        dest="tk2",
        help="transpile into the pytket TK2+TK1 gateset. Requires `pytket`.",
    )
    target_portable.add_argument(
        "--clifford-t",
        action="store_true",
        dest="clifford_t",
        help="transpile into the Clifford+T basis {cx, h, s, sdg, t, tdg}.",
    )
    def extended_basis(value):
        try:
            return parse_extended_basis(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    target_portable.add_argument(
        "--clifford-t-ext",
        nargs="?",
        const="all",
        default=None,
        type=extended_basis,
        metavar="GATES",
        help=("allow all standard named Clifford gates plus t/tdg. Use --clifford-t-ext=[h,s,cx] "
              "to choose Clifford generators; they must generate the full Clifford group without ancillas. "
              "t and tdg remain available."),
    )

    target_sc = parser.add_argument_group(
        "hardware-family proxy targets",
        "These are reduced compilation / cost-model targets. They preserve a hardware family's "
        "dominant entangler and 1q rotation style, but they are not always the vendor's full "
        "documented native gate set.",
    )
    target_sc.add_argument(
        "--cx-sx",
        action="store_true",
        dest="cx_sx",
        help="transpile into the proxy basis {rz, sx, cx}. Generic CX-based superconducting proxy.",
    )
    target_sc.add_argument(
        "--cz-sx",
        action="store_true",
        dest="cz_sx",
        help="transpile into the proxy basis {rz, sx, cz}. CZ-family superconducting proxy.",
    )
    target_sc.add_argument(
        "--ecr-sx",
        action="store_true",
        dest="ecr_sx",
        help="transpile into the proxy basis {rz, sx, ecr}. Cross-resonance / ECR-family proxy.",
    )
    target_sc.add_argument(
        "--iswap-rx",
        action="store_true",
        dest="iswap_rx",
        help="transpile into the proxy basis {rz, rx, iswap}. iSWAP-family proxy.",
    )
    target_sc.add_argument(
        "--rzz-rx",
        action="store_true",
        dest="rzz_rx",
        help="transpile into the proxy basis {rz, rx, rzz}. Parameterized-ZZ proxy.",
    )
    target_sc.add_argument(
        "--rxx-rx",
        action="store_true",
        dest="rxx_rx",
        help="transpile into the proxy basis {rz, rx, rxx}. Parameterized-XX proxy.",
    )
    target_sc.add_argument(
        "--cx-rx",
        action="store_true",
        dest="cx_rx",
        help="transpile into the proxy basis {rz, rx, cx}. CX-family proxy with continuous 1Q rotations.",
    )
    target_sc.add_argument(
        "--cz-rx",
        action="store_true",
        dest="cz_rx",
        help="transpile into the proxy basis {rz, rx, cz}. CZ-family proxy with continuous 1Q rotations.",
    )
    target_sc.add_argument(
        "--sqrtiswap-phxz",
        action="store_true",
        dest="sqrtiswap_phxz",
        help="transpile into the proxy basis {sqrt_iswap, phxz}. sqrt-iSWAP / XY-family proxy. Requires `cirq`.",
    )
    target_sc.add_argument(
        "--xxphase-rx",
        action="store_true",
        dest="xxphase_rx",
        help="transpile into the proxy basis {rz, rx, xxphase}. Requires `pytket`.",
    )

    target_vendor = parser.add_argument_group("exact vendor targets")
    target_vendor.add_argument(
        "--ibm-eagle",
        action="store_true",
        dest="ibm_eagle",
        help="transpile into the IBM Eagle (ECR-family) basis {ecr, id, rz, sx, x}.",
    )
    target_vendor.add_argument(
        "--ibm-heron",
        action="store_true",
        dest="ibm_heron",
        help="transpile into the IBM Heron basis {cz, id, rz, sx, x}.",
    )
    target_vendor.add_argument(
        "--ibm-heron-frac",
        action="store_true",
        dest="ibm_heron_frac",
        help="transpile into the IBM Heron fractional-gate basis {cz, id, rz, sx, x, rx, rzz}.",
    )
    target_vendor.add_argument(
        "--rigetti",
        action="store_true",
        dest="rigetti",
        help="transpile into the Rigetti native basis {rx, rz, iswap}.",
    )
    target_vendor.add_argument(
        "--iqm",
        action="store_true",
        dest="iqm",
        help="transpile into the IQM native basis {prx, cz}. Requires `pytket`.",
    )
    target_vendor.add_argument(
        "--aqt",
        action="store_true",
        dest="aqt",
        help="transpile into the AQT native basis {r, rxx}. Requires `pytket`.",
    )
    target_vendor.add_argument(
        "--quantinuum-h",
        action="store_true",
        dest="quantinuum_h",
        help="transpile into the Quantinuum H-series basis {rz, phasedx, zzphase}. Requires `pytket`.",
    )
    target_vendor.add_argument(
        "--google-sycamore",
        action="store_true",
        dest="google_sycamore",
        help="transpile into the Google Sycamore target {syc, phxz}. Requires `cirq`.",
    )
    target_vendor.add_argument(
        "--google-sqrtiswap",
        action="store_true",
        dest="google_sqrtiswap",
        help="transpile into the Google sqrt-iSWAP target {sqrt_iswap, phxz}. Requires `cirq`.",
    )
    target_vendor.add_argument(
        "--quera-gemini",
        action="store_true",
        dest="quera_gemini",
        help="transpile into the QuEra Gemini native basis {phxz, cz}. Requires `cirq`.",
    )
    target_vendor.add_argument(
        "--ionq-aria",
        action="store_true",
        dest="ionq_aria",
        help="transpile into the IonQ Aria native basis {gpi, gpi2, ms}. Requires `cirq` and `cirq-ionq`.",
    )
    target_vendor.add_argument(
        "--ionq-forte",
        action="store_true",
        dest="ionq_forte",
        help="transpile into the IonQ Forte native basis {gpi, gpi2, zz}. Requires `cirq` and `cirq-ionq`.",
    )

    target_exec = parser.add_argument_group("execution-ready backend targets")
    target_exec.add_argument(
        "--fez",
        action="store_true",
        help="transpile for FakeFez and use the execution-ready circuit.",
    )

    transpile_group = parser.add_argument_group("transpilation")
    transpile_group.add_argument(
        "--opt",
        type=int,
        default=3,
        choices=[0, 1, 2, 3],
        dest="opt_level",
        help="transpiler optimization level (default: 3).",
    )
    transpile_group.add_argument(
        "--eps",
        type=float,
        help=("maximum approximation error per synthesized RZ rotation, not a whole-program "
              "bound. Requires --clifford-t or --clifford-t-ext. Default: 1e-10; 0 also uses the default."),
    )
    transpile_group.add_argument(
        "--width",
        type=int,
        default=None,
        metavar="N",
        help="maximum qubit width available, including ancillas. The optimizer may use extra qubits up to this limit to reduce gate count or depth.",
    )
    transpile_group.add_argument(
        "--max-loop-variants",
        type=int,
        default=None,
        metavar="N",
        help="maximum quantum block variants generated for bounded loops (default: 256). Requires --clifford-t or --clifford-t-ext.",
    )
    transpile_group.add_argument(
        "--max-inline-statements",
        type=int,
        default=None,
        metavar="N",
        help="maximum statements generated by quantum subroutine inlining (default: 10000).",
    )
    transpile_group.add_argument(
        "--no-cancel-swaps",
        action="store_true",
        dest="no_cancel_swaps",
        help="disable SWAP cancellation pre-pass. By default, SWAPs are commuted to the initialisation and dropped (valid for all-|0⟩ circuits).",
    )

    output_group = parser.add_argument_group("output control")
    output_group.add_argument(
        "--json",
        action="store_true",
        help=("emit JSON: the cost metrics by default, or the outputs selected with `--run` (`clbits`, "
              "`statevector`), `--dump` (`qasm3`), `--dump2` (`qasm2`) and `--show` (`diagram`). When several "
              "are selected, simulation results are nested under `run`; add `--cost` to include the metrics."),
    )
    output_group.add_argument(
        "--show",
        action="store_true",
        help="visualize the selected circuit.",
    )
    output_group.add_argument(
        "--dump",
        action="store_true",
        help="dump the selected circuit as OpenQASM 3.",
    )
    output_group.add_argument(
        "--dump2",
        action="store_true",
        help="dump the selected circuit as OpenQASM 2.",
    )
    output_group.add_argument(
        "--run",
        action="store_true",
        help=("simulate one shot of the selected circuit with qblaze, including classical control flow, "
              "and print the classical bits and final sparse state."),
    )
    output_group.add_argument(
        "--cost",
        action="store_true",
        help=("print operation counts even when not visualizing the circuit. One line per metric: "
              "`name: n` is exact, `E[name]: m  [low..high]` is the expectation for qubits starting in "
              "|0⟩ with conservative bounds, and `name: low..high` or `name: ≥ low` are bounds alone."),
    )
    output_group.add_argument(
        "--no-cost",
        action="store_true",
        help="do not print operation counts, including after `--show`.",
    )
    output_group.add_argument(
        "--fold",
        nargs="?",
        type=int,
        const=None,
        default=-1,
        help=(
            "circuit draw fold width. Default: `-1` (no folding). "
            "Use `--fold` for automatic width detection."
        ),
    )
    # The optional list uses '=' so a bare flag never consumes a following
    # input filename. Leave everything after '--' untouched.
    argv = []
    positional_only = False
    for argument in sys.argv[1:]:
        if argument == '--':
            positional_only = True
        argv.append('--clifford-t-ext=all' if argument == '--clifford-t-ext' and not positional_only else argument)
    args = parser.parse_args(argv)

    _targets = [name for name in (
        "cx_u", "tk2", "clifford_t", "clifford_t_ext", "cx_sx", "ecr_sx", "cz_sx",
        "iswap_rx", "rzz_rx", "rxx_rx", "cx_rx", "cz_rx", "xxphase_rx", "sqrtiswap_phxz", "fez",
        "ibm_eagle", "ibm_heron", "ibm_heron_frac", "rigetti",
        "iqm", "aqt", "quantinuum_h", "google_sycamore", "google_sqrtiswap", "quera_gemini",
        "ionq_aria", "ionq_forte",
    ) if getattr(args, name)]
    if len(_targets) > 1:
        parser.error(f"at most one target may be specified, got: {', '.join('--' + t.replace('_', '-') for t in _targets)}")
    args.clifford_t = args.clifford_t or args.clifford_t_ext is not None

    if args.eps is not None and not args.clifford_t:
        parser.error("--eps requires --clifford-t or --clifford-t-ext")
    try:
        validate_epsilon(args.eps)
    except ValueError as exc:
        parser.error(str(exc))
    if args.width is not None and args.width < 1:
        parser.error("--width must be at least 1")
    if args.max_loop_variants is not None:
        if not args.clifford_t:
            parser.error("--max-loop-variants requires --clifford-t or --clifford-t-ext")
        if args.max_loop_variants < 1:
            parser.error("--max-loop-variants must be positive")
    if args.max_inline_statements is not None:
        if args.max_inline_statements < 1:
            parser.error("--max-inline-statements must be positive")
    if args.width is not None and args.fez:
        parser.error("--width cannot be used with --fez")

    # Collect (filename_or_None, qasm_code) pairs.
    if args.qasm_files:
        inputs = []
        for path in args.qasm_files:
            with open(path, "r", encoding="utf-8") as f:
                inputs.append((path, f.read()))
    else:
        inputs = [(None, sys.stdin.read())]

    multiple = len(inputs) > 1

    basis_kwargs = dict(clifford_t=args.clifford_t, cx_u=args.cx_u, tk2=args.tk2, cx_sx=args.cx_sx, ecr_sx=args.ecr_sx, cz_sx=args.cz_sx, iswap_rx=args.iswap_rx, rzz_rx=args.rzz_rx, rxx_rx=args.rxx_rx, cx_rx=args.cx_rx, cz_rx=args.cz_rx, xxphase_rx=args.xxphase_rx, quantinuum_h=args.quantinuum_h, aqt=args.aqt, ionq_aria=args.ionq_aria, ionq_forte=args.ionq_forte, syc_phxz=args.google_sycamore, sqrtiswap_phxz=args.sqrtiswap_phxz or args.google_sqrtiswap, quera_gemini=args.quera_gemini, fez=args.fez, ibm_eagle=args.ibm_eagle, ibm_heron=args.ibm_heron, ibm_heron_frac=args.ibm_heron_frac, rigetti=args.rigetti, iqm=args.iqm)

    json_results = [] if args.json and multiple else None

    # With multiple files, default to --cost rather than --show.
    explicitly_selected_output = args.show or args.dump or args.dump2 or args.run or args.cost or args.json
    default_show = not explicitly_selected_output and not multiple
    # Outputs that need a Qiskit circuit rather than program text or costs.
    circuit_wanted = args.show or args.dump2 or args.run or default_show

    def emit(file_idx, filename, selected, *, costs, qasm3=None, unavailable=None, native_names=False):
        """Write every requested output for one input.

        `selected` is None when the program has no Qiskit circuit; `unavailable`
        then says why, `qasm3` is its program text and `costs` still works.
        """
        source = filename or "stdin"
        do_show = args.show or default_show
        default_cost = do_show or (multiple and not explicitly_selected_output)
        do_cost = (args.cost or (default_cost and (args.show or not args.run))) and not args.no_cost and not args.json
        if selected is None:
            blocked = [name for name, requested in (
                ("--show", args.show), ("--dump", args.dump and qasm3 is None),
                ("--dump2", args.dump2), ("--run", args.run)) if requested]
            if blocked:
                raise SystemExit(f"{source}: {', '.join(blocked)} unavailable: {unavailable}")
            do_show = False

        # Compute everything first: a failing output then leaves stdout empty.
        diagram = dump3 = dump2 = run = None
        if do_show:
            diagram = str(selected.draw(fold=args.fold)).replace("|0>", "|0⟩")
            if native_names:
                for name in ("Phxz", "Syc", "Sqrt_iswap", "Gpi2", "Gpi", "Ms", "Zz", "Phasedx", "Zzphase", "Zzmax", "Xxphase", "Prx", "Rxx", "R(", "Tk2", "U3"):
                    diagram = diagram.replace(name, name.lower())
        if args.dump:
            if qasm3 is not None:
                dump3 = qasm3.rstrip("\n")
            elif args.clifford_t_ext is not None:
                from qasmviz_clifford_qasm import dumps_clifford_t
                dump3 = dumps_clifford_t(selected)
            else:
                from qasmviz_clifford_qasm import dumps_with_phases
                dump3 = dumps_with_phases(selected)
        if args.dump2:
            from qiskit.qasm2 import QASM2ExportError
            try:
                dump2 = dumps_qasm2(selected)
            except QASM2ExportError as exc:
                raise SystemExit(f"{source}: --dump2 unavailable: {exc.message}.") from exc
        if args.run:
            run = run_circuit_and_capture(selected)

        if args.json:
            # Costs are the default content; other outputs are added under their own keys.
            result = {}
            if args.cost or not (args.show or args.dump or args.dump2 or args.run):
                result.update(costs())
            if diagram is not None:
                result["diagram"] = diagram
            if dump3 is not None:
                result["qasm3"] = dump3
            if dump2 is not None:
                result["qasm2"] = dump2
            if run is not None:
                clbits, values = run
                state = {
                    "clbits": format_clbits(clbits) or None,
                    "statevector": [
                        {"basis": basis, "re": val.real, "im": val.imag}
                        for basis, val in values
                    ],
                }
                if result:
                    result["run"] = state
                else:
                    result = state
            if multiple:
                result["file"] = filename
                json_results.append(result)
            else:
                import json
                print(json.dumps(result, indent=2))
            return

        need_blank = False

        def section():
            nonlocal need_blank
            if need_blank:
                print()
            need_blank = True

        if multiple:
            if file_idx > 0:
                print()
            print(f"### {filename}")
            need_blank = True
        for text in (diagram, dump3, dump2):
            if text is not None:
                section()
                print(text)
        if do_cost:
            section()
            print_cost_data(costs())
        if run is not None:
            section()
            clbits, values = run
            clbit_str = format_clbits(clbits)
            if clbit_str:
                print(f"classical bits: {clbit_str}")
            if values:
                max_abs = max(abs(v) for _, v in values)
                print_pretty_state(values, max_abs=max_abs)
            else:
                print("0")

    for file_idx, (filename, qasm3_code) in enumerate(inputs):
        if not qasm3_code.strip():
            source = filename or "stdin"
            raise SystemExit(f"No OpenQASM code in {source}.")

        if args.clifford_t and not qasm3_code.lstrip().startswith("OPENQASM 2"):
            import openqasm3
            from openqasm3.parser import QASM3ParsingError
            from qasmviz_qasm3 import (
                DEFAULT_MAX_LOOP_VARIANTS, DEFAULT_MAX_INLINE_STATEMENTS, SourceCompilationError,
                compile_clifford_t_source_with_ast, needs_source_compilation,
            )

            source = filename or "stdin"
            try:
                program = openqasm3.parse(qasm3_code)
            except QASM3ParsingError as exc:
                raise SystemExit(f"{source}: invalid OpenQASM 3: {exc}") from exc
            if needs_source_compilation(program):
                try:
                    compiled, compiled_program = compile_clifford_t_source_with_ast(
                        qasm3_code, program=program,
                        optimization_level=args.opt_level, epsilon=args.eps, width=args.width,
                        basis_gates=args.clifford_t_ext,
                        max_loop_variants=(args.max_loop_variants if args.max_loop_variants is not None
                                           else DEFAULT_MAX_LOOP_VARIANTS),
                        max_inline_statements=(args.max_inline_statements if args.max_inline_statements is not None
                                               else DEFAULT_MAX_INLINE_STATEMENTS),
                    )
                except SourceCompilationError as exc:
                    raise SystemExit(f"{source}:{exc}") from exc
                from qasmviz_dynamic_costs import collect_dynamic_costs
                from qasmviz_import import flattened
                selected = unavailable = None
                if circuit_wanted:
                    # The compiled text is the result. Re-importing it gives Qiskit a circuit
                    # to draw, export and simulate, like any other dynamic circuit.
                    from qiskit.exceptions import QiskitError
                    from qiskit_qasm3_import.exceptions import ConversionError
                    from qasmviz_import import import_qasm3
                    try:
                        selected = import_qasm3(compiled)
                    except (ConversionError, QiskitError) as exc:
                        unavailable = f"Qiskit cannot import the compiled program ({exc})."
                emit(file_idx, filename, selected, qasm3=compiled, unavailable=unavailable,
                     costs=lambda: collect_dynamic_costs(flattened(compiled_program)))
                continue

        if qasm3_code.lstrip().startswith("OPENQASM 2"):
            from qiskit import qasm2 as _qasm2_mod
            qc = _qasm2_mod.loads(qasm3_code)
        else:
            import openqasm3
            from openqasm3 import ast as qasm3_ast
            from qiskit_qasm3_import.exceptions import ConversionError
            from qasmviz_import import import_qasm3
            from qasmviz_indices import prepare_import_indices

            source = filename or "stdin"
            if not args.clifford_t:
                program = openqasm3.parse(qasm3_code)
            if any(isinstance(statement, qasm3_ast.SubroutineDefinition) for statement in program.statements):
                # Subroutines are expanded for every path, not only for Clifford+T.
                from qasmviz_inline import DEFAULT_MAX_INLINE_STATEMENTS
                from qasmviz_qasm3 import SourceCompilationError, inline_source
                try:
                    qasm3_code, program = inline_source(
                        qasm3_code, program=program, width=args.width,
                        max_inline_statements=(args.max_inline_statements if args.max_inline_statements is not None
                                               else DEFAULT_MAX_INLINE_STATEMENTS))
                except SourceCompilationError as exc:
                    raise SystemExit(f"{source}:{exc}") from exc
            if ':' in qasm3_code:
                prepare_import_indices(program)
            try:
                qc = import_qasm3(qasm3_code)
            except ConversionError as exc:
                # Costs, and the program text itself, do not need a Qiskit circuit.
                if _targets:
                    raise SystemExit(f"{source}: cannot transpile: Qiskit cannot import this program ({exc}).") from exc
                from qasmviz_source_costs import original_costs
                from qasmviz_import import flattened
                costs = original_costs(flattened(program))
                if costs is None:
                    raise SystemExit(f"{source}: Qiskit cannot import this program ({exc}).") from exc
                if args.width is not None and costs['width'] > args.width:
                    raise SystemExit(f"{source}: circuit has {costs['width']} qubits, "
                                     f"which exceeds --width {args.width}.")
                emit(file_idx, filename, None, qasm3=qasm3_code, costs=lambda: costs,
                     unavailable=f"Qiskit cannot import this program ({exc}).")
                continue

        qc = normalize_controlled_phases(qc)
        if not args.no_cancel_swaps:
            qc = cancel_swaps(qc)

        if args.width is not None:
            if qc.num_qubits > args.width:
                source = filename or "stdin"
                raise SystemExit(
                    f"{source}: circuit has {qc.num_qubits} qubits, which exceeds --width {args.width}."
                )
            num_ancillas = args.width - qc.num_qubits
        else:
            num_ancillas = 0

        if num_ancillas > 0:
            from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
            hls_config = HLSConfig(mcx=[("default", {"num_clean_ancillas": num_ancillas})])
        else:
            hls_config = None

        _cirq_qasm2 = None
        _pytket_qasm2 = None
        _compiled_cirq = None
        basis = None
        physical_target = None

        if args.fez:
            from qiskit_ibm_runtime.fake_provider import FakeFez

            backend = FakeFez()
            physical_target = backend.target
            pm = generate_preset_pass_manager(
                optimization_level=args.opt_level,
                backend=backend,
                seed_transpiler=777,
            )
            selected = pm.run(qc)
        elif args.tk2:
            _tk_circuit, selected, _pytket_qasm2 = _compile_pytket_tk2(qc)
        elif args.clifford_t:
            basis = args.clifford_t_ext or CLIFFORD_T_BASIS
            pm = clifford_t_pass_manager(
                optimization_level=args.opt_level,
                epsilon=args.eps,
                hls_config=hls_config,
                basis_gates=args.clifford_t_ext,
            )
            selected = pm.run(qc)
        elif args.cx_u or args.cx_sx or args.ecr_sx or args.cz_sx or args.iswap_rx or args.rzz_rx or args.rxx_rx or args.cx_rx or args.cz_rx:
            basis = (
                CX_U_BASIS if args.cx_u else
                CX_SX_BASIS if args.cx_sx else
                ECR_SX_BASIS if args.ecr_sx else
                CZ_SX_BASIS if args.cz_sx else
                ISWAP_RX_BASIS if args.iswap_rx else
                RZZ_RX_BASIS if args.rzz_rx else
                RXX_RX_BASIS if args.rxx_rx else
                CX_RX_BASIS if args.cx_rx else
                CZ_RX_BASIS
            )
            pm = generate_preset_pass_manager(
                optimization_level=args.opt_level,
                basis_gates=basis,
                seed_transpiler=777,
                **({"hls_config": hls_config} if hls_config is not None else {}),
            )
            selected = pm.run(qc)
        elif args.xxphase_rx:
            try:
                from pytket.passes import AutoRebase
                from pytket import OpType
            except ImportError:
                raise SystemExit("--xy-rx requires pytket: pip install pytket")
            rebase = AutoRebase({OpType.XXPhase, OpType.Rx, OpType.Rz})
            _tk_circuit, selected, _pytket_qasm2 = _compile_pytket(
                qc, rebase_pass=rebase, gateset_name="xy-rx"
            )
        elif args.quantinuum_h:
            try:
                from pytket.passes import AutoRebase
                from pytket import OpType
            except ImportError:
                raise SystemExit("--quantinuum-h requires pytket: pip install pytket")
            rebase = AutoRebase({OpType.PhasedX, OpType.ZZPhase, OpType.Rz})
            _tk_circuit, selected, _pytket_qasm2 = _compile_pytket(
                qc, rebase_pass=rebase, gateset_name="quantinuum-h"
            )
        elif args.iqm:
            try:
                from pytket.passes import AutoRebase
                from pytket import OpType
            except ImportError:
                raise SystemExit("--iqm requires pytket: pip install pytket")
            rebase = AutoRebase({OpType.PhasedX, OpType.CZ, OpType.Rz})
            _tk_circuit, selected, _pytket_qasm2 = _compile_pytket(
                qc, rebase_pass=rebase, gateset_name="iqm",
                phasedx_gate_name="prx",
            )
        elif args.aqt:
            try:
                from pytket.passes import AutoRebase
                from pytket import OpType
            except ImportError:
                raise SystemExit("--aqt requires pytket: pip install pytket")
            rebase = AutoRebase({OpType.PhasedX, OpType.XXPhase, OpType.Rz})
            _tk_circuit, selected, _pytket_qasm2 = _compile_pytket(
                qc, rebase_pass=rebase, gateset_name="aqt",
                phasedx_gate_name="r",
                xxphase_gate_name="rxx",
            )
        elif args.sqrtiswap_phxz or args.google_sycamore or args.google_sqrtiswap or args.quera_gemini:
            gateset_name = "syc" if args.google_sycamore else "cz" if args.quera_gemini else "sqrtiswap"
            _compiled_cirq, selected, _cirq_qasm2 = _compile_cirq(qc, gateset_name=gateset_name)
        elif args.ibm_eagle or args.ibm_heron or args.ibm_heron_frac or args.rigetti:
            basis = (
                IBM_EAGLE_BASIS if args.ibm_eagle else
                IBM_HERON_BASIS if args.ibm_heron else
                IBM_HERON_FRAC_BASIS if args.ibm_heron_frac else
                RIGETTI_BASIS
            )
            pm = generate_preset_pass_manager(
                optimization_level=args.opt_level,
                basis_gates=basis,
                seed_transpiler=777,
                **({"hls_config": hls_config} if hls_config is not None else {}),
            )
            selected = pm.run(qc)
        elif args.ionq_aria or args.ionq_forte:
            gateset_name = "aria" if args.ionq_aria else "forte"
            _compiled_cirq, selected, _cirq_qasm2 = _compile_ionq(qc, gateset_name=gateset_name)
        else:
            selected = qc

        selected = restore_layout(selected, basis_gates=basis, target=physical_target,
                                  initially_zero=True)

        emit(file_idx, filename, selected, costs=lambda: collect_costs(selected, **basis_kwargs),
             native_names=_cirq_qasm2 is not None or _pytket_qasm2 is not None)

    if json_results is not None:
        import json
        print(json.dumps(json_results, indent=2))


if __name__ == "__main__":
    main()
