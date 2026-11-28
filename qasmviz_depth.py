"""Logical layer counts for dynamic circuits, with bounded proof work."""

from qasmviz_expected import Budget, NotEasy, Path, t_layer_weight
from qasmviz_constants import ConstantEvaluationError


def fixed_t_depth(bound, prefix):
    """Zero-weight operations can propagate a layer, but never raise its maximum."""
    total = bound['upper']
    if total is None or total != bound['lower']:
        return None
    if total == 0:
        return 0
    layers, peak, count = {}, 0, 0
    try:
        for operands, schedule in prefix:
            steps = schedule if isinstance(schedule, tuple) else ((operands, schedule),)
            for wires, weight in steps:
                if weight is None:
                    return None
                layer = max((layers.get(wire, 0) for wire in wires), default=0) + weight
                for wire in wires:
                    layers[wire] = layer
                peak = max(peak, layer)
                count += weight
                if count == total:
                    return peak
    except (NotEasy, ConstantEvaluationError):
        pass
    return None


def circuit_prefix(circuit, t_cost):
    from qiskit.circuit import Barrier, Gate
    from qasmviz_expected_circuit import circuit_t_weight
    for instruction in circuit.data:
        op = instruction.operation
        if isinstance(op, Barrier):
            yield instruction.qubits, 0
        elif isinstance(op, Gate):
            yield instruction.qubits, circuit_t_weight(op, instruction.qubits, t_cost(op))
        else:
            return


def source_prefix(program, width, gate_models=None):
    from openqasm3 import ast
    from qasmviz_expected_qasm import Executor
    budget = Budget()
    if width > budget.limits.qubits:
        return
    budget.input(len(program.statements) + width)
    models = gate_models or {}
    executor, env = Executor(program, budget), Path(track=False)
    for statement in program.statements:
        budget.spend()
        if isinstance(statement, (ast.QubitDeclaration, ast.AliasStatement, ast.ConstantDeclaration)):
            executor.statement(statement, env, 0)
        elif isinstance(statement, (ast.Include, ast.QuantumGateDefinition)):
            continue
        elif isinstance(statement, ast.ClassicalDeclaration) and statement.init_expression is None:
            executor.statement(statement, env, 0)
        elif isinstance(statement, ast.QuantumBarrier):
            if statement.qubits:
                wires = tuple(q for operand in statement.qubits for q in executor.wires(operand, env))
            else:
                wires = range(executor.qubits)
            budget.spend(len(wires))
            yield wires, 0
        elif isinstance(statement, ast.QuantumPhase) and not statement.modifiers and not statement.qubits:
            continue
        elif isinstance(statement, ast.QuantumGate) or id(statement) in models:
            model = models.get(id(statement))
            if model is None and (statement.modifiers or statement.arguments):
                return
            weight = int(statement.name.name in ('t', 'tdg')) if model is None else model.t_cost
            for wires in executor.gate_wires(statement, env):
                budget.spend(len(wires))
                yield wires, t_layer_weight(model.name if model else statement.name.name, wires, weight)
        else:
            return


def advance(clock, layers, metric, budget, latest=max, zero=0):
    """Update only the quantum wires involved in these instructions."""
    for wires, weight, t_weight in layers:
        budget.spend(1 + len(wires))
        if metric == 't-depth' and isinstance(t_weight, tuple):
            advance(clock, ((q, 0, t) for q, t in t_weight), metric, budget, latest, zero)
            continue
        if metric == '2q-depth':
            cost = int(weight != 0 and len(wires) == 2)
        else:
            cost = weight if metric == 'depth' else t_weight
        if cost is None:
            raise NotEasy('unknown gate layer cost')
        finish = latest([clock.get(q, zero) for q in wires] or [zero]) + cost
        for q in wires:
            clock[q] = finish


def branch_clocks(clock, ready, branches, metric, budget, latest=max, zero=0):
    # A later use of a conditionally modified wire must wait for the guard,
    # even if the selected arm leaves it alone. Disjoint wires remain free.
    wires = {q for arm in branches for operands, _, _ in arm.layers for q in operands}
    budget.spend(len(wires))
    entry = {q: latest((clock.get(q, zero), ready)) for q in wires}
    arms = [entry.copy(), entry]
    for arm, block in zip(arms, branches):
        advance(arm, block.layers, metric, budget, latest, zero)
    return arms


# Stored values are ready at their last write. A write also waits for earlier
# copies that read the same address while waiting for their own destination.
_LAST_READ = object()


def address(item):
    return item.key if item.address is None else item.address


def copy_layer(bits, item, latest=max, zero=0):
    finish = latest((bits.get(item.source, zero), bits.get(item.target, zero),
                     bits.get((_LAST_READ, item.target), zero)))
    bits[item.target] = finish
    read = (_LAST_READ, item.source)
    bits[read] = latest((bits.get(read, zero), finish))


def measure_layer(clock, bits, item, metric, latest=max, zero=0):
    dest = address(item)
    finish = latest((clock.get(item.wire, zero), bits.get(dest, zero),
                     bits.get((_LAST_READ, dest), zero))) + int(metric == 'depth')
    clock[item.wire] = finish
    if dest is not None:
        bits[dest] = finish


def depth_bounds(items, metric, budget):
    from qasmviz_expected_stream import BitCopy, Choice, Sample
    limits = []
    for extreme in (min, max):
        clock, bits = {}, {}
        for item in items:
            budget.spend()
            if isinstance(item, Sample):
                measure_layer(clock, bits, item, metric)
            elif isinstance(item, BitCopy):
                copy_layer(bits, item)
            elif isinstance(item, Choice):
                left, right = branch_clocks(clock, bits.get(address(item), 0), item.branches, metric, budget)
                for q in left:
                    clock[q] = extreme(left[q], right[q])
            else:
                advance(clock, item.layers, metric, budget)
        limits.append(max(clock.values(), default=0))
    return {'lower': limits[0], 'upper': limits[1]}


def add_depth_bounds(result, build_stream, marginals=None):
    from qasmviz_expected_stream import UnsupportedStream
    budget = Budget()
    if result['2q-count']['upper'] == 0:
        result['2q-depth'] = 0
    if result['width'] > budget.limits.qubits or result.get('clbits', 0) > budget.limits.integer_bits:
        return result
    try:
        items = build_stream(budget)
    except (NotEasy, UnsupportedStream, ConstantEvaluationError):
        return result
    bounds = {}
    for metric in ('depth', 't-depth', '2q-depth'):
        if result[metric] is not None:
            bounds[metric] = {'lower': result[metric], 'upper': result[metric]}
            continue
        try:
            interval = depth_bounds(items, metric, budget)
        except NotEasy:
            continue
        bounds[metric] = interval
        if interval['lower'] == interval['upper']:
            result[metric] = interval['lower']
    if bounds:
        result['depth-bounds'] = bounds
    variable = [name for name, interval in bounds.items() if interval['lower'] != interval['upper']]
    if variable:
        from qasmviz_depth_mean import expected_depth, small_path_means
        from qasmviz_expected_stream import execute, live_readouts, plan
        if marginals is None:
            marginals = {}
        try:
            if not marginals or any(sample not in marginals for _, sample in live_readouts(items, budget)):
                execute(plan(items, budget), budget, marginals, partial=True, need_marginals=True)
        except (UnsupportedStream, NotEasy):
            pass  # A later proof can still be independent of a missing marginal.
        means = {}
        for name in variable:
            try:
                mean = expected_depth(items, name, marginals, budget)
            except NotEasy:
                continue
            if mean is not None:
                means[name] = mean
        missing = [name for name in variable if name not in means]
        if missing:
            try:
                means.update(small_path_means(items, missing, budget))
            except NotEasy:
                pass
        if means:
            result['expected-depths'] = {'initial-state': 'zero'}
            for name, mean in means.items():
                result['expected-depths'][name] = {
                    'numerator': mean.numerator, 'denominator': mean.denominator}
    return result


def circuit_depth_stream(circuit, t_cost, budget):
    from qasmviz_expected_circuit import Executor
    executor = Executor(circuit, t_cost, budget)
    return executor.stream(*executor.prepare(), timing=True)


def source_depth_stream(program, budget, gate_models=None):
    from qasmviz_expected_qasm import Executor
    executor = Executor(program, budget, gate_models)
    executor.preflight()
    return executor.stream(timing=True)


def serial_source(program, models):
    from openqasm3 import ast
    from qasmviz_loops import nodes
    supported = (ast.Include, ast.QubitDeclaration, ast.AliasStatement, ast.ConstantDeclaration,
                 ast.ClassicalDeclaration, ast.IODeclaration, ast.ClassicalAssignment, ast.BranchingStatement,
                 ast.SwitchStatement, ast.CompoundStatement, ast.ForInLoop, ast.WhileLoop,
                 ast.BreakStatement, ast.ContinueStatement, ast.EndStatement, ast.QuantumGateDefinition,
                 ast.QuantumGate, ast.QuantumPhase, ast.QuantumMeasurementStatement, ast.QuantumReset,
                 ast.QuantumBarrier)
    for node in nodes(program):
        if isinstance(node, ast.Statement) and (not isinstance(node, supported) or node.annotations):
            return False
        if isinstance(node, ast.FunctionCall) or getattr(node, 'duration', None) is not None:
            return False
        if isinstance(node, ast.QuantumPhase) and (node.qubits or node.modifiers) and id(node) not in models:
            return False
    return True


class SerialMetrics:
    """A shared physical wire serializes all positive layers for a metric."""
    def __init__(self):
        self.witnesses = dict.fromkeys(('depth', 't-depth', '2q-depth'))

    def touch(self, metric, wires):
        if metric not in self.witnesses:
            return
        old = self.witnesses[metric]
        common = set(wires) if old is None else old.intersection(wires)
        if common:
            self.witnesses[metric] = common
        else:
            del self.witnesses[metric]

    def gate(self, wires, t_cost):
        self.touch('depth', wires)
        if len(wires) == 2:
            self.touch('2q-depth', wires)
        if t_cost is None or (t_cost > 1 and len(wires) > 1):
            # A decomposition may run T gates on different physical wires.
            self.witnesses.pop('t-depth', None)
        elif t_cost:
            self.touch('t-depth', wires)


def serial_circuit(circuit, t_cost):
    from qiskit.circuit import (Barrier, BreakLoopOp, ContinueLoopOp, ForLoopOp, Gate, IfElseOp,
                                Measure, Reset, Store, SwitchCaseOp, WhileLoopOp)
    from qiskit.circuit.library import GlobalPhaseGate
    serial = SerialMetrics()
    pending = [(circuit, None)]
    while pending:
        block, mapping = pending.pop()
        for instruction in block.data:
            op = instruction.operation
            wires = instruction.qubits if mapping is None else tuple(mapping[q] for q in instruction.qubits)
            if isinstance(op, (ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp)):
                pending.extend((body, dict(zip(body.qubits, wires))) for body in op.blocks)
            elif op.base_class in (Reset, Measure):
                for wire in wires:
                    serial.touch('depth', (wire,))
            elif isinstance(op, Gate) and wires:
                serial.gate(wires, t_cost(op) if 't-depth' in serial.witnesses else None)
            elif op.base_class not in (Barrier, BreakLoopOp, ContinueLoopOp, Store, GlobalPhaseGate):
                return ()
            if not serial.witnesses:
                return ()
    return serial.witnesses.keys()


def add_serial_depth(result, serial):
    """When all positive layers are serialized, add their counts pathwise."""
    from fractions import Fraction
    observed = result['expected-counts']
    for metric, counts in (('depth', ('gate-count', 'measurements', 'resets')),
                           ('t-depth', ('t-count',)), ('2q-depth', ('2q-count',))):
        if metric not in serial:
            continue
        bounds = result.setdefault('depth-bounds', {})
        lower = sum(result[key]['lower'] for key in counts)
        highs = [result[key]['upper'] for key in counts]
        upper = None if None in highs else sum(highs)
        if metric in bounds:
            lower = max(lower, bounds[metric]['lower'])
            finite = [v for v in (upper, bounds[metric]['upper']) if v is not None]
            upper = min(finite) if finite else None
        bounds[metric] = {'lower': lower, 'upper': upper}
        if lower == upper:
            result[metric] = lower
            if 'expected-depths' in result:
                means = result['expected-depths']
                means.pop(metric, None)
                if len(means) == 1:
                    del result['expected-depths']
        elif all(observed.get(key) is not None for key in counts):
            mean = sum((Fraction(**observed[key]) for key in counts), Fraction(0))
            means = result.setdefault('expected-depths', {'initial-state': 'zero'})
            means[metric] = {'numerator': mean.numerator, 'denominator': mean.denominator}
    return result
