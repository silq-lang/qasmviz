"""Conservative execution counts for compiled OpenQASM control flow.

Each exit kind carries independent lower/upper bounds. Classical state and
branch correlations are not inferred. Unknown iteration bounds have a null
upper bound; depth is not estimated. A separate bounded pass adds exact
expectations where it can prove measurement probabilities and classical flow.
"""

from dataclasses import dataclass, field

from openqasm3 import ast

from qasmviz_constants import ConstantEvaluationError, ConstantEvaluator
from qasmviz_loops import iterations, nodes, while_induction, writes_name


@dataclass(frozen=True)
class Bound:
    lower: int = 0
    upper: int | None = 0

    def add(self, other):
        return Bound(self.lower + other.lower,
                     None if self.upper is None or other.upper is None else self.upper + other.upper)

    def join(self, other):
        return Bound(min(self.lower, other.lower),
                     None if self.upper is None or other.upper is None else max(self.upper, other.upper))

    def scale(self, count):
        if count == 0:
            return Bound()
        return Bound(self.lower * count, None if self.upper is None else self.upper * count)

    def json(self):
        return {'lower': self.lower, 'upper': self.upper}


def combine(left, right, operation):
    return {key: operation(left.get(key, Bound()), right.get(key, Bound()))
            for key in left.keys() | right.keys()}


def add(left, right):
    return combine(left, right, Bound.add)


def join(left, right):
    return combine(left, right, Bound.join)


def merge(flow, exit_kind, cost):
    flow[exit_kind] = join(flow[exit_kind], cost) if exit_kind in flow else cost


def total(flow):
    result = None
    for cost in flow.values():
        result = cost if result is None else join(result, cost)
    return result or {}


@dataclass
class Scope:
    constants: dict = field(default_factory=dict)
    names: set = field(default_factory=set)
    sizes: dict = field(default_factory=dict)

    def child(self):
        return Scope(dict(self.constants), set(self.names), dict(self.sizes))

    def evaluator(self):
        return ConstantEvaluator(self.constants, self.names)

    def mask(self, name):
        self.constants.pop(name, None)
        self.sizes.pop(name, None)
        self.names.add(name)


class Analyzer:
    def __init__(self, gate_models=None):
        self.gate_models = gate_models or {}
        self.known_t_gates, self.unknown_t_gates = set(), set()
        self.width = 0
        # Counts for large loops use interval multiplication instead of
        # enumerating an arbitrarily large number of classical executions.
        self.remaining_iterations = 1024

    @staticmethod
    def truth(expression, scope):
        try:
            return bool(scope.evaluator().evaluate(expression).value)
        except ConstantEvaluationError:
            return None

    def operand_size(self, node, scope):
        if isinstance(node, ast.Identifier):
            return scope.sizes.get(node.name, Bound(0, None))
        if isinstance(node, ast.Concatenation):
            return self.operand_size(node.lhs, scope).add(self.operand_size(node.rhs, scope))
        if isinstance(node, ast.IndexedIdentifier):
            base = self.operand_size(node.name, scope)
            index = node.indices[0]
        elif isinstance(node, ast.IndexExpression):
            base = self.operand_size(node.collection, scope)
            index = node.index
        else:
            return Bound(0, None)
        if isinstance(index, list):
            if len(index) != 1:
                return Bound(0, None)
            index = index[0]
        if isinstance(index, ast.DiscreteSet):
            return Bound(len(index.values), len(index.values))
        if not isinstance(index, ast.RangeDefinition):
            return Bound(1, 1)
        try:
            evaluator = scope.evaluator()
            step = evaluator.integer(index.step) if index.step is not None else 1
            if step == 0 or base.upper is None or base.lower != base.upper:
                return Bound(0, None)
            size = base.lower
            start = evaluator.integer(index.start) if index.start is not None else (0 if step > 0 else size - 1)
            end = evaluator.integer(index.end) if index.end is not None else (size - 1 if step > 0 else 0)
            start = start + size if start < 0 else start
            end = end + size if end < 0 else end
            count = 0 if (end - start) * step < 0 else abs(end - start) // abs(step) + 1
            return Bound(count, count)
        except ConstantEvaluationError:
            return Bound(0, None)

    def block(self, statements, scope):
        flow = {'normal': {}}
        for i, statement in enumerate(statements):
            prefix = flow.pop('normal', None)
            if prefix is None:
                break
            body = None
            if i and isinstance(statement, ast.WhileLoop):
                body = self.initialized_while(statement, statements[i - 1], scope)
            if body is None:
                body = self.statement(statement, scope)
            for exit_kind, cost in body.items():
                merge(flow, exit_kind, add(prefix, cost))
        return flow

    def initialized_while(self, loop, initializer, scope):
        if not isinstance(initializer, ast.ClassicalDeclaration) or initializer.init_expression is None:
            return None
        induction = while_induction(loop)
        if induction is None or induction.name != initializer.identifier.name:
            return None
        evaluator = scope.evaluator()
        try:
            start = evaluator.cast(initializer.type, evaluator.evaluate(initializer.init_expression))
            count = induction.count(loop, start, evaluator)
        except ConstantEvaluationError:
            return None
        return self.repeat(self.block(loop.block, scope.child()), count)

    def statement(self, statement, scope):
        cost = {}
        model = self.gate_models.get(id(statement))
        if isinstance(statement, ast.QuantumGate) or model is not None:
            name = statement.name.name if model is None else model.name
            sizes = [self.operand_size(operand, scope) for operand in statement.qubits]
            if any(size.upper == 0 for size in sizes):
                copies = Bound()
            else:
                low = 0 if any(size.lower == 0 for size in sizes) else max((s.lower for s in sizes), default=1)
                high = None if any(s.upper is None for s in sizes) else max((s.upper for s in sizes), default=1)
                copies = Bound(low, high)
            cost = {'gate-count': copies, 'gate:' + name: copies}
            weight = int(name in ('t', 'tdg')) if model is None else model.t_cost
            (self.unknown_t_gates if weight is None else self.known_t_gates).add(name)
            if weight is None and copies.upper != 0:
                cost['t-count'] = Bound(0, None)
            elif weight:
                cost['t-count'] = copies.scale(weight)
            if name == 'cx':
                cost['cx-count'] = copies
            if len(sizes) == 2:
                cost['2q-count'] = copies
        elif isinstance(statement, ast.QuantumMeasurementStatement):
            cost['measurements'] = self.operand_size(statement.measure.qubit, scope)
        elif isinstance(statement, ast.QuantumReset):
            cost['resets'] = self.operand_size(statement.qubits, scope)
        elif isinstance(statement, ast.QubitDeclaration):
            size = scope.evaluator().integer(statement.size) if statement.size is not None else 1
            scope.sizes[statement.qubit.name] = Bound(size, size)
            self.width += size
        elif isinstance(statement, ast.ConstantDeclaration):
            evaluator = scope.evaluator()
            try:
                value = evaluator.cast(statement.type, evaluator.evaluate(statement.init_expression))
            except ConstantEvaluationError as exc:
                value = exc
            scope.mask(statement.identifier.name)
            scope.constants[statement.identifier.name] = value
        elif isinstance(statement, (ast.ClassicalDeclaration, ast.IODeclaration)):
            if isinstance(getattr(statement, 'init_expression', None), ast.QuantumMeasurement):
                cost['measurements'] = self.operand_size(statement.init_expression.qubit, scope)
            scope.mask(statement.identifier.name)
        elif isinstance(statement, ast.AliasStatement):
            size = self.operand_size(statement.value, scope)
            scope.mask(statement.target.name)
            scope.sizes[statement.target.name] = size
        elif isinstance(statement, (ast.SubroutineDefinition, ast.ExternDeclaration)):
            scope.mask(statement.name.name)
        elif isinstance(statement, ast.BranchingStatement):
            condition = self.truth(statement.condition, scope)
            flow = {}
            for possible, body in ((condition is not False, statement.if_block),
                                   (condition is not True, statement.else_block)):
                if possible:
                    for exit_kind, result in self.block(body, scope.child()).items():
                        merge(flow, exit_kind, result)
            return self.call_exit(flow, statement.condition)
        elif isinstance(statement, ast.CompoundStatement):
            return self.block(statement.statements, scope.child())
        elif isinstance(statement, ast.SwitchStatement):
            return self.switch(statement, scope)
        elif isinstance(statement, ast.ForInLoop):
            return self.for_loop(statement, scope)
        elif isinstance(statement, ast.WhileLoop):
            condition = self.truth(statement.while_condition, scope)
            if condition is False:
                return {'normal': {}}
            body = self.block(statement.block, scope.child())
            return self.call_exit(self.repeat(body, None, condition is True), statement.while_condition)
        elif isinstance(statement, ast.BreakStatement):
            return {'break': {}}
        elif isinstance(statement, ast.ContinueStatement):
            return {'continue': {}}
        elif isinstance(statement, (ast.EndStatement, ast.ReturnStatement)):
            return {'stop': {}}
        flow = {'normal': cost}
        if isinstance(statement, (ast.ClassicalAssignment, ast.ClassicalDeclaration,
                                  ast.ExpressionStatement, ast.QuantumMeasurementStatement,
                                  ast.QuantumReset, ast.QuantumBarrier, ast.DelayInstruction,
                                  ast.AliasStatement)):
            flow = self.call_exit(flow, statement)
        return flow

    @staticmethod
    def call_exit(flow, expression):
        # A classical call may terminate the program or fail to return.
        # Quantum subroutines have already been inlined by source compilation.
        if any(isinstance(node, ast.FunctionCall) for node in nodes(expression)):
            merge(flow, 'stop', {})
        return flow

    def switch(self, statement, scope):
        try:
            target = scope.evaluator().integer(statement.target)
            selected = None
            for labels, case in statement.cases:
                if target in [scope.evaluator().integer(label) for label in labels]:
                    selected = case
                    break
            selected = selected or statement.default
            flow = self.block(selected.statements, scope.child()) if selected is not None else {'normal': {}}
        except ConstantEvaluationError:
            flow = {}
            cases = [case for _, case in statement.cases] + [statement.default]
            for case in cases:
                for exit_kind, cost in (self.block(case.statements, scope.child()) if case else {'normal': {}}).items():
                    merge(flow, exit_kind, cost)
        return self.call_exit(flow, statement.target)

    def for_loop(self, statement, scope):
        try:
            space = iterations(statement, scope.constants, scope.names)
        except ConstantEvaluationError:
            space = None
        child = scope.child()
        name = statement.identifier.name
        child.mask(name)
        if space is None or space.count > self.remaining_iterations:
            body = self.block(statement.block, child)
            return self.call_exit(self.repeat(body, space.count if space is not None else None),
                                  statement.set_declaration)
        self.remaining_iterations -= space.count
        flow, pending = {}, {}
        mutable = writes_name(statement.block, name)
        for index in range(space.count):
            if pending is None:
                break
            iteration = child.child()
            if not mutable:
                iteration.constants[name] = space.at(index)
            next_pending = None
            for exit_kind, cost in self.block(statement.block, iteration).items():
                cost = add(pending, cost)
                if exit_kind in ('normal', 'continue'):
                    next_pending = cost if next_pending is None else join(next_pending, cost)
                else:
                    merge(flow, 'normal' if exit_kind == 'break' else exit_kind, cost)
            pending = next_pending
        if pending is not None:
            merge(flow, 'normal', pending)
        return self.call_exit(flow, statement.set_declaration)

    @staticmethod
    def repeat(body, count, always=False):
        if count == 0:
            return {'normal': {}}
        repeats = 'normal' in body or 'continue' in body
        if not repeats:
            flow = {}
            for exit_kind, cost in body.items():
                merge(flow, 'normal' if exit_kind == 'break' else exit_kind, cost)
            if count is None and not always:
                merge(flow, 'normal', {})
            return flow
        all_costs = total(body)
        if count is None:
            bounds = {key: Bound(0, 0 if value.upper == 0 else None) for key, value in all_costs.items()}
        else:
            bounds = {key: value.scale(count) for key, value in all_costs.items()}
            if 'break' in body or 'stop' in body:
                bounds = {key: Bound(0, value.upper) for key, value in bounds.items()}
        flow = {}
        if not always or 'break' in body:
            flow['normal'] = bounds
        if count is None or 'stop' in body:
            flow['stop'] = bounds
        return flow


def collect_dynamic_costs(program, *, gate_models=None, serial=None):
    analyzer = Analyzer(gate_models)
    counts = total(analyzer.block(program.statements, Scope()))
    declarations = Analyzer()
    declarations.block([statement for statement in program.statements if isinstance(
        statement, (ast.QubitDeclaration, ast.ConstantDeclaration, ast.ClassicalDeclaration,
                    ast.IODeclaration, ast.SubroutineDefinition, ast.ExternDeclaration)
    )], Scope())
    result = {
        'analysis': 'dynamic', 'bounds': 'conservative', 'width': declarations.width,
        'depth': None, 't-depth': None, '2q-depth': None,
    }
    for key in ('gate-count', 't-count', 'cx-count', '2q-count', 'measurements', 'resets'):
        result[key] = counts.get(key, Bound()).json()
    result['gate-counts'] = {key[5:]: value.json() for key, value in sorted(counts.items())
                           if key.startswith('gate:') and value.upper != 0}
    from qasmviz_depth import add_depth_bounds, add_serial_depth, fixed_t_depth, serial_source, source_depth_stream, source_prefix
    result['t-depth'] = fixed_t_depth(result['t-count'], source_prefix(program, result['width'], gate_models))
    from qasmviz_expected import attach_expected_counts
    from qasmviz_expected_qasm import execute_qasm
    marginals = {}
    attach_expected_counts(result, lambda budget: execute_qasm(program, budget, marginals, gate_models),
                           unknown_t_gates=analyzer.unknown_t_gates - analyzer.known_t_gates)
    add_depth_bounds(result, lambda budget: source_depth_stream(program, budget, gate_models), marginals)
    if serial is None and result['width'] == 1 and serial_source(program, gate_models or {}):
        serial = ('depth', 't-depth', '2q-depth')
    if serial is not None:
        add_serial_depth(result, serial)
    return result


def mixed_number(value):
    whole, remainder = divmod(value['numerator'], value['denominator'])
    return f"{whole} + {remainder}/{value['denominator']}" if remainder else str(whole)


# Entanglers first, then fixed and parameterized one-qubit gates; other names
# follow alphabetically. Shared by the static and the dynamic cost report.
GATE_ORDER = {name: rank for rank, name in enumerate((
    "cx", "ecr", "cz", "iswap", "rzz", "xxphase", "zzphase", "zzmax", "syc", "sqrt_iswap", "sqrt_iswap_inv",
    "swap", "xx", "yy", "zz", "rxx", "ryy",
    "h", "s", "sdg", "t", "tdg", "x", "y", "z", "sx", "sxdg",
    "rx", "ry", "rz", "p", "phxz", "phasedx", "u", "u1", "u2", "u3", "id",
))}


def gate_sort_key(name):
    return GATE_ORDER.get(name, len(GATE_ORDER)), name


def print_rows(rows):
    """Print ``label: value`` lines with the labels right-aligned to one column."""
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        print(f'{label:>{width}}: {value}')


def format_interval(bound):
    low, high = bound['lower'], bound['upper']
    if high is None:
        return f'≥ {low}'
    return str(low) if low == high else f'{low}..{high}'


def _is_exact(bound, mean):
    return (bound is not None and bound['lower'] == bound['upper'] and
            (mean is None or mean['numerator'] == bound['lower'] * mean['denominator']))


def metric_row(name, bound, mean):
    """One metric as (label, value): exact, an expectation with its bounds, or bounds alone."""
    if _is_exact(bound, mean):
        return name, str(bound['lower'])
    if mean is not None:
        return f'E[{name}]', mixed_number(mean) + ('' if bound is None else f'  [{format_interval(bound)}]')
    return name, 'unknown' if bound is None else format_interval(bound)


def cost_rows(costs):
    """Rows of the text report: one line per metric, whatever kind of value is known for it.

    ``name: n`` is exact. ``E[name]: m  [low..high]`` is an exact expectation
    (qubits initially zero) inside conservative bounds. ``name: low..high``
    or ``name: ≥ low`` are conservative bounds without a known expectation.
    Depths count unit gates, measurements and resets with zero classical latency.
    """
    expected = costs.get('expected-counts') or {}
    rows = [('width', str(costs['width']))]
    if costs.get('clbits'):
        rows.append(('clbits', str(costs['clbits'])))

    def count(name, key):
        rows.append(metric_row(name, costs[key], expected.get(key)))

    def depth(name):
        interval = (costs.get('depth-bounds') or {}).get(name)
        if interval is None and costs.get(name) is not None:
            interval = {'lower': costs[name], 'upper': costs[name]}
        rows.append(metric_row(name, interval, (costs.get('expected-depths') or {}).get(name)))

    def shown(key):
        return key in costs and costs[key] != {'lower': 0, 'upper': 0}

    if 'gate-count' in costs:
        label, value = metric_row('gates', costs['gate-count'], expected.get('gate-count'))
        means = expected.get('gate-counts') or {}
        parts = []
        for name, bound in sorted((costs.get('gate-counts') or {}).items(), key=lambda item: gate_sort_key(item[0])):
            mean = means.get(name)
            if _is_exact(bound, mean):
                parts.append(f"{name}={bound['lower']}")
            elif mean is not None:
                # Inside an E[gates] row every entry is an expectation already.
                parts.append((name if label.startswith('E[') else f'E[{name}]') + '=' + mixed_number(mean)
                             + f' [{format_interval(bound)}]')
            else:
                parts.append(f"{name}≥{bound['lower']}" if bound['upper'] is None
                             else f'{name}={format_interval(bound)}')
        rows.append((label, value + (f"  ({', '.join(parts)})" if parts else '')))
    depth('depth')
    for key in ('2q', 't'):
        if shown(key + '-count'):
            count(key + '-count', key + '-count')
            depth(key + '-depth')
    for key in ('measurements', 'resets'):
        if shown(key):
            count(key, key)
    return rows


def print_dynamic_costs(costs):
    rows = cost_rows(costs)
    print_rows(rows)
    reason = (costs.get('expected-counts') or {}).get('reason')
    if reason and any(not label.startswith('E[') and ('..' in value or '≥' in value) for label, value in rows):
        print(f'expectation unavailable: {reason}.')
