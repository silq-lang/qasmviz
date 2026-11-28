"""Cost supported logical source gates when Qiskit cannot import classical code."""

from collections import Counter
from dataclasses import dataclass, replace

from openqasm3 import ast

from qasmviz_constants import ConstantEvaluationError, ConstantEvaluator, Scalar
from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_expected import Budget, Event, NotEasy, Path, canonical_phase
from qasmviz_expected_qasm import Executor, selected
from qasmviz_loops import nodes


_ARITY = dict.fromkeys(('id', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'p', 'rx', 'ry', 'rz'), 1)
_ARITY.update(dict.fromkeys(('cx', 'cy', 'cz', 'swap', 'cp'), 2))
_ARITY['ccx'] = 3
_CLASSICAL = (ast.ClassicalDeclaration, ast.ConstantDeclaration, ast.ClassicalAssignment,
              ast.BranchingStatement, ast.SwitchStatement, ast.ForInLoop, ast.WhileLoop,
              ast.CompoundStatement, ast.BreakStatement, ast.ContinueStatement, ast.EndStatement)


@dataclass(frozen=True)
class OriginalGate:
    name: str
    t_cost: int | None
    events: tuple


def original_gate(statement, evaluator):
    phase = isinstance(statement, ast.QuantumPhase)
    name = 'gphase' if phase else statement.name.name
    arguments = [statement.argument] if phase else statement.arguments
    if getattr(statement, 'duration', None) is not None:
        return None
    open_control = False
    sign = 1
    if statement.modifiers:
        if len(statement.modifiers) != 1:
            return None
        modifier, = statement.modifiers
        if modifier.modifier.name not in ('ctrl', 'negctrl'):
            return None
        if modifier.argument is not None and evaluator.integer(modifier.argument) != 1:
            return None
        open_control = modifier.modifier.name == 'negctrl'
        name = {'gphase': 'p', 'x': 'cx', 'y': 'cy', 'z': 'cz', 'p': 'cp'}.get(name)
        if phase:
            # diag(exp(i*a), 1) and P(-a) differ by a scalar phase only.
            sign = -1 if open_control else 1
            open_control = False
    arity = _ARITY.get(name)
    if arity != len(statement.qubits):
        return None
    wires = tuple(range(arity))
    events = (Event('gate', wires, (name,)),)
    cost = None if name == 'ccx' else int(name in ('t', 'tdg'))
    if name in ('p', 'rx', 'ry', 'rz', 'cp'):
        if len(arguments) != 1:
            return None
        cost = None
        try:
            angle = evaluator.evaluate(arguments[0])
        except ConstantEvaluationError:
            pass
        else:
            if angle.kind not in ('int', 'uint', 'float'):
                return None
            normalized = canonical_phase(name, wires, sign * angle.value)
            if normalized is not None:
                events, cost = normalized
    elif arguments:
        return None
    if open_control:
        flip = (Event('gate', (0,), ('x',)),)
        events = flip + events + flip
        name += '_o0'
    return OriginalGate(name, cost, events)


def original_costs(program):
    # Preserve one logical operation per broadcast element. Give rotations
    # their input angles' cost and action without changing their names.
    if not any(isinstance(s, ast.Include) and s.filename == 'stdgates.inc' for s in program.statements):
        return None
    from qasmviz_qasm3 import needs_source_compilation
    if not needs_source_compilation(program):
        return None
    budget, env = Budget(), Path(track=False)
    executor = Executor(program, budget)
    top_level = {id(stmt) for stmt in program.statements}
    models = {}
    def measurement_fits(operand, target):
        wires = executor.wires(operand, env)
        if target is None:
            return True
        name, indices = selected(target, env, budget)
        return isinstance(env.values[name].type, ast.BitType) and len(wires) == len(indices)

    try:
        # Validate quantum selections, including inside untaken branches.
        # Limit broadcast expansion and reuse the compiler's operand order.
        executor.preflight(require_easy=False)
        declared = set()
        for stmt in program.statements:
            name = (stmt.qubit.name if isinstance(stmt, ast.QubitDeclaration) else
                    stmt.target.name if isinstance(stmt, ast.AliasStatement) else
                    stmt.identifier.name if isinstance(stmt, (ast.ClassicalDeclaration, ast.ConstantDeclaration)) else None)
            if name is not None:
                if name in declared:
                    return None
                declared.add(name)
            if isinstance(stmt, (ast.QubitDeclaration, ast.AliasStatement, ast.ConstantDeclaration)):
                executor.statement(stmt, env, 0)
            elif isinstance(stmt, ast.ClassicalDeclaration) and isinstance(stmt.type, ast.BitType):
                executor.statement(replace(stmt, init_expression=None), env, 0)
        names = Counter(node.identifier.name for node in nodes(program)
                        if isinstance(node, (ast.ClassicalDeclaration, ast.ConstantDeclaration, ast.ForInLoop)))
        # A shadowed name can denote a different value in a nested block.
        constants = {name: cell.value for name, cell in env.values.items()
                     if names[name] == 1 and isinstance(cell.value, Scalar)}
        angles = ConstantEvaluator(constants, names)
        for node in nodes(program):
            budget.spend()
            if getattr(node, 'annotations', None) or isinstance(node, ast.FunctionCall):
                return None
            if isinstance(node, ast.QuantumPhase) and not node.modifiers and not node.qubits:
                continue
            if isinstance(node, (ast.QuantumGate, ast.QuantumPhase)):
                model = original_gate(node, angles)
                if model is None:
                    return None
                models[id(node)] = model
                for wires in executor.gate_wires(node, env):
                    budget.spend(len(wires))
                    if len(set(wires)) != len(node.qubits):
                        return None
            elif isinstance(node, ast.QuantumMeasurementStatement):
                if not measurement_fits(node.measure.qubit, node.target):
                    return None
            elif isinstance(node, ast.ClassicalDeclaration) and isinstance(node.init_expression, ast.QuantumMeasurement):
                if not measurement_fits(node.init_expression.qubit, node.identifier):
                    return None
            elif isinstance(node, (ast.QuantumBarrier, ast.QuantumReset)):
                operands = [node.qubits] if isinstance(node, ast.QuantumReset) else node.qubits
                for operand in operands:
                    executor.wires(operand, env)
            elif isinstance(node, ast.Include):
                if node.filename != 'stdgates.inc':
                    return None
            elif isinstance(node, (ast.QubitDeclaration, ast.AliasStatement)):
                if id(node) not in top_level:
                    return None
            elif isinstance(node, ast.Statement) and not isinstance(node, _CLASSICAL):
                return None
    except (NotEasy, ConstantEvaluationError):
        return None
    return collect_dynamic_costs(program, gate_models=models)
