"""Logical layer counts for dynamic circuits, with bounded proof work."""

from qasmviz_expected import Budget, NotEasy, Path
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
        for wires, weight in prefix:
            if weight is None:
                break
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
    for instruction in circuit.data:
        op = instruction.operation
        if isinstance(op, Barrier):
            yield instruction.qubits, 0
        elif isinstance(op, Gate):
            yield instruction.qubits, t_cost(op)
        else:
            return


def source_prefix(program, width):
    from openqasm3 import ast
    from qasmviz_expected_qasm import Executor
    budget = Budget()
    if width > budget.limits.qubits:
        return
    budget.input(len(program.statements) + width)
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
        elif isinstance(statement, ast.QuantumGate):
            if statement.modifiers or statement.arguments:
                return
            weight = int(statement.name.name in ('t', 'tdg'))
            for wires in executor.gate_wires(statement, env):
                budget.spend(len(wires))
                yield wires, weight
        else:
            return
