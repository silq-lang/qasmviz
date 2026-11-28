"""Cost supported logical source gates when Qiskit cannot import classical code."""

from dataclasses import replace

from openqasm3 import ast

from qasmviz_constants import ConstantEvaluationError
from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_expected import Budget, NotEasy, Path
from qasmviz_expected_qasm import Executor, selected
from qasmviz_loops import nodes


_SINGLE = {'id', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx'}
_DOUBLE = {'cx', 'cy', 'cz', 'swap'}
_CLASSICAL = (ast.ClassicalDeclaration, ast.ConstantDeclaration, ast.ClassicalAssignment,
              ast.BranchingStatement, ast.SwitchStatement, ast.ForInLoop, ast.WhileLoop,
              ast.CompoundStatement, ast.BreakStatement, ast.ContinueStatement, ast.EndStatement)


def original_costs(program):
    # The source analyzer counts named T/Tdg gates after compilation. On an
    # input already in this basis the same model counts its original gates.
    if not any(isinstance(s, ast.Include) and s.filename == 'stdgates.inc' for s in program.statements):
        return None
    from qasmviz_qasm3 import needs_source_compilation
    if not needs_source_compilation(program):
        return None
    budget, env = Budget(), Path(track=False)
    executor = Executor(program, budget)
    top_level = {id(stmt) for stmt in program.statements}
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
        for node in nodes(program):
            budget.spend()
            if getattr(node, 'annotations', None) or isinstance(node, ast.FunctionCall):
                return None
            if isinstance(node, ast.QuantumGate):
                name = node.name.name
                arity = 1 if name in _SINGLE else 2 if name in _DOUBLE else None
                if arity != len(node.qubits) or node.modifiers or node.arguments:
                    return None
                for wires in executor.gate_wires(node, env):
                    budget.spend(len(wires))
                    if len(set(wires)) != arity:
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
    return collect_dynamic_costs(program)
