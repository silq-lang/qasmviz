"""Import OpenQASM 3 as a Qiskit circuit.

Qiskit's importer accepts declarations at global scope only and no bare
`{ ... }` scopes. Both occur wherever a subroutine was inlined, so they are
lowered first, as far as that cannot change the meaning of the program.
"""

from collections import Counter

import openqasm3
from openqasm3 import ast

from qasmviz_indices import prepare_import_indices
from qasmviz_loops import nodes


_DECLARATIONS = (ast.ClassicalDeclaration, ast.ConstantDeclaration, ast.IODeclaration)


def _binding_counts(program):
    counts = Counter()
    for node in nodes(program):
        if isinstance(node, (*_DECLARATIONS, ast.ForInLoop)):
            counts[node.identifier.name] += 1
        elif isinstance(node, ast.QubitDeclaration):
            counts[node.qubit.name] += 1
        elif isinstance(node, ast.AliasStatement):
            counts[node.target.name] += 1
        elif isinstance(node, (ast.ClassicalArgument, ast.QuantumArgument, ast.SubroutineDefinition,
                               ast.QuantumGateDefinition, ast.ExternDeclaration)):
            counts[node.name.name] += 1
        if isinstance(node, ast.QuantumGateDefinition):
            counts.update(item.name for item in (*node.arguments, *node.qubits))
    return counts


def flatten_scopes(program):
    """Splice bare scopes and move bit declarations to global scope, in place.

    Only a name bound once in the whole program is moved, so every use still
    refers to the same binding. A bit declared without a value holds nothing
    that re-entering its scope would have to reset. Returns whether anything
    changed.
    """
    counts = _binding_counts(program)
    changed = False

    def spliceable(statements):
        return all(counts[item.identifier.name] == 1 for item in statements if isinstance(item, _DECLARATIONS))

    def descend(statement, moved):
        if isinstance(statement, ast.BranchingStatement):
            statement.if_block = nested(statement.if_block, moved)
            statement.else_block = nested(statement.else_block, moved)
        elif isinstance(statement, (ast.ForInLoop, ast.WhileLoop)):
            statement.block = nested(statement.block, moved)

    def nested(statements, moved):
        nonlocal changed
        result = []
        for statement in statements:
            if isinstance(statement, ast.CompoundStatement):
                inner = nested(statement.statements, moved)
                if spliceable(inner):
                    result.extend(inner)
                    changed = True
                    continue
                statement.statements = inner
            elif (isinstance(statement, ast.ClassicalDeclaration) and isinstance(statement.type, ast.BitType)
                  and statement.init_expression is None and counts[statement.identifier.name] == 1):
                moved.append(statement)
                changed = True
                continue
            else:
                descend(statement, moved)
            result.append(statement)
        return result

    def top(statements):
        nonlocal changed
        result = []
        for statement in statements:
            if isinstance(statement, ast.CompoundStatement):
                inner = top(statement.statements)
                if spliceable(inner):
                    result.extend(inner)
                    changed = True
                    continue
                statement.statements = inner
            else:
                # Declarations leave the scopes nested in this statement and precede it.
                moved = []
                descend(statement, moved)
                result.extend(moved)
            result.append(statement)
        return result

    program.statements = top(program.statements)
    return changed


def flattened(program):
    """A copy with scopes lowered, for analyses that read straight statement lists."""
    import copy
    program = copy.deepcopy(program)
    flatten_scopes(program)
    return program


def import_qasm3(source):
    """Convert OpenQASM 3 text; raises qiskit_qasm3_import's ConversionError."""
    from qiskit_qasm3_import import convert

    program = openqasm3.parse(source)
    if flatten_scopes(program):
        # Reparse, so that importer diagnostics refer to consistent positions.
        program = openqasm3.parse(openqasm3.dumps(program))
    if ':' in source:
        prepare_import_indices(program)
    return convert(program)
