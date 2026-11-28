"""One-dimensional OpenQASM register selection and inclusive import boundaries."""

from openqasm3 import ast

from qasmviz_constants import ConstantEvaluationError, ConstantEvaluator
from qasmviz_loops import nodes


class SelectionError(ValueError):
    pass


def select_indices(index, size, evaluator):
    def absolute(node):
        value = evaluator.integer(node)
        if not -size <= value < size:
            raise SelectionError('index is out of range')
        return value + size if value < 0 else value

    if index is None:
        return range(size)
    if isinstance(index, ast.DiscreteSet):
        return [absolute(value) for value in index.values]
    if not isinstance(index, ast.RangeDefinition):
        return [absolute(index)]
    step = evaluator.integer(index.step) if index.step is not None else 1
    if step == 0:
        raise SelectionError('slice step must not be zero')
    start = absolute(index.start) if index.start is not None else (0 if step > 0 else size - 1)
    end = absolute(index.end) if index.end is not None else (size - 1 if step > 0 else 0)
    return range(start, end + (1 if step > 0 else -1), step)


def scalar_index(wire):
    if (isinstance(wire, ast.IndexedIdentifier) and len(wire.indices) == 1
            and isinstance(wire.indices[0], list) and len(wire.indices[0]) == 1):
        index = wire.indices[0][0]
        if not isinstance(index, (ast.RangeDefinition, ast.DiscreteSet)):
            return index
    return None


def bit_indices(node, is_bit):
    """Two ordered indices for int(bit), optionally offset by an integer."""
    left = right = None
    if isinstance(node, ast.BinaryExpression) and node.op.name in ('+', '-'):
        if isinstance(node.lhs, ast.IntegerLiteral):
            left, value = node.lhs.value, node.rhs
        elif isinstance(node.rhs, ast.IntegerLiteral):
            right, value = node.rhs.value, node.lhs
        else:
            return None
        op = node.op.name
    else:
        value = node
    if not (isinstance(value, ast.Cast) and isinstance(value.type, ast.IntType)
            and value.type.size is None and isinstance(value.argument, ast.Identifier)
            and is_bit(value.argument.name)):
        return None
    indices = (0, 1)
    if left is not None:
        indices = (left, left + (1 if op == '+' else -1))
    elif right is not None:
        start = right if op == '+' else -right
        indices = (start, start + 1)
    return value.argument.name, indices


def prepare_import_range(index):
    # The Qiskit importer adds +/-1 to the end and then uses a Python
    # slice. Crossing zero changes which end of the register it is relative
    # to. An omitted end spells both of these boundary cases unambiguously.
    if index.end is None:
        return
    evaluator = ConstantEvaluator({})
    try:
        end = evaluator.integer(index.end)
        step = evaluator.integer(index.step) if index.step is not None else 1
    except ConstantEvaluationError:
        return
    if (step > 0 and end == -1) or (step < 0 and end == 0):
        index.end = None


def prepare_import_indices(program):
    """Adjust only operand selections in a private AST about to be imported."""
    for node in nodes(program):
        if isinstance(node, ast.IndexExpression):
            indices = (node.index,)
        elif isinstance(node, ast.IndexedIdentifier):
            indices = node.indices
        else:
            continue
        for index in indices:
            for item in index if isinstance(index, list) else (index,):
                if isinstance(item, ast.RangeDefinition):
                    prepare_import_range(item)
