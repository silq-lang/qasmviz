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
