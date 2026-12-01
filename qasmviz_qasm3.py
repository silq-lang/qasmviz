"""Clifford+T source transformation without importing classical code into Qiskit.

This is deliberately a source compiler, not a complete OpenQASM type checker or
interpreter. Classical statements are preserved. Only straight-line unitary
regions with compile-time parameters and operands are sent to Qiskit.
"""

import copy
import math
from bisect import bisect_left
from dataclasses import dataclass, field, fields, replace

from antlr4 import InputStream
import openqasm3
from openqasm3 import ast
from openqasm3.parser import qasm3Lexer
from qiskit.exceptions import QiskitError
from qiskit_qasm3_import import convert as import_quantum
from qiskit_qasm3_import.exceptions import ConversionError

from qasmviz_clifford_t import CLIFFORD_T_BASIS, clifford_t_pass_manager
from qasmviz_basis import clifford_decomposition, validate_clifford_basis
from qasmviz_clifford_qasm import clifford_definitions
from qasmviz_phases import normalize_controlled_phases
from qasmviz_constants import BIT_FUNCTIONS, ConstantEvaluationError, ConstantEvaluator, Scalar
from qasmviz_indices import SelectionError, bit_indices, prepare_import_range, scalar_index, select_indices
from qasmviz_loops import Iterations, iterations, writes_name
from qasmviz_inline import (
    DEFAULT_MAX_INLINE_STATEMENTS, InliningError, inline_subroutines, quantum_definitions,
)


DEFAULT_MAX_LOOP_VARIANTS = 256


class SourceCompilationError(ValueError):
    """A source construct cannot yet be safely lowered by this compiler."""


class _SourceEditor:
    """Edit quantum regions only, retaining classical spelling and precision.

    The reference AST stores floating literals as Python floats. Printing the
    whole AST could therefore round otherwise untouched float[128] constants.
    Statement spans end at a semicolon or closing brace (one-character tokens).
    """

    def __init__(self, source):
        self.source = source
        self.lines = [0] + [i + 1 for i, char in enumerate(source) if char == "\n"]
        self.edits = []
        # Use the parser's lexer so braces inside comments or strings cannot
        # be mistaken for the scope enclosing a single-statement body.
        self.tokens = [token for token in qasm3Lexer(InputStream(source)).getAllTokens()
                       if token.channel == 0]
        self.starts = [token.start for token in self.tokens]

    def bounds(self, first, last):
        return (self.lines[first.span.start_line - 1] + first.span.start_column,
                self.lines[last.span.end_line - 1] + last.span.end_column + 1)

    @staticmethod
    def lexer_symbol(token_type):
        return qasm3Lexer.symbolicNames[token_type]

    def replace(self, region, replacement, *, scope_body=False, printer=None):
        start, end = self.bounds(region[0], region[-1])
        previous = bisect_left(self.starts, start) - 1
        unbraced = scope_body and previous >= 0 and self.tokens[previous].text != "{"
        line = self.source[self.lines[region[0].span.start_line - 1]:start]
        indent = line[:len(line) - len(line.lstrip(" \t"))]
        text = printer(replacement) if printer else openqasm3.dumps(ast.Program(replacement)).rstrip()
        lines = text.splitlines()
        if unbraced:
            # if (b) x q; must become if (b) { h q; s q; s q; h q; }.
            text = "{\n" + "".join(indent + "  " + line + "\n" for line in lines) + indent + "}"
        else:
            text = ("\n" + indent).join(lines)
        self.edits.append((start, end, text))

    def finish(self, version):
        result, position = [], 0
        for start, end, text in sorted(self.edits):
            if start < position:
                raise SourceCompilationError("overlapping source transformations")
            result.extend((self.source[position:start], text))
            position = end
        result.append(self.source[position:])
        output = "".join(result)
        if version is None:
            output = "OPENQASM 3.0;\n" + output
        return output if output.endswith("\n") else output + "\n"


def _error(node, message):
    span = getattr(node, "span", None)
    location = f"{span.start_line}:{span.start_column + 1}: " if span else ""
    return SourceCompilationError(location + message)


def _nodes(value):
    """Walk nested AST lists and tuples, including switch case bodies."""
    if isinstance(value, ast.QASMNode):
        yield value
        for item in fields(value):
            yield from _nodes(getattr(value, item.name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nodes(item)


def runtime_addressed(statement, mutable):
    if not mutable or not isinstance(statement, (ast.QuantumGate, ast.QuantumPhase)):
        return False
    return any(isinstance(node, ast.Identifier) and node.name in mutable
               for wire in statement.qubits for node in _nodes(scalar_index(wire)))


def parameter_names(statement, mutable):
    if not mutable or not isinstance(statement, (ast.QuantumGate, ast.QuantumPhase)):
        return set()
    params = statement.arguments if isinstance(statement, ast.QuantumGate) else [statement.argument]
    return {n.name for n in _nodes(params) if isinstance(n, ast.Identifier) and n.name in mutable}


def predicate_variants(statement, mutable, declared):
    """Specialize one int(predicate) without enumerating its input values."""
    if not mutable:
        return None
    params = statement.arguments if isinstance(statement, ast.QuantumGate) else [statement.argument]
    for cast in _nodes(params):
        if not (isinstance(cast, ast.Cast) and isinstance(cast.type, (ast.IntType, ast.UintType))
                and cast.type.size is None):
            continue
        guard = cast.argument
        boolean_ops = ('==', '!=', '<', '<=', '>', '>=', '&&', '||')
        if ((isinstance(guard, ast.BinaryExpression) and guard.op.name in boolean_ops)
                or isinstance(guard, ast.UnaryExpression) and guard.op.name == '!'):
            break
    else:
        return None
    functions = set()
    for node in _nodes(guard):
        if isinstance(node, (ast.QuantumMeasurement, ast.DurationOf)):
            return None
        if isinstance(node, ast.FunctionCall):
            if node.name.name not in BIT_FUNCTIONS or node.name.name in declared:
                return None
            functions.add(id(node.name))
        elif isinstance(node, ast.Identifier) and id(node) not in functions and node.name not in declared:
            try:
                ConstantEvaluator({}).evaluate(node)
            except ConstantEvaluationError:
                return None
    # Substitute just the cast being evaluated. Every other parameter must
    # be independent of runtime values for two variants to suffice.
    arms = []
    for outcome in (1, 0):
        arm = copy.copy(statement)
        values = copy.deepcopy(params, {id(cast): ast.IntegerLiteral(outcome)})
        if isinstance(arm, ast.QuantumGate):
            arm.arguments = values
        else:
            arm.argument, = values
        if parameter_names(arm, mutable):
            return None
        arms.append(arm)
    return guard, arms


def needs_source_compilation(program):
    """Keep ordinary static circuits on qasmviz's existing circuit path."""
    circuit_statements = (
        ast.Include, ast.QubitDeclaration, ast.QuantumGateDefinition,
        ast.QuantumGate, ast.QuantumPhase, ast.QuantumReset,
        ast.QuantumBarrier, ast.QuantumMeasurementStatement,
        ast.AliasStatement, ast.DelayInstruction, ast.Pragma,
    )
    bits = set()
    for statement in program.statements:
        if runtime_addressed(statement, bits) or parameter_names(statement, bits):
            return True
        if isinstance(statement, circuit_statements):
            continue
        if (isinstance(statement, ast.ClassicalDeclaration) and isinstance(statement.type, ast.BitType)
                and (statement.init_expression is None
                     or isinstance(statement.init_expression, ast.QuantumMeasurement))):
            bits.add(statement.identifier.name)
            continue
        return True
    return False


@dataclass
class _Scope:
    preamble: list = field(default_factory=list)
    qubit_operands: list = field(default_factory=list)
    quantum_names: set = field(default_factory=set)
    classical_names: set = field(default_factory=set)
    constants: dict = field(default_factory=dict)
    loops: dict = field(default_factory=dict)
    registers: set = field(default_factory=set)
    wire_ranges: dict = field(default_factory=dict)
    scalar_bits: set = field(default_factory=set)

    def child(self):
        return _Scope(
            list(self.preamble), list(self.qubit_operands),
            set(self.quantum_names), set(self.classical_names),
            dict(self.constants),
            dict(self.loops), set(self.registers), dict(self.wire_ranges), set(self.scalar_bits),
        )


def _quantum_alias(expression, names):
    if isinstance(expression, ast.Identifier):
        return expression.name in names
    if isinstance(expression, ast.IndexExpression):
        return _quantum_alias(expression.collection, names)
    if isinstance(expression, ast.Concatenation):
        return _quantum_alias(expression.lhs, names) and _quantum_alias(expression.rhs, names)
    return False


def alias_wire_range(value, scope):
    """Find a compact physical-wire range for a fixed one-dimensional view."""
    if isinstance(value, ast.Identifier):
        return scope.wire_ranges.get(value.name)
    if not isinstance(value, ast.IndexExpression):
        return None
    base = alias_wire_range(value.collection, scope)
    if base is None:
        return None
    index = value.index
    if isinstance(index, list):
        if len(index) != 1:
            return None
        index, = index
    try:
        indices = select_indices(index, len(base), ConstantEvaluator({}))
    except (ConstantEvaluationError, SelectionError):
        return None
    if not indices:
        return range(0)
    if isinstance(indices, range):
        # A descending selection ending at element zero has stop == -1.
        return base[indices.start:None if indices.stop < 0 else indices.stop:indices.step]
    if len(indices) == 1:
        return range(base[indices[0]], base[indices[0]] + 1)
    step = indices[1] - indices[0]
    if not step or any(b - a != step for a, b in zip(indices, indices[1:])):
        return None
    start = base[indices[0]]
    return range(start, start + len(indices) * step * base.step, step * base.step)


def ranges_may_overlap(left, right):
    if len(left) == 1:
        return left[0] in right
    if len(right) == 1:
        return right[0] in left
    if max(left[0], left[-1]) < min(right[0], right[-1]) or max(right[0], right[-1]) < min(left[0], left[-1]):
        return False
    return (left.start - right.start) % math.gcd(left.step, right.step) == 0


def addressed_overlap(left, right):
    left_key, a = left
    right_key, b = right
    if left_key is not None and left_key == right_key:
        return any(x == y for x, y in zip(a, b))
    if left_key is not None:
        return any(x in b for x in a)
    if right_key is not None:
        return any(y in a for y in b)
    return ranges_may_overlap(a, b)


class _Compiler:
    def __init__(self, optimization_level, epsilon, width, editor=None,
                 max_loop_variants=DEFAULT_MAX_LOOP_VARIANTS, basis_gates=None):
        if max_loop_variants < 1:
            raise ValueError('max_loop_variants must be positive')
        self.width = width
        self.editor = editor
        self.max_loop_variants = max_loop_variants
        self.generated_variants = 0
        self.basis = tuple(CLIFFORD_T_BASIS) if basis_gates is None else validate_clifford_basis(basis_gates)
        self.used_gates = set()
        self.pm = clifford_t_pass_manager(
            optimization_level=optimization_level,
            epsilon=epsilon,
            qubits_initially_zero=False,
            basis_gates=basis_gates,
        )

    def add_definitions(self, program):
        definitions = clifford_definitions(self.used_gates)
        if not definitions:
            return
        for index, statement in enumerate(program.statements):
            if isinstance(statement, ast.Include) and statement.filename == 'stdgates.inc':
                program.statements[index + 1:index + 1] = definitions
                if self.editor is not None:
                    _, end = self.editor.bounds(statement, statement)
                    self.editor.edits.append((end, end, '\n' + openqasm3.dumps(ast.Program(definitions))))
                return
        raise SourceCompilationError('extended Clifford gates require include "stdgates.inc"')

    @staticmethod
    def expression(node, scope, bound=()):
        """Fold scalar expressions, except formal gate parameters.

        Constant subexpressions in a gate definition are frozen in its defining
        scope, before a later call can introduce differently named bindings.
        """
        if any(isinstance(child, ast.Identifier) and child.name in bound for child in _nodes(node)):
            result = copy.deepcopy(node)
            if isinstance(result, ast.BinaryExpression):
                result.lhs = _Compiler.expression(result.lhs, scope, bound)
                result.rhs = _Compiler.expression(result.rhs, scope, bound)
            elif isinstance(result, ast.UnaryExpression):
                result.expression = _Compiler.expression(result.expression, scope, bound)
            elif not isinstance(result, ast.Identifier):
                raise _error(node, 'this expression with a formal gate parameter is not supported')
            return result
        try:
            value = ConstantEvaluator(scope.constants, scope.classical_names).evaluate(node)
            if value.kind not in ('int', 'uint', 'float'):
                raise ConstantEvaluationError(node, 'quantum parameters must be numeric constants')
            return value.literal()
        except ConstantEvaluationError as exc:
            raise _error(exc.node, str(exc)) from exc

    @staticmethod
    def index(node, scope):
        if isinstance(node, list):
            return [_Compiler.index(item, scope) for item in node]
        if isinstance(node, ast.RangeDefinition):
            folded = ast.RangeDefinition(*(
                _Compiler.index(item, scope) if item is not None else None
                for item in (node.start, node.end, node.step)
            ))
            prepare_import_range(folded)
            return folded
        if isinstance(node, ast.DiscreteSet):
            return ast.DiscreteSet([_Compiler.index(item, scope) for item in node.values])
        try:
            return ast.IntegerLiteral(ConstantEvaluator(scope.constants, scope.classical_names).integer(node))
        except ConstantEvaluationError as exc:
            raise _error(exc.node, str(exc)) from exc

    @staticmethod
    def operand(node, scope):
        result = copy.deepcopy(node)
        if isinstance(result, ast.IndexedIdentifier):
            result.indices = _Compiler.index(result.indices, scope)
        elif isinstance(result, ast.IndexExpression):
            result.collection = _Compiler.operand(result.collection, scope)
            result.index = _Compiler.index(result.index, scope)
        elif isinstance(result, ast.Concatenation):
            result.lhs = _Compiler.operand(result.lhs, scope)
            result.rhs = _Compiler.operand(result.rhs, scope)
        return result

    @staticmethod
    def quantum_statement(statement, scope, bound=()):
        result = copy.deepcopy(statement)
        if isinstance(result, ast.QuantumGate):
            result.arguments = [_Compiler.expression(arg, scope, bound) for arg in result.arguments]
        elif isinstance(result, ast.QuantumPhase):
            result.argument = _Compiler.expression(result.argument, scope, bound)
        for modifier in getattr(result, 'modifiers', ()):
            if modifier.argument is not None:
                modifier.argument = _Compiler.expression(modifier.argument, scope, bound)
        result.qubits = [_Compiler.operand(qubit, scope) for qubit in result.qubits]
        return result

    @staticmethod
    def preflight(program):
        for node in _nodes(program):
            if getattr(node, "annotations", None):
                raise _error(node, "annotations are not supported by source Clifford+T compilation")
            if isinstance(node, (ast.CalibrationDefinition, ast.CalibrationStatement,
                                 ast.CalibrationGrammarDeclaration, ast.Box, ast.DurationOf)):
                raise _error(node, "calibrations, boxes and durationof need a target timing model")
            if isinstance(node, ast.Include) and node.filename != "stdgates.inc":
                raise _error(node, "source Clifford+T compilation supports only stdgates.inc includes")
            if isinstance(node, ast.Identifier) and node.name.startswith("$"):
                raise _error(node, "physical qubits are not yet supported by source Clifford+T compilation")

    def add_qubits(self, statement, scope):
        folded = copy.deepcopy(statement)
        if folded.size is not None:
            folded.size = self.index(folded.size, scope)
            if folded.size.value < 1:
                raise _error(statement, 'qubit size must be a positive integer constant')
            if self.width is not None and len(scope.qubit_operands) + folded.size.value > self.width:
                raise _error(statement, f'circuit has more qubits than --width {self.width}')
        try:
            circuit = import_quantum(ast.Program([folded], version="3.0"))
        except (ConversionError, QiskitError) as exc:
            raise _error(statement, f"qubit sizes must be compile-time expressions supported by Qiskit: {exc}") from exc
        name = statement.qubit.name
        if name in scope.quantum_names or name in scope.classical_names:
            raise _error(statement, f"duplicate declaration of {name!r}")
        scope.quantum_names.add(name)
        scope.preamble.append(folded)
        start = len(scope.qubit_operands)
        scope.wire_ranges[name] = range(start, start + circuit.num_qubits)
        if statement.size is None:
            scope.qubit_operands.append(ast.Identifier(name))
        else:
            scope.registers.add(name)
            scope.qubit_operands.extend(
                ast.IndexedIdentifier(ast.Identifier(name), [[ast.IntegerLiteral(i)]])
                for i in range(circuit.num_qubits)
            )
        if self.width is not None and len(scope.qubit_operands) > self.width:
            raise _error(statement, f"circuit has more qubits than --width {self.width}")

    def compile_addressed_gate(self, statement, scope):
        # Each formal denotes one distinct physical qubit for the entire
        # decomposition. A dynamic scalar index can select any array element.
        evaluator = ConstantEvaluator(scope.constants, scope.classical_names)
        domains = []
        for wire in statement.qubits:
            name = wire.name if isinstance(wire, ast.Identifier) else wire.name.name
            index = scalar_index(wire)
            domain = scope.wire_ranges.get(name)
            position = key = None
            if name not in scope.quantum_names:
                raise _error(wire, 'runtime operand requires a declared quantum register or qubit')
            if isinstance(wire, ast.Identifier) and name not in scope.registers:
                position = 0
            elif index is None or name not in scope.registers:
                raise _error(wire, 'runtime gate operands must be scalar qubits or scalar indices of a register')
            else:
                function_names = set()
                for node in _nodes(index):
                    if (isinstance(node, ast.FunctionCall) and node.name.name in BIT_FUNCTIONS
                            and node.name.name not in scope.classical_names):
                        function_names.add(id(node.name))
                        continue
                    if isinstance(node, (ast.FunctionCall, ast.QuantumMeasurement, ast.DurationOf)):
                        raise _error(wire, 'runtime qubit indices must be side-effect-free')
                    if (isinstance(node, ast.Identifier) and id(node) not in function_names
                            and node.name not in scope.classical_names):
                        raise _error(node, f'unknown classical index name {node.name!r}')
                if domain is not None and not any(isinstance(n, ast.Identifier) and n.name not in scope.constants
                                                  for n in _nodes(index)):
                    try:
                        position, = select_indices(index, len(domain), evaluator)
                    except (ConstantEvaluationError, SelectionError) as exc:
                        raise _error(wire, str(exc)) from exc
            if domain is None:
                if len(statement.qubits) > 1:
                    raise _error(wire, 'cannot prove runtime gate operands with this alias are disjoint')
                continue
            if not domain:
                raise _error(wire, 'runtime gate operand selects an empty register')
            if position is not None:
                domain = range(domain[position], domain[position] + 1)
            elif index is not None:
                selection = bit_indices(index, scope.scalar_bits.__contains__)
                if selection is not None and all(-len(domain) <= i < len(domain) for i in selection[1]):
                    key, indices = selection
                    domain = tuple(domain[i] for i in indices)
            if any(addressed_overlap((key, domain), other) for other in domains):
                raise _error(wire, 'cannot prove runtime gate operands are disjoint')
            domains.append((key, domain))

        preamble = [entry for entry in scope.preamble
                    if isinstance(entry, (ast.Include, ast.QuantumGateDefinition))]
        occupied = scope.classical_names | {g.name.name for g in preamble
                                             if isinstance(g, ast.QuantumGateDefinition)}
        actual = {}
        formals = []
        for i, wire in enumerate(statement.qubits):
            name = f'__qasmviz_address_{i}'
            while name in occupied:
                name += '_'
            formal = ast.Identifier(name)
            actual[name] = wire
            formals.append(formal)
            preamble.append(ast.QubitDeclaration(formal, None))
        local = _Scope(preamble=preamble, qubit_operands=formals, quantum_names=set(actual),
                       classical_names=scope.classical_names, constants=scope.constants)
        gate = copy.copy(statement)
        gate.qubits = formals
        body = self.compile_region([gate], local)
        for primitive in body:
            primitive.qubits = [copy.deepcopy(actual[formal.name]) for formal in primitive.qubits]
        return body

    def compile_region(self, region, scope):
        if not region:
            return []
        if any(isinstance(space, Iterations) and space.count == 0 for space in scope.loops.values()):
            return []
        used = {node.name for node in _nodes(region) if isinstance(node, ast.Identifier)}
        used = [name for name in scope.loops if name in used]
        if used:
            total = 1
            for name in used:
                space = scope.loops[name]
                if isinstance(space, ConstantEvaluationError):
                    raise _error(region[0], f'cannot specialize loop variable {name!r}: {space}')
                total *= space.count
            if self.generated_variants + total > self.max_loop_variants:
                raise _error(region[0], 'loop specialization exceeds --max-loop-variants '
                             f'{self.max_loop_variants}; use a smaller loop or raise the limit')
            self.generated_variants += total

            def specialize(names, current):
                if not names:
                    return self.compile_region(region, current)
                name, *rest = names
                space = current.loops[name]
                values = dict.fromkeys(space.at(index) for index in range(space.count))
                cases = []
                for value in values:
                    child = current.child()
                    child.loops.pop(name)
                    child.constants[name] = value
                    cases.append((value, specialize(rest, child)))
                # Balanced dispatch avoids deep ASTs and linear predicate cost
                # when the user raises the expansion limit.
                def dispatch(items):
                    if len(items) == 1:
                        return items[0][1]
                    middle = len(items) // 2
                    op = '==' if len(items) == 2 else '<='
                    condition = ast.BinaryExpression(ast.BinaryOperator[op], ast.Identifier(name),
                                                     items[middle - 1][0].literal())
                    return [ast.BranchingStatement(condition, dispatch(items[:middle]), dispatch(items[middle:]))]

                return dispatch(sorted(cases, key=lambda case: case[0].value))

            return specialize(used, scope)
        mutable = scope.classical_names - scope.constants.keys()
        dynamic = []
        for i, statement in enumerate(region):
            names = parameter_names(statement, mutable)
            selection = None
            if len(names) == 1 and names <= scope.scalar_bits:
                bit, = names
                variants = []
                for value in (True, False):
                    constants = scope.constants | {bit: Scalar(value, 'bool')}
                    variants.append((statement, replace(scope, constants=constants)))
                selection = ast.Identifier(bit), variants
            elif names:
                found = predicate_variants(statement, names, scope.classical_names)
                if found is not None:
                    guard, arms = found
                    selection = guard, [(arm, scope) for arm in arms]
            if selection is not None or runtime_addressed(statement, mutable):
                dynamic.append((i, selection))
        if dynamic:
            result, start = [], 0
            for i, selection in dynamic:
                result.extend(self.compile_region(region[start:i], scope))
                if selection is None:
                    result.extend(self.compile_addressed_gate(region[i], scope))
                else:
                    # Branch at this gate. Variants of adjacent gates never multiply.
                    guard, variants = selection
                    arms = [self.compile_region([gate], child) for gate, child in variants]
                    result.append(ast.BranchingStatement(guard, *arms))
                start = i + 1
            return result + self.compile_region(region[start:], scope)
        if not any(isinstance(node, ast.Include) and node.filename == "stdgates.inc"
                   for node in scope.preamble):
            raise _error(region[0], 'source Clifford+T compilation requires include "stdgates.inc"')
        folded = [self.quantum_statement(statement, scope) for statement in region]
        for node in _nodes(folded):
            if isinstance(node, ast.FloatLiteral) and not math.isfinite(node.value):
                raise _error(node, "quantum parameters must be finite")
            if isinstance(node, ast.Identifier) and node.name in scope.classical_names:
                raise _error(node, f"{node.name!r} in a quantum operation requires classical evaluation; "
                             "use literal parameters and static qubit indices for this initial compiler")
        region_program = ast.Program(scope.preamble + folded, version="3.0")
        try:
            original = normalize_controlled_phases(import_quantum(region_program))
            if original.num_qubits != len(scope.qubit_operands):
                raise _error(region[0], "quantum block refers to undeclared qubits")
            if original.parameters:
                raise _error(region[0], "quantum parameters must be known at compile time")
            numbers = [original.global_phase]
            numbers.extend(param for instruction in original.data for param in instruction.operation.params)
            if not all(math.isfinite(float(number)) for number in numbers):
                raise _error(region[0], "quantum parameters must be finite")
            compiled = self.pm.run(original)
        except (ConversionError, QiskitError) as exc:
            raise _error(region[0], "cannot compile quantum block (parameters and indices must be "
                         f"compile-time expressions supported by Qiskit): {exc}") from exc
        return self.emit_region(compiled, scope, region[0])

    def emit_region(self, circuit, scope, source_node):
        """Emit primitives, retaining phase and restoring logical wire order.

        ElidePermutations can remove SWAPs even with qubits_initially_zero=False.
        Its layout is part of the result's semantics. Translate the entry layout
        and explicitly undo the exit permutation before the next source region.
        """
        operands = scope.qubit_operands
        n = len(operands)
        initial = list(range(n))
        final = list(range(n))
        if circuit.layout is not None:
            initial = circuit.layout.initial_index_layout(filter_ancillas=True)
            final = circuit.layout.final_index_layout(filter_ancillas=True)
        if (circuit.num_qubits != n or len(initial) != n or len(final) != n
                or set(initial) != set(range(n)) or set(final) != set(range(n))):
            raise _error(source_node, "backend introduced unsupported extra qubits or layout")
        physical_to_source = [0] * n
        for logical, physical in enumerate(initial):
            physical_to_source[physical] = logical
        result = []

        def gate(name, indices):
            if name in scope.classical_names:
                raise _error(source_node, f"classical name {name!r} shadows an emitted basis gate")
            for i in indices:
                if any(isinstance(node, ast.Identifier) and node.name in scope.classical_names
                       for node in _nodes(operands[i])):
                    raise _error(source_node, "a classical declaration shadows a qubit needed by "
                                 "the compiled block; use distinct names")
            result.append(ast.QuantumGate(
                [], ast.Identifier(name), [], [copy.deepcopy(operands[i]) for i in indices]
            ))
            self.used_gates.add(name)

        phase = float(circuit.global_phase)
        if phase != 0:
            result.append(ast.QuantumPhase([], ast.FloatLiteral(phase), []))
        for instruction in circuit.data:
            operation = instruction.operation
            if operation.name not in self.basis or operation.params or instruction.clbits:
                raise _error(source_node, f"backend left unsupported operation {operation.name!r}")
            gate(operation.name, [physical_to_source[circuit.find_bit(bit).index]
                                  for bit in instruction.qubits])

        positions = [physical_to_source[physical] for physical in final]
        occupants = [0] * n
        for logical, position in enumerate(positions):
            occupants[position] = logical
        for logical in range(n):
            position = positions[logical]
            if position == logical:
                continue
            # Restore a SWAP using only the advertised Clifford+T basis.
            if 'swap' in self.basis:
                gate('swap', [logical, position])
            elif 'cx' in self.basis:
                gate('cx', [logical, position])
                gate('cx', [position, logical])
                gate('cx', [logical, position])
            else:
                swap = clifford_decomposition('swap', self.basis)
                if float(swap.global_phase):
                    result.append(ast.QuantumPhase([], ast.FloatLiteral(float(swap.global_phase)), []))
                for instruction in swap.data:
                    gate(instruction.operation.name,
                         [[logical, position][swap.find_bit(q).index] for q in instruction.qubits])
            displaced = occupants[logical]
            positions[logical], positions[displaced] = logical, position
            occupants[logical], occupants[position] = logical, displaced
        return result

    def block(self, statements, scope, *, global_scope=False, scope_body=False):
        result, region = [], []

        def flush():
            replacement = self.compile_region(region, scope)
            if region and self.editor is not None:
                self.editor.replace(region, replacement, scope_body=scope_body and len(statements) == 1)
            result.extend(replacement)
            region.clear()

        for statement in statements:
            if isinstance(statement, (ast.QuantumGate, ast.QuantumPhase)):
                region.append(statement)
                continue
            flush()
            if isinstance(statement, ast.Include):
                scope.preamble.append(statement)
            elif isinstance(statement, ast.QubitDeclaration):
                if not global_scope:
                    raise _error(statement, "qubit declarations must be at global scope")
                self.add_qubits(statement, scope)
            elif isinstance(statement, ast.QuantumGateDefinition):
                definition = copy.deepcopy(statement)
                bound = {arg.name for arg in definition.arguments + definition.qubits}
                definition.body = [self.quantum_statement(item, scope, bound) for item in definition.body]
                scope.preamble.append(definition)
                # All calls are lowered in place. Keeping the original definition
                # could leave unused non-Clifford gates in the emitted program.
                if self.editor is not None:
                    self.editor.replace([statement], [])
                continue
            elif isinstance(statement, ast.AliasStatement):
                name = statement.target.name
                scope.scalar_bits.discard(name)
                if _quantum_alias(statement.value, scope.quantum_names):
                    if name in scope.quantum_names:
                        raise _error(statement, "shadowing a quantum name with an alias is not yet supported")
                    alias = copy.deepcopy(statement)
                    alias.value = self.operand(alias.value, scope)
                    scope.preamble.append(alias)
                    scope.wire_ranges[name] = alias_wire_range(alias.value, scope)
                    value = alias.value
                    if isinstance(value, ast.IndexExpression):
                        index = value.index[0] if isinstance(value.index, list) else value.index
                        is_register = isinstance(index, (ast.RangeDefinition, ast.DiscreteSet))
                    else:
                        is_register = (isinstance(value, ast.Concatenation) or
                                       isinstance(value, ast.Identifier) and value.name in scope.registers)
                    if is_register:
                        scope.registers.add(name)
                    scope.quantum_names.add(name)
                    scope.classical_names.discard(name)
                else:
                    scope.classical_names.add(name)
                    scope.quantum_names.discard(name)
                scope.constants.pop(name, None)
                scope.loops.pop(name, None)
            elif isinstance(statement, ast.ConstantDeclaration):
                name = statement.identifier.name
                scope.scalar_bits.discard(name)
                evaluator = ConstantEvaluator(scope.constants, scope.classical_names)
                try:
                    value = evaluator.evaluate(statement.init_expression)
                    value = evaluator.cast(statement.type, value)
                except ConstantEvaluationError as exc:
                    # Preserve unsupported classical constants unless a quantum
                    # expression actually needs their values.
                    value = exc
                scope.constants[name] = value
                scope.classical_names.add(name)
                scope.quantum_names.discard(name)
                scope.loops.pop(name, None)
            elif isinstance(statement, (ast.ClassicalDeclaration, ast.IODeclaration)):
                name = statement.identifier.name
                scope.scalar_bits.discard(name)
                if (isinstance(statement.type, ast.BoolType) or
                        isinstance(statement.type, ast.BitType) and statement.type.size is None):
                    scope.scalar_bits.add(name)
                scope.classical_names.add(name)
                scope.quantum_names.discard(name)
                scope.constants.pop(name, None)
                scope.loops.pop(name, None)
            elif isinstance(statement, (ast.SubroutineDefinition, ast.ExternDeclaration)):
                name = statement.name.name
                scope.scalar_bits.discard(name)
                scope.classical_names.add(name)
                scope.constants.pop(name, None)
                scope.loops.pop(name, None)
            elif isinstance(statement, ast.BranchingStatement):
                statement.if_block = self.block(statement.if_block, scope.child(), scope_body=True)
                statement.else_block = self.block(statement.else_block, scope.child(), scope_body=True)
            elif isinstance(statement, (ast.WhileLoop, ast.ForInLoop)):
                child = scope.child()
                if isinstance(statement, ast.ForInLoop):
                    name = statement.identifier.name
                    child.scalar_bits.discard(name)
                    try:
                        space = iterations(statement, scope.constants, scope.classical_names)
                        if writes_name(statement.block, name):
                            raise ConstantEvaluationError(statement, 'the iterator is modified in the loop body')
                    except ConstantEvaluationError as exc:
                        space = exc
                    child.loops[name] = space
                    child.classical_names.add(name)
                    child.quantum_names.discard(name)
                    child.constants.pop(name, None)
                statement.block = self.block(statement.block, child, scope_body=True)
            elif isinstance(statement, ast.SwitchStatement):
                for _, case in statement.cases:
                    case.statements = self.block(case.statements, scope.child())
                if statement.default is not None:
                    statement.default.statements = self.block(statement.default.statements, scope.child())
            elif isinstance(statement, ast.CompoundStatement):
                statement.statements = self.block(statement.statements, scope.child())
            # Measurements, resets, barriers, delays and classical statements
            # retain their original position and form; every one ends a region.
            result.append(statement)
        flush()
        return result


def compile_clifford_t_qasm3(program, *, optimization_level=3, epsilon=None, width=None,
                            max_loop_variants=DEFAULT_MAX_LOOP_VARIANTS,
                            max_inline_statements=DEFAULT_MAX_INLINE_STATEMENTS, basis_gates=None):
    """Return a new AST; never mutate the caller's parsed program.

    Width is an upper bound. This path does not allocate clean ancillas: a qubit
    entering a region may be live or entangled, even if it is unused locally.
    """
    if max_inline_statements < 1:
        raise ValueError('max_inline_statements must be positive')
    if not quantum_definitions(program):
        compiler = _Compiler(optimization_level, epsilon, width, max_loop_variants=max_loop_variants, basis_gates=basis_gates)
        compiler.preflight(program)
        result = copy.deepcopy(program)
        result.statements = compiler.block(result.statements, _Scope(), global_scope=True)
        compiler.add_definitions(result)
        result.version = result.version or '3.0'
        return result
    if any(isinstance(node, (ast.FloatLiteral, ast.ImaginaryLiteral, ast.DurationLiteral))
           and not math.isfinite(node.value) for node in _nodes(program)):
        raise SourceCompilationError('AST contains a non-finite floating literal; use the source API '
                                     'to retain the spelling of high-precision classical literals')
    return compile_clifford_t_source_with_ast(
        openqasm3.dumps(program), optimization_level=optimization_level, epsilon=epsilon,
        width=width, max_loop_variants=max_loop_variants,
        max_inline_statements=max_inline_statements,
        basis_gates=basis_gates,
    )[1]


def compile_clifford_t_source_with_ast(source, *, program=None, optimization_level=3, epsilon=None,
                                      width=None, max_loop_variants=DEFAULT_MAX_LOOP_VARIANTS,
                                      max_inline_statements=DEFAULT_MAX_INLINE_STATEMENTS, basis_gates=None):
    """Transform source text without reprinting its classical statements.

    The optional program must be the unmodified AST parsed from this source;
    it lets the CLI avoid parsing twice when selecting a compilation path.
    """
    program = openqasm3.parse(source) if program is None else program
    _Compiler.preflight(program)
    editor = _SourceEditor(source)
    try:
        source, program, expanded = inline_subroutines(
            source, program, editor, max_inline_statements=max_inline_statements, width=width,
        )
    except InliningError as exc:
        raise SourceCompilationError(str(exc)) from exc
    if expanded:
        editor = _SourceEditor(source)
    compiler = _Compiler(optimization_level, epsilon, width, editor, max_loop_variants, basis_gates)
    try:
        if expanded:
            compiler.preflight(program)
        compiled = copy.deepcopy(program)
        compiled.statements = compiler.block(compiled.statements, _Scope(), global_scope=True)
        compiler.add_definitions(compiled)
    except SourceCompilationError as exc:
        if expanded:
            raise SourceCompilationError('expanded subroutine source: ' + str(exc)) from exc
        raise
    compiled.version = compiled.version or '3.0'
    return editor.finish(program.version), compiled


def inline_source(source, *, program=None, max_inline_statements=DEFAULT_MAX_INLINE_STATEMENTS, width=None):
    """Expand quantum subroutines and leave every other statement as written.

    Returns the new text and its AST; both are the inputs if nothing was expanded.
    """
    program = openqasm3.parse(source) if program is None else program
    try:
        source, program, _ = inline_subroutines(
            source, program, _SourceEditor(source), max_inline_statements=max_inline_statements, width=width,
        )
    except InliningError as exc:
        raise SourceCompilationError(str(exc)) from exc
    return source, program


def compile_clifford_t_source(source, **kwargs):
    """Return compiled source, retaining the spelling of classical statements."""
    return compile_clifford_t_source_with_ast(source, **kwargs)[0]
