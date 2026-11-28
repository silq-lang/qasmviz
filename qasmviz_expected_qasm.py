"""Small classical interpreter for expectations of compiled OpenQASM 3.

Only initialized scalar arithmetic, bit arrays and bounded control flow are
executed. Unsupported classical semantics stop expectation analysis; they do
not affect compilation or the conservative execution-count bounds.
"""

from dataclasses import dataclass, fields, replace
from itertools import count

from openqasm3 import ast

from qasmviz_constants import BIT_FUNCTIONS, ConstantEvaluationError, ConstantEvaluator, Scalar, bit_function
from qasmviz_expected import Event, NotEasy, PartialWord, Path, apply_retry, gate, measure, t_layer_weight
from qasmviz_expected_stream import BitCopy, Choice, Quantum, Sample, UnsupportedStream, execute, plan, resolve_copies
from qasmviz_indices import SelectionError, select_indices
from qasmviz_loops import iterations, nodes, while_induction


@dataclass(frozen=True)
class Cell:
    type: object
    value: object = None


def io_variable(statement):
    if not isinstance(statement.type, (ast.BitType, ast.BoolType, ast.IntType, ast.UintType, ast.FloatType)):
        raise NotEasy('unsupported input or output type')
    # No distribution or initial value is supplied by an I/O declaration.
    return ast.ClassicalDeclaration(statement.type, statement.identifier)


def word_width(cell):
    if isinstance(cell.type, (ast.BitType, ast.IntType, ast.UintType)) and cell.type.size is not None:
        if isinstance(cell.type.size, ast.IntegerLiteral):
            return cell.type.size.value
        if isinstance(cell.value, Scalar):
            return cell.value.width
    return None


def word_bits(cell, width):
    if isinstance(cell.value, PartialWord):
        return cell.value
    if cell.value is None:
        return PartialWord(0, 0)
    mask = (1 << width) - 1
    return PartialWord(cell.value.value & mask, mask)


class Evaluator(ConstantEvaluator):
    def __init__(self, path, budget):
        super().__init__({}, path.values.keys())
        self.path, self.budget, self.level = path, budget, 0

    def evaluate(self, node):
        self.budget.spend()
        self.level += 1
        self.budget.depth(self.level)
        try:
            value = super().evaluate(node)
            if value.kind == 'float':
                raise NotEasy('floating-point classical computation')
            return value
        finally:
            self.level -= 1

    def pack(self, values):
        self.budget.spend(len(values))
        if any(v is None for v in values):
            raise NotEasy('classical bit is unknown')
        return Scalar(sum(int(v.value) << i for i, v in enumerate(values)), 'bits', len(values))

    def _evaluate(self, node):
        if isinstance(node, ast.Identifier):
            cell = self.path.values.get(node.name)
            if cell is None or cell.value is None or isinstance(cell.value, PartialWord) or cell.type == 'qubits':
                raise NotEasy(f'classical value is unknown: {node.name}')
            return cell.value
        if isinstance(node, ast.BitstringLiteral):
            if not 1 <= node.width <= self.budget.limits.integer_bits:
                raise NotEasy('classical size limit reached')
            return Scalar(node.value, 'bits', node.width)
        if isinstance(node, ast.IndexExpression):
            name, indices = selected(node, self.path, self.budget)
            cell = self.path.values[name]
            width = word_width(cell)
            if width is None:
                raise NotEasy('unsupported classical indexing')
            return Scalar(word_bits(cell, width).extract(indices), 'bits', len(indices))
        if isinstance(node, ast.UnaryExpression) and node.op.name == '~':
            value = self.evaluate(node.expression)
            if value.kind in ('bits', 'uint') and value.width is not None:
                return Scalar(value.value ^ ((1 << value.width) - 1), value.kind, value.width)
            raise NotEasy('unsupported bitwise complement')
        if isinstance(node, ast.BinaryExpression) and node.op.name in ('&&', '||'):
            left = bool(self.evaluate(node.lhs).value)
            if (node.op.name == '&&' and not left) or (node.op.name == '||' and left):
                return Scalar(left, 'bool')
            return Scalar(bool(self.evaluate(node.rhs).value), 'bool')
        if isinstance(node, ast.FunctionCall):
            name = node.name.name
            if name in BIT_FUNCTIONS and name not in self.path.values:
                return bit_function(node, name, [self.evaluate(arg) for arg in node.arguments])
            raise NotEasy('classical function call')
        return super()._evaluate(node)

    @staticmethod
    def binary(node, op, left, right, *, float_mod=False):
        # Bit registers use unsigned bitwise operations but retain their
        # width and bit pattern across assignments and signed casts.
        bit_result = left.kind == 'bits' and op in ('&', '|', '^', '<<', '>>')
        left = replace(left, kind='uint') if left.kind == 'bits' else left
        right = replace(right, kind='uint') if right.kind == 'bits' else right
        result = ConstantEvaluator.binary(node, op, left, right, float_mod=float_mod)
        return replace(result, kind='bits') if bit_result else result

    def cast(self, type_node, value, *, explicit=False):
        if isinstance(type_node, ast.BitType):
            width = 1 if type_node.size is None else self.integer(type_node.size)
            if not 1 <= width <= self.budget.limits.integer_bits:
                raise NotEasy('classical size limit reached')
            if width == 1 and value.value in (0, 1) and value.width in (1, None):
                return Scalar(bool(value.value), 'bool')
            if value.kind in ('bits', 'int', 'uint') and value.width == width:
                return Scalar(value.value % (1 << width), 'bits', width)
            raise NotEasy('bit register cast width mismatch')
        if value.kind == 'bits' and isinstance(type_node, (ast.IntType, ast.UintType)):
            if type_node.size is None or self.integer(type_node.size) != value.width:
                raise NotEasy('bit register cast width mismatch')
            if isinstance(type_node, ast.IntType) and value.value >> (value.width - 1):
                value = Scalar(value.value - (1 << value.width), 'int', value.width)
        if not isinstance(type_node, (ast.BoolType, ast.IntType, ast.UintType)):
            raise NotEasy('unsupported classical type')
        return super().cast(type_node, value, explicit=explicit)


def selected(node, path, budget):
    """Resolve a one-dimensional identifier/slice without allocating by width."""
    budget.spend()
    if isinstance(node, ast.Identifier):
        name, index = node.name, None
    elif isinstance(node, ast.IndexedIdentifier) and len(node.indices) == 1:
        name, index = node.name.name, node.indices[0]
    elif isinstance(node, ast.IndexExpression) and isinstance(node.collection, ast.Identifier):
        name, index = node.collection.name, node.index
    else:
        raise NotEasy('unsupported indexed operand')
    cell = path.values.get(name)
    if cell is None:
        raise NotEasy(f'unknown operand: {name}')
    size = len(cell.value) if isinstance(cell.value, tuple) else 1
    width = word_width(cell)
    if width is not None and (index is not None or isinstance(cell.type, ast.BitType)):
        if width > budget.limits.integer_bits:
            raise NotEasy('classical size limit reached')
        size = width
    if isinstance(index, list):
        if len(index) != 1:
            raise NotEasy('multidimensional operand')
        index = index[0]
    evaluator = Evaluator(path, budget)
    limit = budget.limits.qubits if cell.type == 'qubits' else budget.limits.integer_bits
    if isinstance(index, ast.DiscreteSet) and len(index.values) > limit:
        raise NotEasy('operand size limit reached')
    try:
        indices = select_indices(index, size, evaluator)
    except SelectionError as exc:
        raise NotEasy(str(exc)) from exc
    if len(indices) > limit:
        raise NotEasy('operand size limit reached')
    budget.spend(len(indices))
    return name, indices


class Executor:
    def __init__(self, program, budget, gate_models=None):
        self.gate_models = gate_models or {}
        self.program, self.budget = program, budget
        self.qubits = 0
        self.definitions = {}
        self.inductions = {}

    @staticmethod
    def retry_shape(loop):
        body = loop.block
        if not body or not isinstance(body[-1], ast.QuantumMeasurementStatement):
            return False
        target = body[-1].target
        if not isinstance(target, ast.Identifier):
            return False
        # A fixed guard location is essential. An index computed from the
        # measurement itself could select a different bit on the next test.
        if any(isinstance(n, ast.IndexExpression) or
               (isinstance(n, ast.Identifier) and n.name != target.name)
               for n in nodes(loop.while_condition)):
            return False
        return (any(isinstance(s, ast.QuantumReset) for s in body[:-1]) and
                all(isinstance(s, (ast.QuantumGate, ast.QuantumPhase, ast.QuantumBarrier, ast.QuantumReset))
                    for s in body[:-1]))

    def preflight(self, *, require_easy=True):
        # Size the shared budget and reject hard constructs before probability work.
        pending = [(self.program, 0)]
        while pending:
            node, depth = pending.pop()
            self.budget.input()
            self.budget.spend()
            self.budget.depth(depth)
            if isinstance(node, ast.QubitDeclaration) and isinstance(node.size, ast.IntegerLiteral):
                self.budget.input(min(max(0, node.size.value), self.budget.limits.qubits))
            if isinstance(node, ast.BitType) and isinstance(node.size, ast.IntegerLiteral):
                self.budget.input(min(max(0, node.size.value), self.budget.limits.integer_bits))
            if (require_easy and isinstance(node, ast.BranchingStatement)
                    and isinstance(node.condition, ast.BooleanLiteral)):
                pending.append((node.if_block if node.condition.value else node.else_block, depth + 1))
                continue
            if require_easy and isinstance(node, ast.WhileLoop) and not self.retry_shape(node):
                if isinstance(node.while_condition, ast.BooleanLiteral) and not node.while_condition.value:
                    continue
                induction = while_induction(node)
                if induction is None:
                    raise NotEasy('unsupported expectation construct: WhileLoop')
                self.inductions[id(node)] = induction
            if require_easy and isinstance(node, ast.IODeclaration):
                io_variable(node)
            if require_easy and (isinstance(node, (ast.ExternDeclaration, ast.SubroutineDefinition))
                                 or isinstance(node, ast.FunctionCall) and node.name.name not in BIT_FUNCTIONS):
                raise NotEasy(f'unsupported expectation construct: {type(node).__name__}')
            if require_easy and isinstance(node, ast.ForInLoop):
                try:
                    count = iterations(node, {}).count
                except ConstantEvaluationError:
                    pass  # Runtime scalar values may still give a small loop.
                else:
                    if count > self.budget.limits.iterations:
                        raise NotEasy('loop iteration limit reached')
            if isinstance(node, ast.QASMNode):
                pending.extend((getattr(node, f.name), depth + 1) for f in fields(node) if f.name != 'span')
            elif isinstance(node, (list, tuple)):
                self.budget.input(len(node))
                if len(node) > self.budget.remaining:
                    raise NotEasy('analysis work limit reached')
                pending.extend((item, depth) for item in node)

    def run(self, *, partial=False, marginals=None):
        try:
            self.preflight()
            try:
                stream = plan(self.stream(), self.budget)
            except (UnsupportedStream, NotEasy, ConstantEvaluationError):
                # A speculative stream has no measurement values. The same
                # selector can resolve on a concrete path under this budget.
                self.qubits, self.definitions = 0, {}
            else:
                return execute(stream, self.budget, marginals, partial=partial)
            return self.block(self.program.statements, [Path()])
        except ConstantEvaluationError as exc:
            raise NotEasy(f'unsupported classical evaluation: {exc}') from exc

    def bit_key(self, node, path):
        name, indices = selected(node, path, self.budget)
        if not isinstance(path.values[name].type, ast.BitType) or len(indices) != 1:
            raise UnsupportedStream()
        return name, indices[0]

    def samples(self, operand, target, path, ordinals):
        wires = self.wires(operand, path)
        self.budget.spend(len(wires))
        if target is None:
            return [Sample(q, None, next(ordinals)) for q in wires]
        name, indices = selected(target, path, self.budget)
        if not isinstance(path.values[name].type, ast.BitType) or len(indices) != len(wires):
            raise NotEasy('measurement target type or width mismatch')
        return [Sample(q, (name, i), next(ordinals)) for q, i in zip(wires, indices)]

    def condition_bit(self, node, path):
        self.budget.spend()
        if isinstance(node, (ast.Identifier, ast.IndexExpression)):
            return self.bit_key(node, path), True
        if isinstance(node, ast.Cast) and isinstance(node.type, ast.BoolType):
            return self.condition_bit(node.argument, path)
        if isinstance(node, ast.BinaryExpression) and node.op.name in ('&&', '||'):
            identity = node.op.name == '&&'
            for literal, other in ((node.lhs, node.rhs), (node.rhs, node.lhs)):
                if isinstance(literal, ast.BooleanLiteral) and literal.value == identity:
                    return self.condition_bit(other, path)
        if isinstance(node, ast.UnaryExpression) and node.op.name == '!':
            key, polarity = self.condition_bit(node.expression, path)
            return key, not polarity
        if isinstance(node, ast.BinaryExpression) and node.op.name in ('==', '!='):
            left, right = node.lhs, node.rhs
            if isinstance(left, (ast.BooleanLiteral, ast.IntegerLiteral)):
                left, right = right, left
            if isinstance(right, (ast.BooleanLiteral, ast.IntegerLiteral)) and right.value in (0, 1):
                key, polarity = self.condition_bit(left, path)
                return key, (polarity == bool(right.value)) == (node.op.name == '==')
        raise UnsupportedStream()

    def quantum(self, statements, path):
        for statement in statements:
            self.budget.spend()
            if not isinstance(statement, (ast.QuantumGate, ast.QuantumPhase, ast.QuantumReset,
                                          ast.QuantumBarrier, ast.Include)):
                raise UnsupportedStream()
            self.statement(statement, path, 0)
        return Quantum.capture(path)

    def stream(self, *, timing=False):
        ordinals = count()
        has_copies = False
        path, items = Path(track=False, layers=[] if timing else None), []
        for statement in self.program.statements:
            self.budget.spend()
            if isinstance(statement, ast.IODeclaration):
                statement = io_variable(statement)
            if isinstance(statement, (ast.QubitDeclaration, ast.QuantumGateDefinition, ast.AliasStatement,
                                      ast.ConstantDeclaration)):
                self.statement(statement, path, 0)
            elif isinstance(statement, ast.ClassicalDeclaration):
                init = statement.init_expression
                if init is not None and not isinstance(statement.type, ast.BitType):
                    raise UnsupportedStream()
                self.statement(replace(statement, init_expression=None), path, 0)
                if isinstance(init, ast.QuantumMeasurement):
                    items.extend(self.samples(init.qubit, statement.identifier, path, ordinals))
                elif init is not None:
                    key, polarity = self.condition_bit(init, path)
                    items.append(BitCopy(key, self.bit_key(statement.identifier, path), polarity))
                    has_copies = True
            elif isinstance(statement, ast.ClassicalAssignment) and statement.op.name == '=':
                key, polarity = self.condition_bit(statement.rvalue, path)
                items.append(BitCopy(key, self.bit_key(statement.lvalue, path), polarity))
                has_copies = True
            elif isinstance(statement, ast.QuantumMeasurementStatement):
                items.extend(self.samples(statement.measure.qubit, statement.target, path, ordinals))
            elif (isinstance(statement, ast.WhileLoop) and isinstance(statement.while_condition, ast.BooleanLiteral)
                  and not statement.while_condition.value):
                continue
            elif isinstance(statement, ast.BranchingStatement):
                if isinstance(statement.condition, ast.BooleanLiteral):
                    body = statement.if_block if statement.condition.value else statement.else_block
                    items.append(self.quantum(body, path))
                    continue
                key, polarity = self.condition_bit(statement.condition, path)
                yes = self.quantum(statement.if_block, path)
                no = self.quantum(statement.else_block, path)
                items.append(Choice(key, (no, yes) if polarity else (yes, no)))
            else:
                item = self.quantum((statement,), path)
                if item.events or item.counts or item.layers:
                    items.append(item)
        return resolve_copies(items, self.budget) if has_copies else items

    def bind(self, path, name, cell):
        if path.scopes and name not in path.scopes[-1]:
            path.scopes[-1][name] = path.values.get(name)
        path.values[name] = cell

    def block(self, statements, paths, *, scoped=False, depth=0):
        self.budget.depth(depth)
        if scoped:
            for path in paths:
                path.scopes.append({})
        for statement in statements:
            next_paths = []
            for path in paths:
                self.budget.spend()
                next_paths.extend(self.statement(statement, path, depth) if path.exit == 'normal' else [path])
            paths = next_paths
            if all(path.exit != 'normal' for path in paths):
                break
        if scoped:
            for path in paths:
                for name, old in path.scopes.pop().items():
                    if old is None:
                        path.values.pop(name, None)
                    else:
                        path.values[name] = old
        return paths

    def wires(self, operand, path):
        if isinstance(operand, ast.Concatenation):
            return self.wires(operand.lhs, path) + self.wires(operand.rhs, path)
        name, indices = selected(operand, path, self.budget)
        cell = path.values[name]
        if cell.type != 'qubits':
            raise NotEasy('quantum operand is not a qubit')
        return tuple(cell.value[i] for i in indices)

    def assign(self, target, value, path):
        name, indices = selected(target, path, self.budget)
        cell = path.values[name]
        evaluator = Evaluator(path, self.budget)
        whole = isinstance(target, ast.Identifier)
        width = word_width(cell) if not whole or isinstance(cell.type, ast.BitType) else None
        if width is not None:
            if isinstance(value, tuple):
                if len(value) != len(indices):
                    raise NotEasy('classical assignment width mismatch')
                packed = evaluator.pack(value)
            else:
                packed = evaluator.cast(ast.BitType(ast.IntegerLiteral(len(indices))), value)
            if whole:
                word = Scalar(int(packed.value), 'bits', width)
            else:
                word = word_bits(cell, width).updated(indices, packed.value)
                if word.known == (1 << width) - 1:
                    kind = {ast.IntType: 'int', ast.UintType: 'uint', ast.BitType: 'bits'}[type(cell.type)]
                    sign = (1 << width) if kind == 'int' and word.value >> (width - 1) else 0
                    word = Scalar(word.value - sign, kind, width)
            path.values[name] = Cell(cell.type, word)
        else:
            if not isinstance(target, ast.Identifier):
                raise NotEasy('unsupported scalar assignment index')
            if isinstance(value, tuple):
                if len(value) != 1:
                    raise NotEasy('classical assignment width mismatch')
                value = value[0]
            path.values[name] = Cell(cell.type, evaluator.cast(cell.type, value))

    def measurement(self, operand, target, path):
        wires = self.wires(operand, path)
        if target is None:
            for wire in wires:
                path.record(Event('discard', (wire,)), self.budget)
            path.count('measurements', len(wires))
            return [path]
        _, indices = selected(target, path, self.budget)
        if len(wires) != len(indices):
            raise NotEasy('measurement target width mismatch')

        # A fork shares its already sampled prefix. Copying a growing tuple
        # at every step would be quadratic even for a deterministic register.
        outcomes = [(path, None)]
        for wire in wires:
            following = []
            for before, prefix in outcomes:
                for child, bit in measure(before, wire, self.budget):
                    following.append((child, (bit, prefix)))
            outcomes = following
        for child, prefix in outcomes:
            self.budget.spend(len(wires))
            values = [None] * len(wires)
            for i in reversed(range(len(wires))):
                bit, prefix = prefix
                values[i] = Scalar(bool(bit), 'bool')
            self.assign(target, tuple(values), child)
        return [child for child, _ in outcomes]

    def retry(self, loop, path):
        try:
            key, repeat_on = self.condition_bit(loop.while_condition, path)
        except UnsupportedStream as exc:
            raise NotEasy('unsupported retry condition') from exc
        if not Evaluator(path, self.budget).evaluate(loop.while_condition).value:
            return
        measurement = loop.block[-1]
        if key != (measurement.target.name, 0):
            raise NotEasy('retry measurement must write the guard')
        wires = self.wires(measurement.measure.qubit, path)
        if len(wires) != 1:
            raise NotEasy('retry requires one measured qubit')
        self.budget.spend(len(path.values))
        trial = self.quantum(loop.block[:-1], Path(values=path.values.copy(), track=False))
        apply_retry(path, trial, wires[0], repeat_on, self.budget)
        self.assign(measurement.target, Scalar(not repeat_on, 'bool'), path)

    def gate_wires(self, statement, path):
        operands = [self.wires(q, path) for q in statement.qubits]
        length = 0 if any(not operand for operand in operands) else max(map(len, operands), default=0)
        if not operands or any(len(q) not in (1, length) for q in operands):
            raise NotEasy('unsupported gate broadcast')
        for index in range(length):
            yield tuple(q[0] if len(q) == 1 else q[index] for q in operands)

    def quantum_gate(self, statement, path, depth=0, *, count=True):
        self.budget.depth(depth)
        model = self.gate_models.get(id(statement))
        name = statement.name.name if model is None else model.name
        cost = int(name in ('t', 'tdg')) if model is None else model.t_cost
        for wires in self.gate_wires(statement, path):
            if count:
                if path.layers is not None:
                    path.layer(wires, 1, t_layer_weight(name, wires, cost))
                path.count('gate-count')
                path.count('gate:' + name)
                path.count('t-count', cost)
                if len(wires) == 2:
                    path.count('2q-count')
                if name == 'cx':
                    path.count('cx-count')
            if model is not None:
                for event in model.events:
                    path.record(Event(event.kind, tuple(wires[i] for i in event.wires), event.value), self.budget)
            elif statement.modifiers or statement.arguments:
                # Compiled Clifford+T output has neither. A parameterized
                # diagonal can still be skipped by a commutation proof.
                diagonal = name in ('p', 'u1', 'rz', 'cp', 'cu1') and not statement.modifiers
                gate(path, 'diagonal' if diagonal else 'unsupported:' + name,
                     wires, self.budget, None, count=False)
            elif name in self.definitions:
                definition = self.definitions[name]
                if definition.arguments or len(definition.qubits) != len(wires):
                    raise NotEasy('parameterized gate definition')
                path.scopes.append({})
                for formal, wire in zip(definition.qubits, wires):
                    self.bind(path, formal.name, Cell('qubits', (wire,)))
                for item in definition.body:
                    self.budget.spend()
                    if isinstance(item, ast.QuantumGate):
                        self.quantum_gate(item, path, depth + 1, count=False)
                    elif not isinstance(item, ast.QuantumPhase) or item.modifiers or item.qubits:
                        raise NotEasy('unsupported gate definition body')
                for formal, old in path.scopes.pop().items():
                    if old is None:
                        path.values.pop(formal, None)
                    else:
                        path.values[formal] = old
            else:
                gate(path, name, wires, self.budget, None, count=False)

    def statement(self, statement, path, depth):
        if isinstance(statement, ast.IODeclaration):
            statement = io_variable(statement)
        evaluator = Evaluator(path, self.budget)
        if isinstance(statement, ast.QubitDeclaration):
            size = evaluator.integer(statement.size) if statement.size is not None else 1
            if size < 1 or self.qubits + size > self.budget.limits.qubits:
                raise NotEasy('qubit limit reached')
            self.budget.spend(size)
            self.bind(path, statement.qubit.name, Cell('qubits', tuple(range(self.qubits, self.qubits + size))))
            self.qubits += size
        elif isinstance(statement, ast.QuantumGateDefinition):
            self.definitions[statement.name.name] = statement
        elif isinstance(statement, ast.QuantumGate) or id(statement) in self.gate_models:
            self.quantum_gate(statement, path)
        elif isinstance(statement, ast.QuantumPhase):
            if statement.modifiers or statement.qubits:
                raise NotEasy('controlled phase in source expectation analysis')
        elif isinstance(statement, ast.QuantumMeasurementStatement):
            return self.measurement(statement.measure.qubit, statement.target, path)
        elif isinstance(statement, ast.QuantumReset):
            for wire in self.wires(statement.qubits, path):
                path.layer((wire,), 1, 0)
                path.count('resets')
                path.record(Event('reset', (wire,)), self.budget)
        elif isinstance(statement, ast.ConstantDeclaration) and isinstance(statement.type, ast.FloatType):
            # A compile-time angle can be retained without interpreting
            # runtime floating-point classical computation.
            bindings = {}
            for node in nodes(statement):
                self.budget.spend()
                if isinstance(node, ast.Identifier) and node.name in path.values:
                    value = path.values[node.name].value
                    if isinstance(value, Scalar):
                        bindings[node.name] = value
            constants = ConstantEvaluator(bindings, path.values.keys())
            value = constants.cast(statement.type, constants.evaluate(statement.init_expression))
            self.bind(path, statement.identifier.name, Cell(statement.type, value))
        elif isinstance(statement, (ast.ClassicalDeclaration, ast.ConstantDeclaration)):
            type_node = statement.type
            size = getattr(type_node, 'size', None)
            if size is not None:
                size = evaluator.integer(size)
                if not 1 <= size <= self.budget.limits.integer_bits:
                    raise NotEasy('classical size limit reached')
                type_node = type(type_node)(ast.IntegerLiteral(size))
            self.bind(path, statement.identifier.name, Cell(type_node))
            init = statement.init_expression
            if isinstance(init, ast.QuantumMeasurement):
                return self.measurement(init.qubit, statement.identifier, path)
            if init is not None:
                self.assign(statement.identifier, evaluator.evaluate(init), path)
        elif isinstance(statement, ast.ClassicalAssignment):
            value = evaluator.evaluate(statement.rvalue)
            if statement.op.name != '=':
                if not isinstance(statement.lvalue, ast.Identifier):
                    raise NotEasy('indexed compound assignment')
                value = evaluator.binary(statement, statement.op.name[:-1],
                                         evaluator.evaluate(statement.lvalue), value)
            self.assign(statement.lvalue, value, path)
        elif isinstance(statement, ast.AliasStatement):
            self.bind(path, statement.target.name, Cell('qubits', self.wires(statement.value, path)))
        elif isinstance(statement, ast.BranchingStatement):
            body = statement.if_block if evaluator.evaluate(statement.condition).value else statement.else_block
            return self.block(body, [path], scoped=True, depth=depth + 1)
        elif isinstance(statement, ast.WhileLoop):
            induction = self.inductions.get(id(statement))
            if induction is not None:
                start = evaluator.evaluate(statement.while_condition.lhs)
                steps = induction.count(statement, start, evaluator)
                if steps > self.budget.limits.iterations:
                    raise NotEasy('loop iteration limit reached')
                paths = [path]
                for _ in range(steps):
                    paths = self.block(statement.block, paths, scoped=True, depth=depth + 1)
                return paths
            if not isinstance(statement.while_condition, ast.BooleanLiteral) or statement.while_condition.value:
                self.retry(statement, path)
        elif isinstance(statement, ast.CompoundStatement):
            return self.block(statement.statements, [path], scoped=True, depth=depth + 1)
        elif isinstance(statement, ast.SwitchStatement):
            target = evaluator.evaluate(statement.target)
            if target.kind not in ('int', 'uint', 'bits', 'bool'):
                raise NotEasy('unsupported switch selector')
            value = target.value
            body = statement.default
            for labels, case in statement.cases:
                if value in [evaluator.integer(label) for label in labels]:
                    body = case
                    break
            return self.block(body.statements, [path], scoped=True, depth=depth + 1) if body else [path]
        elif isinstance(statement, ast.ForInLoop):
            self.budget.spend(len(path.values))
            bindings = {name: cell.value for name, cell in path.values.items() if isinstance(cell.value, Scalar)}
            space = iterations(statement, bindings, set(path.values))
            if space.count > self.budget.limits.iterations:
                raise NotEasy('loop iteration limit reached')
            paths, finished = [path], []
            for index in range(space.count):
                for current in paths:
                    current.scopes.append({})
                    self.bind(current, statement.identifier.name, Cell(statement.type, space.at(index)))
                body = self.block(statement.block, paths, depth=depth + 1)
                paths = []
                for current in body:
                    for name, old in current.scopes.pop().items():
                        if old is None:
                            current.values.pop(name, None)
                        else:
                            current.values[name] = old
                    if current.exit == 'break':
                        current.exit = 'normal'
                        finished.append(current)
                    elif current.exit == 'stop':
                        finished.append(current)
                    else:
                        current.exit = 'normal'
                        paths.append(current)
                if not paths:
                    break
            return finished + paths
        elif isinstance(statement, (ast.BreakStatement, ast.ContinueStatement, ast.EndStatement)):
            path.exit = {ast.BreakStatement: 'break', ast.ContinueStatement: 'continue', ast.EndStatement: 'stop'}[type(statement)]
        elif isinstance(statement, ast.QuantumBarrier):
            if path.layers is not None:
                wires = (tuple(q for operand in statement.qubits for q in self.wires(operand, path))
                         if statement.qubits else range(self.qubits))
                self.budget.spend(len(wires))
                path.layer(wires, 0, 0)
        elif not isinstance(statement, ast.Include):
            raise NotEasy(f'unsupported expectation statement: {type(statement).__name__}')
        return [path]


def execute_qasm(program, budget, marginals=None, gate_models=None):
    return Executor(program, budget, gate_models).run(partial=True, marginals=marginals)
