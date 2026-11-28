"""Bounded classical execution of Qiskit circuits for exact expected counts."""

import operator
from itertools import count

from qiskit.circuit import (
    Barrier, BoxOp, BreakLoopOp, CASE_DEFAULT, ClassicalRegister, Clbit, ContinueLoopOp,
    ControlledGate, ControlFlowOp, Delay, ForLoopOp, Gate, IfElseOp, Measure, Reset, Store, SwitchCaseOp, WhileLoopOp,
)
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import GlobalPhaseGate, get_standard_gate_name_mapping

from qasmviz_expected import Event, NotEasy, PartialWord, Path, apply_retry, canonical_phase, euler_model, gate, measure, quarter_turns, t_layer_weight
from qasmviz_expected_stream import BitCopy, Choice, Quantum, Sample, UnsupportedStream, execute, plan, resolve_copies


_STANDARD = get_standard_gate_name_mapping()
_BINARY = {
    'BIT_AND': operator.and_, 'BIT_OR': operator.or_, 'BIT_XOR': operator.xor,
    'EQUAL': operator.eq, 'NOT_EQUAL': operator.ne, 'LESS': operator.lt,
    'LESS_EQUAL': operator.le, 'GREATER': operator.gt, 'GREATER_EQUAL': operator.ge,
}
_UINT_ARITHMETIC = {'ADD': operator.add, 'SUB': operator.sub, 'MUL': operator.mul, 'DIV': operator.floordiv}


def standard_gate_name(operation):
    name = operation.name.split('_o')[0] if isinstance(operation, ControlledGate) else operation.name
    standard = _STANDARD.get(name)
    return name if standard is not None and operation.base_class is standard.base_class else None


def circuit_t_weight(operation, wires, cost):
    if cost not in (3, 7) or len(wires) < 2:
        return cost
    name = standard_gate_name(operation)
    if name is None or (name in ('cp', 'cu1') and quarter_turns(operation.params[0]) not in (2, 6)):
        return cost
    return t_layer_weight(name, wires, cost)


def literal_guard(condition):
    if isinstance(condition, expr.Value) and isinstance(condition.type, types.Bool):
        return bool(condition.value)
    return None


def reachable_blocks(operation):
    if isinstance(operation, IfElseOp):
        condition = literal_guard(operation.condition)
        if condition is not None:
            index = int(not condition)
            return operation.blocks[index:index + 1]
    return operation.blocks


class Executor:
    def __init__(self, circuit, t_cost, budget):
        self.circuit, self.t_cost, self.budget = circuit, t_cost, budget

    @staticmethod
    def retry_shape(operation):
        body = operation.blocks[0].data
        return (bool(body) and body[-1].operation.base_class is Measure and
                any(inst.operation.base_class is Reset for inst in body[:-1]) and
                all(isinstance(inst.operation, Gate) or inst.operation.base_class in (Reset, Barrier)
                    for inst in body[:-1]))

    def preflight(self):
        pending = [(self.circuit, 0)]
        while pending:
            circuit, depth = pending.pop()
            self.budget.depth(depth)
            self.budget.input(len(circuit.data))
            if len(circuit.data) > self.budget.remaining:
                raise NotEasy('analysis work limit reached')
            for instruction in circuit.data:
                self.budget.spend()
                operation = instruction.operation
                if isinstance(operation, WhileLoopOp) and literal_guard(operation.condition) is False:
                    continue
                if isinstance(operation, WhileLoopOp) and not self.retry_shape(operation):
                    raise NotEasy('unsupported expectation construct: while loop')
                if isinstance(operation, ForLoopOp):
                    try:
                        count = len(operation.params[0])
                    except OverflowError as exc:
                        raise NotEasy('loop iteration limit reached') from exc
                    if count > self.budget.limits.iterations:
                        raise NotEasy('loop iteration limit reached')
                if isinstance(operation, ControlFlowOp):
                    blocks = reachable_blocks(operation)
                    if len(blocks) > self.budget.remaining:
                        raise NotEasy('analysis work limit reached')
                    pending.extend((block, depth + 1) for block in blocks)

    def prepare(self):
        self.preflight()
        self.budget.input(self.circuit.num_qubits + self.circuit.num_clbits)
        self.budget.spend(self.circuit.num_qubits + self.circuit.num_clbits)
        qmap = {q: i for i, q in enumerate(self.circuit.qubits)}
        cmap = {c: i for i, c in enumerate(self.circuit.clbits)}
        return qmap, cmap

    def run(self, *, partial=False, marginals=None):
        qmap, cmap = self.prepare()
        try:
            stream = plan(self.stream(qmap, cmap), self.budget)
        except UnsupportedStream:
            pass
        else:
            return execute(stream, self.budget, marginals, partial=partial)
        return self.block(self.circuit, [Path()], qmap, cmap)

    def condition_bit(self, condition, cmap, depth=0):
        """Accept a single bit, its negation, or equality to a Boolean."""
        self.budget.spend()
        self.budget.depth(depth)
        if isinstance(condition, Clbit):
            return cmap[condition], True
        if isinstance(condition, ClassicalRegister) and len(condition) == 1:
            return cmap[condition[0]], True
        if isinstance(condition, tuple) and condition[1] in (0, 1):
            key, polarity = self.condition_bit(condition[0], cmap, depth + 1)
            return key, polarity == bool(condition[1])
        if isinstance(condition, expr.Var):
            if isinstance(condition.type, types.Bool) and not isinstance(condition.var, (Clbit, ClassicalRegister)):
                return condition.var, True
            return self.condition_bit(condition.var, cmap, depth + 1)
        if (isinstance(condition, expr.Index) and isinstance(condition.target, expr.Var)
                and isinstance(condition.target.var, ClassicalRegister)
                and isinstance(condition.index, expr.Value)):
            register, index = condition.target.var, condition.index.value
            if isinstance(index, int) and 0 <= index < len(register):
                return cmap[register[index]], True
        if isinstance(condition, expr.Cast) and isinstance(condition.type, types.Bool):
            return self.condition_bit(condition.operand, cmap, depth + 1)
        if isinstance(condition, expr.Binary) and condition.op.name in ('LOGIC_AND', 'LOGIC_OR'):
            identity = condition.op.name == 'LOGIC_AND'
            for literal, other in ((condition.left, condition.right), (condition.right, condition.left)):
                if literal_guard(literal) is identity:
                    return self.condition_bit(other, cmap, depth + 1)
        if isinstance(condition, expr.Unary) and condition.op.name == 'LOGIC_NOT':
            key, polarity = self.condition_bit(condition.operand, cmap, depth + 1)
            return key, not polarity
        if isinstance(condition, expr.Binary) and condition.op.name in ('EQUAL', 'NOT_EQUAL'):
            left, right = condition.left, condition.right
            if isinstance(left, expr.Value):
                left, right = right, left
            if isinstance(right, expr.Value) and right.value in (0, 1):
                key, polarity = self.condition_bit(left, cmap, depth + 1)
                return key, (polarity == bool(right.value)) == (condition.op.name == 'EQUAL')
        raise UnsupportedStream()

    def quantum(self, instructions, qmap, cmap, timing):
        path = Path(track=False, layers=[] if timing else None)
        for instruction in instructions:
            self.budget.spend()
            operation = instruction.operation
            if isinstance(operation, (ControlFlowOp, Store, Measure)):
                raise UnsupportedStream()
            self.instruction(instruction, path, qmap, cmap, 0)
        return Quantum.capture(path)

    def stream(self, qmap, cmap, *, timing=False):
        ordinals, items = count(), []
        has_copies = False
        for instruction in self.circuit.data:
            self.budget.spend()
            operation = instruction.operation
            if operation.base_class is Measure:
                if len(instruction.qubits) != 1 or len(instruction.clbits) != 1:
                    raise UnsupportedStream()
                items.append(Sample(qmap[instruction.qubits[0]], cmap[instruction.clbits[0]], next(ordinals)))
            elif isinstance(operation, Store):
                source, positive = self.condition_bit(operation.rvalue, cmap)
                target, _ = self.condition_bit(operation.lvalue, cmap)
                items.append(BitCopy(source, target, positive))
                has_copies = True
            elif isinstance(operation, WhileLoopOp) and literal_guard(operation.condition) is False:
                continue
            elif isinstance(operation, IfElseOp):
                known = literal_guard(operation.condition)
                if known is None:
                    key, polarity = self.condition_bit(operation.condition, cmap)
                branches = []
                for block in reachable_blocks(operation):
                    branches.append(self.quantum(block.data,
                        {q: qmap[outer] for q, outer in zip(block.qubits, instruction.qubits)},
                        {c: cmap[outer] for c, outer in zip(block.clbits, instruction.clbits)}, timing))
                if known is not None:
                    items.extend(branches)
                    continue
                if len(branches) == 1:
                    branches.append(Quantum((), {}))
                items.append(Choice(key, tuple(reversed(branches)) if polarity else tuple(branches)))
            else:
                item = self.quantum((instruction,), qmap, cmap, timing)
                if item.events or item.counts or item.layers:
                    items.append(item)
        return resolve_copies(items, self.budget) if has_copies else items

    def read(self, value, path, cmap, depth=0):
        self.budget.spend()
        self.budget.depth(depth)
        if isinstance(value, tuple):
            return self.read(value[0], path, cmap, depth + 1) == value[1]
        if isinstance(value, Clbit):
            key = cmap[value]
            if key not in path.values:
                raise NotEasy('classical input is unknown')
            return path.values[key]
        if isinstance(value, ClassicalRegister):
            if len(value) > self.budget.limits.integer_bits:
                raise NotEasy('classical size limit reached')
            return sum(int(self.read(bit, path, cmap, depth + 1)) << i for i, bit in enumerate(value))
        if isinstance(value, expr.Value):
            if not isinstance(value.value, (bool, int)):
                raise NotEasy('unsupported classical literal')
            if abs(value.value).bit_length() > self.budget.limits.integer_bits:
                raise NotEasy('classical size limit reached')
            return value.value
        if isinstance(value, expr.Var):
            if isinstance(value.var, (Clbit, ClassicalRegister)):
                return self.read(value.var, path, cmap, depth + 1)
            raw = path.values.get(value.var)
            if raw is None or isinstance(raw, PartialWord):
                raise NotEasy('classical input is unknown')
            return raw
        if isinstance(value, expr.Index):
            index = self.index(value, path, cmap, depth)
            if isinstance(value.target, expr.Var):
                target = value.target.var
                if isinstance(target, ClassicalRegister):
                    return self.read(target[index], path, cmap, depth + 1)
                partial = path.values.get(target)
                if isinstance(partial, PartialWord):
                    return bool(partial.extract((index,)))
            return bool((self.read(value.target, path, cmap, depth + 1) >> index) & 1)
        if isinstance(value, expr.Cast):
            raw = self.read(value.operand, path, cmap, depth + 1)
            if isinstance(value.type, types.Bool):
                return bool(raw)
            if isinstance(value.type, types.Uint) and value.type.width <= self.budget.limits.integer_bits:
                if 0 <= raw < (1 << value.type.width):
                    return int(raw)
            raise NotEasy('unsupported classical cast')
        if isinstance(value, expr.Unary):
            raw = self.read(value.operand, path, cmap, depth + 1)
            if value.op.name == 'LOGIC_NOT':
                return not raw
            if value.op.name == 'BIT_NOT' and isinstance(value.type, types.Bool):
                return not raw
            if value.op.name == 'BIT_NOT' and isinstance(value.type, types.Uint):
                if value.type.width > self.budget.limits.integer_bits:
                    raise NotEasy('classical size limit reached')
                return raw ^ ((1 << value.type.width) - 1)
        if isinstance(value, expr.Binary):
            left = self.read(value.left, path, cmap, depth + 1)
            name = value.op.name
            if name == 'LOGIC_AND' and not left:
                return False
            if name == 'LOGIC_OR' and left:
                return True
            right = self.read(value.right, path, cmap, depth + 1)
            if name in ('LOGIC_AND', 'LOGIC_OR'):
                return bool(right)
            if name in _BINARY:
                return _BINARY[name](left, right)
            if isinstance(value.type, types.Uint):
                width = value.type.width
                if width > self.budget.limits.integer_bits:
                    raise NotEasy('classical size limit reached')
                if name in ('SHIFT_LEFT', 'SHIFT_RIGHT'):
                    if right < 0:
                        raise NotEasy('negative classical shift count')
                    if right >= width:
                        return 0
                    if name == 'SHIFT_RIGHT':
                        return left >> right
                    return (left << right) & ((1 << width) - 1)
                if name in _UINT_ARITHMETIC:
                    if name == 'DIV' and not right:
                        raise NotEasy('classical division by zero')
                    result = _UINT_ARITHMETIC[name](left, right)
                    if result < 0 or result.bit_length() > width:
                        raise NotEasy('classical arithmetic exceeds its unsigned width')
                    return result
        raise NotEasy('unsupported classical expression')

    def index(self, node, path, cmap, depth):
        index = self.read(node.index, path, cmap, depth + 1)
        width = node.target.type.width
        if width > self.budget.limits.integer_bits or not 0 <= index < width:
            raise NotEasy('classical index out of range or width limit reached')
        return index

    def write(self, target, value, path, cmap):
        if isinstance(target, expr.Index) and isinstance(target.target, expr.Var):
            index = self.index(target, path, cmap, 0)
            var = target.target.var
            if isinstance(var, ClassicalRegister):
                path.values[cmap[var[index]]] = bool(value)
            else:
                full = (1 << target.target.type.width) - 1
                old = path.values.get(var, PartialWord(0, 0))
                word = old if isinstance(old, PartialWord) else PartialWord(old, full)
                word = word.updated((index,), value)
                path.values[var] = word.value if word.known == full else word
            return
        if isinstance(target, expr.Var):
            target = target.var
        if isinstance(target, Clbit):
            path.values[cmap[target]] = bool(value)
        elif isinstance(target, ClassicalRegister):
            for i, bit in enumerate(target):
                path.values[cmap[bit]] = bool((value >> i) & 1)
        elif not isinstance(target, expr.Expr):
            path.values[target] = value
        else:
            raise NotEasy('unsupported classical assignment target')

    def block(self, circuit, paths, qmap, cmap, depth=0):
        self.budget.depth(depth)
        for instruction in circuit.data:
            next_paths = []
            for path in paths:
                self.budget.spend()
                if path.exit == 'normal':
                    next_paths.extend(self.instruction(instruction, path, qmap, cmap, depth))
                else:
                    next_paths.append(path)
            paths = next_paths
            if all(path.exit != 'normal' for path in paths):
                break
        return paths

    def subblock(self, block, instruction, paths, qmap, cmap, depth):
        return self.block(block, paths,
                          {q: qmap[outer] for q, outer in zip(block.qubits, instruction.qubits)},
                          {c: cmap[outer] for c, outer in zip(block.clbits, instruction.clbits)}, depth + 1)

    def retry(self, instruction, path, qmap, cmap):
        operation = instruction.operation
        try:
            key, repeat_on = self.condition_bit(operation.condition, cmap)
        except UnsupportedStream as exc:
            raise NotEasy('unsupported retry condition') from exc
        if not self.read(operation.condition, path, cmap):
            return
        body = operation.blocks[0]
        qubits = {q: qmap[outer] for q, outer in zip(body.qubits, instruction.qubits)}
        clbits = {c: cmap[outer] for c, outer in zip(body.clbits, instruction.clbits)}
        measured = body.data[-1]
        if len(measured.clbits) != 1 or clbits[measured.clbits[0]] != key or len(measured.qubits) != 1:
            raise NotEasy('retry measurement must write the guard')
        trial = self.quantum(body.data[:-1], qubits, clbits, False)
        apply_retry(path, trial, qubits[measured.qubits[0]], repeat_on, self.budget)
        path.values[key] = not repeat_on

    def instruction(self, instruction, path, qmap, cmap, depth):
        operation = instruction.operation
        if isinstance(operation, IfElseOp):
            index = 0 if self.read(operation.condition, path, cmap) else 1
            if index == len(operation.blocks):
                return [path]
            return self.subblock(operation.blocks[index], instruction, [path], qmap, cmap, depth)
        if isinstance(operation, SwitchCaseOp):
            value, default = self.read(operation.target, path, cmap), None
            for labels, block in operation.cases_specifier():
                if value in labels:
                    return self.subblock(block, instruction, [path], qmap, cmap, depth)
                if CASE_DEFAULT in labels:
                    default = block
            return self.subblock(default, instruction, [path], qmap, cmap, depth) if default is not None else [path]
        if isinstance(operation, WhileLoopOp):
            if literal_guard(operation.condition) is not False:
                self.retry(instruction, path, qmap, cmap)
            return [path]
        if isinstance(operation, ForLoopOp):
            paths, finished = [path], []
            for _ in operation.params[0]:
                body = self.subblock(operation.blocks[0], instruction, paths, qmap, cmap, depth)
                paths = []
                for current in body:
                    if current.exit == 'break':
                        current.exit = 'normal'
                        finished.append(current)
                    else:
                        current.exit = 'normal'
                        paths.append(current)
                if not paths:
                    break
            return finished + paths
        if isinstance(operation, BoxOp):
            return self.subblock(operation.blocks[0], instruction, [path], qmap, cmap, depth)
        if isinstance(operation, (BreakLoopOp, ContinueLoopOp)):
            path.exit = 'break' if isinstance(operation, BreakLoopOp) else 'continue'
            return [path]
        if isinstance(operation, ControlFlowOp):
            raise NotEasy(f'unsupported expectation control flow: {operation.name}')
        if isinstance(operation, Store):
            self.write(operation.lvalue, self.read(operation.rvalue, path, cmap), path, cmap)
            return [path]
        wires = tuple(qmap[q] for q in instruction.qubits)
        if operation.name == 'measure':
            if operation.base_class is not Measure or len(wires) != 1 or len(instruction.clbits) != 1:
                raise NotEasy('unsupported measurement instruction')
            outcomes = measure(path, wires[0], self.budget)
            for branch, value in outcomes:
                branch.values[cmap[instruction.clbits[0]]] = bool(value)
            return [branch for branch, _ in outcomes]
        if operation.name == 'reset':
            if operation.base_class is not Reset:
                raise NotEasy('unsupported reset instruction')
            for wire in wires:
                path.layer((wire,), 1, 0)
                path.count('resets')
                path.record(Event('reset', (wire,)), self.budget)
            return [path]
        if operation.base_class is Delay and path.layers is not None:
            raise UnsupportedStream()
        if operation.base_class is Barrier:
            path.layer(wires, 0, 0)
        if operation.base_class in (Barrier, Delay, GlobalPhaseGate):
            return [path]
        if instruction.clbits or not wires:
            raise NotEasy('unsupported instruction with classical effects')
        if not isinstance(operation, Gate):
            raise NotEasy('unsupported quantum instruction')
        name = standard_gate_name(operation) or 'unsupported:' + operation.name
        path.count('gate-count')
        path.count('gate:' + operation.name)
        normalized = (canonical_phase(name, wires, operation.params[0])
                      if len(operation.params) == 1 else euler_model(name, wires, operation.params))
        # Quantum normalization must not override the bounds' cost model.
        cost = self.t_cost(operation)
        path.count('t-count', cost)
        if path.layers is not None:
            path.layer(wires, 1, circuit_t_weight(operation, wires, cost))
        if len(wires) == 2:
            path.count('2q-count')
        if operation.name == 'cx':
            path.count('cx-count')
        open_controls = []
        if not name.startswith('unsupported:') and isinstance(operation, ControlledGate):
            open_controls = [wires[i] for i in range(operation.num_ctrl_qubits) if not (operation.ctrl_state >> i) & 1]
        for wire in open_controls:
            gate(path, 'x', (wire,), self.budget, None, count=False)
        if normalized is None:
            gate(path, name, wires, self.budget, None, count=False)
        else:
            for event in normalized[0]:
                path.record(event, self.budget)
        for wire in reversed(open_controls):
            gate(path, 'x', (wire,), self.budget, None, count=False)
        return [path]


def execute_circuit(circuit, t_cost, budget, marginals=None):
    return Executor(circuit, t_cost, budget).run(partial=True, marginals=marginals)
