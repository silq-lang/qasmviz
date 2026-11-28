"""Cost supported logical source gates when Qiskit cannot import classical code."""

from collections import ChainMap
from dataclasses import dataclass, replace
from itertools import product

from openqasm3 import ast

from qasmviz_constants import BIT_FUNCTIONS, ConstantEvaluationError, ConstantEvaluator, Scalar
from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_depth import SerialMetrics
from qasmviz_expected import Budget, Event, NotEasy, Path, WorkLimit, canonical_phase, euler_model
from qasmviz_expected_qasm import Cell, Executor, io_variable, selected
from qasmviz_indices import bit_indices, scalar_index
from qasmviz_loops import nodes


_ARITY = dict.fromkeys(('id', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'p', 'rx', 'ry', 'rz', 'U', 'u1', 'u2', 'u3'), 1)
_ARITY.update(dict.fromkeys(('cx', 'cy', 'cz', 'swap', 'cp'), 2))
_ARITY['ccx'] = 3


@dataclass(frozen=True)
class OriginalGate:
    name: str
    t_cost: int | None
    events: tuple


def angle_value(argument, evaluator):
    try:
        angle = evaluator.evaluate(argument)
    except ConstantEvaluationError:
        return None
    if angle.kind not in ('int', 'uint', 'float'):
        raise NotEasy('rotation angle must be numeric')
    return angle.value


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
        name = {'gphase': 'p', 'x': 'cx', 'y': 'cy', 'z': 'cz', 'p': 'cp',
                's': 'cs', 'sdg': 'csdg', 'cx': 'ccx', 'cz': 'ccz'}.get(name)
        if phase:
            # diag(exp(i*a), 1) and P(-a) differ by a scalar phase only.
            sign = -1 if open_control else 1
            open_control = False
    arity = _ARITY.get(name)
    if statement.modifiers and name in ('cs', 'csdg', 'ccz'):
        arity = 3 if name == 'ccz' else 2
    if arity != len(statement.qubits):
        return None
    wires = tuple(range(arity))
    events = (Event('gate', wires, (name,)),)
    cost = {'ccx': 7, 'ccz': 7, 'cs': 3, 'csdg': 3}.get(name, int(name in ('t', 'tdg')))
    if name in ('p', 'u1', 'rx', 'ry', 'rz', 'cp'):
        if len(arguments) != 1:
            return None
        cost = None
        value = angle_value(arguments[0], evaluator)
        if value is not None:
            normalized = canonical_phase(name, wires, sign * value)
            if normalized is not None:
                events, cost = normalized
    elif name in ('U', 'u2', 'u3'):
        normalized = euler_model(name, wires, [angle_value(arg, evaluator) for arg in arguments])
        if normalized is None:
            return None
        events, cost = normalized
    elif arguments:
        return None
    if open_control:
        flip = (Event('gate', (0,), ('x',)),)
        events = flip + events + flip
        name += '_o2' if name in ('ccx', 'ccz') else '_o0'
    return OriginalGate(name, cost, events)


class SourceValidator:
    def __init__(self, program):
        self.budget = Budget()
        self.executor = Executor(program, self.budget)
        self.models = {}
        self.serial = SerialMetrics()
        self.standard_gates = False

    def expression(self, expression, env):
        function_names = set()
        for node in nodes(expression):
            self.budget.spend()
            if (isinstance(node, ast.FunctionCall) and node.name.name in BIT_FUNCTIONS
                    and node.name.name not in env.values):
                function_names.add(id(node.name))
                continue
            if isinstance(node, (ast.FunctionCall, ast.DurationOf, ast.QuantumMeasurement)):
                raise NotEasy('unsupported classical expression in source cost analysis')
            if isinstance(node, ast.Identifier) and id(node) not in function_names:
                if node.name not in env.values:
                    ConstantEvaluator({}).evaluate(node)  # Only a built-in constant can resolve.
                elif env.values[node.name].type == 'qubits':
                    raise NotEasy('quantum operand in classical expression')

    def measurement(self, operand, target, env, bindings):
        wires = self.executor.wires(operand, env)
        for wire in wires:
            self.serial.touch('depth', (wire,))
        if target is not None:
            name, indices = selected(target, env, self.budget)
            if (not isinstance(env.values[name].type, ast.BitType) or len(wires) != len(indices)
                    or not isinstance(bindings[name], ConstantEvaluationError)):
                raise NotEasy('measurement target type or width mismatch')

    def gate_selections(self, stmt, env):
        try:
            yield from self.executor.gate_wires(stmt, env)
            return
        except WorkLimit:
            raise
        except (NotEasy, ConstantEvaluationError):
            pass

        def is_bit(name):
            cell = env.values.get(name)
            return cell is not None and (isinstance(cell.type, ast.BoolType) or
                    isinstance(cell.type, ast.BitType) and cell.type.size is None)

        keys, choices = {}, []
        for wire in stmt.qubits:
            index = scalar_index(wire)
            selection = bit_indices(index, is_bit)
            if selection is None:
                actual = self.executor.wires(wire, env)
                if len(actual) != 1:
                    raise NotEasy('runtime gate requires scalar operands')
                choices.append((None, actual))
                continue
            key, indices = selection
            cell = env.values.get(wire.name.name)
            if (cell is None or cell.type != 'qubits' or
                    any(not -len(cell.value) <= i < len(cell.value) for i in indices)):
                raise NotEasy('runtime wire may be out of range')
            position = keys.setdefault(key, len(keys))
            choices.append((position, tuple(cell.value[i] for i in indices)))
        if not keys:
            raise NotEasy('unresolved gate operands')
        # The logical source gate table caps the arity at three. Repeated
        # reads of one selector share its bit in every candidate assignment.
        for values in product((0, 1), repeat=len(keys)):
            self.budget.spend(1 + len(choices))
            yield tuple(wires[0 if key is None else values[key]] for key, wires in choices)

    def gate_models(self, stmt, angles, env):
        from qasmviz_qasm3 import parameter_names, predicate_variants
        names = [name for name in parameter_names(stmt, env.values)
                 if not isinstance(angles.bindings.get(name), Scalar)]
        if len(names) == 1:
            bit, = names
            kind = env.values[bit].type
            if isinstance(kind, ast.BoolType) or (isinstance(kind, ast.BitType) and kind.size is None):
                arms = []
                for value in (True, False):
                    bindings = angles.bindings.new_child({bit: Scalar(value, 'bool')})
                    arms.append(original_gate(stmt, ConstantEvaluator(bindings, env.values)))
                if None in arms:
                    raise NotEasy('unsupported source gate')
                if arms[0] != arms[1]:
                    yes, no = replace(stmt), replace(stmt)
                    self.models[id(yes)], self.models[id(no)] = arms
                    return ast.BranchingStatement(ast.Identifier(bit), [yes], [no]), arms
                self.models[id(stmt)] = arms[0]
                return stmt, arms[:1]
        found = predicate_variants(stmt, names, env.values)
        if found is not None:
            guard, (yes, no) = found
            arms = original_gate(yes, angles), original_gate(no, angles)
            if None in arms:
                raise NotEasy('unsupported source gate')
            self.models[id(yes)], self.models[id(no)] = arms
            return ast.BranchingStatement(guard, [yes], [no]), arms
        model = original_gate(stmt, angles)
        if model is None:
            raise NotEasy('unsupported source gate')
        self.models[id(stmt)] = model
        return stmt, (model,)

    def block(self, statements, outer, constants, *, top=False, loop=False, iterator=None):
        env = Path(values=outer.new_child(), track=False)
        bindings = constants.new_child()
        angles = ConstantEvaluator(bindings, env.values)

        def declare(name):
            if name in env.values.maps[0]:
                raise NotEasy('duplicate declaration')
            # A local variable can shadow an enclosing constant or built-in.
            bindings[name] = ConstantEvaluationError(None, 'runtime classical binding')

        def nested(body, *, in_loop=loop, iterator=None):
            return self.block(body, env.values, bindings, loop=in_loop, iterator=iterator)

        if iterator is not None:
            name = iterator.identifier.name
            declare(name)
            env.values[name] = Cell(iterator.type)
        result = []
        for stmt in statements:
            result.append(stmt)
            self.budget.spend()
            if stmt.annotations:
                raise NotEasy('unsupported annotation')
            if isinstance(stmt, ast.IODeclaration):
                if not top:
                    raise NotEasy('input and output declarations must be global')
                stmt = io_variable(stmt)
            if isinstance(stmt, ast.Include):
                if not top or stmt.filename != 'stdgates.inc' or self.standard_gates:
                    raise NotEasy('unsupported include')
                self.standard_gates = True
            elif isinstance(stmt, (ast.QubitDeclaration, ast.AliasStatement)):
                if isinstance(stmt, ast.QubitDeclaration) and not top:
                    raise NotEasy('qubits must be declared globally')
                declare(stmt.qubit.name if isinstance(stmt, ast.QubitDeclaration) else stmt.target.name)
                self.executor.statement(stmt, env, 0)
            elif isinstance(stmt, (ast.ClassicalDeclaration, ast.ConstantDeclaration)):
                name = stmt.identifier.name
                init = stmt.init_expression
                if not isinstance(init, ast.QuantumMeasurement):
                    self.expression(init, env)
                declare(name)
                if isinstance(stmt, ast.ConstantDeclaration):
                    self.executor.statement(stmt, env, 0)
                    bindings[name] = env.values[name].value
                else:
                    self.executor.statement(replace(stmt, init_expression=None), env, 0)
                    if isinstance(init, ast.QuantumMeasurement):
                        self.measurement(init.qubit, stmt.identifier, env, bindings)
            elif isinstance(stmt, (ast.QuantumGate, ast.QuantumPhase)):
                if isinstance(stmt, ast.QuantumGate):
                    if not self.standard_gates or stmt.name.name in env.values:
                        raise NotEasy('unknown or shadowed gate')
                    self.expression(stmt.arguments, env)
                else:
                    self.expression(stmt.argument, env)
                    if not stmt.qubits and not stmt.modifiers:
                        continue
                result[-1], models = self.gate_models(stmt, angles, env)
                for wires in self.gate_selections(stmt, env):
                    self.budget.spend(len(wires))
                    for model in models:
                        self.serial.gate(wires, model.t_cost)
                    if len(set(wires)) != len(stmt.qubits):
                        raise NotEasy('overlapping gate operands')
            elif isinstance(stmt, ast.QuantumMeasurementStatement):
                self.measurement(stmt.measure.qubit, stmt.target, env, bindings)
            elif isinstance(stmt, (ast.QuantumBarrier, ast.QuantumReset)):
                operands = [stmt.qubits] if isinstance(stmt, ast.QuantumReset) else stmt.qubits
                for operand in operands:
                    wires = self.executor.wires(operand, env)
                    if isinstance(stmt, ast.QuantumReset):
                        for wire in wires:
                            self.serial.touch('depth', (wire,))
            elif isinstance(stmt, ast.ClassicalAssignment):
                self.expression(stmt.lvalue, env)
                self.expression(stmt.rvalue, env)
                name = stmt.lvalue.name
                name = name if isinstance(name, str) else name.name
                if name not in env.values or not isinstance(bindings[name], ConstantEvaluationError):
                    raise NotEasy('assignment requires a variable')
            elif isinstance(stmt, ast.BranchingStatement):
                self.expression(stmt.condition, env)
                result[-1] = replace(stmt, if_block=nested(stmt.if_block), else_block=nested(stmt.else_block))
            elif isinstance(stmt, ast.SwitchStatement):
                self.expression(stmt.target, env)
                cases = []
                for labels, case in stmt.cases:
                    self.expression(labels, env)
                    cases.append((labels, replace(case, statements=nested(case.statements))))
                default = stmt.default
                if default is not None:
                    default = replace(default, statements=nested(default.statements))
                result[-1] = replace(stmt, cases=cases, default=default)
            elif isinstance(stmt, ast.ForInLoop):
                self.expression(stmt.set_declaration, env)
                result[-1] = replace(stmt, block=nested(stmt.block, in_loop=True, iterator=stmt))
            elif isinstance(stmt, ast.WhileLoop):
                self.expression(stmt.while_condition, env)
                result[-1] = replace(stmt, block=nested(stmt.block, in_loop=True))
            elif isinstance(stmt, ast.CompoundStatement):
                result[-1] = replace(stmt, statements=nested(stmt.statements))
            elif not (isinstance(stmt, ast.EndStatement) or
                      (loop and isinstance(stmt, (ast.BreakStatement, ast.ContinueStatement)))):
                raise NotEasy('unsupported source statement')
        return result


def original_costs(program):
    from qasmviz_qasm3 import needs_source_compilation
    if not needs_source_compilation(program):
        return None
    validator = SourceValidator(program)
    try:
        validator.executor.preflight(require_easy=False)
        statements = validator.block(program.statements, ChainMap(), ChainMap(), top=True)
    except (NotEasy, ConstantEvaluationError):
        return None
    if not validator.standard_gates:
        return None
    return collect_dynamic_costs(replace(program, statements=statements), gate_models=validator.models,
                                 serial=validator.serial.witnesses.keys())
