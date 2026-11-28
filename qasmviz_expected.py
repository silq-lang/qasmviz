"""Bounded exact expected counts; no state vectors or floating-point proofs.

Measurement observables are pulled backwards as sparse sums of Hermitian
Paulis with coefficients in Q(sqrt(2)). All work limits are shared by one
analysis, including classical execution and every probability query.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
import math


class NotEasy(ValueError):
    """This analysis cannot establish the expectation within its limits."""


class WorkLimit(NotEasy):
    """The shared analysis budget is exhausted."""


class SymbolicPhase(NotEasy):
    """A parameterized gate might still admit a zero-expectation proof."""


@dataclass(frozen=True)
class Limits:
    steps: int | None = None
    steps_per_input: int = 64
    paths: int = 64
    history: int | None = None
    terms: int = 32
    qubits: int = 4096
    iterations: int = 64
    depth: int = 32
    integer_bits: int = 4096
    coefficient_bits: int = 256


@dataclass
class Budget:
    limits: Limits = field(default_factory=Limits)
    steps: int = 0
    paths: int = 1
    input_size: int = 0

    @property
    def step_limit(self):
        return (self.limits.steps if self.limits.steps is not None else
                256 + self.limits.steps_per_input * self.input_size)

    @property
    def remaining(self):
        return self.step_limit - self.steps

    def input(self, count=1):
        self.input_size += count

    def spend(self, count=1):
        if self.steps + count > self.step_limit:
            raise WorkLimit('analysis work limit reached')
        self.steps += count

    def fork(self):
        if self.paths >= self.limits.paths:
            raise NotEasy('classical path limit reached')
        self.paths += 1
        self.spend()

    def depth(self, depth):
        if depth > self.limits.depth:
            raise NotEasy('analysis nesting limit reached')


@dataclass(frozen=True)
class PartialWord:
    value: int
    known: int

    def extract(self, indices):
        result = 0
        for i, bit in enumerate(indices):
            if not (self.known >> bit) & 1:
                raise NotEasy('classical bit is unknown')
            result |= ((self.value >> bit) & 1) << i
        return result

    def updated(self, indices, value):
        result, known = self.value, self.known
        for i, bit in enumerate(indices):
            mask = 1 << bit
            known |= mask
            result = (result | mask) if (value >> i) & 1 else (result & ~mask)
        return PartialWord(result, known)


@dataclass(frozen=True)
class Event:
    kind: str
    wires: tuple
    value: object = None
    known: tuple | None = None


@dataclass(frozen=True)
class History:
    event: Event
    previous: object
    length: int

    def __len__(self):
        return self.length

    def __reversed__(self):
        node = self
        while isinstance(node, History):
            yield node.event
            node = node.previous
        yield from reversed(node)


@dataclass
class Path:
    probability: Fraction = Fraction(1)
    values: dict = field(default_factory=dict)
    scopes: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    history: object = ()
    exit: str = 'normal'
    facts: object = None
    track: bool = True
    layers: list | None = None
    unknown_probability: str | None = None

    def layer(self, wires, weight, t_weight):
        if self.layers is not None:
            self.layers.append((tuple(wires), weight, t_weight))

    def copy(self):
        return Path(self.probability, dict(self.values), [dict(s) for s in self.scopes],
                    dict(self.counts), self.history, self.exit,
                    self.facts.copy() if self.facts is not None else None, self.track,
                    list(self.layers) if self.layers is not None else None, self.unknown_probability)

    def count(self, name, value=1):
        old = self.counts.get(name, 0)
        self.counts[name] = None if value is None or old is None else old + value

    def record(self, event, budget):
        budget.spend()
        if budget.limits.history is not None and len(self.history) >= budget.limits.history:
            raise NotEasy('quantum history limit reached')
        if self.track:
            if self.facts is None:
                from qasmviz_expected_basis import BasisFacts
                self.facts = BasisFacts()
            self.facts.apply(event, self.history, budget)
            event = replace(event, known=(self.facts.unknown, self.facts.ones))
        self.history = History(event, self.history, len(self.history) + 1)


ONE = (Fraction(1), Fraction(0))
ZERO = (Fraction(0), Fraction(0))


def _add_term(terms, word, coefficient, budget):
    old = terms.get(word, ZERO)
    value = old[0] + coefficient[0], old[1] + coefficient[1]
    if value == ZERO:
        terms.pop(word, None)
    else:
        if word not in terms and len(terms) >= budget.limits.terms:
            raise NotEasy('measurement expression limit reached')
        if any(max(abs(v.numerator).bit_length(), v.denominator.bit_length())
               > budget.limits.coefficient_bits for v in value):
            raise NotEasy('exact arithmetic size limit reached')
        terms[word] = value


def _scale(value, factor):
    return value[0] * factor, value[1] * factor


def reduce_known(terms, known, budget):
    if known is None:
        return terms
    unknown, ones = known
    output = {}
    for (x, z), coefficient in terms.items():
        budget.spend()
        if not x & ~unknown:
            sign = -1 if (z & ones).bit_count() % 2 else 1
            _add_term(output, (x, z & unknown), _scale(coefficient, sign), budget)
    return output


@lru_cache(maxsize=32)
def _clifford_action(name, arity):
    # The existing named-gate tables contain signed, exact tableau actions.
    # Invert the forward permutation for U^dagger P U.
    from qasmviz_basis import _action, _GATES
    if name not in _GATES or _GATES[name].num_qubits != arity:
        return None
    forward = _action(name, tuple(range(arity)), arity)
    inverse = [0] * len(forward)
    for before, after in enumerate(forward):
        inverse[after] = before
    return inverse


_CCX = (
    ('h', (2,)), ('cx', (1, 2)), ('tdg', (2,)), ('cx', (0, 2)),
    ('t', (2,)), ('cx', (1, 2)), ('tdg', (2,)), ('cx', (0, 2)),
    ('t', (1,)), ('t', (2,)), ('h', (2,)), ('cx', (0, 1)),
    ('t', (0,)), ('tdg', (1,)), ('cx', (0, 1)),
)
_CS = (('t', (0,)), ('t', (1,)), ('cx', (0, 1)), ('tdg', (1,)), ('cx', (0, 1)))
_CSDG = tuple(({'t': 'tdg', 'tdg': 't'}.get(g, g), qs) for g, qs in _CS)
_CCZ = (('h', (2,)),) + _CCX + (('h', (2,)),)


def t_layer_weight(name, wires, cost):
    # Multi-qubit source gates count once for logical depth. Schedule the
    # individual T gates of the chosen ancilla-free circuit for T-depth.
    if cost == 3 and len(wires) == 2 and name.split('_o')[0] in ('cs', 'csdg', 'cp', 'cu1'):
        word = _CS
    elif cost == 7 and len(wires) == 3 and name.split('_o')[0] in ('ccx', 'ccz'):
        word = _CCX
    else:
        return cost
    return tuple((tuple(wires[i] for i in indices), int(g in ('t', 'tdg'))) for g, indices in word)


_DIAGONAL = frozenset(('diagonal', 'rz', 'p', 'u1', 'cp', 'cu1', 'crz', 'cs', 'csdg', 'ccz'))
_AXES = {'rx': 'x', 'ry': 'y', 'rxx': 'xx', 'ryy': 'yy', 'rzz': 'zz', 'rzx': 'zx'}
_PHASE_WORDS = ((), ('t',), ('s',), ('s', 't'), ('z',), ('z', 't'), ('sdg',), ('tdg',))


def quarter_turns(angle):
    """Recognize the canonical float for k*pi/4, modulo eight."""
    unit = math.pi / 4
    if isinstance(angle, int):
        return 0 if angle == 0 else None
    # Reject magnitudes where neighboring canonical angles could be
    # ambiguous. Reconstruct the literal with no tolerance.
    if not isinstance(angle, float) or not math.isfinite(angle) or math.ulp(angle) >= unit / 2:
        return None
    k = round(angle / unit)
    return k % 8 if angle == k * unit else None


def canonical_phase(name, wires, angle):
    """Interpret exactly matching canonical pi literals; never use a tolerance."""
    quarter = quarter_turns(angle)
    if quarter is None:
        return None
    if name in ('p', 'u1', 'rz'):
        return tuple(Event('gate', tuple(wires), (word,)) for word in _PHASE_WORDS[quarter]), quarter % 2
    if name in _AXES and len(wires) == len(_AXES[name]):
        if quarter == 0:
            return (), 0
        # Rotate each Pauli axis to Z, then compute its parity on the last
        # wire. Conjugating a single phase rotation this way preserves its
        # T-count; its scalar global phase cancels in every probability.
        basis = []
        for axis, wire in zip(_AXES[name], wires):
            if axis == 'y':
                basis.append(('sdg', (wire,)))
            if axis in 'xy':
                basis.append(('h', (wire,)))
        if len(wires) == 2:
            basis.append(('cx', tuple(wires)))
        inverse = {'h': 'h', 'sdg': 's', 'cx': 'cx'}
        word = basis + [(g, (wires[-1],)) for g in _PHASE_WORDS[quarter]]
        word.extend((inverse[g], qs) for g, qs in reversed(basis))
        return tuple(Event('gate', qs, (g,)) for g, qs in word), quarter % 2
    if name in ('cp', 'cu1') and len(wires) == 2:
        if quarter in (0, 4):
            return (() if quarter == 0 else (Event('gate', tuple(wires), ('cz',)),)), 0
        if quarter in (2, 6):
            return (Event('gate', tuple(wires), ('cs' if quarter == 2 else 'csdg',)),), 3
    return None


def euler_model(name, wires, arguments):
    """U(theta, phi, lambda) in time order, up to a scalar global phase."""
    if name == 'u2' and len(arguments) == 2:
        theta = math.pi / 2
        phi, lam = arguments
    elif name in ('U', 'u', 'u3') and len(arguments) == 3:
        theta, phi, lam = arguments
    else:
        return None
    events, cost = [], 0
    for axis, angle in (('rz', lam), ('ry', theta), ('rz', phi)):
        exact = canonical_phase(axis, wires, angle)
        if exact is None:
            # Keeping the axis still permits proofs based on commutation.
            events.append(Event('gate', tuple(wires), (axis,)))
            cost = None
        else:
            events.extend(exact[0])
            if cost is not None:
                cost += exact[1]
    return tuple(events), cost


def _pull_gate(terms, name, wires, budget):
    mask = sum(1 << q for q in wires)
    output = {}
    arity = len(wires)
    for (x, z), coefficient in terms.items():
        budget.spend()
        if not (x | z) & mask:
            _add_term(output, (x, z), coefficient, budget)
            continue
        if name in ('t', 'tdg'):
            bit = 1 << wires[0]
            if not x & bit:
                _add_term(output, (x, z), coefficient, budget)
                continue
            half_root = coefficient[1], coefficient[0] / 2
            _add_term(output, (x, z), half_root, budget)
            sign = (1 if z & bit else -1) * (1 if name == 't' else -1)
            _add_term(output, (x, z ^ bit), _scale(half_root, sign), budget)
            continue
        # Arbitrary angles are allowed only when commutation proves they have
        # no effect on this observable. Never round an angle to a Clifford.
        if name in _DIAGONAL and not x & mask:
            _add_term(output, (x, z), coefficient, budget)
            continue
        if name in _AXES:
            axes = _AXES[name]
            ax = sum(1 << q for q, axis in zip(wires, axes) if axis in 'xy')
            az = sum(1 << q for q, axis in zip(wires, axes) if axis in 'yz')
            if ((x & az).bit_count() + (z & ax).bit_count()) % 2 == 0:
                _add_term(output, (x, z), coefficient, budget)
                continue
        if name in ('ccx', 'ccz', 'cs', 'csdg'):
            if name == 'ccx':
                controls, target = mask ^ (1 << wires[-1]), 1 << wires[-1]
                if not x & controls and not z & target:
                    _add_term(output, (x, z), coefficient, budget)
                    continue
            word = {'ccx': _CCX, 'ccz': _CCZ, 'cs': _CS, 'csdg': _CSDG}[name]
            expanded = {(x, z): coefficient}
            for g, positions in reversed(word):
                expanded = _pull_gate(expanded, g, tuple(wires[i] for i in positions), budget)
            for pauli, value in expanded.items():
                _add_term(output, pauli, value, budget)
            continue
        if name in _DIAGONAL or name in _AXES:
            raise SymbolicPhase(f'unsupported gate in measurement dependencies: {name}')
        action = _clifford_action(name, arity) if arity <= 2 else None
        if action is None:
            raise NotEasy(f'unsupported gate in measurement dependencies: {name}')
        code = sum(((x >> q) & 1) << i | ((z >> q) & 1) << (arity + i)
                   for i, q in enumerate(wires))
        code = action[code]
        nx = (x & ~mask) | sum(((code >> i) & 1) << q for i, q in enumerate(wires))
        nz = (z & ~mask) | sum(((code >> (arity + i)) & 1) << q for i, q in enumerate(wires))
        sign = -1 if code >> (2 * arity) else 1
        _add_term(output, (nx, nz), _scale(coefficient, sign), budget)
    return output


def _pull_event(terms, event, budget):
    if event.kind == 'gate':
        return _pull_gate(terms, event.value[0], event.wires, budget)
    if event.kind == 'instrument':
        common, branches = event.value
        # Summing the outcomes gives a trace-preserving local channel. Its
        # adjoint fixes every Pauli that is identity on the entire channel.
        budget.spend(len(event.wires) + len(terms))
        touched = sum(1 << q for q in event.wires)
        active, output = {}, {}
        for word, coefficient in terms.items():
            destination = active if (word[0] | word[1]) & touched else output
            destination[word] = coefficient
        if not active:
            return terms
        for outcome, branch in enumerate(branches):
            pulled = active
            for item in reversed(branch):
                pulled = _pull_event(pulled, item, budget)
            for item in reversed(common):
                pulled = _pull_event(pulled, item, budget)
            # Unnormalized projectors sum to the complete, trace-preserving
            # measurement/feedback channel. Do not divide by outcome odds.
            pulled = _pull_event(pulled, Event('measure', event.wires, (outcome, Fraction(1))), budget)
            for word, value in pulled.items():
                _add_term(output, word, value, budget)
        return output
    output = {}
    bit = 1 << event.wires[0]
    for (x, z), coefficient in terms.items():
        budget.spend()
        if x & bit:
            continue
        if event.kind == 'reset':
            _add_term(output, (x, z & ~bit), coefficient, budget)
        elif event.kind == 'discard':
            _add_term(output, (x, z), coefficient, budget)
        else:
            outcome, probability = event.value
            value = _scale(coefficient, 1 / (2 * probability))
            _add_term(output, (x, z), value, budget)
            _add_term(output, (x, z ^ bit), _scale(value, -1 if outcome else 1), budget)
    return output


def _rational_probability(history, wire, budget):
    terms = {(0, 1 << wire): ONE}
    constant = ZERO
    for event in reversed(history):
        terms = reduce_known(terms, event.known, budget)
        identity = terms.pop((0, 0), ZERO)
        constant = constant[0] + identity[0], constant[1] + identity[1]
        if not terms:
            break
        terms = _pull_event(terms, event, budget)
    # Every declared qubit starts in |0>. X/Y terms have zero expectation.
    expectation = constant
    for (x, _), value in terms.items():
        budget.spend()
        if not x:
            expectation = expectation[0] + value[0], expectation[1] + value[1]
    if expectation[1]:
        raise NotEasy('measurement probability is not rational')
    probability = (1 - expectation[0]) / 2
    if not 0 <= probability <= 1:
        raise RuntimeError('inconsistent exact measurement probability')
    return probability


def _zero_expectation(history, wire, budget):
    """Prove zero for every possible coefficient of unknown diagonal phases.

    Overapproximate Pauli support only: a proof succeeds when every surviving
    word has zero expectation in |0...0>. No cancellation or approximate angle
    is assumed. This covers function ancillas even with arbitrary phase gates.
    """
    words = {(0, 1 << wire)}
    budget.spend(len(history))
    history = list(reversed(history))
    history.reverse()
    touched, prefix_masks = 0, []
    for event in history:
        budget.spend(len(event.wires))
        touched |= sum(1 << q for q in event.wires)
        prefix_masks.append(touched)
    for index in range(len(history) - 1, -1, -1):
        event = history[index]
        output = set()
        for x, z in words:
            budget.spend()
            if event.known is not None:
                unknown, _ = event.known
                if x & ~unknown:
                    continue
                z &= unknown
            # An untouched input wire is still an independent |0>. Its X/Y
            # factor proves zero regardless of operations on the other wires.
            if x & ~prefix_masks[index]:
                continue
            if event.kind == 'gate':
                name, = event.value
                mask = sum(1 << q for q in event.wires)
                if name in _DIAGONAL and x & mask:
                    if len(event.wires) >= budget.limits.terms.bit_length():
                        raise NotEasy('measurement expression limit reached')
                    images = ((x, z ^ sum(1 << q for i, q in enumerate(event.wires) if (subset >> i) & 1))
                              for subset in range(1 << len(event.wires)))
                elif name in _AXES:
                    axes = _AXES[name]
                    ax = sum(1 << q for q, axis in zip(event.wires, axes) if axis in 'xy')
                    az = sum(1 << q for q, axis in zip(event.wires, axes) if axis in 'yz')
                    images = [(x, z)]
                    if ((x & az).bit_count() + (z & ax).bit_count()) % 2:
                        images.append((x ^ ax, z ^ az))
                else:
                    images = _pull_gate({(x, z): ONE}, name, event.wires, budget)
            elif event.kind == 'instrument':
                # The exact channel may itself prove zero. Symbolic phases
                # within a feedback channel conservatively stop this proof.
                images = _pull_event({(x, z): ONE}, event, budget)
            else:
                bit = 1 << event.wires[0]
                images = [] if x & bit else ([(x, z & ~bit)] if event.kind == 'reset'
                                             else [(x, z)] if event.kind == 'discard'
                                             else [(x, z), (x, z ^ bit)])
            for word in images:
                budget.spend()
                if word == (0, 0):
                    return False
                output.add(word)
                if len(output) > budget.limits.terms:
                    raise NotEasy('measurement expression limit reached')
        words = output
        if not words:
            return True
    return all(x for x, _ in words)


def probability_one(history, wire, budget):
    """Return an exact rational Born probability, or stop this analysis."""
    if not budget.input_size:
        budget.input(len(history))
    try:
        return _rational_probability(history, wire, budget)
    except SymbolicPhase:
        if _zero_expectation(history, wire, budget):
            return Fraction(1, 2)
        raise


def measure(path, wire, budget):
    probability = path.facts.probability(wire) if path.facts is not None else None
    if probability is None:
        probability = probability_one(path.history, wire, budget)
    outcomes = [(bit, probability if bit else 1 - probability) for bit in (0, 1)]
    outcomes = [(bit, p) for bit, p in outcomes if p]
    if len(outcomes) == 2:
        budget.fork()
    result = []
    for bit, p in outcomes:
        if len(outcomes) == 1:
            branch = path
        else:
            budget.spend(len(path.values) + len(path.counts) + sum(map(len, path.scopes)))
            if path.facts is not None:
                budget.spend(path.facts.copy_size())
            branch = path.copy()
        branch.probability *= p
        branch.count('measurements')
        if p != 1:  # An already certain measurement does not change the state.
            branch.record(Event('measure', (wire,), (bit, p)), budget)
        result.append((branch, bit))
    return result


def apply_retry(path, trial, measured_wire, repeat_on, budget):
    """Sum a geometric retry and retain its success-conditioned output state."""
    fresh = set()
    for event in trial.events:
        budget.spend(1 + len(event.wires))
        if event.kind == 'reset':
            fresh.update(event.wires)
        elif event.kind != 'gate' or any(q not in fresh for q in event.wires):
            raise NotEasy('retry trial must reset each qubit before use')
    if measured_wire not in fresh:
        raise NotEasy('retry trial must reset the measured qubit')

    # The only trial write is to the guard. After failure its entry value
    # is restored, and resets remove all quantum correlations with earlier
    # attempts. One successful trial therefore represents the exit state.
    for event in trial.events:
        path.record(event, budget)
    p = path.facts.probability(measured_wire)
    if p is None:
        p = probability_one(path.history, measured_wire, budget)
    success = 1 - p if repeat_on else p
    if not success:
        raise NotEasy('retry has zero probability of terminating')
    for name, value in trial.counts.items():
        path.count(name, None if value is None else value / success)
    path.count('measurements', 1 / success)
    if success != 1:
        path.record(Event('measure', (measured_wire,), (int(not repeat_on), success)), budget)
    # Eventual success has probability one. The incoming path weight stays
    # unchanged, including when a different earlier measurement enabled it.


def gate(path, name, wires, budget, t_cost, *, count=True):
    budget.spend(len(wires))
    if len(set(wires)) != len(wires):
        raise NotEasy('overlapping gate operands')
    if count:
        path.count('gate-count')
        path.count('gate:' + name)
        path.count('t-count', t_cost)
        if len(wires) == 2:
            path.count('2q-count')
        if name == 'cx':
            path.count('cx-count')
    path.record(Event('gate', tuple(wires), (name,)), budget)


def attach_expected_counts(result, execute, *, limits=None, unknown_t_gates=()):
    """Add expectations without changing conservative bounds or depths.

If execution stops early, discard all partial execution totals. Only exact
point bounds from the existing analysis remain usable as expectations.
"""
    metrics = {key: value for key, value in result.items()
               if isinstance(value, dict) and set(value) == {'lower', 'upper'}}
    metrics.update({'gate:' + name: bound for name, bound in result['gate-counts'].items()})
    expected = {key: Fraction(b['lower']) if b['lower'] == b['upper'] else None
                for key, b in metrics.items()}
    reason = None
    unknown = {key for key, value in expected.items() if value is None}
    if unknown == {'t-count'} and any(
            result['gate-counts'][name]['lower'] > 0 for name in unknown_t_gates if name in result['gate-counts']):
        # A mandatory gate with unknown cost at every occurrence makes the
        # total unknown. Occurrences of one name can have different angles.
        reason = 'some gate costs are unknown'
    elif unknown:
        budget = Budget(limits or Limits())
        try:
            if result['width'] > budget.limits.qubits:
                raise NotEasy('qubit limit reached')
            if result.get('clbits', 0) > budget.limits.integer_bits:
                raise NotEasy('classical size limit reached')
            paths = execute(budget)
            if sum(path.probability for path in paths) != 1:
                raise RuntimeError('incomplete expected-cost execution')
            for key in expected:
                values = [path.counts.get(key, 0) for path in paths]
                if all(value is not None for value in values):
                    expected[key] = sum((path.probability * value for path, value in zip(paths, values)), Fraction())
            if any(value is None for value in expected.values()):
                reason = next((p.unknown_probability for p in paths if p.unknown_probability),
                              'some gate costs are unknown')
        except NotEasy as exc:
            reason = str(exc)
    def encode(value):
        return None if value is None else {'numerator': value.numerator, 'denominator': value.denominator}
    report = {key: encode(value) for key, value in expected.items() if not key.startswith('gate:')}
    report['gate-counts'] = {key[5:]: encode(value) for key, value in expected.items() if key.startswith('gate:')}
    report['status'] = ('exact' if all(v is not None for v in expected.values()) else
                        'partial' if any(v is not None for v in expected.values()) else 'unavailable')
    report['initial-state'] = 'zero'
    if reason is not None:
        report['reason'] = reason
    result['expected-counts'] = report
    return result
