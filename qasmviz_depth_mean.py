"""Exact means when a critical path can be proved without enumerating outcomes."""

from dataclasses import dataclass
from fractions import Fraction

from qasmviz_depth import advance, branch_clocks, measure_layer
from qasmviz_expected_stream import Choice, Sample


@dataclass(frozen=True)
class Layer:
    # The same expression ID denotes the same random variable, up to offset.
    expr: int
    offset: int
    low: int
    high: int
    mean: Fraction | None

    def __add__(self, n):
        if not n:
            return self
        return Layer(self.expr, self.offset + n, self.low + n, self.high + n,
                     None if self.mean is None else self.mean + n)


ZERO = Layer(0, 0, 0, 0, Fraction(0))


class Expressions:
    def __init__(self):
        self.ids = {}
        self.increments = {}

    def intern(self, term):
        return self.ids.setdefault(term, len(self.ids) + 1)

    def dominates(self, left, right):
        if left.low >= right.high:
            return True
        a, b = left.expr, right.expr
        gap = left.offset - right.offset
        # Cancel a common timing prefix. Each conditional increment lies
        # between zero and delta, regardless of the other outcomes. A short
        # ancestor walk keeps comparisons constant-work on long carry chains.
        for _ in range(8):
            if a == b:
                return gap >= 0
            newer = max(a, b)
            if newer not in self.increments:
                return False
            parent, delta = self.increments[newer]
            if a == newer:
                a, gap = parent, gap + min(0, delta)
            else:
                b, gap = parent, gap - max(0, delta)
        return a == b and gap >= 0

    def latest(self, values):
        candidate = max(values, key=lambda v: (v.high, v.low))
        if all(self.dominates(candidate, v) for v in values):
            return candidate
        # Different paths can win on different shots. Retain the expression
        # for later equality checks, but do not take the maximum of the means.
        term = ('max', frozenset((v.expr, v.offset) for v in values))
        return Layer(self.intern(term), 0, max(v.low for v in values), candidate.high, None)

    def choice(self, sample, probability, left, right):
        if probability == 0 or left == right:
            return left
        if probability == 1:
            return right
        lo, hi = min(left.low, right.low), max(left.high, right.high)
        if left.expr == right.expr:
            # Both arms are the same random depth plus different constants.
            # E[D + delta*b] uses only P(b), even when b depends on D.
            delta = right.offset - left.offset
            mean = None if left.mean is None or probability is None else left.mean + delta * probability
            expr = self.intern(('add', left.expr, sample, delta))
            self.increments[expr] = (left.expr, delta)
            return Layer(expr, left.offset, lo, hi, mean)
        term = ('if', sample, left.expr, left.offset, right.expr, right.offset)
        return Layer(self.intern(term), 0, lo, hi, None)


def expected_depth(items, metric, marginals, budget):
    expressions = Expressions()
    latest = expressions.latest
    clock, bits, versions = {}, {}, {}
    for item in items:
        budget.spend()
        if isinstance(item, Sample):
            measure_layer(clock, bits, item, metric, latest, ZERO)
            versions[item.key] = item
        elif isinstance(item, Choice):
            sample = versions.get(item.key, item.key)
            left, right = branch_clocks(clock, bits.get(item.key, ZERO), item.branches,
                                        metric, budget, latest, ZERO)
            for wire in left:
                clock[wire] = expressions.choice(sample, marginals.get(sample), left[wire], right[wire])
        else:
            advance(clock, item.layers, metric, budget, latest, ZERO)
    return latest(list(clock.values()) or [ZERO]).mean


def small_path_means(items, metrics, budget):
    """Resolve a nonlinear maximum for at most three observed measurements."""
    from qasmviz_expected import Event, NotEasy, Path, measure

    needed, live = set(), set()
    for index in reversed(range(len(items))):
        budget.spend()
        item = items[index]
        if isinstance(item, Choice):
            needed.add(item.key)
        elif isinstance(item, Sample) and item.key in needed:
            live.add(index)
            needed.remove(item.key)
            if len(live) > 3:  # At most eight schedules, checked before any forks.
                raise NotEasy('too many measurements for joint depth analysis')
    if needed:
        raise NotEasy('classical input is unknown')

    def copy_clocks(clocks):
        budget.spend(sum(len(clock) + len(ready) for clock, ready in clocks.values()))
        return {name: (clock.copy(), ready.copy()) for name, (clock, ready) in clocks.items()}

    paths = [(Path(), {name: ({}, {}) for name in metrics})]
    last = max(live, default=-1)
    for index, item in enumerate(items):
        following = []
        for state, clocks in paths:
            budget.spend()
            if isinstance(item, Sample):
                for name, (clock, ready) in clocks.items():
                    measure_layer(clock, ready, item, name)
                if index in live:
                    outcomes = measure(state, item.wire, budget)
                    for n, (child, bit) in enumerate(outcomes):
                        child.values[item.key] = bit
                        following.append((child, copy_clocks(clocks) if n else clocks))
                    continue
                if index < last:
                    state.record(Event('discard', (item.wire,)), budget)
            else:
                if isinstance(item, Choice):
                    outcome = state.values[item.key]
                    for name, (clock, ready) in clocks.items():
                        arms = branch_clocks(clock, ready[item.key], item.branches, name, budget)
                        clock.update(arms[outcome])
                    block = item.branches[outcome]
                else:
                    block = item
                    for name, (clock, _) in clocks.items():
                        advance(clock, block.layers, name, budget)
                if index < last:
                    for event in block.events:
                        state.record(event, budget)
            following.append((state, clocks))
        paths = following
    means = dict.fromkeys(metrics, Fraction(0))
    for state, clocks in paths:
        for name, (clock, _) in clocks.items():
            budget.spend(len(clock))
            means[name] += state.probability * max(clock.values(), default=0)
    return means
