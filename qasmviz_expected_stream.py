"""Eliminate measurement results after their last read without enumerating paths.

Each matched measurement and correction becomes its unconditional quantum
channel. This preserves correlations with later measurements. Only the cost
of this correction uses its marginal probability; no independence is assumed.
"""

from dataclasses import dataclass, field, replace
from itertools import chain

from qasmviz_expected import Event, NotEasy, Path, WorkLimit, probability_one


class UnsupportedStream(Exception):
    """Use the bounded classical executor for this control-flow structure."""


@dataclass
class Quantum:
    events: tuple
    counts: dict
    layers: tuple = ()

    @classmethod
    def capture(cls, path):
        result = cls(tuple(reversed(tuple(reversed(path.history)))), path.counts, tuple(path.layers or ()))
        path.history, path.counts = (), {}
        if path.layers is not None:
            path.layers.clear()
        return result


@dataclass(frozen=True)
class Sample:
    wire: int
    key: object
    # Independent count and timing streams share a measurement ordinal. A
    # manually constructed sample is unique unless given an ordinal.
    ordinal: object = field(default_factory=object)
    address: object = None


@dataclass
class Choice:
    key: object
    branches: tuple  # false, true
    address: object = None


@dataclass(frozen=True)
class BitCopy:
    source: object
    target: object
    positive: bool


def resolve_copies(items, budget):
    """Snapshot the measurement version and polarity at each assignment."""
    versions, result = {}, []
    for item in items:
        budget.spend()
        if isinstance(item, Sample) and item.key is not None:
            versions[item.key] = (item.ordinal, True)
            item = replace(item, key=item.ordinal, address=item.key)
        elif isinstance(item, BitCopy):
            if item.source not in versions:
                raise UnsupportedStream()
            key, positive = versions[item.source]
            versions[item.target] = (key, positive == item.positive)
        elif isinstance(item, Choice):
            if item.key not in versions:
                raise UnsupportedStream()
            key, positive = versions[item.key]
            arms = item.branches if positive else tuple(reversed(item.branches))
            item = Choice(key, arms, item.key)
        result.append(item)
    return result


@dataclass
class TerminalFeedback:
    acquisition: list
    corrections: list


def live_readouts(items, budget):
    """Yield only measurements whose value reaches a subsequent guard."""
    needed = set()
    for index in reversed(range(len(items))):
        budget.spend()
        item = items[index]
        if isinstance(item, Choice):
            needed.add(item.key)
        elif isinstance(item, Sample) and item.key in needed:
            needed.remove(item.key)
            yield index, item
    if needed:
        raise NotEasy('classical input is unknown')


def plan(items, budget):
    """Check all result lifetimes before doing any probability work."""
    versions, last_read = {}, {}
    for index, item in enumerate(items):
        budget.spend()
        if isinstance(item, Sample) and item.key is not None:
            versions[item.key] = index
        elif isinstance(item, Choice):
            if item.key not in versions:
                raise UnsupportedStream()
            last_read[versions[item.key]] = index

    # An unread (or overwritten) result still dephases its qubit. Treat
    # that channel as ordinary quantum work even inside another result's
    # lifetime, without splitting paths for its unused value.
    budget.spend(len(items))
    items = [Quantum((Event('discard', (step.wire,)),), {'measurements': 1})
             if isinstance(step, Sample) and i not in last_read else
             Quantum((), {}) if isinstance(step, BitCopy) else step
             for i, step in enumerate(items)]

    def combine(chunks):
        events, counts = [], Path()
        for chunk in chunks:
            budget.spend(len(chunk.events) + len(chunk.counts))
            events.extend(chunk.events)
            _count(counts, chunk.counts)
        return Quantum(tuple(events), counts.counts)

    last_sample = max(last_read, default=-1)
    output, index = [], 0
    while index < len(items):
        budget.spend()
        item = items[index]
        if isinstance(item, Quantum):
            output.append(item)
            index += 1
            continue
        if not isinstance(item, Sample):
            raise UnsupportedStream()
        start, end = index, last_read[index]
        index += 1
        common, branches = [], ([], [])
        while index <= end and isinstance(items[index], Quantum):
            common.append(items[index])
            index += 1
        if index <= end and isinstance(items[index], Sample):
            # No conditional operation precedes the last live readout in
            # this suffix. Its marginals can all be measured on the same
            # unconditional state, regardless of entanglement.
            budget.spend(len(items) - start)
            acquisition = items[start:last_sample + 1]
            if any(isinstance(step, Choice) for step in acquisition):
                raise UnsupportedStream()
            output.append(TerminalFeedback(acquisition, items[last_sample + 1:]))
            break
        while index <= end:
            step = items[index]
            if isinstance(step, Quantum):
                branches[0].append(step)
                branches[1].append(step)
            elif isinstance(step, Choice) and step.key == item.key:
                for outcome in (0, 1):
                    branches[outcome].append(step.branches[outcome])
            else:
                # Overlapping live measurements require their joint law.
                raise UnsupportedStream()
            index += 1
        output.append((item, combine(common), tuple(combine(b) for b in branches)))
    return output


def _count(path, counts, probability=1):
    if not probability:
        return
    for name, count in counts.items():
        path.count(name, None if count is None else probability * count)


def _choice_counts(path, branches, probability):
    left, right = (branch.counts for branch in branches)
    if probability is not None:
        _count(path, left, 1 - probability)
        _count(path, right, probability)
        return
    # An unresolved probability matters only to metrics that differ by arm.
    for name in left.keys() | right.keys():
        a, b = left.get(name, 0), right.get(name, 0)
        path.count(name, a if a == b else None)


def _probability(path, sample, budget, partial):
    known = path.facts.probability(sample.wire) if path.facts is not None else None
    if known is not None:
        return known
    try:
        return probability_one(path.history, sample.wire, budget)
    except WorkLimit:
        raise
    except NotEasy as exc:
        if not partial:
            raise
        path.unknown_probability = path.unknown_probability or str(exc)
        return None


def sample_probability(path, sample, budget, partial, marginals, required):
    if marginals is not None and sample in marginals:
        return marginals[sample]
    if required:
        value = _probability(path, sample, budget, partial)
    else:
        value = path.facts.probability(sample.wire) if path.facts is not None else 0
        if value is None:
            return None  # A later depth query can still ask for this marginal.
    if marginals is not None:
        marginals[sample] = value
    return value


def _terminal(path, batch, budget, marginals, need_marginals, partial):
    totals = {}
    for step in batch.corrections:
        budget.spend()
        if isinstance(step, Choice):
            if step.key not in totals:
                totals[step.key] = (Path(), Path())
            for total, arm in zip(totals[step.key], step.branches):
                _count(total, arm.counts)
        else:
            _count(path, step.counts)
    for step in batch.acquisition:
        budget.spend()
        if isinstance(step, Sample):
            branches = totals[step.key]
            required = need_marginals or branches[0].counts != branches[1].counts
            probability = sample_probability(path, step, budget, partial, marginals, required)
            _choice_counts(path, branches, probability)
            path.count('measurements')
            path.record(Event('discard', (step.wire,)), budget)
        else:
            _count(path, step.counts)
            for event in step.events:
                path.record(event, budget)


def _record_feedback(path, wire, probability, common, branches, budget):
    if probability in (0, 1):
        # A certain Z measurement leaves the joint state unchanged.
        for event in chain(common.events, branches[int(probability)].events):
            path.record(event, budget)
        return
    left, right = (arm.events for arm in branches)
    end = min(len(left), len(right))
    shared = 0
    while shared < end:
        budget.spend()
        if left[-1 - shared] != right[-1 - shared]:
            break
        shared += 1
    suffix = left[len(left) - shared:]
    if shared:
        left, right = left[:-shared], right[:-shared]
    if left or right:
        touched = {q for event in chain(common.events, left, right) for q in event.wires}
        path.record(Event('instrument', (wire,) + tuple(sorted(touched - {wire})),
                          (common.events, (left, right))), budget)
    else:
        # An unread result still dephases its qubit, even with equal arms.
        path.record(Event('discard', (wire,)), budget)
        for event in common.events:
            path.record(event, budget)
    for event in suffix:
        path.record(event, budget)


def execute(items, budget, marginals=None, *, partial=False, need_marginals=False):
    path = Path()
    for item in items:
        budget.spend()
        if isinstance(item, Quantum):
            _count(path, item.counts)
            for event in item.events:
                path.record(event, budget)
            continue
        if isinstance(item, TerminalFeedback):
            _terminal(path, item, budget, marginals, need_marginals, partial)
            continue
        sample, common, branches = item
        wire = sample.wire
        required = need_marginals or branches[0].counts != branches[1].counts
        probability = sample_probability(path, sample, budget, partial, marginals, required)
        path.count('measurements')
        _count(path, common.counts)
        _choice_counts(path, branches, probability)
        _record_feedback(path, wire, probability, common, branches, budget)
    return [path]
