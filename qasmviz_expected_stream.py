"""Eliminate measurement results after their last read without enumerating paths.

Each matched measurement and correction becomes its unconditional quantum
channel. This preserves correlations with later measurements. Only the cost
of this correction uses its marginal probability; no independence is assumed.
"""

from dataclasses import dataclass, field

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


@dataclass
class Choice:
    key: object
    branches: tuple  # false, true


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
             if isinstance(step, Sample) and i not in last_read else step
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


def sample_probability(path, sample, budget, partial, marginals):
    if marginals is None:
        return _probability(path, sample, budget, partial)
    if sample not in marginals:
        marginals[sample] = _probability(path, sample, budget, partial)
    return marginals[sample]


def _terminal(path, batch, budget, marginals, partial):
    by_key = {}
    for step in batch.acquisition:
        budget.spend()
        if isinstance(step, Sample):
            by_key[step.key] = sample_probability(path, step, budget, partial, marginals)
            path.count('measurements')
            path.record(Event('discard', (step.wire,)), budget)
        else:
            _count(path, step.counts)
            for event in step.events:
                path.record(event, budget)
    unresolved = {}
    for step in batch.corrections:
        budget.spend()
        if isinstance(step, Choice):
            probability = by_key[step.key]
            if probability is None:
                if step.key not in unresolved:
                    unresolved[step.key] = (Path(), Path())
                for total, arm in zip(unresolved[step.key], step.branches):
                    _count(total, arm.counts)
            else:
                _choice_counts(path, step.branches, probability)
        else:
            _count(path, step.counts)
    for branches in unresolved.values():
        _choice_counts(path, branches, None)


def execute(items, budget, marginals=None, *, partial=False):
    path = Path()
    for item in items:
        budget.spend()
        if isinstance(item, Quantum):
            _count(path, item.counts)
            for event in item.events:
                path.record(event, budget)
            continue
        if isinstance(item, TerminalFeedback):
            _terminal(path, item, budget, marginals, partial)
            continue
        sample, common, branches = item
        wire = sample.wire
        probability = sample_probability(path, sample, budget, partial, marginals)
        path.count('measurements')
        _count(path, common.counts)
        _choice_counts(path, branches, probability)
        touched = {q for event in common.events for q in event.wires}
        touched.update(q for branch in branches for event in branch.events for q in event.wires)
        path.record(Event('instrument', (wire,) + tuple(sorted(touched - {wire})),
                          (common.events, tuple(branch.events for branch in branches))), budget)
    return [path]
