"""Eliminate measurement results after their last read without enumerating paths.

Each matched measurement and correction becomes its unconditional quantum
channel. This preserves correlations with later measurements. Only the cost
of this correction uses its marginal probability; no independence is assumed.
"""

from dataclasses import dataclass

from qasmviz_expected import Event, Path, probability_one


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


@dataclass(eq=False)
class Sample:
    wire: int
    key: object


@dataclass
class Choice:
    key: object
    branches: tuple  # false, true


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
        end = last_read[index]
        index += 1
        common, branches = [], ([], [])
        while index <= end and isinstance(items[index], Quantum):
            common.append(items[index])
            index += 1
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


def execute(items, budget, marginals=None):
    path = Path()
    for item in items:
        budget.spend()
        if isinstance(item, Quantum):
            _count(path, item.counts)
            for event in item.events:
                path.record(event, budget)
            continue
        sample, common, branches = item
        wire = sample.wire
        probability = path.facts.probability(wire) if path.facts is not None else None
        if probability is None:
            probability = probability_one(path.history, wire, budget)
        if marginals is not None:
            marginals[sample] = probability
        path.count('measurements')
        _count(path, common.counts)
        for outcome, branch in enumerate(branches):
            _count(path, branch.counts, probability if outcome else 1 - probability)
        touched = {q for event in common.events for q in event.wires}
        touched.update(q for branch in branches for event in branch.events for q in event.wires)
        path.record(Event('instrument', (wire,) + tuple(sorted(touched - {wire})),
                          (common.events, tuple(branch.events for branch in branches))), budget)
    return [path]
