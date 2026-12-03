module feedback;

import basis_facts : BasisFacts, diagonal;
import exact : Rational;
import probability : AnalysisUnavailable, ProofBudget;
import schedule : LayerKind, ScheduleNode;

/// An additive cost may be unknown while independent metrics are exact.
struct FeedbackResult {
    Rational*[string] counts;
    Rational*[][ScheduleNode] marginals;
    bool[][ScheduleNode] independent;
    bool partial;
}

private struct Readout {
    ScheduleNode measurement;
    size_t index;
}

private struct BitValue {
    Readout source;
    bool inverted, constantKnown, constantBit;
}

private struct Arm {
    ulong[string] counts;
    bool diagonalOnly = true;
    bool unknownT;
}

private Arm summarize(ScheduleNode[] nodes, ProofBudget budget) {
    Arm result;
    foreach (node; nodes) {
        budget.spend(1);
        final switch (node.kind) {
            case LayerKind.gates:
                foreach (gate; node.events) result.diagonalOnly &= diagonal(gate.name);
                foreach (name, value; node.counts) result.counts[name] += value;
                result.unknownT |= node.unknownT;
                break;
            case LayerKind.fence: break;
            case LayerKind.reset:
                result.counts["resets"] += node.wires.length;
                result.diagonalOnly = false;
                break;
            case LayerKind.measure, LayerKind.choice, LayerKind.copy:
                throw new AnalysisUnavailable();
        }
    }
    return result;
}

struct ReadoutTrace {
    private BitValue[ScheduleNode] guards;
    private bool[Readout] observed;
    private size_t lastMeasurement;
    private bool supported = true;
    size_t activeCount;
}

ReadoutTrace traceReadouts(ScheduleNode[] nodes, ProofBudget budget) {
    BitValue[size_t] values;
    ReadoutTrace trace;
    foreach (i, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) {
            trace.lastMeasurement = i;
            foreach (index, key; node.keys) values[key] = BitValue(Readout(node, index));
        } else if (node.kind == LayerKind.copy) {
            auto value = values.get(node.sourceBit, BitValue.init);
            if (node.sourceBit == size_t.max)
                value = BitValue(Readout.init, false, node.constantKnown, node.constantBit);
            value.inverted ^= node.invertedCopy;
            foreach (key; node.keys) values[key] = value;
        } else if (node.kind == LayerKind.choice) {
            trace.supported &= node.keys.length == 1 && !node.complexGuard;
            foreach (key; node.keys) {
                auto value = values.get(key, BitValue.init);
                trace.supported &= value.source.measurement !is null || value.constantKnown;
                auto measurement = value.source.measurement;
                if (measurement !is null) {
                    trace.observed[value.source] = true;
                    if (node.wires.length) {
                        if (!measurement.activeReadouts.length) measurement.activeReadouts.length = measurement.wires.length;
                        if (!measurement.activeReadouts[value.source.index]) {
                            measurement.activeReadouts[value.source.index] = true;
                            ++trace.activeCount;
                        }
                    }
                }
                if (node.keys.length == 1) trace.guards[node] = value;
            }
        }
    }
    return trace;
}

FeedbackResult analyzeFeedback(ScheduleNode[] nodes, ReadoutTrace trace, ProofBudget budget) {
    if (!trace.supported) throw new AnalysisUnavailable();
    FeedbackResult result;
    auto facts = new BasisFacts(budget);

    void add(string name, Rational* cost) {
        if (auto earlier = name in result.counts) {
            result.counts[name] = *earlier is null || cost is null ? null : (**earlier + *cost).boxed();
        } else result.counts[name] = cost;
        if (cost is null) result.partial = true;
    }

    void quantum(ScheduleNode[] block) {
        foreach (node; block) {
            if (node.kind == LayerKind.reset) {
                foreach (wire; node.wires) facts.reset(wire);
                add("resets", new Rational(cast(long) node.wires.length));
            }
            if (node.kind != LayerKind.gates) continue;
            foreach (gate; node.events) facts.gate(gate);
            foreach (name, cost; node.counts) add(name, new Rational(cast(long) cost));
            if (node.unknownT) add("t-count", null);
        }
    }

    foreach (i, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) {
            Rational*[] samples;
            bool[] isolated;
            foreach (j, _; node.keys) {
                Rational* p;
                if (Readout(node, j) in trace.observed)
                    p = facts.probability(node.wires[j]);
                samples ~= p;
                isolated ~= p !is null && facts.independentReadout(node.wires[j]);
            }
            result.marginals[node] = samples;
            result.independent[node] = isolated;
            foreach (wire; node.wires) facts.loseIsolation(wire);
            facts.boundary();
            add("measurements", new Rational(cast(long) node.wires.length));
        } else if (node.kind == LayerKind.choice) {
            auto value = trace.guards[node];
            Rational* p = value.constantKnown ? new Rational(value.constantBit ? 1 : 0)
                : result.marginals[value.source.measurement][value.source.index];
            auto positive = node.positiveGuard != value.inverted;
            auto yes = positive ? node.yes : node.no;
            auto no = positive ? node.no : node.yes;
            if (p !is null && (*p == Rational(0) || *p == Rational(1))) {
                quantum(p.isZero() ? no : yes);
                continue;
            }
            auto a = summarize(yes, budget), b = summarize(no, budget);
            // Diagonal feedback and unobserved Z readouts preserve every
            // basis-support fact, regardless of outcome correlations. A
            // non-diagonal correction could affect subsequent probabilities.
            if (i < trace.lastMeasurement && (!a.diagonalOnly || !b.diagonalOnly))
                throw new AnalysisUnavailable();
            bool[string] names;
            foreach (name; a.counts.keys) names[name] = true;
            foreach (name; b.counts.keys) names[name] = true;
            if (a.unknownT || b.unknownT) add("t-count", null);
            foreach (name; names.keys) {
                const u = a.counts.get(name, 0), v = b.counts.get(name, 0);
                if (u == v) add(name, new Rational(cast(long) u));
                else if (p is null) add(name, null);
                else add(name, (*p * Rational(cast(long) u) + (Rational(1) - *p) * Rational(cast(long) v)).boxed());
            }
            foreach (wire; node.wires) facts.loseIsolation(wire);
            facts.boundary();
        } else quantum([node]);
    }
    return result;
}
