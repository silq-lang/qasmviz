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
    Rational*[ScheduleNode] branchProbabilities;
    ReadoutAlias[Readout] aliases;
    bool partial;
}

struct Readout {
    ScheduleNode measurement;
    size_t index, position;
}

struct ReadoutAlias {
    Readout source;
    bool inverted;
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
    private BitValue[2][ScheduleNode] guards;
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
            foreach (index, key; node.keys) values[key] = BitValue(Readout(node, index, i));
        } else if (node.kind == LayerKind.copy) {
            auto value = values.get(node.sourceBit, BitValue.init);
            if (node.sourceBit == size_t.max)
                value = BitValue(Readout.init, false, node.constantKnown, node.constantBit);
            value.inverted ^= node.invertedCopy;
            foreach (key; node.keys) values[key] = value;
        } else if (node.kind == LayerKind.choice) {
            trace.supported &= (node.keys.length == 1 || node.guardOutcomes.length == 4) && !node.complexGuard;
            BitValue[2] operands;
            foreach (index, key; node.keys) {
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
                if (index < operands.length) operands[index] = value;
            }
            trace.guards[node] = operands;
        }
    }
    return trace;
}

private Rational* testProbability(bool absent, bool present, Rational* p) {
    if (absent == present) return new Rational(absent ? 1 : 0);
    if (p is null) return null;
    return present ? p : (Rational(1) - *p).boxed();
}

private Rational* branchProbability(ScheduleNode node, BitValue[2] values, ref FeedbackResult feedback) {
    foreach (ref value; values) if (auto link = value.source in feedback.aliases) {
        value.source = link.source;
        value.inverted ^= link.inverted;
    }
    Rational* probability(BitValue value) {
        if (value.constantKnown) return new Rational(value.constantBit != value.inverted ? 1 : 0);
        auto p = feedback.marginals[value.source.measurement][value.source.index];
        return testProbability(value.inverted, !value.inverted, p);
    }
    auto first = probability(values[0]);
    if (!node.guardOutcomes.length)
        return testProbability(!node.positiveGuard, node.positiveGuard, first);

    auto table = node.guardOutcomes;
    auto left = values[0].source, right = values[1].source;
    auto second = probability(values[1]);
    if (left.measurement !is null && left == right) {
        const disagree = values[0].inverted != values[1].inverted;
        return testProbability(table[disagree ? 2 : 0], table[disagree ? 1 : 3], first);
    }
    if (first !is null && (first.isZero() || *first == Rational(1))) {
        const offset = first.isZero() ? 0 : 1;
        return testProbability(table[offset], table[offset + 2], second);
    }
    if (second !is null && (second.isZero() || *second == Rational(1))) {
        const offset = second.isZero() ? 0 : 2;
        return testProbability(table[offset], table[offset + 1], first);
    }
    if (table[0] == table[2] && table[1] == table[3]) return testProbability(table[0], table[1], first);
    if (table[0] == table[1] && table[2] == table[3]) return testProbability(table[0], table[2], second);
    if (first is null || second is null) return null;
    auto later = left.position > right.position ||
                 left.position == right.position && left.index > right.index ? left : right;
    if (!feedback.independent[later.measurement][later.index]) return null;
    Rational[2] x = [Rational(1) - *first, *first], y = [Rational(1) - *second, *second];
    auto total = Rational(0);
    foreach (i; 0 .. table.length) if (table[i]) total = total + x[i & 1] * y[i >> 1];
    return total.boxed();
}

FeedbackResult analyzeFeedback(ScheduleNode[] nodes, ReadoutTrace trace, ProofBudget budget) {
    if (!trace.supported) throw new AnalysisUnavailable();
    FeedbackResult result;
    auto facts = new BasisFacts(budget);
    ReadoutAlias[const(uint)[]] previousParities;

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
            auto samples = new Rational*[node.keys.length];
            auto isolated = new bool[node.keys.length];
            result.marginals[node] = samples;
            result.independent[node] = isolated;
            foreach (j, _; node.keys) {
                auto readout = Readout(node, j, i);
                if (readout !in trace.observed) continue;
                auto wire = node.wires[j];
                auto probability = facts.probability(wire);
                bool inverted;
                auto parity = facts.readoutParity(wire, inverted);
                if (parity.length && parity in previousParities) {
                    auto earlier = previousParities[parity];
                    earlier.inverted ^= inverted;
                    auto first = &result.marginals[earlier.source.measurement][earlier.source.index];
                    if (*first is null) *first = testProbability(earlier.inverted, !earlier.inverted, probability);
                    samples[j] = testProbability(earlier.inverted, !earlier.inverted, *first);
                    result.aliases[readout] = earlier;
                } else {
                    samples[j] = probability;
                    isolated[j] = probability !is null && facts.independentReadout(wire);
                    if (parity.length) previousParities[parity] = ReadoutAlias(readout, inverted);
                }
            }
            foreach (wire; node.wires) facts.loseIsolation(wire);
            facts.boundary();
            add("measurements", new Rational(cast(long) node.wires.length));
        } else if (node.kind == LayerKind.choice) {
            auto p = branchProbability(node, trace.guards[node], result);
            if (node.guardOutcomes.length) result.branchProbabilities[node] = p;
            auto yes = node.yes, no = node.no;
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
