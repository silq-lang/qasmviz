module feedback;

import basis_facts : BasisFacts, diagonal;
import exact : Rational;
import gates : Primitive, Wire;
import probability : AnalysisUnavailable, ProofBudget;
import schedule : LayerKind, ScheduleNode, guardWidthLimit;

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

    bool precedes(Readout other) const {
        return position < other.position || position == other.position && index < other.index;
    }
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
    bool[size_t] flips;
    bool basisEffectsKnown = true;
    bool unknownT;
}

private struct BasisReadout {
    const(uint)[] parity;
    bool inverted;
}

private Arm summarize(ScheduleNode[] nodes, ProofBudget budget) {
    Arm result;
    foreach (node; nodes) {
        budget.spend(1);
        final switch (node.kind) {
            case LayerKind.gates:
                if (!node.diagonalEffect) foreach (gate; node.events) {
                    if (diagonal(gate.name)) continue;
                    if (gate.name == "x" || gate.name == "y") {
                        auto wire = gate.wires[0].id;
                        if (!result.flips.remove(wire)) result.flips[wire] = true;
                    } else result.basisEffectsKnown = false;
                }
                foreach (name, value; node.counts) result.counts[name] += value;
                result.unknownT |= node.unknownT;
                break;
            case LayerKind.fence: break;
            case LayerKind.reset:
                result.counts["resets"] += node.wires.length;
                result.basisEffectsKnown = false;
                break;
            case LayerKind.measure, LayerKind.choice, LayerKind.copy:
                throw new AnalysisUnavailable();
        }
    }
    return result;
}

struct ReadoutTrace {
    private BitValue[guardWidthLimit][ScheduleNode] guards;
    private bool[Readout] observed;
    private size_t lastObservedReadout;
    private bool supported = true;
    size_t activeCount;
}

ReadoutTrace traceReadouts(ScheduleNode[] nodes, ProofBudget budget) {
    BitValue[size_t] values;
    ReadoutTrace trace;
    foreach (i, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) {
            foreach (index, key; node.keys) values[key] = BitValue(Readout(node, index, i));
        } else if (node.kind == LayerKind.copy) {
            BitValue[guardWidthLimit] captured;
            foreach (index, key; node.sources) captured[index] = values.get(key, BitValue.init);
            foreach (index, key; node.keys) {
                auto value = node.sources.length ? captured[index] :
                             BitValue(Readout.init, false, node.constantKnown, node.constantBit);
                value.inverted ^= node.invertedCopy;
                values[key] = value;
            }
        } else if (node.kind == LayerKind.choice) {
            trace.supported &= (node.keys.length == 1 || node.guardOutcomes.length != 0) && !node.complexGuard;
            BitValue[guardWidthLimit] operands;
            foreach (index, key; node.keys) {
                auto value = values.get(key, BitValue.init);
                trace.supported &= value.source.measurement !is null || value.constantKnown;
                auto measurement = value.source.measurement;
                if (measurement !is null) {
                    trace.observed[value.source] = true;
                    if (value.source.position > trace.lastObservedReadout) trace.lastObservedReadout = value.source.position;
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

private Rational* branchProbability(ScheduleNode node, BitValue[guardWidthLimit] values, ref FeedbackResult feedback) {
    auto inputs = values[0 .. node.keys.length];
    foreach (ref value; inputs) if (auto link = value.source in feedback.aliases) {
        value.source = link.source;
        value.inverted ^= link.inverted;
    }
    Rational* marginal(BitValue value) {
        if (value.constantKnown) return new Rational(value.constantBit ? 1 : 0);
        return feedback.marginals[value.source.measurement][value.source.index];
    }
    if (!node.guardOutcomes.length) {
        auto positive = node.positiveGuard != values[0].inverted;
        return testProbability(!positive, positive, marginal(values[0]));
    }

    // Fold known bits and repeated or inverted readouts before testing
    // whether the remaining samples have a known joint distribution.
    size_t[guardWidthLimit] masks;
    bool[guardWidthLimit] flipped;
    Readout[guardWidthLimit] samples;
    Rational*[guardWidthLimit] probabilities;
    size_t count;
    foreach (i, value; inputs) {
        auto p = marginal(value);
        flipped[i] = value.inverted;
        if (p !is null && (p.isZero() || *p == Rational(1))) {
            flipped[i] ^= !p.isZero();
            continue;
        }
        size_t position;
        while (position < count && samples[position] != value.source) ++position;
        if (position == count) {
            samples[count] = value.source;
            probabilities[count++] = p;
        }
        masks[i] = 1U << position;
    }
    bool[1U << guardWidthLimit] outcomes;
    const assignments = 1U << count;
    foreach (assignment; 0 .. assignments) {
        size_t lookup;
        foreach (i; 0 .. inputs.length)
            if (((assignment & masks[i]) != 0) != flipped[i]) lookup |= 1U << i;
        outcomes[assignment] = node.guardOutcomes[lookup];
    }
    bool[guardWidthLimit] used;
    size_t earliest = count, relevant;
    foreach (i, sample; samples[0 .. count]) {
        auto bit = 1U << i;
        foreach (assignment; 0 .. assignments) {
            if (outcomes[assignment] == outcomes[assignment ^ bit]) continue;
            used[i] = true;
            relevant |= bit;
            if (earliest == count || sample.precedes(samples[earliest])) earliest = i;
            break;
        }
    }
    if (!relevant) return new Rational(outcomes[0] ? 1 : 0);
    Rational[2][guardWidthLimit] weights;
    foreach (i, sample; samples[0 .. count]) {
        if (!used[i]) continue;
        auto p = probabilities[i];
        if (p is null || i != earliest && !feedback.independent[sample.measurement][sample.index]) return null;
        weights[i] = [Rational(1) - *p, *p];
    }
    auto total = Rational(0);
    foreach (assignment; 0 .. assignments) {
        if (!outcomes[assignment] || assignment & ~relevant) continue;
        auto weight = Rational(1);
        foreach (i; 0 .. count)
            if (used[i]) weight = weight * weights[i][assignment >> i & 1];
        total = total + weight;
    }
    return total.boxed();
}

FeedbackResult analyzeFeedback(ScheduleNode[] nodes, ReadoutTrace trace, ProofBudget budget) {
    if (!trace.supported) throw new AnalysisUnavailable();
    FeedbackResult result;
    auto facts = new BasisFacts(budget);
    ReadoutAlias[const(uint)[]] previousParities;
    BasisReadout[Readout] basisReadouts;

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
                basisReadouts[readout] = BasisReadout(parity, inverted);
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
            foreach (wire; node.wires) facts.loseIsolation(wire);
            if (i < trace.lastObservedReadout) {
                // A guarded bit flip XORs the latched measurement's basis
                // expression with the target, even after the bit is copied.
                if (!a.basisEffectsKnown || !b.basisEffectsKnown) throw new AnalysisUnavailable();
                foreach (wire; a.flips.keys) if (b.flips.remove(wire)) {
                    a.flips.remove(wire);
                    facts.gate(Primitive("x", [Wire(wire)]));
                }
                if (a.flips.length || b.flips.length) {
                    auto bit = trace.guards[node][0];
                    auto sample = bit.source in basisReadouts;
                    if (node.guardOutcomes.length || sample is null) throw new AnalysisUnavailable();
                    auto inverted = sample.inverted ^ bit.inverted ^ !node.positiveGuard;
                    foreach (wire; a.flips.keys) facts.flipByReadout(wire, sample.parity, inverted);
                    foreach (wire; b.flips.keys) facts.flipByReadout(wire, sample.parity, !inverted);
                }
            }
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
            facts.boundary();
        } else quantum([node]);
    }
    return result;
}
