module feedback;

import affine : BasisReadout, Match, ParitySystem, affineSupport;
import basis_facts : BasisFacts, diagonal;
import exact : Rational;
import gates : Primitive, Wire;
import probability : AnalysisUnavailable, ProofBudget;
import schedule : LayerKind, ScheduleNode, guardWidthLimit;
import std.algorithm : max, min, sort;

/// An additive cost may be unknown while independent metrics are exact.
struct FeedbackResult {
    Rational*[string] counts;
    Rational*[][ScheduleNode] marginals;
    bool[][ScheduleNode] independent;
    Rational*[ScheduleNode] branchProbabilities;
    ReadoutAlias[Readout] aliases;
    BasisReadout[Readout] fairParities;
    BasisReadout[ScheduleNode] fairGuards;
    Match[ScheduleNode] matches;
    bool partial;
}

struct Readout {
    ScheduleNode node;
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

    bool valid() const { return source.node !is null || constantKnown; }
}

private struct Arm {
    ulong[string] counts;
    bool[size_t] flips;
    bool basisEffectsKnown = true;
    bool unknownT;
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

private struct ArmTraces {
    ReadoutTrace* yes, no;
}

struct ReadoutTrace {
    private BitValue[][ScheduleNode] guards;
    private bool[Readout] observed; // Whether the readout also controls a quantum operation.
    private BitValue[][Readout] xorInputs;
    private size_t lastBasisQuery;
    private bool supported = true;
    private ArmTraces[ScheduleNode] branches;
    size_t activeLower, activeUpper;

    bool activeReadoutsKnown() const { return supported || !branches.length; }
}

ReadoutTrace traceReadouts(ScheduleNode[] nodes, ProofBudget budget) {
    BitValue[size_t] values;
    ReadoutTrace trace;

    void observe(Readout source, bool active) {
        if (source.node is null) return;
        Readout[] pending = [source];
        while (pending.length) {
            budget.spend(1);
            auto sample = pending[$-1];
            pending = pending[0 .. $-1].assumeSafeAppend();
            if (auto prior = sample in trace.observed) if (*prior || !active) continue;
            trace.observed[sample] = active;
            if (auto inputs = sample in trace.xorInputs) {
                foreach (input; *inputs) if (input.source.node !is null) pending ~= input.source;
                continue;
            }
            trace.lastBasisQuery = max(trace.lastBasisQuery, sample.position);
            if (!active) continue;
            auto measurement = sample.node;
            if (!measurement.activeReadouts.length) measurement.activeReadouts.length = measurement.wires.length;
            if (!measurement.activeReadouts[sample.index]) {
                measurement.activeReadouts[sample.index] = true;
                ++trace.activeLower;
                ++trace.activeUpper;
            }
        }
    }

    foreach (i, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) {
            foreach (index, key; node.keys) values[key] = BitValue(Readout(node, index, i));
        } else if (node.kind == LayerKind.copy) {
            if (node.xorCopy) {
                auto inputs = new BitValue[node.sources.length];
                foreach (index, key; node.sources) inputs[index] = values.get(key, BitValue.init);
                auto sample = Readout(node, 0, i);
                trace.xorInputs[sample] = inputs;
                values[node.keys[0]] = BitValue(sample);
                continue;
            }
            auto captured = new BitValue[node.sources.length];
            foreach (index, key; node.sources) captured[index] = values.get(key, BitValue.init);
            foreach (index, key; node.keys) {
                auto value = node.sources.length ? captured[index] :
                             BitValue(Readout.init, false, node.constantKnown, node.constantAt(index));
                value.inverted ^= node.invertedCopy;
                values[key] = value;
            }
        } else if (node.kind == LayerKind.choice) {
            trace.supported &= !node.complexGuard &&
                (node.keys.length == 1 || node.guardOutcomes.length != 0 || node.guardPattern.length != 0);
            auto operands = new BitValue[node.keys.length];
            foreach (index, key; node.keys) {
                auto value = values.get(key, BitValue.init);
                trace.supported &= value.valid;
                observe(value.source, node.wires.length != 0);
                operands[index] = value;
            }
            trace.guards[node] = operands;
            if (node.nestedFlow) {
                // An arm starts with its own readout versions. A write that
                // escapes the arm requires a path-dependent value at the join.
                auto yes = new ReadoutTrace;
                auto no = new ReadoutTrace;
                *yes = traceReadouts(node.yes, budget);
                *no = traceReadouts(node.no, budget);
                trace.branches[node] = ArmTraces(yes, no);
                trace.lastBasisQuery = i;
                trace.supported &= yes.supported && no.supported;
                trace.activeLower += min(yes.activeLower, no.activeLower);
                trace.activeUpper += max(yes.activeUpper, no.activeUpper);
                foreach (key; node.writtenKeys) values.remove(key);
            }
        }
    }
    return trace;
}

private Rational* testProbability(bool absent, bool present, Rational* p) {
    if (absent == present) return new Rational(absent ? 1 : 0);
    if (p is null) return null;
    return present ? p : (Rational(1) - *p).boxed();
}

private Rational* branchProbability(ScheduleNode node, BitValue[] values,
                                    ref FeedbackResult feedback, ProofBudget budget) {
    auto inputs = values.dup;
    foreach (ref value; inputs) if (auto link = value.source in feedback.aliases) {
        value.source = link.source;
        value.inverted ^= link.inverted;
    }
    Rational* marginal(BitValue value) {
        if (value.constantKnown) return new Rational(value.constantBit ? 1 : 0);
        return feedback.marginals[value.source.node][value.source.index];
    }
    if (!node.guardOutcomes.length) {
        auto positive = node.positiveGuard != inputs[0].inverted;
        return testProbability(!positive, positive, marginal(inputs[0]));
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
    BasisReadout[guardWidthLimit] forms;
    bool product = true;
    Rational[2][guardWidthLimit] weights;
    foreach (i, sample; samples[0 .. count]) {
        if (!used[i]) continue;
        auto p = probabilities[i];
        if (p is null) return null;
        if (i != earliest && !feedback.independent[sample.node][sample.index]) product = false;
        weights[i] = [Rational(1) - *p, *p];
    }
    if (!product) {
        foreach (i, sample; samples[0 .. count]) {
            if (!used[i]) continue;
            auto form = sample in feedback.fairParities;
            if (form is null) return null;
            forms[i] = *form;
        }
        auto support = affineSupport(forms[0 .. count], budget);
        if (!support.length) return null;
        long hits;
        foreach (assignment; support) if (outcomes[assignment]) ++hits;
        return (Rational(hits) / Rational(cast(long) support.length)).boxed();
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

FeedbackResult analyzeFeedback(ScheduleNode[] nodes, ReadoutTrace trace, ProofBudget budget, BasisFacts facts = null) {
    if (!trace.supported) throw new AnalysisUnavailable();
    FeedbackResult result;
    if (facts is null) facts = new BasisFacts(budget);
    ReadoutAlias[const(uint)[]] previousParities;
    BasisReadout[Readout] basisReadouts;
    auto half = (Rational(1) / Rational(2)).boxed();

    void recordReadout(Readout readout, BasisReadout form, Rational* probability, bool isolated = false) {
        basisReadouts[readout] = form;
        if (facts.hasFairVariables(form.parity)) {
            result.fairParities[readout] = form;
            if (probability is null) probability = form.parity.length ? half : new Rational(form.inverted ? 1 : 0);
        }
        auto samples = result.marginals[readout.node];
        if (auto earlier = form.parity in previousParities) {
            auto link = *earlier;
            link.inverted ^= form.inverted;
            auto first = &result.marginals[link.source.node][link.source.index];
            if (*first is null) *first = testProbability(link.inverted, !link.inverted, probability);
            samples[readout.index] = testProbability(link.inverted, !link.inverted, *first);
            result.aliases[readout] = link;
        } else {
            samples[readout.index] = probability;
            result.independent[readout.node][readout.index] = probability !is null && isolated;
            if (form.parity.length) previousParities[form.parity] = ReadoutAlias(readout, form.inverted);
        }
    }

    bool readoutForm(BitValue value, out BasisReadout form) {
        if (value.constantKnown) form.inverted = value.constantBit;
        else {
            auto source = value.source in basisReadouts;
            if (source is null) return false;
            form = *source;
        }
        form.inverted ^= value.inverted;
        return true;
    }

    Rational* matchProbability(ScheduleNode node) {
        ParitySystem system;
        Match pattern;
        pattern.inverted = !node.positiveGuard;
        foreach (i, input; trace.guards[node]) {
            if (node.guardMask.length && !node.guardMask[i]) {
                if (node.guardPattern[i]) return new Rational(pattern.inverted ? 1 : 0);
                continue;
            }
            BasisReadout form;
            if (!readoutForm(input, form) || !facts.hasFairVariables(form.parity)) return null;
            form.inverted ^= node.guardPattern[i];
            pattern.constraints ~= form;
            if (!system.constrain(form, false, budget)) return null;
        }
        result.matches[node] = pattern;
        return testProbability(pattern.inverted, !pattern.inverted, system.probability());
    }

    bool guardForm(ScheduleNode node, out BasisReadout form) {
        auto inputs = trace.guards[node];
        if (!node.guardOutcomes.length) {
            if (!readoutForm(inputs[0], form)) return false;
            form.inverted ^= !node.positiveGuard;
            return true;
        }
        // An affine guard has the same derivative along every parallel edge.
        auto table = node.guardOutcomes;
        form.inverted = table[0];
        foreach (i; 0 .. node.keys.length) {
            auto mask = 1U << i;
            bool changes = table[mask] ^ table[0];
            foreach (j, value; table)
                if ((value ^ table[j ^ mask]) != changes) return false;
            if (!changes) continue;
            BasisReadout input;
            if (!readoutForm(inputs[i], input)) return false;
            budget.spend(form.parity.length + input.parity.length);
            form.parity = BasisFacts.xorParity(form.parity, input.parity);
            form.inverted ^= input.inverted;
        }
        return true;
    }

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
            result.marginals[node] = new Rational*[node.keys.length];
            result.independent[node] = new bool[node.keys.length];
            foreach (j, _; node.keys) {
                auto readout = Readout(node, j, i);
                if (readout !in trace.observed) continue;
                auto wire = node.wires[j];
                auto probability = facts.probability(wire);
                bool inverted;
                auto parity = facts.readoutParity(wire, inverted);
                recordReadout(readout, BasisReadout(parity, inverted), probability, facts.independentReadout(wire));
            }
            foreach (wire; node.wires) facts.loseIsolation(wire);
            facts.boundary();
            add("measurements", new Rational(cast(long) node.wires.length));
        } else if (node.kind == LayerKind.copy && node.xorCopy) {
            auto readout = Readout(node, 0, i);
            if (readout !in trace.observed) continue;
            result.marginals[node] = new Rational*[1];
            result.independent[node] = new bool[1];
            BasisReadout form;
            form.inverted = node.invertedCopy;
            bool known = true;
            auto inputs = trace.xorInputs[readout];
            bool[uint] odd;
            foreach (index, input; inputs) {
                if (index < node.xorExcluded.length && node.xorExcluded[index]) continue;
                BasisReadout term;
                if (!readoutForm(input, term)) {
                    known = false;
                    break;
                }
                budget.spend(1 + term.parity.length);
                if (inputs.length <= 2) form.parity = BasisFacts.xorParity(form.parity, term.parity);
                else {
                    // Avoid repeatedly copying the growing prefix of a wide XOR.
                    foreach (id; term.parity)
                        if (!odd.remove(id)) odd[id] = true;
                }
                form.inverted ^= term.inverted;
            }
            if (known && odd.length) {
                auto ids = odd.keys;
                ids.sort();
                form.parity = ids;
            }
            if (known) recordReadout(readout, form, null);
        } else if (node.kind == LayerKind.choice) {
            BasisReadout guard;
            bool affine = !node.guardPattern.length && guardForm(node, guard);
            auto p = node.guardPattern.length ? matchProbability(node) :
                     branchProbability(node, trace.guards[node], result, budget);
            if (node.guardOutcomes.length && affine && facts.hasFairVariables(guard.parity)) {
                result.fairGuards[node] = guard;
                p = guard.parity.length ? half : new Rational(guard.inverted ? 1 : 0);
            }
            if (node.guardOutcomes.length || node.guardPattern.length) result.branchProbabilities[node] = p;
            auto yes = node.yes, no = node.no;
            if (auto arms = node in trace.branches) {
                FeedbackResult local(ScheduleNode[] block, ReadoutTrace* readouts) {
                    if (!block.length) return FeedbackResult.init;
                    return analyzeFeedback(block, *readouts, budget, facts.armInput(node.wires));
                }
                auto one = Rational(1);
                if (p !is null && (p.isZero() || *p == one)) {
                    auto chosen = p.isZero() ? local(no, arms.no) : local(yes, arms.yes);
                    foreach (name, value; chosen.counts) add(name, value);
                } else {
                    auto a = local(yes, arms.yes), b = local(no, arms.no);
                    bool[string] names;
                    foreach (name; a.counts.keys) names[name] = true;
                    foreach (name; b.counts.keys) names[name] = true;
                    auto zero = new Rational(0);
                    foreach (name; names.keys) {
                        auto u = a.counts.get(name, zero), v = b.counts.get(name, zero);
                        if (u is null || v is null) add(name, null);
                        else if (*u == *v) add(name, u);
                        else add(name, p is null ? null : (*p * *u + (one - *p) * *v).boxed());
                    }
                }
                foreach (wire; node.wires) facts.invalidate(wire);
                facts.boundary();
                continue;
            }
            if (p !is null && (*p == Rational(0) || *p == Rational(1))) {
                quantum(p.isZero() ? no : yes);
                continue;
            }
            auto a = summarize(yes, budget), b = summarize(no, budget);
            foreach (wire; node.wires) facts.loseIsolation(wire);
            if (i < trace.lastBasisQuery) {
                // A guarded bit flip XORs the latched measurement's basis
                // expression with the target, even after the bit is copied.
                if (!a.basisEffectsKnown || !b.basisEffectsKnown) throw new AnalysisUnavailable();
                foreach (wire; a.flips.keys) if (b.flips.remove(wire)) {
                    a.flips.remove(wire);
                    facts.gate(Primitive("x", [Wire(wire)]));
                }
                if (a.flips.length || b.flips.length) {
                    if (!affine) throw new AnalysisUnavailable();
                    foreach (wire; a.flips.keys) facts.flipByReadout(wire, guard.parity, guard.inverted);
                    foreach (wire; b.flips.keys) facts.flipByReadout(wire, guard.parity, !guard.inverted);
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
