module feedback;

import basis_facts : BasisFacts, diagonal;
import exact : Rational;
import probability : AnalysisUnavailable, ProofBudget;
import schedule : LayerKind, ScheduleNode;

/// An additive cost may be unknown while independent metrics are exact.
struct FeedbackResult {
    Rational*[string] counts;
    Rational*[size_t] probabilities;
    Rational*[][ScheduleNode] marginals;
    bool partial;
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
            case LayerKind.measure, LayerKind.choice:
                throw new AnalysisUnavailable();
        }
    }
    return result;
}

FeedbackResult analyzeFeedback(ScheduleNode[] nodes, ProofBudget budget) {
    size_t[size_t] lastNeeded;
    size_t lastMeasurement;
    foreach (i, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) lastMeasurement = i;
        if (node.kind == LayerKind.choice) {
            if (node.keys.length != 1 || node.complexGuard) throw new AnalysisUnavailable();
            lastNeeded[node.keys[0]] = i;
        }
    }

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
            foreach (j, key; node.keys) {
                auto last = key in lastNeeded;
                Rational* p;
                if (last !is null && *last > i) {
                    p = facts.probability(node.wires[j]);
                    result.probabilities[key] = p;
                }
                samples ~= p;
            }
            result.marginals[node] = samples;
            facts.boundary();
            add("measurements", new Rational(cast(long) node.wires.length));
        } else if (node.kind == LayerKind.choice) {
            auto key = node.keys[0];
            if (key !in result.probabilities) throw new AnalysisUnavailable();
            auto p = result.probabilities[key];
            auto yes = node.positiveGuard ? node.yes : node.no;
            auto no = node.positiveGuard ? node.no : node.yes;
            if (p !is null && (*p == Rational(0) || *p == Rational(1))) {
                quantum(p.isZero() ? no : yes);
                continue;
            }
            auto a = summarize(yes, budget), b = summarize(no, budget);
            // Diagonal feedback and unobserved Z readouts preserve every
            // basis-support fact, regardless of outcome correlations. A
            // non-diagonal correction could affect subsequent probabilities.
            if (i < lastMeasurement && (!a.diagonalOnly || !b.diagonalOnly))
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
            facts.boundary();
        } else quantum([node]);
    }
    return result;
}
