module mean_depth;

import exact : Rational;
import affine : BasisReadout, Match, ParitySystem, affineSupport;
import basis_facts : diagonal;
import conditional_depth : ConditionalPath, GuardedWork, conditionalMaximum;
import feedback : FeedbackResult, ReadoutAddress = Readout;
import probability : ProofBudget;
import schedule : Layer, LayerKind, ScheduleNode, guardWidthLimit;
import std.algorithm : max, min, sort;
import std.bigint : BigInt;

private struct Depth {
    long low, high, offset;
    size_t expression;
    Rational* mean;
}

private struct Increment {
    size_t parent, sample;
    long weight;
}

private struct Path {
    long offset;
    long[size_t] weights;
}

private struct Conditional {
    size_t sample, left, right;
    long leftOffset, rightOffset;
}

private struct Outcomes {
    long absent, present;
    Rational* probability;
}

private struct Predicate {
    size_t[guardWidthLimit] inputs;
    ushort trueCases;
}

private enum incrementLookback = 8;

/// A scheduling max is tractable when one input dominates, or their ordering
/// depends on a small set of readouts with a proven joint distribution.
/// A conditional adds a weighted bit to the mean only when its arms share
/// a common scheduling expression. No independence assumptions are used.
private final class DepthExpressions {
    private Increment[size_t] byID;
    private size_t[Increment] increments;
    private size_t[Conditional] conditions;
    private Rational*[size_t] probabilities;
    private bool[size_t] independent;
    private BasisReadout[size_t] fairParities;
    private Match[size_t] matches;
    private Predicate[size_t] predicates;
    private size_t next = 1;
    private ProofBudget budget;
    Depth zero;

    this(ProofBudget budget) {
        this.budget = budget;
        zero.mean = new Rational(0);
    }

    Depth add(Depth source, long weight) {
        source.low += weight;
        source.high += weight;
        source.offset += weight;
        if (weight && source.mean !is null) source.mean = (*source.mean + Rational(weight)).boxed();
        return source;
    }

    void readout(size_t sample, Rational* probability, bool isolated) {
        if (!sample || probability is null) return;
        probabilities[sample] = probability;
        if (isolated) independent[sample] = true;
    }

    void certifyParity(size_t sample, BasisReadout form, bool inverted = false) {
        form.inverted ^= inverted;
        fairParities[sample] = form;
    }

    void definePredicate(size_t sample, Predicate predicate) {
        predicates[sample] = predicate;
    }

    void defineMatch(size_t sample, Match pattern) {
        matches[sample] = pattern;
    }

    // Find probabilities of intersections, then subtract supersets to
    // recover each exact outcome of the few competing guards.
    private bool matchMasses(scope const(size_t)[] samples, out Rational[1U << guardWidthLimit] masses) {
        Match[guardWidthLimit] events;
        size_t inverted;
        foreach (i, sample; samples) {
            if (auto pattern = sample in matches) events[i] = *pattern;
            else if (auto form = sample in fairParities) events[i] = Match([*form], true);
            else return false;
            if (events[i].inverted) inverted |= 1U << i;
        }
        auto count = 1U << samples.length;
        foreach (subset; 0 .. count) {
            ParitySystem system;
            foreach (i, event; events[0 .. samples.length]) {
                if (!(subset & (1U << i))) continue;
                if (event.constraints.length > budget.remaining) return false;
                budget.spend(event.constraints.length);
                foreach (row; event.constraints)
                    if (!system.constrain(row, false, budget)) return false;
            }
            auto p = system.probability();
            if (p is null) return false;
            masses[subset ^ inverted] = *p;
        }
        foreach (i; 0 .. samples.length) {
            auto bit = 1U << i;
            foreach (subset; 0 .. count) {
                if (subset & bit) continue;
                auto index = subset ^ inverted;
                masses[index] = masses[index] - masses[index ^ bit];
            }
        }
        return true;
    }

    private bool independentSamples(scope const(size_t)[] samples) {
        auto earliest = size_t.max;
        foreach (sample; samples) earliest = min(earliest, sample);
        bool isolated = true;
        foreach (sample; samples) isolated &= sample == earliest || sample in independent;
        if (isolated) return true;

        // Linear independence over GF(2) makes the selected parities jointly uniform.
        ParitySystem system;
        foreach (i, sample; samples) {
            auto form = sample in fairParities;
            if (form is null || !system.constrain(*form, false, budget) || system.pivots.length <= i) return false;
        }
        return true;
    }

    private bool sampleMasses(scope const(size_t)[] samples, out Rational[1U << guardWidthLimit] masses) {
        auto assignments = 1U << samples.length;
        if (!independentSamples(samples)) {
            BasisReadout[guardWidthLimit] forms;
            foreach (i, sample; samples) {
                auto form = sample in fairParities;
                if (form is null) return false;
                forms[i] = *form;
            }
            auto support = affineSupport(forms[0 .. samples.length], budget);
            if (!support.length) return false;
            masses[0 .. assignments] = Rational(0);
            auto weight = Rational(1) / Rational(cast(long) support.length);
            foreach (assignment; support) masses[assignment] = weight;
            return true;
        }
        Rational[2][guardWidthLimit] direct;
        foreach (i, sample; samples) {
            auto marginal = probabilities.get(sample, null);
            if (marginal is null) return false;
            direct[i] = [Rational(1) - *marginal, *marginal];
        }
        foreach (assignment, ref mass; masses[0 .. assignments]) {
            mass = Rational(1);
            foreach (i; 0 .. samples.length) mass = mass * direct[i][assignment >> i & 1];
        }
        return true;
    }

    private bool joint(scope const(size_t)[] samples, out Rational[1U << guardWidthLimit] masses) {
        foreach (sample; samples) if (sample in matches) return matchMasses(samples, masses);
        if (sampleMasses(samples, masses)) return true;
        auto assignments = 1U << samples.length;
        Predicate[guardWidthLimit] events;
        foreach (i, sample; samples) {
            events[i].inputs[0] = sample;
            events[i].trueCases = 0b10;
            if (auto event = sample in predicates) events[i] = *event;
        }
        size_t[guardWidthLimit] inputs;
        size_t count;
        foreach (event; events[0 .. samples.length]) foreach (key; event.inputs) {
            if (!key) continue;
            size_t i;
            while (i < count && inputs[i] != key) ++i;
            if (i == count) {
                if (count == inputs.length) return false;
                inputs[count++] = key;
            }
        }
        sort(inputs[0 .. count]);
        Rational[1U << guardWidthLimit] weights;
        if (!sampleMasses(inputs[0 .. count], weights)) return false;
        size_t[guardWidthLimit][guardWidthLimit] positions;
        foreach (i, event; events[0 .. samples.length])
            foreach (j, input; event.inputs)
                foreach (k, key; inputs[0 .. count])
                    if (input == key) positions[i][j] = 1U << k;
        masses[0 .. assignments] = Rational(0);
        foreach (assignment; 0 .. (1U << count)) {
            auto weight = weights[assignment];
            size_t outcome;
            foreach (i, event; events[0 .. samples.length]) {
                size_t slot;
                foreach (j, bit; positions[i]) if (assignment & bit) slot |= 1U << j;
                if (event.trueCases & (1U << slot)) outcome |= 1U << i;
            }
            masses[outcome] = masses[outcome] + weight;
        }
        return true;
    }

    private bool maximum(Depth a, Depth b, out Depth result) {
        if (a.low >= b.high) { result = a; return true; }
        if (b.low >= a.high) { result = b; return true; }
        long[incrementLookback] deltas;
        size_t[incrementLookback] samples;
        size_t terms;
        auto x = a.expression, y = b.expression;
        foreach (_; 0 .. incrementLookback) {
            if (x == y) break;
            auto latest = max(x, y);
            auto step = latest in byID;
            if (step is null) return false;
            size_t index;
            while (index < terms && samples[index] != step.sample) ++index;
            if (index == terms) samples[terms++] = step.sample;
            if (x == latest) {
                x = step.parent;
                deltas[index] += step.weight;
            } else {
                y = step.parent;
                deltas[index] -= step.weight;
            }
        }
        if (x != y) return false;
        auto gap = a.offset - b.offset;
        auto low = gap, high = gap;
        size_t[guardWidthLimit] changes;
        size_t differing;
        foreach (i, change; deltas[0 .. terms]) {
            low += min(0, change);
            high += max(0, change);
            if (change) {
                if (differing < changes.length) changes[differing] = i;
                ++differing;
            }
        }
        if (low >= 0) { result = a; return true; }
        if (high <= 0) { result = b; return true; }
        if (differing == 1) {
            // max(a,b) is a plus a correction that depends only on this sample.
            auto difference = changes[0];
            auto sample = samples[difference];
            auto absent = add(a, max(0L, -gap));
            auto present = add(a, max(0L, -(gap + deltas[difference])));
            result = choose(sample, probabilities.get(sample, null), absent, present);
            result.low = max(result.low, max(a.low, b.low));
            result.high = min(result.high, max(a.high, b.high));
            return true;
        }
        if (differing > changes.length || a.mean is null) return false;
        size_t[guardWidthLimit] relevant;
        foreach (i, change; changes[0 .. differing]) relevant[i] = samples[change];
        Rational[1U << guardWidthLimit] weights;
        if (!joint(relevant[0 .. differing], weights)) return false;
        auto mean = *a.mean;
        foreach (outcome, weight; weights[0 .. 1U << differing]) {
            auto difference = gap;
            foreach (i, change; changes[0 .. differing])
                if (outcome & (1U << i)) difference += deltas[change];
            if (difference < 0) mean = mean + weight * Rational(-difference);
        }
        result = Depth(max(a.low, b.low), max(a.high, b.high), 0, next++, mean.boxed());
        return true;
    }

    private Rational* parallelMean(Depth[] candidates, long lower) {
        // Group paths that share a prefix and depend on at most one extra
        // readout. A path attaining the largest lower bound dominates any
        // path whose upper bound is no greater.
        size_t anchor;
        Depth probe;
        foreach (i, path; candidates) {
            if (path.low == lower) anchor = i;
            if (path.high > lower && path.expression >= probe.expression) probe = path;
        }
        auto last = probe.expression in byID;
        if (last is null || probe.mean is null) return null;
        auto prefix = last.parent;
        auto probability = probabilities.get(last.sample, null);
        if (probability is null) return null;
        auto base = *probe.mean - Rational(probe.offset) - *probability * Rational(last.weight);

        Outcomes[size_t] groups;
        long floor = long.min;
        foreach (i, path; candidates) {
            if (i != anchor && path.high <= lower) continue;
            if (path.expression == prefix) {
                floor = max(floor, path.offset);
                continue;
            }
            auto delta = path.expression in byID;
            if (delta is null || delta.parent != prefix) return null;
            if (auto previous = delta.sample in groups) {
                previous.absent = max(previous.absent, path.offset);
                previous.present = max(previous.present, path.offset + delta.weight);
            } else {
                auto p = probabilities.get(delta.sample, null);
                if (p is null) return null;
                groups[delta.sample] = Outcomes(path.offset, path.offset + delta.weight, p);
            }
        }

        foreach (outcome; groups) floor = max(floor, min(outcome.absent, outcome.present));
        struct FinishLevel {
            Rational probability;
            size_t fair;
            size_t[] samples;
        }
        enum maxLevels = 16;
        FinishLevel[long] levels;
        size_t[] samples;
        bool affine = true;
        foreach (sample, outcome; groups) {
            auto finish = max(outcome.absent, outcome.present);
            if (finish <= floor) continue;
            samples ~= sample;
            affine &= (sample in fairParities) !is null;
            if (finish !in levels) {
                if (levels.length == maxLevels) return null;
                levels[finish] = FinishLevel(Rational(1));
            }
            levels[finish].samples ~= sample;
        }
        if (!affine && !independentSamples(samples)) return null;

        auto half = Rational(1) / Rational(2);
        if (!affine) foreach (outcome; groups) {
            auto level = max(outcome.absent, outcome.present) in levels;
            if (level is null) continue;
            auto p = outcome.present < outcome.absent ? *outcome.probability : Rational(1) - *outcome.probability;
            if (p == half) ++level.fair;
            else level.probability = level.probability * p;
        }
        // Above the floor a group's CDF changes once, at its higher finish
        // time. Accumulate the product from the latest finish down.
        auto times = levels.keys;
        if (!times.length) return (base + Rational(floor)).boxed();
        times.sort();
        auto mean = base + Rational(times[$-1]);
        auto probabilityProduct = Rational(1);
        size_t fair;
        ParitySystem system;
        foreach_reverse (i, time; times) {
            auto level = levels[time];
            if (affine) {
                foreach (sample; level.samples) {
                    auto path = groups[sample];
                    if (!system.constrain(fairParities[sample], path.present < path.absent, budget)) return null;
                }
                if (system.impossible) break;
                fair = system.pivots.length;
            } else {
                probabilityProduct = probabilityProduct * level.probability;
                fair += level.fair;
            }
            if (fair >= 4096) return null;
            auto cumulative = probabilityProduct / Rational(BigInt(1) << fair, BigInt(1));
            auto previous = i ? times[i-1] : floor;
            mean = mean - cumulative * Rational(time - previous);
        }
        return mean.boxed();
    }

    private size_t commonPrefix(Depth[] paths) {
        auto prefix = paths[0].expression;
        foreach (path; paths[1 .. $]) {
            auto expression = path.expression;
            for (size_t step; prefix != expression; ++step) {
                if (step == 2 * incrementLookback) return size_t.max;
                auto suffix = max(prefix, expression) in byID;
                if (suffix is null) return size_t.max;
                if (prefix > expression) prefix = suffix.parent;
                else expression = suffix.parent;
            }
        }
        return prefix;
    }

    private Rational* pathMean(Depth[] candidates, long lower) {
        Depth[] paths;
        bool anchored;
        foreach (path; candidates) {
            if (path.high > lower) paths ~= path;
            else if (!anchored && path.low == lower) {
                paths ~= path;
                anchored = true;
            }
        }
        auto prefix = commonPrefix(paths);
        if (prefix == size_t.max) return null;
        auto base = prefix ? null : zero.mean;
        // Keep nearby guards together, regardless of qubit map iteration order.
        paths.sort!((a, b) => a.expression < b.expression);
        Path[] suffixes;
        foreach (path; paths) {
            long[size_t] weights;
            auto expression = path.expression;
            for (size_t step; expression != prefix; ++step) {
                if (step == incrementLookback) return null;
                auto increment = byID[expression];
                weights[increment.sample] += increment.weight;
                expression = increment.parent;
            }
            suffixes ~= Path(path.offset, weights);
            if (base is null && path.mean !is null) {
                auto mean = Rational(path.offset);
                foreach (sample, weight; weights) {
                    if (!weight) continue;
                    auto p = probabilities.get(sample, null);
                    if (p is null) return null;
                    mean = mean + *p * Rational(weight);
                }
                base = (*path.mean - mean).boxed();
            }
        }
        if (base is null) return null;
        auto mean = independentPathMean(suffixes);
        if (mean is null) mean = conditionalPathMean(suffixes);
        return mean is null ? null : (*base + *mean).boxed();
    }

    private Rational* conditionalPathMean(Path[] paths) {
        if (matches.length) {
            foreach (path; paths) foreach (sample; path.weights.byKey)
                if (sample in matches) return matchedPathMean(paths);
        }
        auto lanes = new ConditionalPath[paths.length];
        foreach (i, path; paths) {
            lanes[i].offset = path.offset;
            foreach (sample, weight; path.weights) {
                if (!weight) continue;
                GuardedWork term;
                term.weight = weight;
                if (auto parity = sample in fairParities) {
                    term.inputs[0] = *parity;
                    term.trueCases = 0b10;
                } else if (auto predicate = sample in predicates) {
                    term.trueCases = predicate.trueCases;
                    foreach (j, key; predicate.inputs) {
                        if (!key) continue;
                        auto form = key in fairParities;
                        if (form is null) return null;
                        term.inputs[j] = *form;
                    }
                } else return null;
                lanes[i].terms ~= term;
            }
        }
        return conditionalMaximum(lanes, budget);
    }

    private Rational* matchedPathMean(Path[] paths) {
        size_t[] samples;
        size_t[size_t] masks;
        foreach (path; paths) foreach (sample, weight; path.weights) {
            if (!weight || sample in masks) continue;
            if (samples.length == guardWidthLimit) return null;
            masks[sample] = 1U << samples.length;
            samples ~= sample;
        }
        Rational[1U << guardWidthLimit] masses;
        if (!matchMasses(samples, masses)) return null;
        auto mean = Rational(0);
        foreach (assignment, mass; masses[0 .. 1U << samples.length]) {
            if (mass.isZero()) continue;
            auto peak = long.min;
            foreach (path; paths) {
                auto finish = path.offset;
                foreach (sample, weight; path.weights)
                    if (weight && (assignment & masks[sample])) finish += weight;
                peak = max(peak, finish);
            }
            mean = mean + mass * Rational(peak);
        }
        return mean.boxed();
    }

    private Rational* independentPathMean(Path[] paths) {
        bool[size_t] used;
        Rational[long][] distributions;
        long floor = long.min;
        foreach (path; paths) {
            Rational[long] mass = [path.offset: Rational(1)];
            foreach (sample, weight; path.weights) {
                if (!weight) continue;
                auto p = probabilities.get(sample, null);
                if (p is null || sample in used || mass.length > budget.remaining) return null;
                budget.spend(mass.length);
                used[sample] = true;
                Rational[long] combined;
                void add(long time, Rational probability) {
                    if (!probability.isZero())
                        combined[time] = combined.get(time, Rational(0)) + probability;
                }
                auto absent = Rational(1) - *p;
                foreach (time, probability; mass) {
                    add(time, probability * absent);
                    add(time + weight, probability * *p);
                }
                if (combined.length > (1U << guardWidthLimit)) return null;
                mass = combined;
            }
            long minimum = long.max;
            foreach (time; mass.byKey) minimum = min(minimum, time);
            floor = max(floor, minimum);
            distributions ~= mass;
        }
        if (!independentSamples(used.keys)) return null;

        // Above the largest lane minimum every CDF is positive. Updating
        // the product at each jump avoids iterating over joint outcomes.
        Rational[long] ratios;
        auto cumulative = Rational(1);
        foreach (mass; distributions) {
            if (mass.length > budget.remaining) return null;
            budget.spend(mass.length);
            auto times = mass.keys;
            times.sort();
            auto lane = Rational(0);
            auto atFloor = Rational(0);
            foreach (time; times) {
                auto previous = lane;
                lane = lane + mass[time];
                if (time > floor)
                    ratios[time] = ratios.get(time, Rational(1)) * (lane / previous);
                else atFloor = lane;
            }
            cumulative = cumulative * atFloor;
        }
        auto times = ratios.keys;
        times.sort();
        auto mean = Rational(floor);
        foreach (time; times) {
            mean = mean + (Rational(1) - cumulative) * Rational(time - floor);
            cumulative = cumulative * ratios[time];
            floor = time;
        }
        return mean.boxed();
    }

    Depth latest(Depth[] candidates) {
        if (!candidates.length) return zero;
        size_t first;
        foreach (i, other; candidates) {
            auto best = candidates[first];
            if (other.high > best.high || other.high == best.high && other.low > best.low) first = i;
        }

        auto highest = candidates[first];
        auto lower = highest.low, upper = highest.high;
        bool proof = true;
        foreach (i, other; candidates) {
            // After a merge only the mean may survive. Reintroducing the
            // initial path would then require its lost joint distribution.
            if (i == first) continue;
            lower = max(lower, other.low);
            if (proof) {
                Depth merged;
                proof = maximum(highest, other, merged);
                if (proof) highest = merged;
            }
        }
        if (proof) return highest;
        // A mean alone does not identify the joint expression.
        auto mean = candidates.length < 3 ? null : parallelMean(candidates, lower);
        if (mean is null) mean = pathMean(candidates, lower);
        return Depth(lower, upper, 0, next++, mean);
    }

    Depth choose(size_t sample, Rational* probability, Depth absent, Depth present, bool isolated = false) {
        if (probability !is null) {
            if (probability.isZero()) return absent;
            if (*probability == Rational(1)) return present;
            readout(sample, probability, isolated);
        }
        auto lo = min(absent.low, present.low), hi = max(absent.high, present.high);
        if (absent.expression == present.expression) {
            auto delta = present.offset - absent.offset;
            if (!delta) return absent;
            auto increment = Increment(absent.expression, sample, delta);
            auto existing = increment in increments;
            size_t id;
            if (existing is null) {
                id = next++;
                increments[increment] = id;
                byID[id] = increment;
            } else id = *existing;
            Rational* mean;
            if (absent.mean !is null && probability !is null)
                mean = (*absent.mean + *probability * Rational(delta)).boxed();
            return Depth(lo, hi, absent.offset, id, mean);
        }
        auto combination = Conditional(sample, absent.expression, present.expression, absent.offset, present.offset);
        auto prior = combination in conditions;
        if (prior is null) {
            conditions[combination] = next++;
            prior = combination in conditions;
        }
        return Depth(lo, hi, 0, *prior, null);
    }
}

Rational* expectedDepth(ScheduleNode[] nodes, FeedbackResult feedback,
                        size_t metric, ProofBudget budget) {
    auto expressions = new DepthExpressions(budget);
    struct Readout {
        size_t ordinal;
        Depth ready;
        Rational* probability;
        bool valid, inverted, independent;
    }
    size_t sequence;
    Readout[size_t] bits;
    Readout[size_t] basisReadouts;
    Readout[ReadoutAddress] linkedSamples;
    foreach (link; feedback.aliases) linkedSamples[link.source] = Readout.init;
    Depth[size_t] clocks;
    auto zero = expressions.zero;

    Readout capture(ReadoutAddress address, Depth finish, Rational* probability, bool independent,
                    Readout* repeated = null) {
        Readout sample;
        if (auto link = address in feedback.aliases) {
            sample = linkedSamples[link.source];
            sample.inverted ^= link.inverted;
        } else if (repeated !is null) {
            sample = *repeated;
            if (sample.probability is null && probability !is null)
                sample.probability = sample.inverted ? (Rational(1) - *probability).boxed() : probability;
        } else sample = Readout(++sequence, finish, probability, true, false, independent);
        // Aliases retain their value but the destination waits for this write.
        sample.ready = finish;
        if (auto linked = address in linkedSamples) *linked = sample;
        expressions.readout(sample.ordinal, sample.probability, sample.independent);
        if (auto form = address in feedback.fairParities)
            expressions.certifyParity(sample.ordinal, *form, sample.inverted);
        return sample;
    }

    bool update(ref Depth[size_t] state, Layer[] layers) {
        foreach (layer; layers) {
            budget.spend(1 + layer.wires.length);
            if (metric == 1 && layer.unknownT) return false;
            if (!(layer.metrics & (1U << metric))) continue;
            Depth[] incoming;
            foreach (wire; layer.wires) incoming ~= state.get(wire, zero);
            auto finish = expressions.add(expressions.latest(incoming), cast(long) layer.weight(metric));
            foreach (wire; layer.wires) state[wire] = finish;
        }
        return true;
    }

    bool arm(ref Depth[size_t] state, ScheduleNode[] block, bool unconditional = false) {
        foreach (node; block) {
            budget.spend(1);
            final switch (node.kind) {
                case LayerKind.gates:
                    if (!update(state, node.layers)) return false;
                    if (node.diagonalEffect) break;
                    foreach (gate; node.events) {
                        if (diagonal(gate.name)) continue;
                        if (unconditional && (gate.name == "x" || gate.name == "y")) {
                            if (auto previous = gate.wires[0].id in basisReadouts) previous.inverted = !previous.inverted;
                        } else foreach (wire; gate.wires) basisReadouts.remove(wire.id);
                    }
                    break;
                case LayerKind.fence: if (!update(state, [Layer(node.wires)])) return false; break;
                case LayerKind.reset:
                    foreach (wire; node.wires) {
                        if (!update(state, [Layer.operation([wire], 0)])) return false;
                        basisReadouts.remove(wire);
                    }
                    break;
                case LayerKind.measure, LayerKind.choice, LayerKind.copy: return false;
            }
        }
        return true;
    }

    foreach (position, node; nodes) {
        budget.spend(1);
        if (node.kind == LayerKind.measure) {
            auto probabilities = feedback.marginals.get(node, []);
            auto independent = feedback.independent.get(node, []);
            foreach (i, wire; node.wires) {
                Depth[] incoming = [clocks.get(wire, zero)];
                if (node.keys.length && node.keys[i] in bits) incoming ~= bits[node.keys[i]].ready;
                auto finish = expressions.add(expressions.latest(incoming), metric == 0 ? 1 : 0);
                clocks[wire] = finish;
                auto probability = probabilities.length ? probabilities[i] : null;
                auto address = ReadoutAddress(node, i, position);
                auto sample = capture(address, finish, probability, independent.length && independent[i], wire in basisReadouts);
                basisReadouts[wire] = sample;
                if (node.keys.length) bits[node.keys[i]] = sample;
            }
        } else if (node.kind == LayerKind.copy) {
            auto captured = new Readout[node.xorCopy ? 0 : node.sources.length];
            Depth ready;
            if (node.sources.length || node.constantKnown) {
                Depth[] incoming;
                foreach (index, key; node.sources) {
                    auto value = bits.get(key, Readout(0, zero));
                    if (!node.xorCopy) captured[index] = value;
                    incoming ~= value.ready;
                }
                foreach (key; node.keys ~ node.copyDependencies) incoming ~= bits.get(key, Readout(0, zero)).ready;
                ready = expressions.latest(incoming);
            }
            if (node.xorCopy) {
                auto p = feedback.marginals.get(node, []);
                bits[node.keys[0]] = capture(ReadoutAddress(node, 0, position), ready, p.length ? p[0] : null, false);
                continue;
            }
            foreach (index, key; node.keys) {
                auto value = node.sources.length ? captured[index] : Readout.init;
                if (node.constantKnown) {
                    value.probability = new Rational(node.constantAt(index) ? 1 : 0);
                    value.valid = true;
                }
                value.inverted ^= node.invertedCopy;
                value.ready = node.sources.length || node.constantKnown ? ready : bits.get(key, Readout(0, zero)).ready;
                bits[key] = value;
            }
        } else if (node.kind == LayerKind.choice) {
            if (node.complexGuard || !node.keys.length) return null;
            auto measurement = bits.get(node.keys[0], Readout.init);
            if (!measurement.valid) return null;
            auto positive = node.positiveGuard != measurement.inverted;
            if (node.guardPattern.length) {
                Depth[] incoming;
                foreach (key; node.keys) {
                    auto value = bits.get(key, Readout.init);
                    if (!value.valid) return null;
                    incoming ~= value.ready;
                }
                auto probability = feedback.branchProbabilities.get(node, null);
                measurement = Readout(++sequence, expressions.latest(incoming), probability, true);
                if (auto pattern = node in feedback.matches) expressions.defineMatch(measurement.ordinal, *pattern);
                positive = true;
            } else if (node.guardOutcomes.length) {
                auto probability = feedback.branchProbabilities.get(node, null);
                Readout[guardWidthLimit] inputs;
                Depth[guardWidthLimit] ready;
                foreach (i, key; node.keys) {
                    auto value = bits.get(key, Readout.init);
                    if (!value.valid) return null;
                    inputs[i] = value;
                    ready[i] = value.ready;
                }
                auto count = node.keys.length;
                Predicate predicate;
                foreach (i, input; inputs[0 .. count]) {
                    if (input.probability is null ||
                        !input.probability.isZero() && *input.probability != Rational(1))
                        predicate.inputs[i] = input.ordinal;
                }
                foreach (assignment; 0 .. node.guardOutcomes.length) {
                    size_t slot;
                    foreach (i, input; inputs[0 .. count]) {
                        bool value = predicate.inputs[i] ? (assignment & (1U << i)) != 0
                                                         : input.probability !is null && !input.probability.isZero();
                        if (value != input.inverted) slot |= 1U << i;
                    }
                    if (node.guardOutcomes[slot]) predicate.trueCases |= cast(ushort)(1U << assignment);
                }
                measurement = Readout(++sequence, expressions.latest(ready[0 .. count]), probability, true);
                expressions.definePredicate(measurement.ordinal, predicate);
                if (auto form = node in feedback.fairGuards) expressions.certifyParity(measurement.ordinal, *form);
                positive = true;
            }
            Depth[size_t] yes, no;
            foreach (wire; node.wires) {
                auto start = expressions.latest([clocks.get(wire, zero), measurement.ready]);
                yes[wire] = no[wire] = start;
            }
            if (!arm(yes, positive ? node.yes : node.no) ||
                !arm(no, positive ? node.no : node.yes)) return null;
            foreach (wire; node.wires)
                clocks[wire] = expressions.choose(measurement.ordinal, measurement.probability, no[wire], yes[wire],
                                                  measurement.independent);
        } else if (!arm(clocks, [node], true)) return null;
    }
    return expressions.latest(clocks.values).mean;
}
