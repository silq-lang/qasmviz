module schedule;

import gates : Primitive, sqrtTWeight;
import std.algorithm : max, min;

enum Metric : size_t { logical, t, two, st, weightedT }
private alias Times = ulong[Metric.max + 1];
enum LayerKind { gates, measure, reset, fence, choice, copy }

enum guardWidthLimit = 4;

struct Layer {
    size_t[] wires;
    ulong[3] work;
    bool unknownT;
    ubyte metrics = 0b11111;
    bool sqrtT;

    ulong weight(size_t metric) const {
        if (metric == Metric.st) return sqrtT;
        if (metric == Metric.weightedT) return work[Metric.t] + sqrtTWeight * sqrtT;
        return work[metric];
    }

    static Layer operation(size_t[] wires, ulong tWeight, bool tUnknown = false, bool sqrtT = false) {
        return Layer(wires, [1, tWeight, cast(ulong)(wires.length == 2)], tUnknown, 0b11111, sqrtT);
    }
}

final class ScheduleNode {
    LayerKind kind;
    Layer[] layers;
    Primitive[] events;
    Primitive[] selected;
    string instruction;
    ulong[string] counts;
    bool unknownT, positiveGuard, complexGuard;
    bool diagonalEffect; // Exact diagonal operation whose basis decomposition may change intermediate bits.
    bool[] guardOutcomes; // Truth table, indexed by the bits in keys.
    bool[] guardPattern; // A single matching or excluded assignment for a wide guard.
    bool[] guardMask; // Masked-out bits still determine when the register is ready.
    size_t[] wires; // Includes both fields for a measurement, or all possible wires of a branch.
    size_t[] keys;
    size_t[] sources; // Snapshot one source per destination, or all terms of an XOR.
    size_t[] copyDependencies; // Other inputs needed before the copy is ready.
    bool xorCopy, invertedCopy, constantKnown, constantBit;
    bool[] xorExcluded; // Masked inputs still participate in readout tracing and scheduling.
    bool[] constantBits;

    bool[] activeReadouts;
    ScheduleNode[] yes, no;
    bool nestedFlow;
    size_t[] branchKeys, writtenKeys;

    this(LayerKind kind) { this.kind = kind; }

    bool constantAt(size_t index) const {
        return constantBits.length ? constantBits[index] : constantBit;
    }
}

struct Clock {
    private Times[size_t] qubits, bits;
    bool unknownT;

    Clock copy() {
        Clock result;
        result.qubits = qubits.dup;
        result.bits = bits.dup;
        result.unknownT = unknownT;
        return result;
    }

    void apply(Layer layer) {
        Times finish;
        unknownT |= layer.unknownT;
        foreach (wire; layer.wires) mergeMax(finish, qubits.get(wire, Times.init));
        foreach (i; 0 .. finish.length) finish[i] += layer.weight(i);
        foreach (wire; layer.wires) {
            auto previous = qubits.get(wire, Times.init);
            foreach (i; 0 .. Times.length)
                if (layer.metrics & (1U << i)) previous[i] = finish[i];
            qubits[wire] = previous;
        }
    }

    void gate(Layer[] layers) {
        foreach (layer; layers) apply(layer);
    }

    void sync(size_t[] wires, size_t[] guard) {
        Times ready;
        foreach (key; guard) mergeMax(ready, bits.get(key, Times.init));
        foreach (wire; wires) {
            auto prior = qubits.get(wire, Times.init);
            mergeMax(prior, ready);
            qubits[wire] = prior;
        }
    }

    void copyBits(size_t[] source, size_t[] target, bool freshStorage = false) {
        Times ready;
        foreach (key; source) mergeMax(ready, bits.get(key, Times.init));
        if (!freshStorage) foreach (key; target) mergeMax(ready, bits.get(key, Times.init));
        foreach (key; target) bits[key] = ready;
    }

    void copyCells(size_t[][] sources, size_t[] targets) {
        auto times = new Times[targets.length];
        foreach (i, ref ready; times) {
            ready = bits.get(targets[i], Times.init);
            foreach (source; sources[i]) mergeMax(ready, bits.get(source, Times.init));
        }
        foreach (i, target; targets) bits[target] = times[i];
    }

    void measure(size_t wire, size_t[] keys, ulong depth = 1) {
        auto ready = qubits.get(wire, Times.init);
        foreach (key; keys) mergeMax(ready, bits.get(key, Times.init));
        ready[Metric.logical] += depth;
        qubits[wire] = ready;
        foreach (key; keys) bits[key] = ready;
    }

    void capture(size_t[] wires, size_t key) {
        auto ready = bits.get(key, Times.init);
        foreach (wire; wires) mergeMax(ready, qubits.get(wire, Times.init));
        bits[key] = ready;
    }

    void visit(ScheduleNode[] nodes, bool upper, bool measurementDepth = false) {
        foreach (node; nodes) {
            final switch (node.kind) {
                case LayerKind.gates:
                    if (measurementDepth) foreach (layer; node.layers) apply(Layer(layer.wires));
                    else gate(node.layers);
                    break;
                case LayerKind.fence:
                    apply(Layer(node.wires));
                    break;
                case LayerKind.reset:
                    foreach (wire; node.wires)
                        apply(measurementDepth ? Layer([wire]) : Layer.operation([wire], 0));
                    break;
                case LayerKind.measure:
                    foreach (i, wire; node.wires) {
                        auto weight = !measurementDepth || node.activeReadouts.length && node.activeReadouts[i] ? 1 : 0;
                        measure(wire, node.keys.length ? node.keys[i .. i+1] : [], weight);
                    }
                    break;
                case LayerKind.copy:
                    if (node.sources.length || node.constantKnown)
                        copyBits(node.sources ~ node.copyDependencies, node.keys);
                    break;
                case LayerKind.choice:
                    if (!node.wires.length) break;
                    sync(node.wires, node.keys);
                    // Preserve the entry clocks for both arms.
                    Clock alternative;
                    foreach (wire; node.wires) alternative.qubits[wire] = qubits[wire];
                    foreach (key; node.branchKeys)
                        alternative.bits[key] = bits.get(key, Times.init);
                    alternative.visit(node.no, upper, measurementDepth);
                    visit(node.yes, upper, measurementDepth);
                    unknownT |= alternative.unknownT;
                    void merge(ref Times[size_t] state, Times[size_t] other, size_t[] keys) {
                        foreach (key; keys) {
                            auto selected = state.get(key, Times.init);
                            auto competing = other.get(key, Times.init);
                            foreach (i; 0 .. Times.length)
                                selected[i] = upper ? max(selected[i], competing[i]) : min(selected[i], competing[i]);
                            state[key] = selected;
                        }
                    }
                    merge(qubits, alternative.qubits, node.wires);
                    merge(bits, alternative.bits, node.writtenKeys);
                    break;
            }
        }
    }

    Times peak() const {
        Times result;
        foreach (ready; qubits) mergeMax(result, ready);
        return result;
    }
}

private void mergeMax(ref Times destination, Times source) {
    foreach (i; 0 .. destination.length) destination[i] = max(destination[i], source[i]);
}
