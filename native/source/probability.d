module probability;

import exact : Rational;
import unitary : Matrix, unitary;
import std.bigint : BigInt;
import std.math : abs, SQRT2;

final class AnalysisUnavailable : Exception {
    this() { super("exact expectation proof unavailable"); }
}

/// A + B sqrt(2), retaining an irrational part until costs have been summed.
struct Quadratic {
    Rational rational, root;

    this(long value) {
        rational = Rational(value);
        root = Rational(0);
    }

    Quadratic opBinary(string op : "+")(Quadratic other) const {
        auto result = Quadratic(0);
        result.rational = rational + other.rational;
        result.root = root + other.root;
        return result;
    }

    Quadratic opBinary(string op : "*")(Quadratic other) const {
        auto result = Quadratic(0);
        result.rational = rational * other.rational + Rational(2) * (root * other.root);
        result.root = rational * other.root + root * other.rational;
        return result;
    }

    Quadratic opBinary(string op : "*")(Rational factor) const {
        auto result = Quadratic(0);
        result.rational = rational * factor;
        result.root = root * factor;
        return result;
    }
}

// Each amplitude is (a + b sqrt(2) + i(c + d sqrt(2))) / 2^power,
// with a shared power throughout one unnormalized measurement path.
private struct Ring {
    BigInt a, b, c, d;

    Ring opBinary(string op : "+")(Ring right) const {
        return Ring(a + right.a, b + right.b, c + right.c, d + right.d);
    }

    Ring opBinary(string op : "*")(Ring right) const {
        return Ring(a * right.a + 2 * b * right.b - c * right.c - 2 * d * right.d,
                    a * right.b + b * right.a - c * right.d - d * right.c,
                    a * right.c + 2 * b * right.d + c * right.a + 2 * d * right.b,
                    a * right.d + b * right.c + c * right.b + d * right.a);
    }

    bool zero() const { return a == 0 && b == 0 && c == 0 && d == 0; }
    bool even() const { return a % 2 == 0 && b % 2 == 0 && c % 2 == 0 && d % 2 == 0; }
    Ring half() const { return Ring(a / 2, b / 2, c / 2, d / 2); }
}

private struct ExactMatrix {
    Ring[16] entries;
    size_t size;
}

private ExactMatrix exactMatrix(string name) {
    // Only fixed named gates reach this table. Their published entries
    // have rational parts 0, ±1/2, ±1 or a single ±sqrt(2)/2 term.
    auto matrix = unitary(name);
    ExactMatrix result;
    result.size = matrix.size;
    foreach (i, value; matrix.data[0 .. matrix.size * matrix.size]) {
        void convert(double scalar, out BigInt a, out BigInt b) {
            if (abs(scalar) < 1e-13) return;
            auto magnitude = abs(scalar);
            auto sign = scalar > 0 ? 1 : -1;
            if (abs(magnitude - SQRT2 / 2) < 1e-13) b = BigInt(sign);
            else if (abs(magnitude - 0.5) < 1e-13) a = BigInt(sign);
            else if (abs(magnitude - 1) < 1e-13) a = BigInt(2 * sign);
            else throw new AnalysisUnavailable();
        }
        auto entry = &result.entries[i];
        convert(value.re, entry.a, entry.b);
        convert(value.im, entry.c, entry.d);
    }
    return result;
}

final class ProofBudget {
    size_t remaining, forks;
    private ExactMatrix[string] matrices;
    private size_t[size_t] qubitIndices;

    this(size_t work) { remaining = work; }

    void spend(size_t cost) {
        if (cost > remaining) throw new AnalysisUnavailable();
        remaining -= cost;
    }

    void fork() {
        if (++forks > 48) throw new AnalysisUnavailable();
    }

    size_t qubitIndex(size_t wire) {
        if (auto index = wire in qubitIndices) return *index;
        if (qubitIndices.length == ExactVector.maxQubits) throw new AnalysisUnavailable();
        auto index = qubitIndices.length;
        qubitIndices[wire] = index;
        return index;
    }

    private const(ExactMatrix)* forGate(string name) {
        auto prior = name in matrices;
        if (prior !is null) return prior;
        matrices[name] = exactMatrix(name);
        return name in matrices;
    }
}

final class ExactVector {
    enum maxQubits = 8;
    private Ring[ulong] amplitudes;
    private uint power;
    private ProofBudget budget;

    this(ProofBudget budget) {
        this.budget = budget;
        amplitudes[0] = Ring(BigInt(1));
    }

    private this(ProofBudget budget, uint power, Ring[ulong] amplitudes) {
        this.budget = budget;
        this.power = power;
        this.amplitudes = amplitudes;
    }

    ExactVector independent() {
        return new ExactVector(budget);
    }

    void gate(string name, size_t[] wires) {
        if (name == "gphase" || name == "id") return;
        auto matrix = budget.forGate(name);
        budget.spend(amplitudes.length * (1 + matrix.size));
        ulong[] flips = [0];
        size_t[] indices;
        foreach (wire; wires) {
            auto index = budget.qubitIndex(wire);
            indices ~= index;
            auto length = flips.length;
            foreach (i; 0 .. length) flips ~= flips[i] | (1UL << index);
        }
        if (flips.length != matrix.size) throw new AnalysisUnavailable();
        auto change = flips[$-1];
        Ring[ulong] next;
        foreach (word, amplitude; amplitudes) {
            size_t column;
            foreach (i, index; indices) column |= cast(size_t)(((word >> index) & 1) << i);
            foreach (row, toggle; flips) {
                auto coefficient = matrix.entries[row * matrix.size + column];
                if (coefficient.zero) continue;
                auto destination = (word & ~change) | toggle;
                next[destination] = next.get(destination, Ring.init) + coefficient * amplitude;
            }
        }
        ulong[] vanished;
        bool even = true;
        foreach (word, value; next) {
            if (value.zero) vanished ~= word;
            else even = even && value.even;
        }
        foreach (word; vanished) next.remove(word);
        if (even) foreach (ref value; next) value = value.half();
        else if (++power > 128) throw new AnalysisUnavailable();
        amplitudes = next;
    }

    ExactVector[2] measure(size_t wire) {
        budget.spend(amplitudes.length);
        Ring[ulong][2] images;
        auto mask = 1UL << budget.qubitIndex(wire);
        foreach (word, amplitude; amplitudes) images[(word & mask) != 0][word] = amplitude;
        if (images[0].length && images[1].length) budget.fork();
        ExactVector[2] result;
        foreach (bit, image; images)
            if (image.length) result[bit] = new ExactVector(budget, power, image);
        return result;
    }

    Quadratic probability() {
        budget.spend(amplitudes.length);
        BigInt constant = BigInt(0), root = BigInt(0);
        foreach (value; amplitudes) {
            constant += value.a * value.a + value.c * value.c + 2 * (value.b * value.b + value.d * value.d);
            root += 2 * (value.a * value.b + value.c * value.d);
        }
        auto denominator = BigInt(1) << (2 * power);
        auto result = Quadratic(0);
        result.rational = Rational(constant, denominator);
        result.root = Rational(root, denominator);
        return result;
    }
}
