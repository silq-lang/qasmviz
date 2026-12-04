module simulation;

import unitary : Complex64, Matrix, cis, unitary;
import gates : canonicalName;
import std.algorithm : sort;
import std.bigint : BigInt;
import std.json : JSONValue;
import std.math : sqrt;
import std.random : Random, uniform;

interface Statevector {
    void gate(string name, size_t[] wires, double[] args = null, string modifier = "");
    void gate(Matrix matrix, size_t[] wires, string modifier);
    bool measure(size_t wire);
    void reset(size_t wire);
    void restart();
    JSONValue json(size_t outputWidth);
}

Statevector newStatevector(size_t width, uint seed) {
    if (width <= ulong.sizeof * 8) return new SparseState!ulong(width, seed);
    return new SparseState!BigInt(width, seed);
}

private final class SparseState(Word) : Statevector {
    private Complex64[Word] amplitudes;
    private size_t width, work;
    private Random random;

    this(size_t width, uint seed) {
        this.width = width;
        random.seed(seed);
        restart();
    }

    void restart() {
        work = 0;
        amplitudes = null;
        amplitudes[integer(0)] = Complex64(1, 0);
    }

    private static Word integer(ulong value) {
        static if (is(Word == ulong)) return value;
        else return BigInt(value);
    }

    private static bool bitAt(Word word, size_t wire) {
        static if (is(Word == ulong)) return ((word >> wire) & 1) != 0;
        else {
            enum digitBits = ulong.sizeof * 8;
            auto digit = wire / digitBits;
            return digit < word.ulongLength() && ((word.getDigit(digit) >> (wire % digitBits)) & 1) != 0;
        }
    }

    private void spend(size_t amount) {
        if (amount > 200_000_000 - work)
            throw new Exception("simulation exceeded its amplitude work budget");
        work += amount;
    }

    void phase(double radians) {
        spend(amplitudes.length);
        auto phase = cis(radians);
        foreach (ref amplitude; amplitudes) amplitude *= phase;
    }

    void gate(string name, size_t[] wires, double[] args = null, string modifier = "") {
        name = canonicalName(name);
        size_t controls;
        bool open;
        if (modifier.length) {
            controls = 1;
            open = modifier == "negctrl";
        }
        if (name == "gphase") {
            if (!controls) {
                phase(args[0]);
            } else {
                spend(amplitudes.length);
                auto scalar = cis(args[0]);
                foreach (word, ref amplitude; amplitudes)
                    if (bitAt(word, wires[0]) != open) amplitude *= scalar;
            }
            return;
        }
        if (name == "ccx" || name == "cswap" || name == "cx") {
            controls += name == "ccx" ? 2 : 1;
            name = name == "cswap" ? "swap" : "x";
        }
        auto mask = integer(0);
        foreach (wire; wires[0 .. controls]) mask |= integer(1) << wire;
        auto required = open ? mask ^ (integer(1) << wires[0]) : mask;
        apply(unitary(name, args), wires[controls .. $], mask, required);
    }

    void gate(Matrix matrix, size_t[] wires, string modifier) {
        if (!modifier.length) apply(matrix, wires, integer(0), integer(0));
        else {
            auto control = integer(1) << wires[0];
            apply(matrix, wires[1 .. $], control, modifier == "ctrl" ? control : integer(0));
        }
    }

    private void apply(Matrix gate, size_t[] wires, Word control, Word required) {
        spend(amplitudes.length * gate.size);
        Word[] flips = [integer(0)];
        foreach (wire; wires) {
            auto preceding = flips.length;
            auto bit = integer(1) << wire;
            foreach (i; 0 .. preceding) flips ~= flips[i] | bit;
        }
        auto change = flips[$-1];
        Complex64[Word] updated;
        foreach (word, amplitude; amplitudes) {
            if ((word & control) != required) {
                updated[word] = amplitude;
                continue;
            }
            size_t column;
            foreach (i, wire; wires) column |= cast(size_t)bitAt(word, wire) << i;
            auto otherWires = word ^ (word & change);
            foreach (row, toggle; flips) {
                auto coefficient = gate.at(row, column);
                if (coefficient.re || coefficient.im) {
                    auto target = otherWires | toggle;
                    auto current = updated.get(target, Complex64(0, 0));
                    updated[target] = current + coefficient * amplitude;
                }
            }
        }
        // Keep cancellation leftovers below roundoff out of the sparse map.
        // Measurement samples are taken from the resulting norm.
        Word[] zeroes;
        foreach (word, amplitude; updated)
            if (norm(amplitude) <= 1e-30) zeroes ~= word;
        foreach (word; zeroes) updated.remove(word);
        if (updated.length > 4_194_304)
            throw new Exception("simulation exceeded four million populated basis states");
        amplitudes = updated;
    }

    bool measure(size_t wire) {
        spend(amplitudes.length);
        double[2] probabilities = [0.0, 0.0];
        foreach (word, amplitude; amplitudes) probabilities[bitAt(word, wire)] += norm(amplitude);
        auto result = uniform(0.0, probabilities[0] + probabilities[1], random) >= probabilities[0];
        auto scale = sqrt(probabilities[result]);
        Word[] rejected;
        foreach (word, ref amplitude; amplitudes) {
            if (bitAt(word, wire) != result) rejected ~= word;
            else amplitude /= scale;
        }
        foreach (word; rejected) amplitudes.remove(word);
        return result;
    }

    void reset(size_t wire) {
        if (measure(wire)) gate("x", [wire]);
    }

    JSONValue json(size_t outputWidth) {
        assert(outputWidth >= width);
        if (outputWidth && amplitudes.length > 100_000_000 / outputWidth)
            throw new Exception("simulation basis labels exceed the output size limit");
        JSONValue[] states;
        auto words = amplitudes.keys;
        words.sort();
        foreach (word; words) {
            auto amplitude = amplitudes[word];
            auto basis = new char[outputWidth];
            basis[width .. $] = '0';
            foreach (index; 0 .. width)
                basis[index] = bitAt(word, index) ? '1' : '0';
            states ~= JSONValue(["basis": JSONValue(basis.idup), "re": JSONValue(amplitude.re),
                                 "im": JSONValue(amplitude.im)]);
        }
        return JSONValue(states);
    }
}

private double norm(Complex64 a) { return a.re * a.re + a.im * a.im; }
