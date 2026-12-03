module simulation;

import unitary : Complex64, Matrix, cis, controlled, unitary;
import gates : canonicalName;
import std.algorithm : sort;
import std.json : JSONValue;
import std.math : sqrt;
import std.random : Random, uniform, unpredictableSeed;

final class Statevector {
    private Complex64[ulong] amplitudes;
    private size_t width, work;
    private Random random;

    this(size_t width) {
        if (width > 63) throw new Exception("simulation supports at most 63 logical qubits");
        this.width = width;
        random.seed(unpredictableSeed);
        amplitudes[0] = Complex64(1, 0);
    }

    private void spend(size_t amount) {
        work += amount;
        if (work > 200_000_000)
            throw new Exception("simulation exceeded its amplitude work budget");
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
                auto bit = 1UL << wires[0];
                auto scalar = cis(args[0]);
                foreach (word, ref amplitude; amplitudes)
                    if (((word & bit) != 0) != open) amplitude *= scalar;
            }
            return;
        }
        if (name == "ccx" || name == "cswap" || name == "cx") {
            controls += name == "ccx" ? 2 : 1;
            name = name == "cswap" ? "swap" : "x";
        }
        ulong mask;
        foreach (wire; wires[0 .. controls]) mask |= 1UL << wire;
        auto required = open ? mask & ~(1UL << wires[0]) : mask;
        apply(unitary(name, args), wires[controls .. $], mask, required);
    }

    void gate(Matrix matrix, size_t[] wires, string modifier) {
        if (!modifier.length) apply(matrix, wires, 0, 0);
        else {
            auto control = 1UL << wires[0];
            apply(matrix, wires[1 .. $], control, modifier == "ctrl" ? control : 0);
        }
    }

    private void apply(Matrix gate, size_t[] wires, ulong control, ulong required) {
        spend(amplitudes.length * gate.size);
        ulong[] flips = [0];
        foreach (wire; wires) {
            auto preceding = flips.length;
            foreach (i; 0 .. preceding) flips ~= flips[i] | (1UL << wire);
        }
        auto change = flips[$-1];
        Complex64[ulong] updated;
        foreach (word, amplitude; amplitudes) {
            if ((word & control) != required) {
                updated[word] = amplitude;
                continue;
            }
            size_t column;
            foreach (i, wire; wires) column |= cast(size_t)(((word >> wire) & 1) << i);
            foreach (row, toggle; flips) {
                auto coefficient = gate.at(row, column);
                if (coefficient.re || coefficient.im) {
                    auto target = (word & ~change) | toggle;
                    auto current = updated.get(target, Complex64(0, 0));
                    updated[target] = current + coefficient * amplitude;
                }
            }
        }
        // Keep cancellation leftovers below roundoff out of the sparse map.
        // Measurement samples are taken from the resulting norm.
        ulong[] zeroes;
        foreach (word, amplitude; updated)
            if (norm(amplitude) <= 1e-30) zeroes ~= word;
        foreach (word; zeroes) updated.remove(word);
        if (updated.length > 4_194_304)
            throw new Exception("simulation exceeded four million populated basis states");
        amplitudes = updated;
    }

    bool measure(size_t wire) {
        spend(amplitudes.length);
        auto bit = 1UL << wire;
        double[2] probabilities = [0.0, 0.0];
        foreach (word, amplitude; amplitudes) probabilities[(word & bit) != 0] += norm(amplitude);
        auto result = uniform(0.0, probabilities[0] + probabilities[1], random) >= probabilities[0];
        auto scale = sqrt(probabilities[result]);
        ulong[] rejected;
        foreach (word, ref amplitude; amplitudes) {
            if (((word & bit) != 0) != result) rejected ~= word;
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
        JSONValue[] states;
        auto words = amplitudes.keys;
        words.sort();
        foreach (word; words) {
            auto amplitude = amplitudes[word];
            auto basis = new char[outputWidth];
            basis[width .. $] = '0';
            foreach (index; 0 .. width)
                basis[index] = (word >> index) & 1 ? '1' : '0';
            states ~= JSONValue(["basis": JSONValue(basis.idup), "re": JSONValue(amplitude.re),
                                 "im": JSONValue(amplitude.im)]);
        }
        return JSONValue(states);
    }
}

private double norm(Complex64 a) { return a.re * a.re + a.im * a.im; }
