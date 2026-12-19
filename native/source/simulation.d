module simulation;

import unitary : Complex64, Matrix, cis, unitary;
import gates : canonicalName;
import std.algorithm : sort;
import std.bigint : BigInt;
import std.json : JSONValue;
import std.math : sqrt;
import std.random : Random, uniform;

version (QBlaze) enum hasQBlaze = true;
else enum hasQBlaze = false;
enum Simulator { automatic, native, qblaze }

interface Statevector {
    void close();
    void gate(string name, size_t[] wires, double[] args = null, string modifier = "");
    void gate(Matrix matrix, size_t[] wires, string modifier);
    bool measure(size_t wire);
    void reset(size_t wire);
    void restart();
    JSONValue json(size_t outputWidth);
}

Statevector newStatevector(size_t width, uint seed, Simulator backend, bool amplitudes, size_t limit, size_t threads) {
    version (QBlaze) {
        import qblaze : BlazeState, qblaze_max_qubit_count;
        if (backend != Simulator.native && width <= qblaze_max_qubit_count())
            return new BlazeState(width, seed, amplitudes, limit, threads);
        if (backend == Simulator.qblaze)
            throw new Exception("circuit exceeds the qblaze qubit limit, use --no-qblaze");
    } else if (backend == Simulator.qblaze)
        throw new Exception("--use-qblaze requires a build with QBLAZE=1");
    if (width <= ulong.sizeof * 8) return new State!ulong(width, seed);
    return new State!BigInt(width, seed);
}

private final class State(Word) : Statevector {
    private enum maxDenseWidth = 20;
    private enum minDensePopulation = 256;
    private enum roundingFloor = 1e-30;
    private Complex64[Word] amplitudes;
    private Complex64[] dense;
    private size_t populated;
    private size_t width, work;
    private Random random;

    this(size_t width, uint seed) {
        this.width = width;
        random.seed(seed);
        restart();
    }

    void close() {}

    void restart() {
        work = 0;
        dense = null;
        populated = 0;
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
        spend(population);
        auto phase = cis(radians);
        if (dense.length) {
            foreach (ref amplitude; dense) amplitude *= phase;
        } else {
            foreach (ref amplitude; amplitudes) amplitude *= phase;
        }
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
                spend(population);
                auto scalar = cis(args[0]);
                auto wire = wires[0];
                if (dense.length) {
                    foreach (word, ref amplitude; dense)
                        if (((word >> wire) & 1) != open) amplitude *= scalar;
                } else {
                    foreach (word, ref amplitude; amplitudes)
                        if (bitAt(word, wire) != open) amplitude *= scalar;
                }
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
        spend(population * gate.size);
        Word[] flips = [integer(0)];
        foreach (wire; wires) {
            auto preceding = flips.length;
            auto bit = integer(1) << wire;
            foreach (i; 0 .. preceding) flips ~= flips[i] | bit;
        }
        static if (is(Word == ulong)) {
            if (dense.length) {
                applyDense(gate, flips, control, required);
                return;
            }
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
            if (norm(amplitude) <= roundingFloor) zeroes ~= word;
        foreach (word; zeroes) updated.remove(word);
        if (updated.length > 4_194_304)
            throw new Exception("simulation exceeded four million populated basis states");
        amplitudes = updated;
        static if (is(Word == ulong)) promote();
    }

    private size_t population() const {
        return dense.length ? populated : amplitudes.length;
    }

    static if (is(Word == ulong)) {
        private void promote() {
            if (width > maxDenseWidth || amplitudes.length < minDensePopulation) return;
            auto length = cast(size_t)1 << width;
            if (amplitudes.length < length / 4) return;
            dense = new Complex64[length];
            dense[] = Complex64(0, 0);
            foreach (word, amplitude; amplitudes) dense[cast(size_t)word] = amplitude;
            populated = amplitudes.length;
            amplitudes = null;
        }

        private void compact() {
            if (populated >= minDensePopulation / 2 && populated >= dense.length / 16) return;
            foreach (word, amplitude; dense)
                if (nonzero(amplitude)) amplitudes[word] = amplitude;
            dense = null;
        }

        private void applyDense(ref Matrix gate, ulong[] flips, ulong control, ulong required) {
            auto input = new Complex64[flips.length];
            auto fixedBits = flips[$-1] | control;
            // Each group is independent. Visit the assignments to the free
            // bits and update the target subvector in place after reading it.
            for (ulong base; base < dense.length; base = ((base | fixedBits) + 1) & ~fixedBits) {
                auto word = base | required;
                foreach (column, flip; flips) {
                    input[column] = dense[cast(size_t)(word | flip)];
                    populated -= nonzero(input[column]);
                }
                foreach (row, flip; flips) {
                    auto amplitude = Complex64(0, 0);
                    foreach (column, value; input) {
                        auto coeff = gate.at(row, column);
                        if (nonzero(value) && nonzero(coeff)) amplitude += coeff * value;
                    }
                    if (norm(amplitude) <= roundingFloor) amplitude = Complex64(0, 0);
                    else ++populated;
                    dense[cast(size_t)(word | flip)] = amplitude;
                }
            }
            compact();
        }
    }

    bool measure(size_t wire) {
        spend(population);
        double[2] probabilities = [0.0, 0.0];
        static if (is(Word == ulong)) {
            if (dense.length) {
                foreach (word, amplitude; dense) probabilities[bitAt(word, wire)] += norm(amplitude);
                auto result = sample(probabilities);
                auto scale = sqrt(probabilities[result]);
                populated = 0;
                foreach (word, ref amplitude; dense) {
                    if (bitAt(word, wire) != result) amplitude = Complex64(0, 0);
                    else if (nonzero(amplitude)) {
                        amplitude /= scale;
                        ++populated;
                    }
                }
                compact();
                return result;
            }
        }
        foreach (word, amplitude; amplitudes) probabilities[bitAt(word, wire)] += norm(amplitude);
        auto result = sample(probabilities);
        auto scale = sqrt(probabilities[result]);
        Word[] rejected;
        foreach (word, ref amplitude; amplitudes) {
            if (bitAt(word, wire) != result) rejected ~= word;
            else amplitude /= scale;
        }
        foreach (word; rejected) amplitudes.remove(word);
        return result;
    }

    private bool sample(double[2] probabilities) {
        return uniform(0.0, probabilities[0] + probabilities[1], random) >= probabilities[0];
    }

    void reset(size_t wire) {
        if (measure(wire)) gate("x", [wire]);
    }

    JSONValue json(size_t outputWidth) {
        assert(outputWidth >= width);
        if (outputWidth && population > 100_000_000 / outputWidth)
            throw new Exception("simulation basis labels exceed the output size limit");
        JSONValue[] states;
        void append(Word word, Complex64 amplitude) {
            auto basis = new char[outputWidth];
            basis[width .. $] = '0';
            foreach (index; 0 .. width)
                basis[index] = bitAt(word, index) ? '1' : '0';
            states ~= JSONValue(["basis": JSONValue(basis.idup), "re": JSONValue(amplitude.re),
                                 "im": JSONValue(amplitude.im)]);
        }
        static if (is(Word == ulong)) {
            if (dense.length) {
                foreach (word, amplitude; dense)
                    if (nonzero(amplitude)) append(word, amplitude);
                return JSONValue(states);
            }
        }
        auto words = amplitudes.keys;
        words.sort();
        foreach (word; words) append(word, amplitudes[word]);
        return JSONValue(states);
    }
}

private double norm(Complex64 a) { return a.re * a.re + a.im * a.im; }
private bool nonzero(Complex64 a) { return a.re != 0 || a.im != 0; }
