module basis_facts;

import basis : cliffordNames;
import exact : Rational;
import gates : Primitive, Wire;
import probability : AnalysisUnavailable, ProofBudget, Quadratic;
import unitary : Complex64, Matrix, unitary;
import core.bitop : bsf, popcnt;
import std.algorithm : canFind;
import std.complex : abs;

struct Pauli {
    ulong x, z;
}

private alias Terms = Quadratic[Pauli];

bool diagonal(string name) {
    return ["id", "z", "s", "sdg", "t", "tdg", "st", "stdg", "rz", "p", "u1", "cp", "cu1", "cz", "diagonal", "gphase"].canFind(name);
}

ulong support(Primitive gate) {
    ulong mask;
    foreach (wire; gate.wires) mask |= 1UL << wire.id;
    return mask;
}

private ulong writes(Primitive gate) {
    if (diagonal(gate.name)) return 0;
    if (gate.name == "cx" || gate.name == "cy" || gate.name == "ccx") return 1UL << gate.wires[$-1].id;
    return support(gate);
}

private Matrix pauliMatrix(size_t x, size_t z, size_t width) {
    auto matrix = Matrix(1UL << width);
    static immutable phases = [Complex64(1, 0), Complex64(0, 1), Complex64(-1, 0), Complex64(0, -1)];
    auto phase = phases[popcnt(x & z) % 4];
    foreach (i; 0 .. matrix.size) matrix.at(i ^ x, i) = (popcnt(i & z) % 2) ? -phase : phase;
    return matrix;
}

private struct LocalAction {
    size_t x, z;
    bool negative;
}

private final class Pullback {
    private LocalAction[][string] actions;
    private ProofBudget budget;

    this(ProofBudget budget) { this.budget = budget; }

    private LocalAction[] action(string name, size_t width) {
        if (auto ready = name in actions) return *ready;
        if (!cliffordNames.canFind(name) || width > 2) throw new AnalysisUnavailable();
        auto matrix = unitary(name);
        auto adjoint = matrix.conjugateTranspose();
        LocalAction[] result;
        foreach (z; 0 .. matrix.size) {
            foreach (x; 0 .. matrix.size) {
                auto image = adjoint * pauliMatrix(x, z, width) * matrix;
                size_t imageX, imageZ;
                while (imageX < matrix.size && abs(image.at(imageX, 0)) < 0.5) ++imageX;
                if (imageX == matrix.size) throw new AnalysisUnavailable();
                auto phase = image.at(imageX, 0);
                foreach (i; 0 .. width)
                    if (abs(image.at(imageX ^ (1UL << i), 1UL << i) + phase) < 1e-10)
                        imageZ |= 1UL << i;
                auto reference = pauliMatrix(imageX, imageZ, width);
                auto negative = abs(phase + reference.at(imageX, 0)) < 1e-10;
                foreach (i; 0 .. matrix.size * matrix.size)
                    if (abs(image.data[i] - (negative ? -reference.data[i] : reference.data[i])) > 1e-10)
                        throw new AnalysisUnavailable();
                result ~= LocalAction(imageX, imageZ, negative);
            }
        }
        return actions[name] = result;
    }

    static void add(ref Terms result, Pauli word, Quadratic value) {
        auto coefficient = result.get(word, Quadratic(0)) + value;
        if (coefficient.root.isZero() && coefficient.rational.isZero()) result.remove(word);
        else result[word] = coefficient;
        if (result.length > 48) throw new AnalysisUnavailable();
    }

    Terms pull(Terms terms, Primitive gate) {
        auto mask = support(gate);
        Terms result;
        foreach (word, coefficient; terms) {
            budget.spend(1);
            if (!((word.x | word.z) & mask) || diagonal(gate.name) && !(word.x & mask)) {
                add(result, word, coefficient);
                continue;
            }
            if (gate.name == "t" || gate.name == "tdg") {
                auto halfRoot = Quadratic(0);
                halfRoot.rational = coefficient.root;
                halfRoot.root = coefficient.rational / Rational(2);
                add(result, word, halfRoot);
                auto positive = ((word.z & mask) != 0) == (gate.name == "t");
                add(result, Pauli(word.x, word.z ^ mask), halfRoot * Rational(positive ? 1 : -1));
                continue;
            }
            auto width = gate.wires.length;
            auto transform = action(gate.name, width);
            size_t x, z;
            foreach (i, wire; gate.wires) {
                x |= ((word.x >> wire.id) & 1) << i;
                z |= ((word.z >> wire.id) & 1) << i;
            }
            auto image = transform[x | (z << width)];
            auto after = Pauli(word.x & ~mask, word.z & ~mask);
            foreach (i, wire; gate.wires) {
                after.x |= ((image.x >> i) & 1) << wire.id;
                after.z |= ((image.z >> i) & 1) << wire.id;
            }
            add(result, after, coefficient * Rational(image.negative ? -1 : 1));
        }
        return result;
    }

    Terms restrictKnown(Terms terms, ulong unknown, ulong ones) {
        Terms result;
        foreach (word, coefficient; terms) {
            budget.spend(1);
            if (word.x & ~unknown) continue;
            auto parity = popcnt(word.z & ones) % 2;
            add(result, Pauli(word.x, word.z & unknown), coefficient * Rational(parity ? -1 : 1));
        }
        return result;
    }
}

private struct Record {
    Primitive gate;
    ubyte[5] before; // 0 for known zero, 1 for known one, 2 for unknown.
}

private struct Opening {
    size_t ordinal;
    ubyte before;
}

private struct WireFacts {
    uint[] expression;
    size_t[] witnesses;
    bool functional = true;
    bool fair;
    bool isolated = true;

    ubyte basisValue() const {
        if (!expression.length) return 0;
        return expression.length == 1 && expression[0] == 0 ? 1 : 2;
    }
}

/// Track computational-basis support without a state vector. A functional
/// wire is determined by its witnesses' Z-basis values, independently of phase.
final class BasisFacts {
    private WireFacts[size_t] wires;
    private bool[size_t][size_t] users;
    private Opening[size_t] starts;
    private uint nextVariable;
    private bool[uint] fairVariables;
    private enum window = 32;
    private Record[window + 1] history;
    private size_t ordinal;
    private ProofBudget budget;
    private Pullback pullback;

    this(ProofBudget budget) {
        this.budget = budget;
        pullback = new Pullback(budget);
    }

    Rational* probability(size_t wire) {
        auto entry = wires.get(wire, WireFacts.init);
        auto basis = entry.basisValue;
        if (basis != 2) return new Rational(basis);
        if (entry.fair) return (Rational(1) / Rational(2)).boxed();
        return null;
    }

    bool independentReadout(size_t wire) {
        return wires.get(wire, WireFacts.init).isolated;
    }

    const(uint)[] readoutParity(size_t wire, out bool inverted) {
        auto expression = wires.get(wire, WireFacts.init).expression;
        inverted = expression.length && expression[0] == 0;
        return inverted ? expression[1 .. $] : expression;
    }

    bool hasFairVariables(scope const(uint)[] variables) {
        foreach (variable; variables) if (variable !in fairVariables) return false;
        return true;
    }

    void loseIsolation(size_t wire) {
        auto entry = wires.get(wire, WireFacts.init);
        if (!entry.isolated) return;
        entry.isolated = false;
        wires[wire] = entry;
    }

    void boundary() {
        ordinal = 0;
        starts = null;
    }

    void reset(size_t wire) {
        boundary();
        change(wire, [], true, []);
        wires[wire].isolated = true;
    }

    void invalidate(size_t wire) {
        change(wire, fresh(), false, []);
        wires[wire].isolated = false;
    }

    BasisFacts armInput(size_t[] selected) {
        auto entry = new BasisFacts(budget);
        foreach (wire; selected) {
            auto basis = wires.get(wire, WireFacts.init).basisValue;
            if (basis == 1) entry.gate(Primitive("x", [Wire(wire)]));
            if (basis == 2) entry.invalidate(wire);
        }
        return entry;
    }

    private uint[] fresh() { return [++nextVariable]; }

    void flipByReadout(size_t wire, const(uint)[] sample, bool inverted) {
        auto expression = xorParity(wires.get(wire, WireFacts.init).expression, sample);
        if (inverted) expression = xorParity(expression, [0]);
        change(wire, expression, false, []);
        // A known basis value factors out even when the readout was entangled.
        wires[wire].isolated = wires[wire].basisValue != 2;
    }

    static uint[] xorParity(const(uint)[] a, const(uint)[] b) {
        size_t i, j;
        uint[] result;
        while (i < a.length && j < b.length) {
            if (a[i] < b[j]) result ~= a[i++];
            else if (b[j] < a[i]) result ~= b[j++];
            else { ++i; ++j; }
        }
        result ~= a[i .. $];
        result ~= b[j .. $];
        return result;
    }

    private void forget(size_t wire) {
        auto entry = wires.get(wire, WireFacts.init);
        foreach (witness; entry.witnesses) {
            if (auto readers = witness in users) {
                (*readers).remove(wire);
                if (!(*readers).length) users.remove(witness);
            }
        }
        entry.witnesses = [];
        entry.functional = false;
        wires[wire] = entry;
    }

    private void setExpression(size_t wire, uint[] expression) {
        auto entry = wires.get(wire, WireFacts.init);
        entry.expression = expression;
        if (entry.basisValue != 2) entry.functional = true;
        wires[wire] = entry;
    }

    private void recordFunction(size_t wire, size_t[] dependencies) {
        if (dependencies.length > 32 || dependencies.canFind(wire)) return;
        auto entry = wires.get(wire, WireFacts.init);
        entry.witnesses = dependencies;
        entry.functional = true;
        wires[wire] = entry;
        foreach (dependency; dependencies) users[dependency][wire] = true;
    }

    private void change(size_t wire, uint[] expression, bool deterministic, size_t[] dependencies) {
        auto readers = users.get(wire, null);
        budget.spend(1 + readers.length);
        foreach (dependent; readers.keys) forget(dependent);
        forget(wire);
        wires[wire].fair = false;
        setExpression(wire, expression.length <= 32 ? expression : fresh());
        if (deterministic && wires[wire].basisValue == 2) recordFunction(wire, dependencies);
    }

    void gate(Primitive operation) {
        budget.spend(1);
        if (operation.name == "gphase") return;
        if (operation.wires.length > 1 || operation.name == "unsupported" || operation.name == "diagonal")
            foreach (wire; operation.wires) loseIsolation(wire.id);
        auto slot = ordinal % history.length;
        if (ordinal >= history.length && history[slot].gate.name == "h") {
            auto wire = history[slot].gate.wires[0].id;
            if (auto opening = wire in starts)
                if (opening.ordinal == ordinal - history.length) starts.remove(wire);
        }
        Record record;
        record.gate = operation;
        if (operation.wires.length <= record.before.length)
            foreach (i, wire; operation.wires) record.before[i] = wires.get(wire.id, WireFacts.init).basisValue;

        if (operation.name == "h") {
            auto wire = operation.wires[0].id;
            auto prior = wires.get(wire, WireFacts.init);
            auto variable = fresh();
            // A Hadamard on a separate basis state adds an independent fair bit.
            if (prior.isolated && prior.basisValue != 2) fairVariables[variable[0]] = true;
            change(wire, variable, false, []);
            if (prior.functional) wires[wire].fair = true;
            if (auto opening = wire in starts)
                if (ordinal - opening.ordinal <= window) recognize(wire, operation, *opening);
            starts.remove(wire);
            if (prior.basisValue != 2) starts[wire] = Opening(ordinal, prior.basisValue);
        } else if (operation.name == "cx" || operation.name == "cy") {
            auto control = operation.wires[0].id, target = operation.wires[1].id;
            auto source = wires.get(control, WireFacts.init), previous = wires.get(target, WireFacts.init);
            auto dependencies = previous.witnesses;
            if (!dependencies.canFind(control)) dependencies = dependencies ~ control;
            change(target, xorParity(source.expression, previous.expression), previous.functional, dependencies);
        } else if (operation.name == "x" || operation.name == "y") {
            auto wire = operation.wires[0].id;
            setExpression(wire, xorParity(wires.get(wire, WireFacts.init).expression, [0]));
        } else if (!diagonal(operation.name)) {
            foreach (wire; operation.wires) change(wire.id, fresh(), false, []);
        }
        history[slot] = record;
        ++ordinal;
    }

    private void recognize(size_t wire, Primitive closing, Opening opening) {
        // The 64-bit Pauli representation is local to this proof. Each
        // newly connected wire contributes its basis fact immediately
        // before its first interaction with the observed wire's cone.
        size_t[5] active;
        active[0] = wire;
        size_t activeLength = 1;
        ulong initialUnknown, initialOnes = opening.before == 1 ? 1 : 0;
        Primitive[] local;
        foreach (index; opening.ordinal .. ordinal) {
            budget.spend(1);
            auto event = history[index % history.length];
            bool touches;
            foreach (operand; event.gate.wires) touches |= active[0 .. activeLength].canFind(operand.id);
            if (!touches) continue;
            if (event.gate.wires.length > active.length) return;
            Wire[] operands;
            foreach (i, operand; event.gate.wires) {
                size_t address;
                while (address < activeLength && active[address] != operand.id) ++address;
                if (address == activeLength) {
                    if (activeLength == active.length) return;
                    active[activeLength++] = operand.id;
                    if (event.before[i] == 2) initialUnknown |= 1UL << address;
                    if (event.before[i] == 1) initialOnes |= 1UL << address;
                }
                operands ~= Wire(address, "");
            }
            local ~= Primitive(event.gate.name, operands);
        }
        local ~= Primitive(closing.name, [Wire(0, "")]);
        Terms terms = [Pauli(0, 1): Quadratic(1)];
        try {
            foreach_reverse (gate; local) terms = pullback.pull(terms, gate);
            terms = pullback.restrictKnown(terms, initialUnknown, initialOnes);
        } catch (AnalysisUnavailable) {
            return;
        }
        ulong dependencies, modified;
        foreach (word; terms.keys) {
            if (word.x) return;
            dependencies |= word.z;
        }
        foreach (operation; local) modified |= writes(operation);
        if (dependencies & modified) return;

        // A single signed Z product reads the parity of the unchanged
        // witnesses. Retain that relation for later classical feedback.
        if (terms.length == 1) {
            auto coefficient = terms[Pauli(0, dependencies)];
            if (!coefficient.root.isZero() ||
                (coefficient.rational != Rational(1) && coefficient.rational != Rational(-1))) return;
            uint[] expression = coefficient.rational == Rational(-1) ? [0] : [];
            size_t[] witnesses;
            while (dependencies) {
                auto witness = active[bsf(dependencies)];
                dependencies &= dependencies - 1;
                witnesses ~= witness;
                expression = xorParity(expression, wires.get(witness, WireFacts.init).expression);
            }
            change(wire, expression, true, witnesses);
            return;
        }
        if (popcnt(dependencies) > 3) return;

        bool allZero = true, allOne = true;
        for (ulong values = dependencies;; values = (values - 1) & dependencies) {
            auto expectation = Quadratic(0);
            foreach (word, coefficient; terms) {
                budget.spend(1);
                auto sign = popcnt(word.z & values) % 2 ? -1 : 1;
                expectation = expectation + coefficient * Rational(sign);
            }
            if (!expectation.root.isZero()) return;
            if (expectation.rational == Rational(1)) allOne = false;
            else if (expectation.rational == Rational(-1)) allZero = false;
            else return;
            if (!values) break;
        }
        wires[wire].fair = false;
        if (allZero || allOne) setExpression(wire, allOne ? [0] : []);
        else {
            size_t[] witnesses;
            while (dependencies) {
                auto index = bsf(dependencies);
                dependencies &= dependencies - 1;
                witnesses ~= active[index];
            }
            recordFunction(wire, witnesses);
        }
    }
}
