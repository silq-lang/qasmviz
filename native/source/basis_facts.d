module basis_facts;

import basis : cliffordNames;
import exact : Rational;
import gates : Primitive;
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
    return ["id", "z", "s", "sdg", "t", "tdg", "rz", "p", "u1", "cp", "cu1", "cz", "diagonal", "gphase"].canFind(name);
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
    ulong unknown, ones; // After the operation.
}

private struct Candidate {
    size_t index;
    ulong unknown, ones; // Before the opening H.
}

/// Track computational-basis support without a state vector. A functional
/// wire is determined by its witnesses' Z-basis values, independently of phase.
final class BasisFacts {
    private ulong unknown, ones, fair, functional = ulong.max, candidates;
    private ulong[64] witnesses, users;
    private Candidate[64] starts;
    private uint[][64] expressions;
    private uint nextVariable;
    private Record[] history;
    private ProofBudget budget;
    private Pullback pullback;

    this(ProofBudget budget) {
        this.budget = budget;
        pullback = new Pullback(budget);
    }

    Rational* probability(size_t wire) {
        auto bit = 1UL << wire;
        if (!(unknown & bit)) return new Rational((ones & bit) != 0 ? 1 : 0);
        if (fair & bit) return (Rational(1) / Rational(2)).boxed();
        return null;
    }

    void boundary() {
        history.length = 0;
        candidates = 0;
    }

    void reset(size_t wire) {
        boundary();
        change(wire, [], true, 0);
    }

    private uint[] fresh() { return [++nextVariable]; }

    private static uint[] parity(uint[] a, uint[] b) {
        size_t i, j;
        uint[] result;
        while (i < a.length && j < b.length) {
            if (a[i] < b[j]) result ~= a[i++];
            else if (b[j] < a[i]) result ~= b[j++];
            else { ++i; ++j; }
        }
        return result ~ a[i .. $] ~ b[j .. $];
    }

    private void forget(size_t wire) {
        auto bit = 1UL << wire;
        auto links = witnesses[wire];
        while (links) {
            auto q = bsf(links);
            links &= links - 1;
            users[q] &= ~bit;
        }
        witnesses[wire] = 0;
        functional &= ~bit;
    }

    private void setExpression(size_t wire, uint[] expression) {
        expressions[wire] = expression;
        auto bit = 1UL << wire;
        if (!expression.length || expression == [0]) {
            unknown &= ~bit;
            functional |= bit;
            if (expression.length) ones |= bit;
            else ones &= ~bit;
        } else {
            unknown |= bit;
            ones &= ~bit;
        }
    }

    private void recordFunction(size_t wire, ulong dependencies) {
        auto bit = 1UL << wire;
        if ((dependencies & bit) || popcnt(dependencies) > 32) return;
        witnesses[wire] = dependencies;
        functional |= bit;
        while (dependencies) {
            auto q = bsf(dependencies);
            dependencies &= dependencies - 1;
            users[q] |= bit;
        }
    }

    private void change(size_t wire, uint[] expression, bool deterministic, ulong dependencies) {
        auto bit = 1UL << wire;
        auto affected = users[wire] | bit;
        budget.spend(1 + popcnt(affected));
        while (affected) {
            auto q = bsf(affected);
            affected &= affected - 1;
            forget(q);
        }
        fair &= ~bit;
        setExpression(wire, expression.length <= 32 ? expression : fresh());
        if (deterministic && (unknown & bit)) recordFunction(wire, dependencies);
    }

    void gate(Primitive operation) {
        budget.spend(1);
        if (operation.name == "gphase") return;
        if (operation.name == "h") {
            auto wire = operation.wires[0].id;
            auto bit = 1UL << wire;
            bool known = !(unknown & bit);
            bool wasFunction = (functional & bit) != 0;
            auto before = Candidate(history.length, unknown, ones);
            change(wire, fresh(), false, 0);
            if (wasFunction) fair |= bit;
            if ((candidates & bit) && history.length - starts[wire].index <= 32)
                recognize(wire, operation, starts[wire]);
            candidates &= ~bit;
            if (known) {
                starts[wire] = before;
                candidates |= bit;
            }
        } else if (operation.name == "cx" || operation.name == "cy") {
            auto control = operation.wires[0].id, target = operation.wires[1].id;
            auto bit = 1UL << target;
            auto older = witnesses[target];
            auto value = parity(expressions[control], expressions[target]);
            change(target, value, (functional & bit) != 0, older | (1UL << control));
        } else if (operation.name == "x" || operation.name == "y") {
            auto wire = operation.wires[0].id;
            setExpression(wire, parity(expressions[wire], [0]));
        } else if (!diagonal(operation.name)) {
            foreach (wire; operation.wires) change(wire.id, fresh(), false, 0);
        }
        history ~= Record(operation, unknown, ones);
    }

    private void recognize(size_t wire, Primitive closing, Candidate opening) {
        auto bit = 1UL << wire;
        auto active = bit;
        auto initialUnknown = opening.unknown, initialOnes = opening.ones;
        Primitive[] local;
        foreach (event; history[opening.index .. $]) {
            budget.spend(1);
            auto mask = support(event.gate);
            if (mask & active) {
                active |= mask;
                local ~= event.gate;
            } else {
                // The event commutes with the entire prefix. Move its support
                // facts to the local proof's initial boundary.
                initialUnknown = (initialUnknown & ~mask) | (event.unknown & mask);
                initialOnes = (initialOnes & ~mask) | (event.ones & mask);
            }
        }
        local ~= closing;
        if (popcnt(active) > 5) return;
        Terms terms = [Pauli(0, bit): Quadratic(1)];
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
        if ((dependencies & modified) || popcnt(dependencies) > 3) return;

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
        fair &= ~bit;
        if (allZero || allOne) setExpression(wire, allOne ? [0] : []);
        else recordFunction(wire, dependencies);
    }
}
