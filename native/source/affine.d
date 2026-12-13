module affine;

import basis_facts : BasisFacts;
import exact : Rational;
import probability : ProofBudget;
import schedule : guardWidthLimit;
import std.bigint : BigInt;

struct BasisReadout {
    const(uint)[] parity;
    bool inverted;
}

// A match holds when every affine expression is zero. An OR guard
// complements the match for which every operand is false.
struct Match {
    BasisReadout[] constraints;
    bool inverted;
}

// Each independent seed toggles a column of the readout map. Its image is
// uniform, even when some combinations of readout values are impossible.
size_t[] affineSupport(scope const(BasisReadout)[] inputs, ProofBudget budget) {
    assert(inputs.length <= guardWidthLimit);
    size_t origin;
    size_t[uint] columns;
    foreach (i, input; inputs) {
        if (input.parity.length > budget.remaining) return null;
        budget.spend(input.parity.length);
        if (input.inverted) origin |= 1U << i;
        foreach (variable; input.parity) columns[variable] |= 1U << i;
    }
    bool[1U << guardWidthLimit] span;
    span[0] = true;
    size_t[] support = [origin];
    foreach (column; columns) {
        if (span[column]) continue;
        foreach (value; support) {
            span[value ^ origin ^ column] = true;
            support ~= value ^ column;
        }
    }
    return support;
}

// A consistent system of r independent parity constraints on fair bits
// has probability 2^-r. New constraints can be added as the deadline falls.
struct ParitySystem {
    BasisReadout[uint] pivots;
    bool impossible;

    Rational* probability() {
        if (impossible) return new Rational(0);
        if (pivots.length >= 4096) return null;
        return new Rational(BigInt(1), BigInt(1) << pivots.length);
    }

    bool constrain(BasisReadout row, bool value, ProofBudget budget) {
        row.inverted ^= value;
        while (row.parity.length) {
            auto key = row.parity[$-1];
            auto pivot = key in pivots;
            if (pivot is null) {
                pivots[key] = row;
                return true;
            }
            auto work = row.parity.length + pivot.parity.length;
            if (work > budget.remaining) return false;
            budget.spend(work);
            row.parity = BasisFacts.xorParity(row.parity, pivot.parity);
            row.inverted ^= pivot.inverted;
        }
        impossible |= row.inverted;
        return true;
    }
}
