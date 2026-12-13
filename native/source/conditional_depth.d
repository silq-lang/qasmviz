module conditional_depth;

import core.bitop : bsf, popcnt;
import exact : Rational;
import feedback : BasisReadout;
import probability : ProofBudget;
import schedule : guardWidthLimit;
import std.algorithm : max;
import std.bigint : BigInt;

struct GuardedWork {
    BasisReadout[guardWidthLimit] inputs;
    ushort trueCases;
    long weight;
}

struct ConditionalPath {
    long offset;
    GuardedWork[] terms;
}

private struct Test {
    ulong[guardWidthLimit] masks;
    size_t flipped;
    ushort trueCases;
    long weight;

    long work(ulong bits) const {
        size_t index = flipped;
        foreach (i, mask; masks)
            if (popcnt(bits & mask) & 1) index ^= 1U << i;
        return trueCases & (1U << index) ? weight : 0;
    }
}

private struct State {
    ulong bits;
    long peak;
}

/// Keep only fair bits needed by both processed and future paths. Conditioned
/// on these bits, future work is independent of the peak accumulated so far.
Rational* conditionalMaximum(ConditionalPath[] paths, ProofBudget budget) {
    size_t[uint] lastUse;
    foreach (i, path; paths) foreach (term; path.terms) foreach (input; term.inputs) {
        if (input.parity.length > budget.remaining) return null;
        budget.spend(input.parity.length);
        foreach (variable; input.parity) lastUse[variable] = i;
    }
    if (lastUse.length >= 4096) return null;

    ulong[uint] slots;
    ulong live;
    BigInt[State] counts = [State(0, long.min): BigInt(1)];
    foreach (i, path; paths) {
        auto tests = new Test[path.terms.length];
        ulong fresh, expired;
        foreach (j, term; path.terms) {
            tests[j].trueCases = term.trueCases;
            tests[j].weight = term.weight;
            foreach (k, input; term.inputs) {
                if (input.inverted) tests[j].flipped |= 1U << k;
                foreach (variable; input.parity) {
                    if (variable !in slots) {
                        if (live == ulong.max) return null;
                        auto slot = 1UL << bsf(~live);
                        slots[variable] = slot;
                        live |= slot;
                        fresh |= slot;
                    }
                    auto slot = slots[variable];
                    tests[j].masks[k] |= slot;
                    if (lastUse[variable] == i) expired |= slot;
                }
            }
        }
        live &= ~expired;
        auto width = popcnt(fresh);
        auto work = counts.length * (1 + tests.length);
        if (width >= size_t.sizeof * 8 || work > (budget.remaining >> width)) return null;
        budget.spend(work << width);
        BigInt[State] next;
        foreach (state, count; counts) {
            // Enumerate only bits first seen on this path, reusing earlier decisions.
            for (auto assignment = fresh;; assignment = (assignment - 1) & fresh) {
                auto bits = state.bits | assignment;
                auto finish = path.offset;
                foreach (test; tests) finish += test.work(bits);
                auto key = State(bits & live, max(state.peak, finish));
                next[key] = next.get(key, BigInt(0)) + count;
                // Bound the working set even when the source grants a large work budget.
                if (next.length > 16_384) return null;
                if (!assignment) break;
            }
        }
        counts = next;
    }
    BigInt total;
    foreach (state, count; counts) total += count * state.peak;
    return Rational(total, BigInt(1) << lastUse.length).boxed();
}
