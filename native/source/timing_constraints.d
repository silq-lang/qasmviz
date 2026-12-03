module timing_constraints;

import exact : Rational;
import probability : AnalysisUnavailable, ProofBudget;
import std.algorithm : swap;

struct Constraint {
    Rational[size_t] coefficients;
    Rational upper;
}

/// Minimize one nonnegative variable subject to linear inequalities.
/// The first simplex phase provides a feasible basis. Both phases use
/// Bland's rule to keep degenerate timing constraints from cycling.
bool minimize(Constraint[] constraints, size_t variables, size_t objective, ProofBudget budget,
              out Rational minimum, Rational[] selected = null) {
    const rows = constraints.length, columns = variables + 2;
    if (rows + 2 > budget.remaining / columns) throw new AnalysisUnavailable();
    const cells = (rows + 2) * columns;
    budget.spend(cells);
    auto tableau = new Rational[](cells);
    tableau[] = Rational(0);
    auto basic = new size_t[](rows);
    auto nonbasic = new size_t[](variables + 1);
    const artificial = size_t.max;
    const rhs = variables + 1;
    const phaseOne = rows + 1;

    ref Rational at(size_t i, size_t j) { return tableau[i * columns + j]; }

    size_t first;
    foreach (i, row; constraints) {
        foreach (j, value; row.coefficients) at(i, j) = value;
        at(i, variables) = Rational(-1);
        at(i, rhs) = row.upper;
        basic[i] = variables + i;
        if (at(i, rhs) < at(first, rhs)) first = i;
    }
    foreach (j; 0 .. variables) nonbasic[j] = j;
    nonbasic[variables] = artificial;
    at(rows, objective) = Rational(1);
    at(phaseOne, variables) = Rational(1);

    void pivot(size_t row, size_t column) {
        budget.spend(cells);
        auto reciprocal = Rational(1) / at(row, column);
        foreach (i; 0 .. rows + 2) {
            if (i == row || at(i, column).isZero()) continue;
            auto factor = at(i, column) * reciprocal;
            foreach (j; 0 .. columns)
                if (j != column && !at(row, j).isZero()) at(i, j) = at(i, j) - at(row, j) * factor;
            at(i, column) = -factor;
        }
        foreach (j; 0 .. columns)
            if (j != column) at(row, j) = at(row, j) * reciprocal;
        at(row, column) = reciprocal;
        swap(basic[row], nonbasic[column]);
    }

    bool simplex(size_t target) {
        while (true) {
            budget.spend(rows + variables + 1);
            size_t entering = size_t.max;
            foreach (j; 0 .. variables + 1) {
                if (target == rows && nonbasic[j] == artificial || at(target, j) >= Rational(0)) continue;
                if (entering == size_t.max || nonbasic[j] < nonbasic[entering]) entering = j;
            }
            if (entering == size_t.max) return true;
            size_t leaving = size_t.max;
            Rational lowest;
            foreach (i; 0 .. rows) {
                if (at(i, entering) <= Rational(0)) continue;
                auto ratio = at(i, rhs) / at(i, entering);
                if (leaving == size_t.max || ratio < lowest || ratio == lowest && basic[i] < basic[leaving]) {
                    leaving = i;
                    lowest = ratio;
                }
            }
            if (leaving == size_t.max) return false;
            pivot(leaving, entering);
        }
    }

    if (rows && at(first, rhs) < Rational(0)) {
        pivot(first, variables);
        if (!simplex(phaseOne) || !at(phaseOne, rhs).isZero()) return false;
        foreach (i; 0 .. rows) {
            if (basic[i] != artificial) continue;
            size_t entering = size_t.max;
            foreach (j; 0 .. variables + 1)
                if (!at(i, j).isZero() && (entering == size_t.max || nonbasic[j] < nonbasic[entering])) entering = j;
            if (entering != size_t.max) pivot(i, entering);
            break;
        }
    }
    if (!simplex(rows)) throw new AnalysisUnavailable();
    minimum = -at(rows, rhs);
    if (selected.length) {
        budget.spend(selected.length + basic.length);
        selected[] = Rational(0);
        foreach (row, variable; basic)
            if (variable < selected.length) selected[variable] = at(row, rhs);
    }
    return true;
}
