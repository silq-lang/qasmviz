module matrix_lowering;

import core.bitop : bsf;
import exact : Rational;
import gates : Angle, SynthesisError, Wire;
import syntax : Span;
import std.complex : abs, arg;
import std.math : PI, realAbs = abs, hypot, remainder, round;
import unitary : Complex64, Matrix, euler, transformEigenphases, unitary;

private enum tolerance = 16 * double.epsilon;
private enum pi = cast(double)PI;
private alias Emit = void delegate(string name, string modifier, Angle[] angles, Wire[] wires);

private Angle phaseAngle(double radians) {
    auto normalized = remainder(radians, 2 * pi);
    auto quarters = round(normalized / (pi / 4));
    if (realAbs(normalized - quarters * (pi / 4)) <= tolerance)
        return Angle(Rational(cast(long)quarters) / Rational(4));
    return Angle(normalized);
}

private struct Rotation {
    size_t first, second;
    Matrix adjoint;
}

private Rotation[] eliminate(ref Matrix matrix) {
    Rotation[] rotations;
    foreach (column; 0 .. matrix.size - 1)
        foreach_reverse (row; column + 1 .. matrix.size) {
            auto b = matrix.at(row, column);
            if (abs(b) <= tolerance) continue;
            auto a = matrix.at(row - 1, column);
            auto magnitude = hypot(abs(a), abs(b));
            auto u = a / magnitude, v = b / magnitude;
            foreach (j; column .. matrix.size) {
                auto top = matrix.at(row - 1, j), bottom = matrix.at(row, j);
                matrix.at(row - 1, j) = Complex64(u.re, -u.im) * top + Complex64(v.re, -v.im) * bottom;
                matrix.at(row, j) = u * bottom - v * top;
            }
            auto adjoint = Matrix(2);
            adjoint.data[0 .. 4] = [u, Complex64(-v.re, v.im), v, Complex64(u.re, -u.im)];
            rotations ~= Rotation(row - 1, row, adjoint);
        }
    return rotations;
}

void lowerConditionalPhase(Angle angle, Wire[] wires, scope Emit emit) {
    if (!angle.numeric()) return;
    switch (wires.length) {
        case 0: emit("gphase", "", [angle], []); return;
        case 1: emit("p", "", [angle], wires); return;
        case 2: emit("cp", "", [angle], wires); return;
        default: break;
    }
    foreach (i; 1 .. wires.length) angle = angle.half();
    // Expand the conjunction of n bits into signed parities, with
    // coefficient 2^(1-n). Restore every parity before the next term.
    foreach (mask; 1 .. 1UL << wires.length) {
        Wire[] parity;
        foreach (i, wire; wires) if (mask & (1UL << i)) parity ~= wire;
        auto target = parity[$-1];
        foreach (wire; parity[0 .. $-1]) emit("cx", "", [], [wire, target]);
        emit("p", "", [parity.length % 2 ? angle : angle.negated()], [target]);
        foreach_reverse (wire; parity[0 .. $-1]) emit("cx", "", [], [wire, target]);
    }
}

private void conditionalUnitary(Matrix matrix, Wire target, Wire[] controls, scope Emit emit) {
    if (abs(matrix.at(0, 1)) <= tolerance && abs(matrix.at(1, 0)) <= tolerance) {
        auto phase = arg(matrix.at(0, 0));
        lowerConditionalPhase(phaseAngle(phase), controls, emit);
        lowerConditionalPhase(phaseAngle(arg(matrix.at(1, 1)) - phase), controls ~ target, emit);
        return;
    }
    if (controls.length <= 1) {
        auto angles = euler(matrix);
        // Theta is in [0, pi]. Keep its u3 convention independent of
        // the phases, which may be reduced modulo 2pi.
        emit("u3", controls.length ? "ctrl" : "",
             [phaseAngle(angles.theta), phaseAngle(angles.phi), phaseAngle(angles.lambda)],
             controls ~ target);
        lowerConditionalPhase(phaseAngle(angles.phase), controls, emit);
        return;
    }
    auto root = transformEigenphases(matrix, (phase) => phase / 2);
    auto last = controls[$-1 .. $];
    auto preceding = controls[0 .. $-1];
    void toggle() {
        if (preceding.length == 1) emit("cx", "", [], controls);
        else if (preceding.length == 2) emit("ccx", "", [], controls);
        else conditionalUnitary(unitary("x"), last[0], preceding, emit);
    }
    conditionalUnitary(root, target, last, emit);
    toggle();
    conditionalUnitary(root.conjugateTranspose(), target, last, emit);
    toggle();
    conditionalUnitary(root, target, preceding, emit);
}

private void twoLevel(Rotation rotation, Wire[] wires, Wire[] external, scope Emit emit) {
    auto differing = rotation.first ^ rotation.second;
    auto target = cast(size_t)bsf(differing);
    auto common = rotation.first;
    Wire[] flipped, mixed, controls = external;
    foreach (i, wire; wires) {
        if (i == target) continue;
        if (differing & (1UL << i)) {
            emit("cx", "", [], [wires[target], wire]);
            mixed ~= wire;
            if (common & (1UL << target)) common ^= 1UL << i;
        }
        controls ~= wire;
    }
    foreach (i, wire; wires) {
        if (i == target || common & (1UL << i)) continue;
        emit("x", "", [], [wire]);
        flipped ~= wire;
    }
    auto matrix = rotation.adjoint;
    if (common & (1UL << target)) {
        auto flip = unitary("x");
        matrix = flip * matrix * flip;
    }
    conditionalUnitary(matrix, wires[target], controls, emit);
    foreach_reverse (wire; flipped) emit("x", "", [], [wire]);
    foreach_reverse (wire; mixed) emit("cx", "", [], [wires[target], wire]);
}

void lowerMatrix(Matrix original, string modifier, Wire[] wires, size_t limit, Span span, scope Emit output) {
    void emit(string name, string control, Angle[] angles, Wire[] operands) {
        if (!limit) throw new SynthesisError(span, "powered decomposition exceeds --max-inline-statements");
        --limit;
        output(name, control, angles, operands);
    }
    auto external = modifier.length ? wires[0 .. 1] : wires[0 .. 0];
    wires = wires[external.length .. $];
    if (modifier == "negctrl") emit("x", "", [], external);
    auto matrix = original.copy();
    auto rotations = eliminate(matrix);
    auto phases = new double[matrix.size];
    foreach (i; 0 .. matrix.size) phases[i] = arg(matrix.at(i, i));
    // Convert phases indexed by basis word to coefficients indexed by
    // the subset of wires on which each phase is conditioned.
    foreach (i, wire; wires)
        foreach (mask; 0 .. matrix.size)
            if (mask & (1UL << i)) phases[mask] -= phases[mask ^ (1UL << i)];
    foreach (mask, phase; phases) {
        Wire[] selected = external;
        foreach (i, wire; wires) if (mask & (1UL << i)) selected ~= wire;
        lowerConditionalPhase(phaseAngle(phase), selected, &emit);
    }
    foreach_reverse (rotation; rotations) twoLevel(rotation, wires, external, &emit);
    if (modifier == "negctrl") emit("x", "", [], external);
}
