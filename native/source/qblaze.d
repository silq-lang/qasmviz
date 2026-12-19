module qblaze;

version (QBlaze):

import gates : Angle, Wire, canonicalName;
import matrix_lowering : lowerMatrix;
import simulation : Statevector;
import syntax : Span;
import unitary : Complex64, Matrix, cis, euler, qubitEigenbasis, unitary;
import std.algorithm : reverse, sort;
import std.complex : abs, arg;
import std.format : format;
import std.json : JSONValue;
import std.math : PI;
import std.random : Random, uniform;

// C ABI from vendor/qblaze/include/qblaze.h. The iterator's flexible
// bitmap starts immediately after the fixed fields, little-endian.
private struct Config { int option; size_t value; }
private struct Control { size_t qubit; bool value; }
private struct Iterator { double re, im; size_t bits; }

extern(C) {
    size_t qblaze_max_qubit_count();
    private void* qblaze_new(const(Config)*);
    private void qblaze_del(void*);
    private void qblaze_reset_state(void*);
    private int qblaze_flush(void*);
    private int qblaze_apply_u3(void*, size_t, double, double, double);
    private int qblaze_apply_mcx(void*, const(Control)*, size_t, size_t);
    private int qblaze_apply_mcphase(void*, const(Control)*, size_t, double);
    private int qblaze_apply_mcswap(void*, const(Control)*, size_t, size_t, size_t);
    private int qblaze_measure(void*, size_t, ulong, double*, double*);
    private size_t qblaze_state_len(void*);
    private Iterator* qblaze_iter_new(void*);
    private bool qblaze_iter_next(Iterator*);
    private void qblaze_iter_del(Iterator*);
}

private void check(int status) {
    if (status >= 0) return;
    switch (status) {
        case -1: throw new Exception("qblaze ran out of memory");
        case -2: throw new Exception("qblaze received an invalid gate parameter");
        case -3: throw new Exception("qblaze qubit index out of range");
        case -4: throw new Exception("qblaze received overlapping gate operands");
        default: throw new Exception(format!"qblaze error %s"(status));
    }
}

final class BlazeState : Statevector {
    private void* sim;
    private Random random;
    private Complex64 scalar = Complex64(1, 0);
    private bool amplitudes;
    private size_t limit, width;

    this(size_t width, uint seed, bool amplitudes, size_t limit, size_t threads) {
        this.width = width;
        this.limit = limit;
        this.amplitudes = amplitudes;
        random.seed(seed);
        Config[3] config;
        config[0] = Config(2, width); // QBLAZE_OPT_QUBIT_COUNT
        if (threads) config[1] = Config(3, threads); // QBLAZE_OPT_THREAD_COUNT
        sim = qblaze_new(config.ptr);
        if (!sim) throw new Exception("unable to initialize qblaze");
    }

    void close() {
        if (sim) qblaze_del(sim);
        sim = null;
    }

    void restart() {
        qblaze_reset_state(sim);
        scalar = Complex64(1, 0);
    }

    // qblaze can combine pending one-qubit gates up to global phase.
    // Counts allow that freedom. For --run, retain the scalar in D and
    // commit each canonical U3 before another pending gate can absorb it.
    private void commitSingle() {
        if (amplitudes) check(qblaze_flush(sim));
    }

    private void phase(Control[] controls, double theta) {
        if (!theta) return;
        if (!controls.length) {
            if (amplitudes) scalar *= cis(theta);
            return;
        }
        if (amplitudes && controls.length == 1 && !controls[0].value)
            scalar *= cis(theta);
        check(qblaze_apply_mcphase(sim, controls.ptr, controls.length, theta));
        if (controls.length == 1) commitSingle();
    }

    private void flip(Control[] controls, size_t target) {
        check(qblaze_apply_mcx(sim, controls.ptr, controls.length, target));
        if (!controls.length) commitSingle();
    }

    private void single(Matrix m, size_t target) {
        auto r = euler(m);
        if (abs(m.at(0, 0)) < 1e-15) {
            // At theta=pi qblaze normalizes the off-diagonal pair to
            // X followed by a phase, with upper-right entry one.
            auto upper = arg(m.at(0, 1));
            phase(null, upper);
            flip(null, target);
            Control[1] on = [Control(target, true)];
            phase(on[], arg(m.at(1, 0)) - upper);
        } else {
            phase(null, r.phase);
            check(qblaze_apply_u3(sim, target, r.theta, r.phi, r.lambda));
            commitSingle();
        }
    }

    void gate(string name, size_t[] wires, double[] args = null, string modifier = "") {
        name = canonicalName(name);
        // Direct sparse operations keep reversible networks in the
        // backend's queue, with no dense matrix or per-gate state copy.
        Control[4] buffer;
        auto count = wires.length;
        if (count <= buffer.length) {
            auto controls = buffer[0 .. count];
            foreach (i, w; wires) controls[i] = Control(w, i != 0 || modifier != "negctrl");
            switch (name) {
                case "id": return;
                case "x", "cx", "ccx": flip(controls[0 .. $-1], wires[$-1]); return;
                case "swap", "cswap":
                    check(qblaze_apply_mcswap(sim, buffer.ptr, count-2, wires[$-2], wires[$-1]));
                    return;
                case "p", "u1", "cp", "cu1", "gphase": phase(controls, args[0]); return;
                case "z", "cz": phase(controls, PI); return;
                case "s", "sdg": phase(controls, name == "s" ? PI/2 : -PI/2); return;
                case "t", "tdg": phase(controls, name == "t" ? PI/4 : -PI/4); return;
                case "rz":
                    phase(controls[0 .. $-1], -args[0]/2);
                    phase(controls, args[0]);
                    return;
                case "h":
                    if (!modifier.length) {
                        check(qblaze_apply_u3(sim, wires[0], PI/2, 0, PI));
                        commitSingle();
                        return;
                    }
                    break;
                default: break;
            }
        }
        gate(unitary(name, args), wires, modifier);
    }

    void gate(Matrix matrix, size_t[] wires, string modifier) {
        if (matrix.size == 2) {
            if (!modifier.length) { single(matrix, wires[0]); return; }
            // Both eigenphases matter when the matrix is controlled.
            double[2] angles;
            auto basis = qubitEigenbasis(matrix, angles);
            auto t = wires[1];
            Control[2] controls = [Control(wires[0], modifier != "negctrl"), Control(t, true)];
            single(basis.conjugateTranspose(), t);
            phase(controls[0 .. 1], angles[0]);
            phase(controls[], angles[1] - angles[0]);
            single(basis, t);
            return;
        }
        Wire[] operands;
        foreach (w; wires) operands ~= Wire(w, "");
        lowerMatrix(matrix, modifier, operands, limit, Span.init,
            (string name, string control, Angle[] angles, Wire[] qs) {
                size_t[] indices;
                double[] params;
                foreach (q; qs) indices ~= q.id;
                foreach (a; angles) params ~= a.numeric();
                gate(name, indices, params, control);
            });
    }

    bool measure(size_t wire) {
        auto draw = uniform(0.0, 1.0, random);
        auto result = qblaze_measure(sim, wire, cast(ulong)(draw * 0x1p64), null, null);
        check(result);
        return result != 0;
    }

    void reset(size_t wire) {
        if (measure(wire)) flip(null, wire);
    }

    JSONValue json(size_t outputWidth) {
        check(qblaze_flush(sim));
        if (outputWidth && qblaze_state_len(sim) > 100_000_000 / outputWidth)
            throw new Exception("simulation basis labels exceed the output size limit");
        auto iter = qblaze_iter_new(sim);
        if (!iter) throw new Exception("qblaze could not read the final state");
        scope(exit) qblaze_iter_del(iter);
        struct Entry { char[] bits; Complex64 value; }
        Entry[] entries;
        while (qblaze_iter_next(iter)) {
            auto value = Complex64(iter.re, iter.im) * scalar;
            if (abs(value) <= 1e-15) continue;
            auto bits = new char[outputWidth];
            bits[] = '0';
            auto bitmap = cast(ubyte*)(iter + 1);
            foreach (i; 0 .. width)
                if (i < iter.bits && (bitmap[i / 8] & (1 << (i % 8)))) bits[$-1-i] = '1';
            entries ~= Entry(bits, value);
        }
        // Numeric order, then wire zero on the left as in State.json.
        entries.sort!((a, b) => a.bits < b.bits);
        JSONValue[] result;
        foreach (entry; entries) {
            entry.bits.reverse();
            result ~= JSONValue(["basis": JSONValue(entry.bits.idup), "re": JSONValue(entry.value.re),
                                 "im": JSONValue(entry.value.im)]);
        }
        return JSONValue(result);
    }
}
