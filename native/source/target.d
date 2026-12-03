module target;

import gates : Angle, Primitive, Synthesis, SynthesisError, Wire;
import syntax : Span;
import unitary : Matrix, unitary;
import std.complex : abs, arg;
import std.format : format;
import std.math : PI, atan2, remainder;
import std.algorithm : canFind;

private enum Single { u, rzRx, rzSx }
private enum Pair { cx, cz, ecr, iswap, rxx, rzz }

struct NativeTarget {
    string flag;
    private Single single;
    private Pair pair;
    bool physicalX;

    Primitive[] lower(string name, string modifier, Angle[] angles, Wire[] wires, Span span) const {
        auto compiler = Rebase(this, span);
        double[] args;
        foreach (angle; angles) args ~= angle.numeric();
        compiler.logical(name, modifier, args, wires);
        return compiler.operations;
    }
}

NativeTarget parseTarget(string flag) {
    NativeTarget target;
    target.flag = flag;
    switch (flag) {
        case "--cx-u": target.single = Single.u; target.pair = Pair.cx; break;
        case "--cx-sx": target.single = Single.rzSx; target.pair = Pair.cx; break;
        case "--cz-sx": target.single = Single.rzSx; target.pair = Pair.cz; break;
        case "--ecr-sx": target.single = Single.rzSx; target.pair = Pair.ecr; break;
        case "--ibm-eagle": target.single = Single.rzSx; target.pair = Pair.ecr; target.physicalX = true; break;
        case "--ibm-heron": target.single = Single.rzSx; target.pair = Pair.cz; target.physicalX = true; break;
        case "--ibm-heron-frac": target.single = Single.rzRx; target.pair = Pair.cz; target.physicalX = true; break;
        case "--iswap-rx", "--rigetti": target.single = Single.rzRx; target.pair = Pair.iswap; break;
        case "--rxx-rx": target.single = Single.rzRx; target.pair = Pair.rxx; break;
        case "--rzz-rx": target.single = Single.rzRx; target.pair = Pair.rzz; break;
        case "--cx-rx": target.single = Single.rzRx; target.pair = Pair.cx; break;
        case "--cz-rx": target.single = Single.rzRx; target.pair = Pair.cz; break;
        default: throw new Exception("unknown native target " ~ flag);
    }
    return target;
}

/// Euler angles in the OpenQASM 3.0 U convention, plus its scalar phase.
private struct Euler { double theta, phi, lambda, phase; }

private Euler euler(Matrix matrix) {
    auto cosine = abs(matrix.at(0, 0)), sine = abs(matrix.at(1, 0));
    auto theta = 2 * atan2(sine, cosine);
    if (cosine < 1e-15) return Euler(theta, arg(matrix.at(1, 0)), arg(-matrix.at(0, 1)), 0);
    auto phase = arg(matrix.at(0, 0));
    if (sine < 1e-15) return Euler(theta, 0, arg(matrix.at(1, 1)) - phase, phase);
    return Euler(theta, arg(matrix.at(1, 0)) - phase, arg(-matrix.at(0, 1)) - phase, phase);
}

private struct Rebase {
    NativeTarget target;
    Span span;
    Primitive[] operations;

    void emit(string name, Wire[] wires, double[] arguments = []) {
        operations ~= Primitive(name, wires, "", arguments);
    }

    void phase(double value) {
        value = remainder(value, 2 * cast(double) PI);
        if (value) operations ~= Primitive("gphase", [], format!"%.17g"(value), [value]);
    }

    void rz(double angle, Wire q) {
        if (angle == 0) return;
        if (target.single == Single.u) {
            emit("U", [q], [0, 0, angle]);
            phase(-angle / 2);
        } else emit("rz", [q], [angle]);
    }

    void rx(double angle, Wire q) {
        if (angle == 0) return;
        if (target.single == Single.u) {
            emit("U", [q], [angle, -PI/2, PI/2]);
        } else if (target.single == Single.rzRx) {
            emit("rx", [q], [angle]);
        } else if (angle == PI / 2) {
            emit("sx", [q]);
            phase(-PI / 4);
        } else if (target.physicalX && angle == PI) {
            emit("x", [q]);
            phase(-PI / 2);
        } else {
            rz(PI / 2, q);
            emit("sx", [q]);
            rz(angle - PI, q);
            emit("sx", [q]);
            rz(PI / 2, q);
            phase(-PI / 2);
        }
    }

    void one(Euler operation, Wire q) {
        if (target.single == Single.u) {
            emit("U", [q], [operation.theta, operation.phi, operation.lambda]);
            phase(operation.phase);
            return;
        }
        if (operation.theta != 0) {
            rz(operation.lambda - PI / 2, q);
            rx(operation.theta, q);
            rz(operation.phi + PI / 2, q);
        } else rz(operation.phi + operation.lambda, q);
        phase(operation.phase + (operation.phi + operation.lambda) / 2);
    }

    void single(string name, double[] args, Wire q) {
        switch (name) {
            case "rz": rz(args[0], q); return;
            case "rx": rx(args[0], q); return;
            case "ry": one(Euler(args[0], 0, 0, 0), q); return;
            case "U", "u3": one(Euler(args[0], args[1], args[2], 0), q); return;
            case "u2": one(Euler(PI/2, args[0], args[1], 0), q); return;
            case "p", "u1": rz(args[0], q); phase(args[0] / 2); return;
            case "id":
                if (target.physicalX) emit(name, [q]);
                return;
            case "x":
                if (target.physicalX) { emit(name, [q]); return; }
                break;
            case "sx":
                if (target.single == Single.rzSx || target.physicalX) { emit(name, [q]); return; }
                break;
            default: break;
        }
        one(euler(unitary(name, args)), q);
    }

    void cphase(double angle, Wire a, Wire b) {
        single("p", [angle / 2], a);
        single("p", [angle / 2], b);
        cx(a, b);
        single("p", [-angle / 2], b);
        cx(a, b);
    }

    void cz(Wire a, Wire b) {
        if (target.pair == Pair.cz) { emit("cz", [a,b]); return; }
        if (target.pair == Pair.cx || target.pair == Pair.ecr) {
            single("h", [], b);
            cx(a, b);
            single("h", [], b);
            return;
        }
        rzz(-PI / 2, a, b);
        rz(PI / 2, a);
        rz(PI / 2, b);
        phase(PI / 4);
    }

    void cx(Wire a, Wire b) {
        if (target.pair == Pair.cx) { emit("cx", [a,b]); return; }
        if (target.pair == Pair.ecr) {
            single("sdg", [], a);
            single("sxdg", [], b);
            emit("ecr", [a,b]);
            single("x", [], a);
            phase(PI / 4);
            return;
        }
        single("h", [], b);
        cz(a, b);
        single("h", [], b);
    }

    void rzz(double angle, Wire a, Wire b) {
        if (target.pair == Pair.rzz || target.flag == "--ibm-heron-frac") {
            if (target.flag != "--ibm-heron-frac" || (angle >= 0 && angle <= PI/2)) {
                emit("rzz", [a,b], [angle]);
                return;
            }
        }
        if (target.pair == Pair.rxx) {
            single("h", [], a);
            single("h", [], b);
            emit("rxx", [a,b], [angle]);
            single("h", [], a);
            single("h", [], b);
            return;
        }
        if (target.pair == Pair.iswap) {
            rx(-PI / 2, b);
            emit("iswap", [a,b]);
            single("z", [], a);
            single("z", [], b);
            rx(angle, a);
            emit("iswap", [a,b]);
            rx(PI / 2, b);
            return;
        }
        cx(a, b);
        rz(angle, b);
        cx(a, b);
    }

    void controlledSingle(Euler operation, Wire a, Wire b) {
        // Controlled U Euler decomposition. Its scalar phase becomes a
        // conditional phase on the control wire.
        single("p", [operation.phase + (operation.lambda + operation.phi) / 2], a);
        single("p", [(operation.lambda - operation.phi) / 2], b);
        cx(a, b);
        one(Euler(-operation.theta / 2, 0, -(operation.phi + operation.lambda) / 2, 0), b);
        cx(a, b);
        one(Euler(operation.theta / 2, operation.phi, 0, 0), b);
    }

    void logical(string name, string modifier, double[] args, Wire[] wires) {
        if (modifier.length) {
            if (modifier == "negctrl") single("x", [], wires[0]);
            switch (name) {
                case "gphase": single("p", args, wires[0]); break;
                case "x": cx(wires[0], wires[1]); break;
                case "z": cz(wires[0], wires[1]); break;
                case "p", "u1": cphase(args[0], wires[0], wires[1]); break;
                case "cx", "CX": logical("ccx", "", [], wires); break;
                default:
                    if (wires.length != 2) throw new SynthesisError(span, "unsupported controlled gate " ~ name);
                    controlledSingle(euler(unitary(name, args)), wires[0], wires[1]);
                    break;
            }
            if (modifier == "negctrl") single("x", [], wires[0]);
            return;
        }

        if (wires.length == 1) {
            single(name, args, wires[0]);
            return;
        }
        switch (name) {
            case "gphase": phase(args[0]); break;
            case "cx", "CX": cx(wires[0], wires[1]); break;
            case "cy":
                single("sdg", [], wires[1]);
                cx(wires[0], wires[1]);
                single("s", [], wires[1]);
                break;
            case "cz": cz(wires[0], wires[1]); break;
            case "cp", "cu1": cphase(args[0], wires[0], wires[1]); break;
            case "swap":
                cx(wires[0], wires[1]);
                cx(wires[1], wires[0]);
                cx(wires[0], wires[1]);
                break;
            case "dcx":
                cx(wires[0], wires[1]);
                cx(wires[1], wires[0]);
                break;
            case "iswap":
                if (target.pair == Pair.iswap) emit("iswap", wires);
                else {
                    single("s", [], wires[0]);
                    single("s", [], wires[1]);
                    cz(wires[0], wires[1]);
                    logical("swap", "", [], wires);
                }
                break;
            case "ecr":
                if (target.pair == Pair.ecr) emit("ecr", wires);
                else {
                    single("s", [], wires[0]);
                    single("sx", [], wires[1]);
                    cx(wires[0], wires[1]);
                    single("x", [], wires[0]);
                    phase(-PI / 4);
                }
                break;
            case "rzz": rzz(args[0], wires[0], wires[1]); break;
            case "rxx":
                if (target.pair == Pair.rxx) emit(name, wires, args);
                else {
                    single("h", [], wires[0]);
                    single("h", [], wires[1]);
                    rzz(args[0], wires[0], wires[1]);
                    single("h", [], wires[0]);
                    single("h", [], wires[1]);
                }
                break;
            case "ccx":
                auto canonical = Synthesis([], span);
                canonical.ccx(wires[0], wires[1], wires[2]);
                foreach (gate; canonical.operations) logical(gate.name, "", [], gate.wires);
                break;
            default: throw new SynthesisError(span, "unsupported gate on target " ~ target.flag ~ ": " ~ name);
        }
    }
}

string targetDefinitions(string[] names) {
    string output;
    if (names.canFind("rzz") || names.canFind("rxx"))
        output ~= "gate rzz(theta) a, b { cx a, b; rz(theta) b; cx a, b; }\n";
    if (names.canFind("rxx"))
        output ~= "gate rxx(theta) a, b { h a; h b; rzz(theta) a, b; h a; h b; }\n";
    return output;
}
