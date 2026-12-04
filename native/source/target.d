module target;

import gates : Angle, Primitive, Synthesis, SynthesisError, Wire;
import routing : FezLayout;
import syntax : Span;
import unitary : Euler, euler, piLiteral, unitary;
import std.format : format;
import std.math : PI, abs, fmod, remainder;
import std.algorithm : canFind, count;
private enum double pi = PI;

private enum Single { u, u3, rzRx, rzSx, phxz, phasedX, prx, r, ion }
private enum Pair { cx, cz, ecr, iswap, rxx, rzz, tk2, zzphase, xxphase, sqrtIswap, syc, ms, zz }

struct PulseBasis {
    string one, two;
    bool virtualZ, weightedX;

    bool isVirtual(string name) const {
        return virtualZ && ["rz", "p", "u1", "id"].canFind(name);
    }
}

struct ParametricGate {
    string name;
    string[] arguments;
    size_t[] lanes;
    bool rebase;
}

struct NativeTarget {
    string flag;
    private Single single;
    private Pair pair;
    bool physicalX;
    FezLayout layout;

    bool isFez() const { return flag == "--fez"; }

    PulseBasis pulses() const {
        if (!flag.length) return PulseBasis.init;
        immutable string[] singles = ["", "u3", "rx", "sx", "phxz", "phasedx", "prx", "r", "gpi2"];
        immutable string[] pairs = ["cx", "cz", "ecr", "iswap", "rxx", "rzz", "tk2", "zzphase",
                                    "xxphase", "sqrt_iswap", "syc", "ms", "zz"];
        if (flag == "--ibm-heron-frac") return PulseBasis("1q", "2q", true);
        const weighted = flag == "--ibm-eagle" || flag == "--ibm-heron";
        return PulseBasis(singles[single], pairs[pair], single != Single.u && single != Single.u3, weighted);
    }

    Primitive[] lower(string name, string modifier, Angle[] angles, Wire[] wires, Span span) {
        auto compiler = Rebase(this, span);
        double[] args;
        foreach (angle; angles) args ~= angle.numeric();
        compiler.logical(name, modifier, args, wires);
        if (layout is null) return compiler.operations;
        auto routed = Rebase(this, span);
        routed.route(compiler.operations, wires);
        return routed.operations;
    }

    ParametricGate[] parametricSingle(string name, string[] arguments) const {
        if (!flag.length || !["rx", "ry", "rz", "p", "u1", "U", "u2", "u3"].canFind(name)) return [];
        ParametricGate[] gates;
        enum halfPi = "(" ~ piLiteral ~ "/2)";
        void emit(string name, string[] values) { gates ~= ParametricGate(name, values); }
        void phase(string amount) { emit("gphase", [amount]); }
        void equatorial(string angle, string axis) {
            auto gate = single == Single.r ? "r" : single == Single.prx ? "prx" : "phasedx";
            emit(gate, [angle ~ "/" ~ piLiteral, axis ~ "/" ~ piLiteral]);
        }
        void rz(string angle) {
            switch (single) {
                case Single.u, Single.u3:
                    emit("u3", ["0", "0", angle]);
                    phase("-" ~ angle ~ "/2");
                    break;
                case Single.phxz: emit("phxz", ["0", "0", angle ~ "/" ~ piLiteral]); break;
                case Single.r, Single.prx:
                    equatorial(piLiteral, "0");
                    equatorial(piLiteral, "(" ~ angle ~ "/2)");
                    phase(piLiteral);
                    break;
                case Single.ion:
                    emit("gpi", ["0"]);
                    emit("gpi", [angle ~ "/(4*" ~ piLiteral ~ ")"]);
                    break;
                default: emit("rz", [angle]); break;
            }
        }
        void rx(string angle) {
            final switch (single) {
                case Single.u, Single.u3: emit("u3", [angle, "-" ~ halfPi, halfPi]); break;
                case Single.rzRx: emit("rx", [angle]); break;
                case Single.phxz: emit("phxz", ["0", angle ~ "/" ~ piLiteral, "0"]); break;
                case Single.r, Single.prx, Single.phasedX: equatorial(angle, "0"); break;
                case Single.ion:
                    emit("gpi2", ["0.75"]);
                    rz(angle);
                    emit("gpi2", ["0.25"]);
                    break;
                case Single.rzSx:
                    rz(halfPi);
                    emit("sx", []);
                    rz("(" ~ angle ~ "-" ~ piLiteral ~ ")");
                    emit("sx", []);
                    rz(halfPi);
                    phase("-" ~ halfPi);
                    break;
            }
        }
        void euler(string theta, string phi, string lambda, bool openQasmU) {
            if (single == Single.u || single == Single.u3) {
                emit("u3", [theta, phi, lambda]);
                if (openQasmU) phase(theta ~ "/2");
                return;
            }
            auto z = "(" ~ phi ~ "+" ~ lambda ~ ")";
            if (single == Single.phxz) {
                emit("phxz", ["0.5-" ~ lambda ~ "/" ~ piLiteral, theta ~ "/" ~ piLiteral, z ~ "/" ~ piLiteral]);
            } else if ([Single.r, Single.prx, Single.phasedX].canFind(single)) {
                equatorial(theta, "(" ~ halfPi ~ "-" ~ lambda ~ ")");
                rz(z);
            } else {
                rz("(" ~ lambda ~ "-" ~ halfPi ~ ")");
                rx(theta);
                rz("(" ~ phi ~ "+" ~ halfPi ~ ")");
            }
            phase(openQasmU ? "(" ~ theta ~ "+" ~ z ~ ")/2" : z ~ "/2");
        }

        string arg(size_t i) { return "float[64](" ~ arguments[i] ~ ")"; }
        switch (name) {
            case "rx": rx(arg(0)); break;
            case "ry": euler(arg(0), "0", "0", false); break;
            case "rz": rz(arg(0)); break;
            case "p", "u1":
                if (single == Single.u || single == Single.u3) emit("u3", ["0", "0", arg(0)]);
                else { rz(arg(0)); phase(arg(0) ~ "/2"); }
                break;
            case "u2": euler(halfPi, arg(0), arg(1), false); break;
            case "U", "u3": euler(arg(0), arg(1), arg(2), name == "U"); break;
            default: assert(0);
        }
        return gates;
    }

    ParametricGate[] parametricPair(string name, string modifier, string[] arguments) const {
        ParametricGate[] gates;
        void fixedGate(string name, size_t[] lanes) { gates ~= ParametricGate(name, [], lanes, true); }
        void singleGate(string name, string[] args, size_t lane) {
            foreach (step; parametricSingle(name, args)) {
                step.lanes = [lane];
                gates ~= step;
            }
        }
        void cx() { fixedGate("cx", [0, 1]); }
        void both(string name) {
            fixedGate(name, [0]);
            fixedGate(name, [1]);
        }
        string arg(size_t i) { return "float[64](" ~ arguments[i] ~ ")"; }

        void zz(string angle) {
            switch (pair) {
                case Pair.rzz: gates ~= ParametricGate("rzz", [angle]); break;
                case Pair.zzphase: gates ~= ParametricGate("zzphase", [angle ~ "/" ~ piLiteral]); break;
                case Pair.zz: gates ~= ParametricGate("zz", [angle ~ "/(2*" ~ piLiteral ~ ")"]); break;
                case Pair.tk2: gates ~= ParametricGate("tk2", ["0", "0", angle]); break;
                default:
                    cx();
                    singleGate("rz", [angle], 1);
                    cx();
                    break;
            }
        }
        void xx(string angle) {
            switch (pair) {
                case Pair.rxx: gates ~= ParametricGate("rxx", [angle]); break;
                case Pair.xxphase: gates ~= ParametricGate("xxphase", [angle ~ "/" ~ piLiteral]); break;
                case Pair.tk2: gates ~= ParametricGate("tk2", [angle, "0", "0"]); break;
                default:
                    both("h");
                    zz(angle);
                    both("h");
                    break;
            }
        }
        void controlledZ(string angle) {
            singleGate("rz", [angle ~ "/2"], 1);
            cx();
            singleGate("rz", ["-" ~ angle ~ "/2"], 1);
            cx();
        }
        void controlledEuler(string theta, string phi, string lambda, string phase) {
            auto sum = "(" ~ phi ~ "+" ~ lambda ~ ")/2";
            singleGate("p", [phase ~ "+" ~ sum], 0);
            singleGate("p", ["(" ~ lambda ~ "-" ~ phi ~ ")/2"], 1);
            cx();
            singleGate("u3", ["-" ~ theta ~ "/2", "0", "-" ~ sum], 1);
            cx();
            singleGate("u3", [theta ~ "/2", phi, "0"], 1);
        }

        if (modifier.length) {
            switch (name) {
                case "p", "u1": name = "cp"; break;
                case "rx", "ry", "rz": name = "c" ~ name; break;
                case "U", "u2", "u3": break;
                default: return [];
            }
        }
        if (modifier == "negctrl") fixedGate("x", [0]);
        switch (name) {
            case "rzz": zz(arg(0)); break;
            case "rxx": xx(arg(0)); break;
            case "ryy":
                if (pair == Pair.tk2) gates ~= ParametricGate("tk2", ["0", arg(0), "0"]);
                else {
                    both("sdg");
                    xx(arg(0));
                    both("s");
                }
                break;
            case "cp":
                singleGate("p", [arg(0) ~ "/2"], 0);
                singleGate("p", [arg(0) ~ "/2"], 1);
                cx();
                singleGate("p", ["-" ~ arg(0) ~ "/2"], 1);
                cx();
                break;
            case "crz": controlledZ(arg(0)); break;
            case "crx":
                fixedGate("h", [1]);
                controlledZ(arg(0));
                fixedGate("h", [1]);
                break;
            case "cry":
                fixedGate("sx", [1]);
                controlledZ(arg(0));
                fixedGate("sxdg", [1]);
                break;
            case "cu", "cu3":
                controlledEuler(arg(0), arg(1), arg(2), name == "cu" ? arg(3) : "0");
                break;
            case "U", "u3":
                if (!modifier.length) return [];
                controlledEuler(arg(0), arg(1), arg(2), name == "U" ? arg(0) ~ "/2" : "0");
                break;
            case "u2":
                if (!modifier.length) return [];
                controlledEuler("(" ~ piLiteral ~ "/2)", arg(0), arg(1), "0");
                break;
            default: return [];
        }
        if (modifier == "negctrl") fixedGate("x", [0]);
        return gates;
    }
}

NativeTarget parseTarget(string flag) {
    NativeTarget target;
    target.flag = flag;
    switch (flag) {
        case "--cx-u": target.single = Single.u; target.pair = Pair.cx; break;
        case "--tk2": target.single = Single.u3; target.pair = Pair.tk2; break;
        case "--cx-sx": target.single = Single.rzSx; target.pair = Pair.cx; break;
        case "--cz-sx": target.single = Single.rzSx; target.pair = Pair.cz; break;
        case "--ecr-sx": target.single = Single.rzSx; target.pair = Pair.ecr; break;
        case "--ibm-eagle": target.single = Single.rzSx; target.pair = Pair.ecr; target.physicalX = true; break;
        case "--ibm-heron", "--fez": target.single = Single.rzSx; target.pair = Pair.cz; target.physicalX = true; break;
        case "--ibm-heron-frac": target.single = Single.rzRx; target.pair = Pair.cz; target.physicalX = true; break;
        case "--iswap-rx", "--rigetti": target.single = Single.rzRx; target.pair = Pair.iswap; break;
        case "--rxx-rx": target.single = Single.rzRx; target.pair = Pair.rxx; break;
        case "--rzz-rx": target.single = Single.rzRx; target.pair = Pair.rzz; break;
        case "--cx-rx": target.single = Single.rzRx; target.pair = Pair.cx; break;
        case "--cz-rx": target.single = Single.rzRx; target.pair = Pair.cz; break;
        case "--xxphase-rx": target.single = Single.rzRx; target.pair = Pair.xxphase; break;
        case "--aqt": target.single = Single.r; target.pair = Pair.rxx; break;
        case "--iqm": target.single = Single.prx; target.pair = Pair.cz; break;
        case "--quantinuum-h": target.single = Single.phasedX; target.pair = Pair.zzphase; break;
        case "--sqrtiswap-phxz", "--google-sqrtiswap":
            target.single = Single.phxz; target.pair = Pair.sqrtIswap; break;
        case "--google-sycamore": target.single = Single.phxz; target.pair = Pair.syc; break;
        case "--quera-gemini": target.single = Single.phxz; target.pair = Pair.cz; break;
        case "--ionq-aria": target.single = Single.ion; target.pair = Pair.ms; break;
        case "--ionq-forte": target.single = Single.ion; target.pair = Pair.zz; break;
        default: throw new Exception("unknown native target " ~ flag);
    }
    return target;
}

private struct Rebase {
    NativeTarget target;
    Span span;
    Primitive[] operations;

    void route(Primitive[] decomposition, Wire[] wires) {
        auto layout = target.layout;
        if (wires.length == 2 && !layout.adjacent(wires[0].id, wires[1].id) &&
            decomposition.count!(op => op.wires.length == 2) > 1) {
            auto path = layout.path(wires[0].id, wires[1].id);
            if (!path.length) throw new SynthesisError(span, "no FakeFez path between gate operands");
            // Every primitive belongs to the same source gate, so the first
            // operand can stay adjacent until the decomposition is complete.
            auto moves = path[0 .. $-1];
            moveAlong(moves);
            auto moved = layout.wire(moves[$-1]);
            foreach (operation; decomposition) {
                operation.wires = operation.wires.dup;
                foreach (ref wire; operation.wires)
                    if (wire.id == wires[0].id) wire = moved;
                operations ~= operation;
            }
            moveAlong(moves, true);
            return;
        }
        foreach (operation; decomposition) route(operation);
    }

    void moveAlong(size_t[] path, bool reverse = false) {
        foreach (step; 1 .. path.length) {
            auto i = reverse ? path.length - step : step;
            logical("swap", "", [], [target.layout.wire(path[i-1]), target.layout.wire(path[i])]);
        }
    }

    void route(Primitive operation) {
        auto layout = target.layout;
        if (operation.wires.length != 2) {
            operations ~= operation;
            return;
        }
        auto a = operation.wires[0].id;
        auto b = operation.wires[1].id;
        if (layout.adjacent(a, b)) {
            operations ~= operation;
            return;
        }
        assert(operation.name == "cz");
        auto route = layout.path(a, b);
        if (!route.length) throw new SynthesisError(span, "no FakeFez path between gate operands");
        auto moves = route[0 .. $-1];
        moveAlong(moves);
        emit("cz", [layout.wire(moves[$-1]), operation.wires[1]]);
        moveAlong(moves, true);
    }

    void emit(string name, Wire[] wires, double[] arguments = []) {
        operations ~= Primitive(name, wires, "", arguments);
    }

    void phase(double value) {
        value = remainder(value, 2 * cast(double) pi);
        if (value) operations ~= Primitive("gphase", [], format!"%.17g"(value), [value]);
    }

    void equatorial(double angle, double axis, Wire q) {
        string name = target.single == Single.r ? "r" : target.single == Single.prx ? "prx" : "phasedx";
        emit(name, [q], [angle / pi, axis / pi]);
    }

    void ionPulse(string name, double turns, Wire q) {
        turns = fmod(turns, 1);
        emit(name, [q], [turns < 0 ? turns + 1 : turns]);
    }

    void rz(double angle, Wire q) {
        if (angle == 0) return;
        switch (target.single) {
            case Single.u, Single.u3:
                emit("u3", [q], [0, 0, angle]);
                phase(-angle / 2);
                break;
            case Single.phxz: emit("phxz", [q], [0, 0, angle / pi]); break;
            case Single.r, Single.prx:
                equatorial(pi, 0, q);
                equatorial(pi, angle / 2, q);
                phase(pi);
                break;
            case Single.ion:
                ionPulse("gpi", 0, q);
                ionPulse("gpi", angle / (4 * pi), q);
                break;
            default: emit("rz", [q], [angle]); break;
        }
    }

    void rx(double angle, Wire q) {
        if (angle == 0) return;
        final switch (target.single) {
            case Single.u, Single.u3:
                emit("u3", [q], [angle, -pi/2, pi/2]);
                break;
            case Single.rzRx: emit("rx", [q], [angle]); break;
            case Single.phxz: emit("phxz", [q], [0, angle / pi, 0]); break;
            case Single.r, Single.prx, Single.phasedX: equatorial(angle, 0, q); break;
            case Single.ion:
                if (angle == pi / 2 || angle == -pi / 2) {
                    ionPulse("gpi2", angle > 0 ? 0 : 0.5, q);
                } else if (abs(angle) == cast(double) pi) {
                    ionPulse("gpi", 0, q);
                    phase(angle > 0 ? -pi / 2 : pi / 2);
                } else {
                    ionPulse("gpi2", 0.75, q);
                    rz(angle, q);
                    ionPulse("gpi2", 0.25, q);
                }
                break;
            case Single.rzSx:
                if (angle == pi / 2) {
                    emit("sx", [q]);
                    phase(-pi / 4);
                } else if (target.physicalX && angle == pi) {
                    emit("x", [q]);
                    phase(-pi / 2);
                } else {
                    rz(pi / 2, q);
                    emit("sx", [q]);
                    rz(angle - pi, q);
                    emit("sx", [q]);
                    rz(pi / 2, q);
                    phase(-pi / 2);
                }
                break;
        }
    }

    void one(Euler operation, Wire q) {
        if (target.single == Single.u || target.single == Single.u3) {
            emit("u3", [q], [operation.theta, operation.phi, operation.lambda]);
            phase(operation.phase);
            return;
        }
        auto z = operation.phi + operation.lambda;
        if (target.single == Single.phxz) {
            emit("phxz", [q], [0.5 - operation.lambda / pi, operation.theta / pi, z / pi]);
        } else if (target.single == Single.prx || target.single == Single.r || target.single == Single.phasedX) {
            if (operation.theta != 0) equatorial(operation.theta, pi / 2 - operation.lambda, q);
            rz(z, q);
        } else if (operation.theta != 0) {
            rz(operation.lambda - pi / 2, q);
            rx(operation.theta, q);
            rz(operation.phi + pi / 2, q);
        } else rz(z, q);
        phase(operation.phase + z / 2);
    }

    void single(string name, double[] args, Wire q) {
        switch (name) {
            case "rz": rz(args[0], q); return;
            case "rx": rx(args[0], q); return;
            case "ry": one(Euler(args[0], 0, 0, 0), q); return;
            case "U", "u3":
                one(Euler(args[0], args[1], args[2], name == "U" ? args[0] / 2 : 0), q);
                return;
            case "u2": one(Euler(pi/2, args[0], args[1], 0), q); return;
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
        if (target.pair == Pair.syc) {
            // SYC is iSWAP inverse times CP(-pi/6). Its sixth power is
            // CZ times a Z on each wire.
            foreach (i; 0 .. 6) emit("syc", [a,b]);
            single("z", [], a);
            single("z", [], b);
            return;
        }
        if (target.pair == Pair.cx || target.pair == Pair.ecr) {
            single("h", [], b);
            cx(a, b);
            single("h", [], b);
            return;
        }
        rzz(-pi / 2, a, b);
        rz(pi / 2, a);
        rz(pi / 2, b);
        phase(pi / 4);
    }

    void cx(Wire a, Wire b) {
        if (target.pair == Pair.cx) { emit("cx", [a,b]); return; }
        if (target.pair == Pair.ecr) {
            single("sdg", [], a);
            single("sxdg", [], b);
            emit("ecr", [a,b]);
            single("x", [], a);
            phase(pi / 4);
            return;
        }
        single("h", [], b);
        cz(a, b);
        single("h", [], b);
    }

    void rzz(double angle, Wire a, Wire b) {
        if (angle == 0) return;
        switch (target.pair) {
            case Pair.tk2: emit("tk2", [a,b], [0, 0, angle]); return;
            case Pair.zzphase: emit("zzphase", [a,b], [angle / pi]); return;
            case Pair.zz:
                auto reduced = remainder(angle, 4 * cast(double) pi);
                if (reduced < 0) single("x", [], a);
                auto remaining = abs(reduced) / (2 * pi);
                while (remaining > 0.25) {
                    emit("zz", [a,b], [0.25]);
                    remaining -= 0.25;
                }
                if (remaining > 0) emit("zz", [a,b], [remaining]);
                if (reduced < 0) single("x", [], a);
                return;
            case Pair.ms:
                if (abs(angle) == pi / 2) {
                    single("h", [], a);
                    single("h", [], b);
                    emit("ms", [a,b], [angle > 0 ? 0 : 0.5, 0]);
                    single("h", [], a);
                    single("h", [], b);
                    return;
                }
                break;
            default: break;
        }
        if (target.pair == Pair.rzz || target.flag == "--ibm-heron-frac") {
            if (target.flag != "--ibm-heron-frac" || (angle >= 0 && angle <= pi/2)) {
                emit("rzz", [a,b], [angle]);
                return;
            }
        }
        if (target.pair == Pair.rxx || target.pair == Pair.xxphase) {
            single("h", [], a);
            single("h", [], b);
            if (target.pair == Pair.rxx) emit("rxx", [a,b], [angle]);
            else emit("xxphase", [a,b], [angle / pi]);
            single("h", [], a);
            single("h", [], b);
            return;
        }
        if (target.pair == Pair.sqrtIswap && abs(angle) == pi / 2) {
            // An X echo cancels the YY term in sqrt-iSWAP. Conjugating by H
            // on both wires turns the remaining XX rotation into ZZ.
            auto gate = angle < 0 ? "sqrt_iswap" : "sqrt_iswap_inv";
            single("h", [], a);
            single("h", [], b);
            emit(gate, [a,b]);
            single("x", [], a);
            emit(gate, [a,b]);
            single("x", [], a);
            single("h", [], a);
            single("h", [], b);
            return;
        }
        if (target.pair == Pair.iswap || target.pair == Pair.sqrtIswap) {
            rx(-pi / 2, b);
            if (target.pair == Pair.iswap) {
                emit("iswap", [a,b]);
                single("z", [], a);
                single("z", [], b);
            } else {
                emit("sqrt_iswap_inv", [a,b]);
                emit("sqrt_iswap_inv", [a,b]);
            }
            rx(angle, a);
            if (target.pair == Pair.iswap) emit("iswap", [a,b]);
            else {
                emit("sqrt_iswap", [a,b]);
                emit("sqrt_iswap", [a,b]);
            }
            rx(pi / 2, b);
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
            case "ch": controlledSingle(euler(unitary("h")), wires[0], wires[1]); break;
            case "crx", "cry", "crz":
                controlledSingle(euler(unitary(name[1 .. $], args)), wires[0], wires[1]);
                break;
            case "cu", "cu3":
                controlledSingle(Euler(args[0], args[1], args[2], name == "cu" ? args[3] : 0), wires[0], wires[1]);
                break;
            case "cswap":
                cx(wires[2], wires[1]);
                logical("ccx", "", [], wires);
                cx(wires[2], wires[1]);
                break;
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
                else if (target.pair == Pair.sqrtIswap) {
                    emit("sqrt_iswap", wires);
                    emit("sqrt_iswap", wires);
                }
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
                    phase(-pi / 4);
                }
                break;
            case "rzz": rzz(args[0], wires[0], wires[1]); break;
            case "rxx":
                if (target.pair == Pair.rxx) emit(name, wires, args);
                else if (target.pair == Pair.xxphase) emit("xxphase", wires, [args[0] / pi]);
                else if (target.pair == Pair.tk2) emit("tk2", wires, [args[0], 0, 0]);
                else {
                    single("h", [], wires[0]);
                    single("h", [], wires[1]);
                    rzz(args[0], wires[0], wires[1]);
                    single("h", [], wires[0]);
                    single("h", [], wires[1]);
                }
                break;
            case "ryy":
                if (target.pair == Pair.tk2) emit("tk2", wires, [0, args[0], 0]);
                else {
                    foreach (wire; wires) single("sdg", [], wire);
                    logical("rxx", "", args, wires);
                    foreach (wire; wires) single("s", [], wire);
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

string targetDefinitions(string[] names, bool qasm2 = false) {
    auto has = (string name) => names.canFind(name);
    auto iswapFamily = has("sqrt_iswap") || has("sqrt_iswap_inv") || has("syc");
    auto yy = iswapFamily || has("ryy") || has("tk2");
    auto xx = yy || has("rxx") || has("xxphase") || has("ms");
    string output;
    if (has("rzz") || has("zzphase") || has("zz") || has("tk2"))
        output ~= "gate rzz(theta) a, b { cx a, b; rz(theta) b; cx a, b; }\n";
    if (xx) output ~= "gate rxx(theta) a, b { cx a, b; rx(theta) a; cx a, b; }\n";
    if (yy)
        output ~= "gate ryy(theta) a, b { sdg a; sdg b; rxx(theta) a, b; s a; s b; }\n";
    if (has("tk2"))
        output ~= "gate tk2(x, y, z) a, b { rxx(x) a, b; ryy(y) a, b; rzz(z) a, b; }\n";
    foreach (name; ["phasedx", "prx", "r"])
        if (has(name))
            output ~= "gate " ~ name ~ "(alpha, beta) q { rz(-beta*pi) q; rx(alpha*pi) q; rz(beta*pi) q; }\n";
    if (has("phxz"))
        output ~= "gate phxz(a, x, z) q { rz(-a*pi) q; rx(x*pi) q; rz((a+z)*pi) q; }\n";
    if (has("xxphase")) output ~= "gate xxphase(t) a, b { rxx(t*pi) a, b; }\n";
    if (has("zzphase")) output ~= "gate zzphase(t) a, b { rzz(t*pi) a, b; }\n";
    if (has("zz")) output ~= "gate zz(t) a, b { rzz(2*t*pi) a, b; }\n";
    if (has("sqrt_iswap"))
        output ~= "gate sqrt_iswap a, b { rxx(-pi/4) a, b; ryy(-pi/4) a, b; }\n";
    if (has("sqrt_iswap_inv") || has("syc"))
        output ~= "gate sqrt_iswap_inv a, b { rxx(pi/4) a, b; ryy(pi/4) a, b; }\n";
    if (has("syc"))
        output ~= "gate syc a, b { sqrt_iswap_inv a, b; sqrt_iswap_inv a, b; "
            ~ (qasm2 ? "cu1" : "cp") ~ "(-pi/6) a, b; }\n";
    if (has("gpi"))
        output ~= "gate gpi(p) q { rz(-2*p*pi) q; x q; rz(2*p*pi) q; }\n";
    if (has("gpi2"))
        output ~= "gate gpi2(p) q { rz(-2*p*pi) q; rx(pi/2) q; rz(2*p*pi) q; }\n";
    if (has("ms"))
        output ~= "gate ms(x, y) a, b { rz(-2*x*pi) a; rz(-2*y*pi) b; rxx(pi/2) a, b; "
            ~ "rz(2*x*pi) a; rz(2*y*pi) b; }\n";
    return output;
}

enum namedTargetGates = ["rxx", "ryy", "rzz", "tk2", "phasedx", "phxz", "prx", "r",
    "xxphase", "zzphase", "zz", "sqrt_iswap", "sqrt_iswap_inv", "syc", "gpi", "gpi2", "ms"];
