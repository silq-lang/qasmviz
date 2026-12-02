module gates;

import exact : Rational;
import syntax : Diagnostic, Span;
import std.format : format;

struct Signature {
    size_t wires, arguments;
}

bool signature(string name, out Signature result) {
    switch (name) {
        case "gphase": result = Signature(0, 1); return true;
        case "id", "h", "s", "sdg", "t", "tdg", "x", "y", "z", "sx":
            result = Signature(1, 0); return true;
        case "p", "u1", "rx", "ry", "rz": result = Signature(1, 1); return true;
        case "U", "u3": result = Signature(1, 3); return true;
        case "u2": result = Signature(1, 2); return true;
        case "cx", "CX", "cy", "cz", "swap": result = Signature(2, 0); return true;
        case "cp": result = Signature(2, 1); return true;
        case "ccx": result = Signature(3, 0); return true;
        default: return false;
    }
}

struct Wire {
    size_t id;
    string text;
}

struct Primitive {
    string name;
    Wire[] wires;
    string phase;
}

class SynthesisError : Diagnostic {
    this(Span span, string message) { super(span, message); }
}

struct Synthesis {
    Primitive[] operations;
    Span span;

    void emit(string name, Wire[] wires ...) {
        operations ~= Primitive(name, wires.dup);
    }

    void phase(Rational amount) {
        auto reduced = Rational(amount.numerator % (2 * amount.denominator), amount.denominator);
        if (!reduced.isZero()) operations ~= Primitive("gphase", [], reduced.piText());
    }

    int quarters(Rational angle) {
        auto scaled = angle * Rational(4);
        if (!scaled.isInteger())
            throw new SynthesisError(span, "rotation requires approximate synthesis");
        return scaled.numerator % 8;
    }

    void p(Rational angle, Wire wire) {
        auto k = (quarters(angle) + 8) % 8;
        switch (k) {
            case 0: break;
            case 1: emit("t", wire); break;
            case 2: emit("s", wire); break;
            case 3: emit("s", wire); emit("t", wire); break;
            case 4: emit("s", wire); emit("s", wire); break;
            case 5: emit("sdg", wire); emit("tdg", wire); break;
            case 6: emit("sdg", wire); break;
            case 7: emit("tdg", wire); break;
            default: assert(0);
        }
    }

    void x(Wire w) {
        emit("h", w);
        emit("s", w);
        emit("s", w);
        emit("h", w);
    }

    void rotate(string name, Rational angle, Wire w) {
        if (quarters(angle) == 0) {
            phase(-(angle / Rational(2)));
            return;
        }
        if (name == "ry") emit("sdg", w);
        if (name != "rz") emit("h", w);
        p(angle, w);
        if (name != "rz") emit("h", w);
        if (name == "ry") emit("s", w);
        phase(-(angle / Rational(2)));
    }

    void cp(Rational angle, Wire a, Wire b) {
        auto k = (quarters(angle) + 8) % 8;
        if (k == 0) return;
        if (k == 4) {
            emit("h", b);
            emit("cx", a, b);
            emit("h", b);
            return;
        }
        if (k % 2) throw new SynthesisError(span, "controlled phase requires approximate synthesis");
        auto half = angle / Rational(2);
        p(half, a);
        p(half, b);
        emit("cx", a, b);
        p(-half, b);
        emit("cx", a, b);
    }

    void ccx(Wire a, Wire b, Wire c) {
        emit("h", c);
        emit("cx", b, c);
        emit("tdg", c);
        emit("cx", a, c);
        emit("t", c);
        emit("cx", b, c);
        emit("tdg", c);
        emit("cx", a, c);
        emit("t", b);
        emit("t", c);
        emit("h", c);
        emit("cx", a, b);
        emit("t", a);
        emit("tdg", b);
        emit("cx", a, b);
    }

    void lower(string name, string modifier, Rational[] args, Wire[] qs) {
        if (modifier == "ctrl" || modifier == "negctrl") {
            if (name == "gphase") {
                if (modifier == "negctrl") {
                    phase(args[0]);
                    p(-args[0], qs[0]);
                } else p(args[0], qs[0]);
                return;
            }
            if (modifier == "negctrl") x(qs[0]);
            switch (name) {
                case "x": emit("cx", qs[0], qs[1]); break;
                case "y": lower("cy", "", [], qs); break;
                case "z": lower("cz", "", [], qs); break;
                case "p", "u1": cp(args[0], qs[0], qs[1]); break;
                case "s": cp(Rational(1) / Rational(2), qs[0], qs[1]); break;
                case "sdg": cp(Rational(-1) / Rational(2), qs[0], qs[1]); break;
                case "cx": ccx(qs[0], qs[1], qs[2]); break;
                default: throw new SynthesisError(span, format!"controlled %s is not supported"(name));
            }
            if (modifier == "negctrl") x(qs[0]);
            return;
        }

        switch (name) {
            case "id": break;
            case "h", "s", "sdg", "t", "tdg": emit(name, qs[0]); break;
            case "x": x(qs[0]); break;
            case "z": emit("s", qs[0]); emit("s", qs[0]); break;
            case "y": emit("sdg", qs[0]); x(qs[0]); emit("s", qs[0]); break;
            case "sx": emit("h", qs[0]); emit("s", qs[0]); emit("h", qs[0]); break;
            case "p", "u1": p(args[0], qs[0]); break;
            case "rx", "ry", "rz": rotate(name, args[0], qs[0]); break;
            case "U", "u3", "u2":
                auto theta = name == "u2" ? Rational(1) / Rational(2) : args[0];
                auto phi = args[$-2];
                auto lambda = args[$-1];
                p(lambda, qs[0]);
                rotate("ry", theta, qs[0]);
                p(phi, qs[0]);
                break;
            case "cx", "CX": emit("cx", qs[0], qs[1]); break;
            case "cy":
                emit("sdg", qs[1]);
                emit("cx", qs[0], qs[1]);
                emit("s", qs[1]);
                break;
            case "cz":
                emit("h", qs[1]);
                emit("cx", qs[0], qs[1]);
                emit("h", qs[1]);
                break;
            case "swap":
                emit("cx", qs[0], qs[1]); emit("cx", qs[1], qs[0]); emit("cx", qs[0], qs[1]);
                break;
            case "cp": cp(args[0], qs[0], qs[1]); break;
            case "ccx": ccx(qs[0], qs[1], qs[2]); break;
            default: throw new SynthesisError(span, format!"unsupported gate '%s'"(name));
        }
    }
}
