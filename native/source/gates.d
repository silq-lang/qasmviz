module gates;

import approximation : Approximation, Input;
import exact : Rational;
import syntax : Diagnostic, Span;
import std.format : format;
import std.math : PI, abs, atan2, cos, sin;

struct Signature {
    size_t wires, arguments;
}

string canonicalName(string name) {
    switch (name) {
        case "phase": return "p";
        case "cphase": return "cp";
        case "CX": return "cx";
        default: return name;
    }
}

bool signature(string name, out Signature result) {
    switch (canonicalName(name)) {
        case "gphase": result = Signature(0, 1); return true;
        case "id", "h", "s", "sdg", "t", "tdg", "x", "y", "z", "sx", "sxdg":
            result = Signature(1, 0); return true;
        case "p", "u1", "rx", "ry", "rz": result = Signature(1, 1); return true;
        case "U", "u3": result = Signature(1, 3); return true;
        case "u2": result = Signature(1, 2); return true;
        case "cx", "cy", "cz", "ch", "swap", "iswap", "ecr", "dcx":
            result = Signature(2, 0); return true;
        case "cp", "cu1", "crx", "cry", "crz", "rxx", "ryy", "rzz":
            result = Signature(2, 1); return true;
        case "cu": result = Signature(2, 4); return true;
        case "cu3": result = Signature(2, 3); return true;
        case "ccx", "cswap": result = Signature(3, 0); return true;
        default: return false;
    }
}

int rotationPeriod(string name, size_t parameter = 0) {
    switch (canonicalName(name)) {
        case "rx", "ry", "rz", "crx", "cry", "crz", "rxx", "ryy", "rzz": return 4;
        case "u3", "cu", "cu3": return parameter == 0 ? 4 : 2;
        case "U", "u2", "p", "u1", "cp", "cu1", "gphase": return 2;
        default: return 0;
    }
}

struct Angle {
    Rational turnsOfPi;
    double radians;
    bool exact;

    this(Rational fraction) {
        turnsOfPi = fraction;
        exact = true;
    }

    this(double radians) {
        this.radians = radians;
    }

    Angle negated() const { return exact ? Angle(-turnsOfPi) : Angle(-radians); }
    Angle half() const { return exact ? Angle(turnsOfPi / Rational(2)) : Angle(radians / 2); }
    Angle add(Angle other) const {
        return exact && other.exact ? Angle(turnsOfPi + other.turnsOfPi) : Angle(numeric() + other.numeric());
    }

    Angle reduced(int period) const {
        if (!period) return this;
        if (!exact) {
            auto scale = period / 2.0;
            if (abs(radians) <= scale * PI) return this;
            // The trigonometric functions reduce the argument using more
            // than a machine-precision approximation of π.
            auto halfFrequency = radians / scale;
            return Angle(scale * atan2(sin(halfFrequency), cos(halfFrequency)));
        }
        auto modulus = period * turnsOfPi.denominator;
        auto midpoint = modulus / 2;
        if (turnsOfPi.numerator >= -midpoint && turnsOfPi.numerator <= midpoint) return this;
        auto numerator = turnsOfPi.numerator % modulus;
        if (numerator > midpoint) numerator -= modulus;
        if (numerator < -midpoint) numerator += modulus;
        return Angle(Rational(numerator, turnsOfPi.denominator));
    }

    double numeric() const {
        if (!exact) return radians;
        return cast(double)(PI * (cast(real) turnsOfPi.numerator / cast(real) turnsOfPi.denominator));
    }
}
struct Wire {
    size_t id;
    string text;
}

bool sqrtTGate(string name) { return name == "st" || name == "stdg"; }

enum sqrtTWeight = 3;

struct Primitive {
    string name;
    Wire[] wires;
    string phase;
    double[] parameters;
}

class SynthesisError : Diagnostic {
    this(Span span, string message) { super(span, message); }
}

struct Synthesis {
    Primitive[] operations;
    Span span;
    Approximation approximation;

    void emit(string name, Wire[] wires ...) {
        operations ~= Primitive(name, wires.dup);
    }

    void phase(Angle amount) {
        auto reduced = amount.reduced(2);
        if (reduced.exact) {
            if (!reduced.turnsOfPi.isZero())
                operations ~= Primitive("gphase", [], reduced.turnsOfPi.piText(), [reduced.numeric()]);
        } else {
            auto radians = reduced.radians;
            if (radians != 0) operations ~= Primitive("gphase", [], format!"%.17g"(radians), [radians]);
        }
    }

    int quarters(Angle angle) {
        if (!angle.exact) return -1;
        auto scaled = angle.turnsOfPi * Rational(4);
        if (!scaled.isInteger()) return -1;
        return (scaled.numerator % 8 + 8) % 8;
    }

    // Both backends write matrix products, so the last letter executes first.
    void emitWord(string word, Wire wire) {
        int omega, eighths;
        void flush() {
            if (eighths) p(Angle(Rational(eighths) / Rational(8)), wire);
            eighths = 0;
        }
        foreach_reverse (letter; word) {
            // Absorb T next to sqrt(T) into an inverse sqrt(T) and S.
            if (approximation.sqrtT) {
                switch (letter) {
                    case 'Q': ++eighths; continue;
                    case 'q': --eighths; continue;
                    case 'T': eighths += 2; continue;
                    case 't': eighths -= 2; continue;
                    case 'S': eighths += 4; continue;
                    case 's': eighths -= 4; continue;
                    case 'Z': eighths += 8; continue;
                    default: flush(); break;
                }
            }
            switch (letter) {
                case 'I': break;
                case 'H': emit("h", wire); break;
                case 'S': emit("s", wire); break;
                case 's': emit("sdg", wire); break;
                case 'T': emit("t", wire); break;
                case 't': emit("tdg", wire); break;
                case 'X': x(wire); break;
                case 'Y': lower("y", "", [], [wire]); break;
                case 'Z': lower("z", "", [], [wire]); break;
                case 'W': ++omega; break;
                default: throw new SynthesisError(span, "unexpected gate in synthesis word");
            }
        }
        flush();
        if (omega) phase(Angle(Rational(omega) / Rational(4)));
    }

    // Cyclosynth ignores global phase. Align the word to the SU(2) target
    // using the phase of Tr(word† target). The gate determinants constrain
    // the correction to a multiple of pi/16, including the sign ambiguity.
    void alignedWord(string word, Wire wire, Input[] inputs) {
        import std.complex : arg;
        import std.math : round;
        import unitary : Matrix, unitary;
        auto start = operations.length;
        emitWord(word, wire);
        if (approximation.useCycloSynth) {
            auto actual = Matrix.identity(2);
            foreach (gate; operations[start .. $])
                actual = unitary(gate.name) * actual;
            auto target = unitary("rz", [inputs[$-1].radians]);
            if (inputs.length == 3)
                target = unitary("rz", [inputs[1].radians]) * unitary("ry", [inputs[0].radians]) * target;
            auto delta = actual.conjugateTranspose() * target;
            auto steps = cast(long)round(arg(delta.at(0, 0) + delta.at(1, 1)) * 16 / PI);
            phase(Angle(Rational(steps) / Rational(16)));
        }
    }

    void approximateRz(Angle angle, Wire wire) {
        if (approximation is null) throw new SynthesisError(span, "rotation requires approximate synthesis");
        auto inputs = [Input.fromAngle(angle)];
        string word;
        try {
            if (!approximation.synthesize(inputs, word))
                throw new Exception("could not synthesize a rotation to the requested --eps");
        } catch (Exception exc) { throw new SynthesisError(span, exc.msg); }
        alignedWord(word, wire, inputs);
    }

    // Serialized rotations (including QASM 2 u1 exports) can spell an
    // eighth turn as its nearest double. Never snap a nearby value.
    Angle recognizeEighth(Angle angle) {
        import std.math : round;
        if (angle.exact || approximation is null || !approximation.sqrtT) return angle;
        double step = cast(double)PI / 8;
        auto k = round(angle.radians / step);
        if (abs(k) <= 1_000_000 && angle.radians == k * step)
            return Angle(Rational(cast(long)k) / Rational(8));
        return angle;
    }

    bool exactPhase(Angle angle) {
        if (!angle.exact) return false;
        return (angle.turnsOfPi * Rational(approximation !is null && approximation.sqrtT ? 8 : 4)).isInteger();
    }

    void p(Angle angle, Wire wire) {
        angle = recognizeEighth(angle);
        auto k = quarters(angle);
        if (k < 0 && exactPhase(angle)) {
            // Odd eighths need one sqrt(T) and a Clifford correction.
            // Choose the sign giving the cheapest remaining quarter-turn.
            auto eighths = angle.turnsOfPi * Rational(8);
            auto residue = (eighths.numerator % 16 + 16) % 16;
            int sign = residue % 4 == 3 ? -1 : 1;
            emit(sign == 1 ? "st" : "stdg", wire);
            p(angle.add(Angle(Rational(-sign) / Rational(8))), wire);
            return;
        }
        if (k < 0) {
            approximateRz(angle, wire);
            phase(angle.half());
            return;
        }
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

    void rotate(string name, Angle angle, Wire w) {
        angle = recognizeEighth(angle);
        auto k = quarters(angle);
        if (k == 0) {
            phase(angle.half().negated());
            return;
        }
        if (name == "ry") emit("sdg", w);
        if (name != "rz") emit("h", w);
        if (k < 0 && !exactPhase(angle)) approximateRz(angle, w);
        else {
            p(angle, w);
            phase(angle.half().negated());
        }
        if (name != "rz") emit("h", w);
        if (name == "ry") emit("s", w);
    }

    void cp(Angle angle, Wire a, Wire b) {
        auto k = quarters(angle);
        if (k == 0) return;
        if (k == 4) {
            emit("h", b);
            emit("cx", a, b);
            emit("h", b);
            return;
        }
        auto half = angle.half();
        p(half, a);
        p(half, b);
        emit("cx", a, b);
        p(half.negated(), b);
        emit("cx", a, b);
    }

    void ccx(Wire a, Wire b, Wire c) {
        if (approximation !is null && approximation.optimizeControls) {
            // CCZ has +T on the odd subsets and -T on the pairs.
            // Visit the seven parities in three T layers, restoring a,b,c.
            emit("h", c);
            emit("t", a);
            emit("t", b);
            emit("t", c);
            emit("cx", a, b);
            emit("tdg", b);
            emit("cx", c, a);
            emit("tdg", a);
            emit("cx", b, c);
            emit("t", c);
            emit("cx", b, a);
            emit("tdg", a);
            emit("cx", c, a);
            emit("cx", b, c);
            emit("cx", a, b);
            emit("h", c);
            return;
        }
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

    void controlledRotation(string axis, Angle theta, Wire control, Wire target) {
        if (axis == "rx") emit("h", target);
        auto base = axis == "ry" ? "ry" : "rz";
        rotate(base, theta.half(), target);
        emit("cx", control, target);
        rotate(base, theta.half().negated(), target);
        emit("cx", control, target);
        if (axis == "rx") emit("h", target);
    }

    void controlledU(Angle theta, Angle phi, Angle lambda, Wire control, Wire target) {
        auto sum = phi.add(lambda);
        p(sum.half(), control);
        p(lambda.add(phi.negated()).half(), target);
        emit("cx", control, target);
        p(sum.half().negated(), target);
        rotate("ry", theta.half().negated(), target);
        emit("cx", control, target);
        rotate("ry", theta.half(), target);
        p(phi, target);
    }

    void lower(string name, string modifier, Angle[] args, Wire[] qs) {
        if (modifier == "ctrl" || modifier == "negctrl") {
            if (name == "gphase") {
                if (modifier == "negctrl") {
                    phase(args[0]);
                    p(args[0].negated(), qs[0]);
                } else p(args[0], qs[0]);
                return;
            }
            if (modifier == "negctrl") x(qs[0]);
            switch (name) {
                case "id": break;
                case "x": emit("cx", qs[0], qs[1]); break;
                case "y": lower("cy", "", [], qs); break;
                case "z": lower("cz", "", [], qs); break;
                case "h":
                    auto quarter = Angle(Rational(1) / Rational(4));
                    rotate("ry", quarter.negated(), qs[1]);
                    lower("cz", "", [], qs);
                    rotate("ry", quarter, qs[1]);
                    break;
                case "p", "u1": cp(args[0], qs[0], qs[1]); break;
                case "s": cp(Angle(Rational(1) / Rational(2)), qs[0], qs[1]); break;
                case "sdg": cp(Angle(Rational(-1) / Rational(2)), qs[0], qs[1]); break;
                case "t": cp(Angle(Rational(1) / Rational(4)), qs[0], qs[1]); break;
                case "tdg": cp(Angle(Rational(-1) / Rational(4)), qs[0], qs[1]); break;
                case "sx", "sxdg":
                    emit("h", qs[1]);
                    cp(Angle(Rational(name == "sx" ? 1 : -1) / Rational(2)), qs[0], qs[1]);
                    emit("h", qs[1]);
                    break;
                case "rx", "ry", "rz": controlledRotation(name, args[0], qs[0], qs[1]); break;
                case "U", "u2", "u3":
                    auto theta = name == "u2" ? Angle(Rational(1) / Rational(2)) : args[0];
                    if (name == "U") p(theta.half(), qs[0]);
                    controlledU(theta, args[$-2], args[$-1], qs[0], qs[1]);
                    break;
                case "cx", "CX": ccx(qs[0], qs[1], qs[2]); break;
                case "cy":
                    emit("sdg", qs[2]);
                    ccx(qs[0], qs[1], qs[2]);
                    emit("s", qs[2]);
                    break;
                case "cz":
                    emit("h", qs[2]);
                    ccx(qs[0], qs[1], qs[2]);
                    emit("h", qs[2]);
                    break;
                case "swap":
                    emit("cx", qs[2], qs[1]);
                    ccx(qs[0], qs[1], qs[2]);
                    emit("cx", qs[2], qs[1]);
                    break;
                case "dcx":
                    ccx(qs[0], qs[1], qs[2]);
                    ccx(qs[0], qs[2], qs[1]);
                    break;
                case "rzz", "rxx", "ryy":
                    if (name == "rxx") { emit("h", qs[1]); emit("h", qs[2]); }
                    if (name == "ryy") {
                        emit("sdg", qs[1]); emit("sdg", qs[2]);
                        emit("h", qs[1]); emit("h", qs[2]);
                    }
                    emit("cx", qs[1], qs[2]);
                    controlledRotation("rz", args[0], qs[0], qs[2]);
                    emit("cx", qs[1], qs[2]);
                    if (name == "rxx") { emit("h", qs[1]); emit("h", qs[2]); }
                    if (name == "ryy") {
                        emit("h", qs[1]); emit("h", qs[2]);
                        emit("s", qs[1]); emit("s", qs[2]);
                    }
                    break;
                default: throw new SynthesisError(span, format!"controlled %s is not supported"(name));
            }
            if (modifier == "negctrl") x(qs[0]);
            return;
        }

        switch (name) {
            case "gphase": phase(args[0]); break;
            case "id": break;
            case "h", "s", "sdg", "t", "tdg": emit(name, qs[0]); break;
            case "x": x(qs[0]); break;
            case "z": emit("s", qs[0]); emit("s", qs[0]); break;
            case "y": emit("sdg", qs[0]); x(qs[0]); emit("s", qs[0]); break;
            case "sx": emit("h", qs[0]); emit("s", qs[0]); emit("h", qs[0]); break;
            case "p", "u1": p(args[0], qs[0]); break;
            case "rx", "ry", "rz": rotate(name, args[0], qs[0]); break;
            case "U", "u3", "u2":
                auto theta = name == "u2" ? Angle(Rational(1) / Rational(2)) : args[0];
                theta = recognizeEighth(theta);
                auto phi = recognizeEighth(args[$-2]);
                auto lambda = recognizeEighth(args[$-1]);
                // Joint lattice synthesis is useful when several independent
                // rotations would require approximation. Keep the exact fast
                // path and the axial construction outside the joint range.
                if (approximation !is null && approximation.jointAvailable &&
                    !exactPhase(theta) + !exactPhase(phi) + !exactPhase(lambda) >= 2) {
                    auto inputs = [Input.fromAngle(theta), Input.fromAngle(phi), Input.fromAngle(lambda)];
                    string word;
                    if (approximation.synthesize(inputs, word)) {
                        alignedWord(word, qs[0], inputs);
                        phase(phi.add(lambda).half());
                        if (name == "U") phase(theta.half());
                        break;
                    }
                }
                p(lambda, qs[0]);
                rotate("ry", theta, qs[0]);
                p(phi, qs[0]);
                if (name == "U") phase(theta.half());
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
            case "cp", "cu1": cp(args[0], qs[0], qs[1]); break;
            case "ch": lower("h", "ctrl", [], qs); break;
            case "crx", "cry", "crz": controlledRotation(name[1 .. $], args[0], qs[0], qs[1]); break;
            case "cu", "cu3":
                if (name == "cu") p(args[3], qs[0]);
                controlledU(args[0], args[1], args[2], qs[0], qs[1]);
                break;
            case "cswap": lower("swap", "ctrl", [], qs); break;
            case "ryy":
                emit("sdg", qs[0]); emit("sdg", qs[1]);
                lower("rxx", "", args, qs);
                emit("s", qs[0]); emit("s", qs[1]);
                break;
            case "rzz", "rxx":
                if (name == "rxx") { emit("h", qs[0]); emit("h", qs[1]); }
                emit("cx", qs[0], qs[1]);
                rotate("rz", args[0], qs[1]);
                emit("cx", qs[0], qs[1]);
                if (name == "rxx") { emit("h", qs[0]); emit("h", qs[1]); }
                break;
            case "ccx": ccx(qs[0], qs[1], qs[2]); break;
            default: throw new SynthesisError(span, format!"unsupported gate '%s'"(name));
        }
    }
}
