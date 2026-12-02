module frontend;

import exact : ArithmeticLimit, Rational;
import gates : Primitive, Signature, Synthesis, SynthesisError, Wire, signature;
import syntax;
import singlewire : AnalysisUnavailable, State, apply, outcomes;
import std.algorithm : canFind, max, min;
import std.array : appender, join, replace;
import std.bigint : BigInt;
import std.conv : to;
import std.format : format;
import std.json : JSONValue;
import std.math : PI, abs, isFinite, round;

struct Bound {
    ulong lower, upper;
    bool unknownUpper;

    JSONValue json() const {
        return JSONValue(["lower": JSONValue(lower),
                          "upper": unknownUpper ? JSONValue(null) : JSONValue(upper)]);
    }
}

struct Result {
    string qasm;
    size_t width, clbits;
    bool dynamic;
    Bound[string] counts;
    JSONValue[string] expectations, expectedDepths;
    Bound[string] depthBounds;

    JSONValue json(bool withCosts, bool withDump) {
        JSONValue[string] result;
        if (withCosts) {
            result["analysis"] = JSONValue(dynamic ? "dynamic" : "static");
            result["bounds"] = JSONValue("conservative");
            result["width"] = JSONValue(width);
            result["clbits"] = JSONValue(clbits);
            JSONValue[string] depths;
            foreach (metric; ["depth", "t-depth", "2q-depth"]) {
                auto interval = metric in depthBounds;
                const fixed = interval !is null && !interval.unknownUpper && interval.lower == interval.upper;
                result[metric] = fixed ? JSONValue(interval.lower) : JSONValue(null);
                if (interval !is null) depths[metric] = interval.json();
            }
            if (depths.length) result["depth-bounds"] = JSONValue(depths);
            if (expectations.length) result["expected-counts"] = JSONValue(expectations);
            if (expectedDepths.length) result["expected-depths"] = JSONValue(expectedDepths);
            foreach (metric; metrics) result[metric] = counts.get(metric, Bound.init).json();
            JSONValue[string] gateCounts;
            foreach (key, bound; counts)
                if (key.length > 5 && key[0 .. 5] == "gate:") gateCounts[key[5 .. $]] = bound.json();
            result["gate-counts"] = JSONValue(gateCounts);
        }
        if (withDump) result["qasm3"] = JSONValue(qasm);
        return JSONValue(result);
    }

    static immutable metrics = ["gate-count", "t-count", "cx-count", "2q-count", "measurements", "resets"];
}

private struct Number {
    Rational value;
    bool inPi;
    bool fractional; // Decimal division, even when its current value is integral.
    bool unsignedInt;
    size_t integerWidth;
}

private class Binding {
    Type type;
    size_t size = 1, first, valueWidth;
    bool array, immutableValue;
    Number* value;
}

private class Shot {
    Rational probability = void;
    State state;
    Number*[Binding] values;
    ulong[string] counts;

    this() { probability = Rational(1); }

    Shot fork() {
        auto result = new Shot();
        result.probability = probability;
        result.state = state;
        result.values = values.dup;
        result.counts = counts.dup;
        return result;
    }
}

private struct TraceGate {
    Primitive[] primitives;
    Bound[string] counts;
}

private struct Edit {
    Span span;
    string text;
}

Result analyze(Program program, bool cliffordT) {
    auto analysis = new Frontend(program, cliffordT);
    return analysis.run();
}

private class Frontend {
    Program program;
    bool cliffordT, stdgates, addedGates;
    size_t emitted;
    Binding[string][] scopes;
    Edit[] edits;
    Result result;
    Binding[Expr] reads;
    Binding[Statement] destinations;
    TraceGate[Statement] traceGates;
    size_t forks;

    this(Program program, bool cliffordT) {
        this.program = program;
        this.cliffordT = cliffordT;
        scopes.length = 1;
    }

    Result run() {
        block(program.statements, result.counts);
        if (result.width == 1) analyzeSingleWire();
        auto buffer = appender!string;
        if (!program.headerEnd) buffer.put("OPENQASM 3.0;\n");
        size_t cursor;
        if (addedGates && !stdgates) {
            cursor = program.headerEnd;
            buffer.put(program.source[0 .. cursor]);
            buffer.put("\ninclude \"stdgates.inc\";\n");
        }
        foreach (edit; edits) {
            buffer.put(program.source[cursor .. edit.span.begin]);
            buffer.put(edit.text);
            cursor = edit.span.end;
        }
        buffer.put(program.source[cursor .. $]);
        result.qasm = buffer.data;
        return result;
    }

    Binding lookup(string name) {
        foreach_reverse (ref scope_; scopes)
            if (auto p = name in scope_) return *p;
        return null;
    }

    Binding requireBinding(Reference ref_) {
        auto binding = lookup(ref_.name);
        if (binding is null) throw new Diagnostic(ref_.span, format!"undeclared identifier '%s'"(ref_.name));
        return binding;
    }

    void checkExpr(Expr expression, Binding[]* runtime = null) {
        if (expression is null) return;
        if (expression.kind == ExprKind.name) {
            auto binding = lookup(expression.text);
            if (binding is null) {
                if (expression.text == "pi" || expression.text == "π" ||
                    expression.text == "tau" || expression.text == "τ" || expression.text == "euler") return;
                throw new Diagnostic(expression.span, format!"undeclared identifier '%s'"(expression.text));
            }
            reads[expression] = binding;
            if (binding.type == Type.qubit)
                throw new Diagnostic(expression.span, "a quantum wire cannot be read as a classical expression");
            if (runtime !is null && binding.value is null && !canFind(*runtime, binding)) *runtime ~= binding;
        }
        if (expression.kind == ExprKind.cast_ && expression.castType == Type.qubit)
            throw new Diagnostic(expression.span, "invalid classical cast to qubit");
        checkExpr(expression.left, runtime);
        checkExpr(expression.right, runtime);
        checkExpr(expression.castWidth, runtime);
    }

    Number* known(Expr e, Shot shot = null) {
        if (e is null) return null;
        final switch (e.kind) {
            case ExprKind.integer:
                auto digits = e.text.replace("_", "");
                if (digits.length > 256) throw new Diagnostic(e.span, "constant integer exceeds 256 digits");
                return new Number(Rational(BigInt(digits), BigInt(1)));
            case ExprKind.boolean:
                return new Number(Rational(e.text == "true" ? 1 : 0));
            case ExprKind.decimal:
                // Recognize the same serialized pi/4 values as the Python baseline.
                // Other decimal angles reach the approximate-synthesis diagnostic.
                double value;
                try { value = to!double(e.text.replace("_", "")); }
                catch (Exception) { throw new Diagnostic(e.span, "invalid numeric literal"); }
                double step = cast(double) PI / 4;
                double scaled = value / step;
                if (!isFinite(scaled) || abs(scaled) > 1_000_000) return null;
                auto k = cast(long) round(scaled);
                if (value == 0) return new Number(Rational(0), false, true);
                if (value != k * step) return null;
                return new Number(Rational(k) / Rational(4), true, true);
            case ExprKind.name:
                auto binding = shot is null ? lookup(e.text) : reads.get(e, null);
                if (binding !is null)
                    return shot is null || binding.immutableValue ? binding.value : shot.values.get(binding, null);
                if (e.text == "pi" || e.text == "π") return new Number(Rational(1), true, true);
                if (e.text == "tau" || e.text == "τ") return new Number(Rational(2), true, true);
                return null;
            case ExprKind.index:
                return null;
            case ExprKind.unary:
                auto a = known(e.left, shot);
                if (a is null) return null;
                switch (e.text) {
                    case "-":
                        if (a.unsignedInt || (a.integerWidth &&
                                a.value.numerator == -(BigInt(1) << (a.integerWidth - 1)))) return null;
                        return new Number(-a.value, a.inPi, a.fractional, false, a.integerWidth);
                    case "!": return new Number(Rational(a.value.isZero() ? 1 : 0));
                    default: return null;
                }
            case ExprKind.cast_:
                auto a = known(e.left, shot);
                if (a is null || e.castWidth !is null) return null;
                switch (e.castType) {
                    case Type.bit, Type.bool_:
                        return new Number(Rational(a.value.isZero() ? 0 : 1));
                    case Type.int_, Type.uint_:
                        if (a.inPi) return null;
                        if (e.castType == Type.uint_ && a.value.numerator < 0) return null;
                        return new Number(Rational(a.value.numerator / a.value.denominator, BigInt(1)),
                                          false, false, e.castType == Type.uint_, shot is null ? 0 : 64);
                    case Type.float_, Type.angle:
                        return new Number(a.value, a.inPi, true);
                    default: return null;
                }
            case ExprKind.binary:
                auto a = known(e.left, shot);
                if (a is null) return null;
                if (e.text == "&&" && a.value.isZero()) return new Number(Rational(0));
                if (e.text == "||" && !a.value.isZero()) return new Number(Rational(1));
                auto b = known(e.right, shot);
                if (b is null) return null;
                auto sameUnit = a.inPi == b.inPi || a.value.isZero() || b.value.isZero();
                auto pi = (a.inPi && !a.value.isZero()) || (b.inPi && !b.value.isZero());
                auto fractional = a.fractional || b.fractional;
                if (a.unsignedInt != b.unsignedInt &&
                        (a.value.numerator < 0 || b.value.numerator < 0)) return null;
                const sized = a.integerWidth || b.integerWidth;
                bool test;
                switch (e.text) {
                    case "+": return sameUnit && (!sized || fractional) ? new Number(a.value + b.value, pi, fractional) : null;
                    case "-": return sameUnit && (!sized || fractional) ? new Number(a.value - b.value, pi, fractional) : null;
                    case "*": return (a.inPi && b.inPi) || (sized && !fractional) ? null :
                                      new Number(a.value * b.value, pi, fractional);
                    case "/":
                        if (b.value.isZero()) throw new Diagnostic(e.span, "division by zero");
                        if (b.inPi || (sized && !fractional)) return null;
                        if (!fractional)
                            return new Number(Rational(a.value.numerator / b.value.numerator, BigInt(1)));
                        return new Number(a.value / b.value, pi, true);
                    case "==": if (!sameUnit) return null; test = a.value == b.value; break;
                    case "!=": if (!sameUnit) return null; test = a.value != b.value; break;
                    case "<": if (!sameUnit) return null; test = a.value < b.value; break;
                    case "<=": if (!sameUnit) return null; test = a.value <= b.value; break;
                    case ">": if (!sameUnit) return null; test = a.value > b.value; break;
                    case ">=": if (!sameUnit) return null; test = a.value >= b.value; break;
                    case "&&", "||": test = !b.value.isZero(); break;
                    default: return null;
                }
                return new Number(Rational(test ? 1 : 0));
        }
        assert(0);
    }

    long integer(Expr expression, string message) {
        auto value = known(expression);
        if (value is null || value.inPi || value.fractional || !value.value.isInteger() ||
            value.value.numerator < long.min || value.value.numerator > long.max)
            throw new SynthesisError(expression.span, message);
        return value.value.numerator.toLong();
    }

    size_t index(Reference operand, Binding binding) {
        if (!binding.array)
            throw new Diagnostic(operand.span, format!"'%s' is not an indexed register"(operand.name));
        auto value = integer(operand.index, "register index must resolve to an integer");
        if (value < 0) value += binding.size;
        if (value < 0 || cast(ulong) value >= binding.size)
            throw new Diagnostic(operand.span, "register index out of range");
        return cast(size_t) value;
    }

    size_t operandSize(Reference operand, Type type) {
        auto binding = requireBinding(operand);
        if (binding.type != type) throw new Diagnostic(operand.span, "operand has the wrong register type");
        checkExpr(operand.index);
        if (operand.index !is null) {
            if (known(operand.index) !is null) index(operand, binding);
            else if (!binding.array) throw new Diagnostic(operand.span, "scalar operand cannot be indexed");
            return 1;
        }
        return binding.size;
    }

    Wire wireAt(Reference operand, size_t element) {
        auto binding = requireBinding(operand);
        auto i = operand.index is null ? (binding.size == 1 ? 0 : element) : index(operand, binding);
        auto text = binding.array ? format!"%s[%s]"(operand.name, i) : operand.name;
        return Wire(binding.first + i, text);
    }

    void checkMeasurement(Reference operand, Reference target, bool hasTarget) {
        auto size = operandSize(operand, Type.qubit);
        if (hasTarget && (requireBinding(target).immutableValue || operandSize(target, Type.bit) != size))
            throw new Diagnostic(target.span, "measurement needs a writable bit target of the same width");
    }

    void block(Statement[] statements, ref Bound[string] counts) {
        foreach (stmt; statements) {
            final switch (stmt.op) {
                case Op.include:
                    if (scopes.length != 1 || stmt.name != "\"stdgates.inc\"" || stdgates)
                        throw new Diagnostic(stmt.span, "expected a single global stdgates.inc include");
                    stdgates = true;
                    break;
                case Op.declare: declare(stmt, counts); break;
                case Op.assign:
                    auto target = requireBinding(stmt.target);
                    destinations[stmt] = target;
                    if (target.type == Type.qubit || target.immutableValue)
                        throw new Diagnostic(stmt.span, "assignment requires a mutable classical variable");
                    checkExpr(stmt.target.index);
                    checkExpr(stmt.value);
                    if (stmt.target.index !is null && known(stmt.target.index) !is null) index(stmt.target, target);
                    result.dynamic = true;
                    break;
                case Op.measure:
                    checkMeasurement(stmt.wires[0], stmt.target, stmt.target.name.length != 0);
                    if (stmt.target.name.length) destinations[stmt] = requireBinding(stmt.target);
                    add(counts, "measurements", operandSize(stmt.wires[0], Type.qubit));
                    break;
                case Op.reset, Op.barrier:
                    foreach (operand; stmt.wires) {
                        auto size = operandSize(operand, Type.qubit);
                        if (stmt.op == Op.reset) add(counts, "resets", size);
                    }
                    break;
                case Op.gate: gate(stmt, counts); break;
                case Op.if_:
                    result.dynamic = true;
                    checkExpr(stmt.value);
                    Bound[string] yes, no;
                    nested(stmt.body, yes);
                    nested(stmt.alternative, no);
                    auto guard = known(stmt.value);
                    append(counts, guard is null ? join(yes, no) : (guard.value.isZero() ? no : yes));
                    break;
                case Op.block:
                    nested(stmt.body, counts);
                    break;
            }
        }
    }

    void nested(Statement[] body, ref Bound[string] counts) {
        scopes.length += 1;
        scope(exit) scopes.length -= 1;
        block(body, counts);
    }

    void declare(Statement stmt, ref Bound[string] counts) {
        if (stmt.name in scopes[$-1] || ((stdgates || cliffordT) && recognizedGate(stmt.name)))
            throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
        auto binding = new Binding;
        binding.type = stmt.type;
        binding.array = stmt.size !is null && (stmt.type == Type.qubit || stmt.type == Type.bit);
        binding.immutableValue = stmt.constant;
        if (stmt.size !is null) {
            checkExpr(stmt.size);
            auto size = integer(stmt.size, "size must be a positive constant integer");
            if (size <= 0 || size > int.max) throw new Diagnostic(stmt.size.span, "size is out of range");
            if (binding.array) binding.size = cast(size_t) size;
            else binding.valueWidth = cast(size_t) size;
            if (stmt.type == Type.bool_) throw new Diagnostic(stmt.size.span, "bool does not have a width");
        }
        if (stmt.type == Type.qubit) {
            if (scopes.length != 1 || stmt.constant || stmt.value !is null || stmt.wires.length)
                throw new Diagnostic(stmt.span, "qubits require uninitialized global declarations");
            binding.first = result.width;
            result.width += binding.size;
        } else {
            if (stmt.type == Type.bit) result.clbits += binding.size;
            checkExpr(stmt.value);
            if (stmt.constant) {
                if (stmt.value is null) throw new Diagnostic(stmt.span, "const declaration requires an initializer");
                binding.value = known(stmt.value);
                // A numeric constant that cannot be represented here can still
                // be carried through the preserved classical source.
                if (binding.value !is null && (stmt.type == Type.float_ || stmt.type == Type.angle)) {
                    // A fixed-width angle or float may round the initializer.
                    if (binding.valueWidth && !(stmt.type == Type.float_ && binding.valueWidth == 64))
                        binding.value = null;
                    else binding.value = new Number(binding.value.value, binding.value.inPi, true);
                }
                if (stmt.type == Type.int_ || stmt.type == Type.uint_) {
                    if (binding.value !is null && (binding.value.inPi || binding.value.fractional))
                        throw new Diagnostic(stmt.span, "integer constant requires an integer initializer");
                    if (binding.value !is null && stmt.type == Type.uint_ && binding.value.value.numerator < 0)
                        throw new Diagnostic(stmt.span, "unsigned constant cannot be negative");
                    if (binding.value !is null && binding.valueWidth && binding.valueWidth <= 4096) {
                        auto limit = BigInt(1) << (binding.valueWidth - (stmt.type == Type.int_));
                        auto number = binding.value.value.numerator;
                        auto minimum = stmt.type == Type.int_ ? -limit : BigInt(0);
                        if (number < minimum || number >= limit)
                            throw new Diagnostic(stmt.span, "constant is outside its declared integer width");
                    }
                } else if (binding.value !is null && stmt.type == Type.bool_) {
                    binding.value = new Number(Rational(!binding.value.value.isZero()));
                } else if (binding.value !is null && stmt.type == Type.bit) {
                    if (binding.array || binding.value.inPi || !binding.value.value.isInteger() ||
                        binding.value.value.numerator < 0 || binding.value.value.numerator > 1)
                        throw new Diagnostic(stmt.span, "unsupported const bit initializer");
                }
            }
        }
        scopes[$-1][stmt.name] = binding;
        destinations[stmt] = binding;
        if (stmt.wires.length) {
            checkMeasurement(stmt.wires[0], Reference(stmt.span, stmt.name), true);
            add(counts, "measurements", operandSize(stmt.wires[0], Type.qubit));
        }
    }

    bool recognizedGate(string name) {
        Signature spec;
        return signature(name, spec);
    }

    void gate(Statement stmt, ref Bound[string] counts) {
        Signature spec;
        if (!signature(stmt.name, spec) || lookup(stmt.name) !is null ||
            (!stdgates && stmt.name != "U" && stmt.name != "gphase"))
            throw new Diagnostic(stmt.span, format!"unsupported or undefined gate '%s'"(stmt.name));
        const controlled = stmt.modifier == "ctrl" || stmt.modifier == "negctrl";
        if (stmt.modifier.length && !controlled)
            throw new Diagnostic(stmt.span, "only one ctrl or negctrl modifier is supported");
        if (stmt.wires.length != spec.wires + controlled || stmt.arguments.length != spec.arguments)
            throw new Diagnostic(stmt.span, "incorrect gate operand or parameter count");

        size_t copies = 1;
        size_t[] sizes;
        Binding[] runtime;
        string selector;
        foreach (operand; stmt.wires) {
            auto length = operandSize(operand, Type.qubit);
            copies = max(copies, length);
            sizes ~= length;
            checkExpr(operand.index, &runtime);
        }
        foreach (length; sizes)
            if (length != 1 && length != copies) throw new Diagnostic(stmt.span, "gate broadcast widths do not match");
        const runtimeWires = runtime.length != 0;
        foreach (arg; stmt.arguments) checkExpr(arg, &runtime);

        if (!stmt.wires.length && stmt.name == "gphase") return;

        Bound[string] loweredCounts;
        Primitive[] trace;
        string replacement;
        try {
            if (!runtime.length) {
                replacement = lower(stmt, copies, loweredCounts, &trace);
                if (copies == 1 && result.width == 1) {
                    if (cliffordT) traceGates[stmt] = TraceGate(trace, loweredCounts);
                    else {
                        Bound[string] logical;
                        addGate(logical, stmt.name, stmt.wires.length, 1);
                        if (auto t = "t-count" in loweredCounts) logical["t-count"] = *t;
                        traceGates[stmt] = TraceGate(trace, logical);
                    }
                }
            } else {
                if (runtime.length != 1 || runtime[0].array ||
                    (runtime[0].type != Type.bit && runtime[0].type != Type.bool_))
                    throw new SynthesisError(stmt.span, "rotation parameters and qubit indices must be constant or depend on one scalar bit");
                auto bit = runtime[0];
                foreach (ref scope_; scopes)
                    foreach (name, binding; scope_) if (binding is bit) selector = name;
                scope(exit) bit.value = null;
                Bound[string] yes, no;
                bit.value = new Number(Rational(1));
                auto on = lower(stmt, copies, yes);
                bit.value = new Number(Rational(0));
                auto off = lower(stmt, copies, no);
                replacement = format!"if (%s) {\n%s} else {\n%s}\n"(selector, on, off);
                loweredCounts = join(yes, no);
                result.dynamic = true;
            }
        } catch (SynthesisError exc) {
            if (cliffordT || (runtimeWires && stmt.wires.length > 1)) throw exc;
            // Known addresses must still be checked when the gate angle is unknown.
            if (!runtimeWires) validateBroadcast(stmt, copies);
            loweredCounts["t-count"] = Bound(0, 0, true);
        }

        if (cliffordT) {
            if (stmt.needsBraces) replacement = "{\n" ~ replacement ~ "}";
            // Indent generated lines relative to the beginning of the source line.
            auto start = stmt.span.begin - (stmt.span.column - 1);
            size_t indent;
            while (start + indent < stmt.span.begin &&
                   (program.source[start + indent] == ' ' || program.source[start + indent] == '\t')) ++indent;
            if (replacement.length && replacement[$-1] == '\n') replacement = replacement[0 .. $-1];
            auto prefix = program.source[start .. start + indent];
            if (prefix.length) replacement = replacement.replace("\n", "\n" ~ prefix);
            edits ~= Edit(stmt.span, replacement);
            append(counts, loweredCounts);
        } else {
            addGate(counts, stmt.name, stmt.wires.length, copies);
            if (auto cost = "t-count" in loweredCounts)
                append(counts, ["t-count": *cost]);
        }
    }

    void validateBroadcast(Statement stmt, size_t copies) {
        Wire[] first;
        bool[] moves;
        foreach (operand; stmt.wires) {
            first ~= wireAt(operand, 0);
            moves ~= operand.index is null && requireBinding(operand).size > 1;
        }
        foreach (i, wire; first) {
            foreach (j, other; first[0 .. i]) {
                bool overlap = wire.id == other.id;
                if (moves[i] && !moves[j])
                    overlap = other.id >= wire.id && other.id - wire.id < copies;
                else if (!moves[i] && moves[j])
                    overlap = wire.id >= other.id && wire.id - other.id < copies;
                if (overlap) throw new Diagnostic(stmt.span, "overlapping gate operands");
            }
        }
    }

    string lower(Statement stmt, size_t copies, ref Bound[string] counts, Primitive[]* trace = null) {
        validateBroadcast(stmt, copies);

        Rational[] angles;
        foreach (arg; stmt.arguments) {
            auto value = known(arg);
            if (value is null || (!value.inPi && !value.value.isZero()))
                throw new SynthesisError(arg.span, "angle requires approximate synthesis or a supported constant expression");
            angles ~= value.value;
        }
        auto replacement = appender!string;
        foreach (i; 0 .. (cliffordT ? copies : 1)) {
            Wire[] wires;
            foreach (operand; stmt.wires) wires ~= wireAt(operand, i);
            auto synthesis = Synthesis([], stmt.span);
            synthesis.lower(stmt.name, stmt.modifier, angles, wires);
            if (trace !is null && copies == 1 && result.width == 1) *trace = synthesis.operations;
            if (!synthesis.operations.length) return "";
            if (!cliffordT) {
                foreach (primitive; synthesis.operations)
                    if (primitive.name == "t" || primitive.name == "tdg") add(counts, "t-count", copies);
                return "";
            }
            foreach (primitive; synthesis.operations) {
                if (++emitted > 1_000_000)
                    throw new SynthesisError(stmt.span, "compiled output exceeds one million operations");
                if (primitive.name == "gphase") {
                    replacement.put(format!"gphase(%s);\n"(primitive.phase));
                } else {
                    string[] names;
                    foreach (wire; primitive.wires) names ~= wire.text;
                    replacement.put(format!"%s %s;\n"(primitive.name, names.join(", ")));
                    if (primitive.name == "t" || primitive.name == "tdg") add(counts, "t-count", 1);
                    addGate(counts, primitive.name, primitive.wires.length, 1);
                    addedGates = true;
                }
            }
        }
        return replacement.data;
    }

    static JSONValue fraction(Rational value) {
        return JSONValue(["numerator": JSONValue(value.numerator.toLong()),
                          "denominator": JSONValue(value.denominator.toLong())]);
    }

    void analyzeSingleWire() {
        auto total = Bound.init;
        foreach (name; ["gate-count", "measurements", "resets"]) {
            auto bound = result.counts.get(name, Bound.init);
            total.lower += bound.lower;
            total.upper += bound.upper;
            total.unknownUpper |= bound.unknownUpper;
        }
        result.depthBounds = ["depth": total, "t-depth": result.counts.get("t-count", Bound.init),
                              "2q-depth": Bound.init];
        if (!result.dynamic) return;
        Shot[] paths;
        try {
            paths = execute(program.statements, [new Shot()]);
        } catch (ArithmeticLimit) {
            return;
        } catch (AnalysisUnavailable) {
            return;
        } catch (Diagnostic) {
            return;
        }
        Rational[string] sums;
        foreach (shot; paths) {
            foreach (name, amount; shot.counts) {
                auto prev = sums.get(name, Rational(0));
                sums[name] = prev + shot.probability * Rational(cast(long) amount);
            }
        }
        auto expected = ["status": JSONValue("exact"), "initial-state": JSONValue("zero")];
        foreach (metric; Result.metrics) expected[metric] = fraction(sums.get(metric, Rational(0)));
        JSONValue[string] gates;
        foreach (name, bound; result.counts) {
            if (name.length > 5 && name[0 .. 5] == "gate:")
                gates[name[5 .. $]] = fraction(sums.get(name, Rational(0)));
        }
        expected["gate-counts"] = JSONValue(gates);
        result.expectations = expected;
        auto depth = sums.get("gate-count", Rational(0)) +
                     sums.get("measurements", Rational(0)) + sums.get("resets", Rational(0));
        if (total.lower != total.upper) result.expectedDepths["depth"] = fraction(depth);
        auto cost = result.depthBounds["t-depth"];
        if (cost.lower != cost.upper) result.expectedDepths["t-depth"] = expected["t-count"];
        if (result.expectedDepths.length) result.expectedDepths["initial-state"] = JSONValue("zero");
    }

    Shot[] execute(Statement[] statements, Shot[] paths) {
        foreach (stmt; statements) {
            Shot[] next;
            foreach (shot; paths) {
                final switch (stmt.op) {
                    case Op.include, Op.barrier: break;
                    case Op.declare:
                        if (stmt.type == Type.qubit || stmt.constant) break;
                        if (stmt.wires.length) {
                            next ~= readout(stmt, shot);
                            continue;
                        }
                        if (stmt.value !is null) store(stmt, shot);
                        else shot.values.remove(destinations[stmt]);
                        break;
                    case Op.measure:
                        next ~= readout(stmt, shot);
                        continue;
                    case Op.reset:
                        checkSingleWire(stmt.wires[0], shot);
                        shot.state = State.zero;
                        ++shot.counts["resets"];
                        break;
                    case Op.assign:
                        if (stmt.target.index !is null || stmt.name != "=") throw new AnalysisUnavailable();
                        store(stmt, shot);
                        break;
                    case Op.gate:
                        if (stmt.name == "gphase" && !stmt.wires.length) break;
                        auto gate = stmt in traceGates;
                        if (gate is null) throw new AnalysisUnavailable();
                        foreach (op; gate.primitives)
                            if (op.name != "gphase") shot.state = apply(shot.state, op.name);
                        foreach (name, count; gate.counts) shot.counts[name] += count.lower;
                        break;
                    case Op.if_:
                        auto test = known(stmt.value, shot);
                        if (test is null) throw new AnalysisUnavailable();
                        next ~= execute(test.value.isZero() ? stmt.alternative : stmt.body, [shot]);
                        continue;
                    case Op.block:
                        next ~= execute(stmt.body, [shot]);
                        continue;
                }
                next ~= shot;
            }
            paths = next;
        }
        return paths;
    }

    static Number* stored(Binding destination, Number* value) {
        if (value is null || destination.array || value.inPi || !value.value.isInteger())
            throw new AnalysisUnavailable();
        auto raw = value.value.numerator;
        switch (destination.type) {
            case Type.bool_: return new Number(Rational(raw != 0));
            case Type.bit:
                if (raw == 0 || raw == 1) return value;
                break;
            case Type.int_, Type.uint_:
                if (value.fractional) break;
                auto width = destination.valueWidth ? destination.valueWidth : 64;
                if (width > 64) break;
                const signed = destination.type == Type.int_;
                auto upper = BigInt(1) << (width - signed);
                if (raw >= (signed ? -upper : BigInt(0)) && raw < upper)
                    return new Number(value.value, false, false, !signed, width);
                break;
            default: break;
        }
        throw new AnalysisUnavailable();
    }

    void store(Statement stmt, Shot shot) {
        auto target = destinations[stmt];
        shot.values[target] = stored(target, known(stmt.value, shot));
    }

    void checkSingleWire(Reference operand, Shot shot) {
        if (operand.index is null) return;
        auto value = known(operand.index, shot);
        if (value is null || value.inPi || value.fractional || !value.value.isInteger() ||
                (value.value.numerator != 0 && value.value.numerator != -1))
            throw new AnalysisUnavailable();
    }

    Shot[] readout(Statement stmt, Shot shot) {
        checkSingleWire(stmt.wires[0], shot);
        auto target = destinations.get(stmt, null);
        if (target !is null && (target.array || stmt.target.index !is null))
            throw new AnalysisUnavailable();
        auto bits = outcomes(shot.state);
        if (bits.length > 1 && ++forks > 24) throw new AnalysisUnavailable();
        ++shot.counts["measurements"];
        shot.probability = shot.probability / Rational(cast(long) bits.length);
        auto alternate = bits.length > 1 ? shot.fork() : null;
        Shot[] result;
        foreach (i, value; bits) {
            auto path = i == 0 ? shot : alternate;
            path.state = value ? State.one : State.zero;
            if (target !is null) path.values[target] = new Number(Rational(value));
            result ~= path;
        }
        return result;
    }

}

private void add(ref Bound[string] counts, string name, ulong value) {
    auto old = counts.get(name, Bound.init);
    counts[name] = Bound(old.lower + value, old.upper + value, old.unknownUpper);
}

private void addGate(ref Bound[string] counts, string name, size_t arity, ulong copies) {
    add(counts, "gate-count", copies);
    add(counts, "gate:" ~ name, copies);
    if (arity == 2) add(counts, "2q-count", copies);
    if (name == "cx" || name == "CX") add(counts, "cx-count", copies);
}

private void append(ref Bound[string] dest, Bound[string] source) {
    foreach (name, addition; source) {
        auto old = dest.get(name, Bound.init);
        dest[name] = Bound(old.lower + addition.lower, old.upper + addition.upper,
                           old.unknownUpper || addition.unknownUpper);
    }
}

private Bound[string] join(Bound[string] yes, Bound[string] no) {
    Bound[string] result;
    foreach (name, a; yes) {
        auto b = no.get(name, Bound.init);
        result[name] = Bound(min(a.lower, b.lower), max(a.upper, b.upper), a.unknownUpper || b.unknownUpper);
    }
    foreach (name, b; no)
        if (name !in yes) result[name] = Bound(0, b.upper, b.unknownUpper);
    return result;
}
