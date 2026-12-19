module inlining;

import syntax;
import scratch : Boundaries, ScratchPool;
import conjunction : AndStep, ControlPair, reduceControls;
import array_views : ArrayAxis, ArraySection, IndexSpan;
import classical : integerLiteral, integerPower;
import exact : Rational;
import gates : Angle, Signature, canonicalName, signature;
import unitary : eulerGate, fitsUnitary, piLiteral, poweredMatrixGate;
import std.algorithm : canFind, max, min, reverse, sort;
import std.array : appender, join;
import std.bigint : BigInt;
import std.format : format;

private bool scalarIndex(Expr index) {
    return index !is null && ![ExprKind.range, ExprKind.set, ExprKind.subscripts].canFind(index.kind);
}

private bool needsExpansion(Statement[] statements, bool legacyU, bool[string] externResults, bool phasePairs) {
    bool callsExtern(Expr expression) {
        if (expression is null) return false;
        if (expression.kind == ExprKind.call && expression.text in externResults) return true;
        if (callsExtern(expression.left) || callsExtern(expression.right)) return true;
        return expression.arguments.canFind!(argument => callsExtern(argument));
    }
    foreach (stmt; statements) {
        if (stmt.op == Op.alias_) {
            foreach (operand; stmt.wires) {
                auto index = operand.index;
                if (scalarIndex(index) && index.kind != ExprKind.integer ||
                    index !is null && (index.kind == ExprKind.set || index.kind == ExprKind.range) &&
                    index.arguments.canFind!(item => item !is null && item.kind != ExprKind.integer)) return true;
            }
        }
        if (phasePairs && stmt.op == Op.gate &&
            (stmt.modifier.length || ["cp", "cu1", "cphase"].canFind(stmt.name))) return true;
        if (stmt.op == Op.subroutine || stmt.op == Op.gateDef || stmt.modifiers.length ||
            stmt.modifier.length && stmt.wires.length > 2 ||
            (legacyU && stmt.op == Op.gate && stmt.name == "U") ||
            (externResults.length && stmt.op == Op.gate && stmt.arguments.canFind!(arg => callsExtern(arg))) ||
            needsExpansion(stmt.body, legacyU, externResults, phasePairs) ||
            needsExpansion(stmt.alternative, legacyU, externResults, phasePairs))
            return true;
        foreach (arm; stmt.cases) if (needsExpansion(arm.body, legacyU, externResults, phasePairs)) return true;
    }
    return false;
}

// The scale predicts the cost of halving a phase, independently of
// its sign and of the spelling of the source expression.
enum PhaseScale { unknown, half, quarter, finer }

struct ControlPolicy {
    bool cliffordT, optimizeControls, sqrtT, lowerMCX, useMBU;
    Angle function(Expr) literalPhase;
    bool plan() const { return optimizeControls || lowerMCX || useMBU; }
}

Program expandDefinitions(Program program, size_t limit, size_t maxWidth, bool legacyU, bool specialize,
                          ControlPolicy policy, ref Boundaries bounds, out string mbuBit) {
    bool[string] externResults;
    if (specialize)
        foreach (stmt; program.statements)
            if (stmt.op == Op.extern_ && stmt.returnsValue) externResults[stmt.name] = true;
    bool repeated;
    if (policy.optimizeControls) {
        size_t toffolis, phases;
        foreach (s; program.statements) if (s.op == Op.gate) {
            if (s.name == "ccx") ++toffolis;
            if (s.wires.length == 2 && (s.modifier.length ||
                ["cp", "cu1", "cphase", "cz"].canFind(s.name))) ++phases;
            if (toffolis >= 2 || phases >= 2) { repeated = true; break; }
        }
    }
    if (policy.useMBU || policy.lowerMCX || bounds.specified || repeated || program.qasm2 ||
        needsExpansion(program.statements, legacyU, externResults, policy.optimizeControls && maxWidth != 0)) {
        auto expander = new Expander(program, limit, maxWidth, legacyU, externResults.length != 0, policy, bounds);
        auto source = expander.run();
        mbuBit = expander.mbuBit;
        return parse(source);
    }
    return program;
}

string typeName(Type type) {
    final switch (type) {
        case Type.qubit: return "qubit";
        case Type.bit: return "bit";
        case Type.bool_: return "bool";
        case Type.int_: return "int";
        case Type.uint_: return "uint";
        case Type.float_: return "float";
        case Type.complex_: return "complex";
        case Type.angle: return "angle";
        case Type.duration: return "duration";
        case Type.stretch: return "stretch";
    }
}

string sizedTypeName(Type type, string width) {
    if (!width.length) return typeName(type);
    if (type == Type.complex_) return "complex[float[" ~ width ~ "]]";
    return typeName(type) ~ "[" ~ width ~ "]";
}

private struct Name {
    string text;
    Type type;
    bool register, boundElement;
    bool stable;
    BigInt* constantInteger;
    size_t extent;
    bool constantDeclaration;
    size_t[] arrayShape;
    ArrayAxis[] arrayView;
    size_t elementWidth;
    bool readonlyArray;
    QubitRegion[] qubits;
    bool scalarSelection;
    string[] capturedArrayIndices;
    CapturedRange[] capturedArrayRanges;
    string[] capturedRegisterIndices;
    size_t capturedRegisterWidth;
    CapturedRange capturedRange;
    PhaseScale phaseScale;
}

private struct CapturedRange {
    string first, step, last, length;
}

private struct QubitRegion {
    string registerName;
    IndexSpan indices;
}

private struct Control {
    string wire;
    bool negative;
    bool vector;
    size_t width;
}

private enum Eigenbasis { diagonal, x, y, h, xx, yy, zz, bell }

private struct Definition {
    Statement node;
    Name[string] globals;
    size_t position;
}

private struct RetainedGate {
    size_t position, order;
    string text;
}

private struct ReturnFrame {
    string destination;
    string finished;
    bool active, returnsValue;
}

private class Expander {
    Program program;
    bool legacyU, specializeExternAngles, captureExternValues;
    ControlPolicy policy;
    alias policy this;
    string prefix = "__qasmviz_";
    size_t nextName, limit, generated;
    size_t spareWidth, usedAncillas, ancillaInsert, remainingRegisters;
    bool explicitWidth;
    ScratchPool pool;
    size_t position;
    string[] borrowed;
    string mbuBit;
    bool[string] reservedTargets;
    Definition[string] definitions;
    bool[Statement] retained;
    RetainedGate[] retainedGates;
    string[] callStack;
    typeof(appender!string()) source;

    this(Program program, size_t limit, size_t maxWidth, bool legacyU, bool specializeExternAngles,
         ControlPolicy policy, ref Boundaries bounds) {
        this.policy = policy;
        this.program = program;
        this.limit = limit;
        this.legacyU = legacyU || program.qasm2;
        this.specializeExternAngles = specializeExternAngles;
        while (program.source.canFind(prefix)) prefix ~= "_";
        source = appender!string();
        if (program.source.canFind('$')) {
            if (bounds.specified) throw new Exception("logical widths require declared qubits");
        } else if (maxWidth || bounds.specified || policy.plan) setSpareWidth(maxWidth, bounds);
    }

    void setSpareWidth(size_t maxWidth, ref Boundaries bounds) {
        if (policy.plan) pool = new ScratchPool;
        Name[string] names;
        size_t width;
        foreach (stmt; program.statements) {
            if (stmt.op != Op.declare) continue;
            if (stmt.type == Type.qubit) {
                ++remainingRegisters;
                auto size = stmt.size is null ? new BigInt(1) : integerConstant(stmt.size, names);
                if (size is null || *size <= 0 || *size > int.max) {
                    pool = null;
                    if (bounds.specified) throw new Diagnostic(stmt.span, "logical widths require static register sizes");
                    return;
                }
                auto extent = cast(size_t)size.toLong();
                if (pool !is null) {
                    pool.add(stmt.name, width, extent, stmt.size !is null);
                    if (bounds.specified) bounds.extents[stmt.name] = extent;
                }
                width += extent;
            } else if (stmt.constant && (stmt.type == Type.int_ || stmt.type == Type.uint_)) {
                auto binding = Name(stmt.name, stmt.type);
                binding.constantInteger = integerConstant(stmt.value, names);
                names[stmt.name] = binding;
            }
        }
        if (bounds.input != size_t.max && bounds.input > width)
            throw new Exception(format!"--input-width exceeds the declared width of %s"(width));
        if (bounds.output != size_t.max && bounds.output > width)
            throw new Exception(format!"--output-width exceeds the declared width of %s"(width));
        if (pool !is null) pool.analyze(program, bounds);
        explicitWidth = maxWidth != 0;
        if (maxWidth > width) spareWidth = maxWidth - width;
        else if (!maxWidth && (lowerMCX || useMBU)) spareWidth = 1;
    }

    string run() {
        source.put(program.versionHeader());
        if (legacyU) line("include \"stdgates.inc\";");
        block(program.statements, null, ReturnFrame.init, true);
        auto result = source.data;
        if (usedAncillas)
            retainedGates ~= RetainedGate(ancillaInsert, 0, format!"qubit[%s] %s;\n"(usedAncillas, ancillaName));
        if (mbuBit.length)
            retainedGates ~= RetainedGate(ancillaInsert, 0, "bit " ~ mbuBit ~ ";\n");
        if (!retainedGates.length) return result;
        auto combined = appender!string();
        size_t cursor;
        foreach (gate; retainedGates.sort!((a, b) => a.position == b.position ? a.order < b.order : a.position < b.position)) {
            combined.put(result[cursor .. gate.position]);
            combined.put(gate.text);
            cursor = gate.position;
        }
        combined.put(result[cursor .. $]);
        return combined.data;
    }

    string ancillaName() const { return prefix ~ "scratch"; }

    string ancilla(size_t index) const {
        if (index < borrowed.length) return borrowed[index];
        return format!"%s[%s]"(ancillaName, index - borrowed.length);
    }

    bool reserveAncillas(size_t count, bool declaredOnly = false) {
        if (!ancillaInsert || remainingRegisters) return false;
        if (pool !is null && borrowed.length < count) borrowed = pool.available(position, count, false, reservedTargets);
        auto added = count > borrowed.length ? count - borrowed.length : 0;
        if (added > spareWidth || declaredOnly && added) return false;
        if (added > usedAncillas) usedAncillas = added;
        return true;
    }

    string fresh() { return format!"%s%s"(prefix, nextName++); }

    void line(string text) {
        source.put(text);
        source.put("\n");
    }

    void annotate(Statement stmt) {
        foreach (span; stmt.annotations) line(program.source[span.begin .. span.end]);
    }

    void spend(Span span) {
        if (callStack.length && ++generated > limit)
            throw new Diagnostic(span, "definition expansion exceeds --max-inline-statements");
    }

    string typeText(Type type, Expr width, Name[string] names) {
        return sizedTypeName(type, expr(width, names));
    }

    string calibrationCall(Statement stmt, Name[string] names) {
        auto call = stmt.quantumCall;
        auto args = expressionList(call.arguments, names, true);
        auto operands = wires(stmt.wires, names);
        return call.text ~ (call.kind == ExprKind.call ? "(" ~ args.join(", ") ~ ")" : "") ~
               " " ~ operands.join(", ");
    }

    Name visibleName(string name, Span span, Name[string] names) {
        if (auto binding = name in names) return *binding;
        if (callStack.length && !name.isPhysical &&
            !["pi", "π", "tau", "τ", "euler", "ℇ"].canFind(name))
            throw new Diagnostic(span, name ~ " is not in scope of " ~ callStack[$-1]);
        return Name(name);
    }

    Definition* visibleDefinition(string name, Span span) {
        auto definition = name in definitions;
        if (definition !is null && callStack.length && definition.node.span.begin > definitions[callStack[$-1]].node.span.begin)
            throw new Diagnostic(span, name ~ " was declared after " ~ callStack[$-1]);
        return definition;
    }

    string expr(Expr expression, Name[string] names, bool runtime = false, bool snapshot = false) {
        if (expression is null) return "";
        string operand(Expr item) { return expr(item, names, runtime, snapshot); }
        final switch (expression.kind) {
            case ExprKind.bits: return format!"\"%s\""(expression.text);
            case ExprKind.integer, ExprKind.decimal, ExprKind.boolean:
                return expression.text;
            case ExprKind.imaginary: return expression.text ~ "im";
            case ExprKind.name:
                return selected(expression.text, null, expression.span, names, runtime);
            case ExprKind.index:
                if (expression.left.kind != ExprKind.name) {
                    auto left = expr(expression.left, names, runtime, snapshot || runtime && hasCall(expression.right));
                    string[] indices = expressionList(axes(expression.right), names, runtime, snapshot);
                    return "(" ~ left ~ ")[" ~ indices.join("][") ~ "]";
                }
                auto access = selected(expression.text, expression.right, expression.span, names, runtime, snapshot);
                auto array = names.get(expression.text, Name.init);
                auto indices = axes(expression.right);
                if (snapshot && array.arrayShape.length && indices.length >= array.arrayShape.length &&
                    !indices.canFind!(index => index.kind == ExprKind.range || index.kind == ExprKind.set) &&
                    !array.constantDeclaration) {
                    auto newName = fresh();
                    auto type = indices.length > array.arrayShape.length ? "bit" : arrayElementType(array);
                    line(type ~ " " ~ newName ~ " = " ~ access ~ ";");
                    return newName;
                }
                return access;
            case ExprKind.unary:
                return "(" ~ expression.text ~ operand(expression.left) ~ ")";
            case ExprKind.binary:
                auto rightCalls = runtime && hasCall(expression.right);
                auto shortCircuit = rightCalls && (expression.text == "&&" || expression.text == "||");
                auto left = expr(expression.left, names, runtime, snapshot || rightCalls && !shortCircuit);
                if (shortCircuit) {
                    auto result = fresh();
                    line("bool " ~ result ~ " = bool(" ~ left ~ ");");
                    line("if (" ~ (expression.text == "&&" ? result : "!" ~ result) ~ ") {");
                    auto right = operand(expression.right);
                    line(result ~ " = bool(" ~ right ~ ");");
                    line("}");
                    return result;
                }
                auto right = operand(expression.right);
                return format!"(%s %s %s)"(left, expression.text, right);
            case ExprKind.cast_:
                auto type = typeText(expression.castType, expression.castWidth, names);
                if (expression.castDimensions.length) {
                    auto shape = expressionList(expression.castDimensions, names, false);
                    type = "array[" ~ type ~ ", " ~ shape.join(", ") ~ "]";
                }
                return type ~ "(" ~ operand(expression.left) ~ ")";
            case ExprKind.set, ExprKind.aggregate, ExprKind.subscripts:
                auto list = expressionList(expression.arguments, names, runtime, snapshot).join(", ");
                return expression.kind == ExprKind.subscripts ? list : "{" ~ list ~ "}";
            case ExprKind.range:
                auto items = expression.arguments;
                auto first = operand(items[0]);
                auto step = items[1] is null ? "" : operand(items[1]) ~ ":";
                return first ~ ":" ~ step ~ operand(items[2]);
            case ExprKind.timing: return operand(expression.left) ~ expression.text;
            case ExprKind.durationOf:
                auto previous = source;
                source = appender!string();
                scope(exit) source = previous;
                block(expression.timingBody, names, ReturnFrame.init);
                return "durationof({\n" ~ source.data ~ "})";
            case ExprKind.call:
                auto definition = visibleDefinition(expression.text, expression.span);
                if (definition !is null && definition.node.op != Op.extern_) {
                    if (!runtime) throw new Diagnostic(expression.span, "subroutine call requires a runtime expression");
                    if (definition.node.op != Op.subroutine || !definition.node.returnsValue)
                        throw new Diagnostic(expression.span, "expression requires a value-returning subroutine");
                    return expandSubroutine(expression.span, *definition, expression.arguments, names);
                }
                auto args = expressionList(expression.arguments, names, runtime, snapshot && expression.text != "sizeof");
                auto call = expression.text ~ "(" ~ args.join(", ") ~ ")";
                if (runtime && captureExternValues && definition !is null && definition.node.returnsValue) {
                    auto stored = fresh();
                    auto type = typeText(definition.node.type, definition.node.size, definition.globals);
                    line(type ~ " " ~ stored ~ " = " ~ call ~ ";");
                    return stored;
                }
                return call;
        }
    }

    string[] expressionList(Expr[] expressions, Name[string] names, bool runtime, bool snapshot = false) {
        size_t lastCall;
        if (runtime && !snapshot)
            foreach_reverse (i, expression; expressions)
                if (hasCall(expression)) { lastCall = i; break; }
        string[] result;
        foreach (i, expression; expressions)
            result ~= expr(expression, names, runtime, snapshot || i < lastCall);
        return result;
    }

    string selected(string name, Expr index, Span span, Name[string] names, bool runtime = false, bool snapshot = false) {
        auto actual = visibleName(name, span, names);
        if (actual.arrayView.length) return renderArrayView(actual, index, span, names, runtime, snapshot);
        if (actual.capturedRange.first.length) {
            auto range = actual.capturedRange;
            if (index is null) return format!"%s[%s:%s:%s]"(actual.text, range.first, range.step, range.last);
            if (scalarIndex(index))
                return actual.text ~ "[" ~ capturedRangeIndex(actual, expr(index, names, runtime, snapshot)) ~ "]";
            if (index.kind != ExprKind.set)
                throw new Diagnostic(span, "a runtime register range supports scalar and index-set projections");
            string[] selected;
            foreach (item; index.arguments) selected ~= capturedRangeIndex(actual, expr(item, names, runtime, snapshot));
            return actual.text ~ "[{" ~ selected.join(", ") ~ "}]";
        }
        if (actual.capturedRegisterIndices.length) {
            if (scalarIndex(index))
                return actual.text ~ "[" ~ capturedRegisterIndex(actual, index, names, runtime, snapshot) ~ "]";
            auto indices = capturedRegisterIndices(actual, index, names, runtime, snapshot);
            return actual.text ~ "[{" ~ indices.join(", ") ~ "}]";
        }
        if (index is null) return actual.text;
        if (actual.boundElement)
            throw new Diagnostic(span, "cannot index a scalar qubit parameter");
        if (actual.arrayShape.length && index.kind == ExprKind.subscripts &&
            index.arguments.length == actual.arrayShape.length + 1) {
            auto parts = expressionList(index.arguments, names, runtime, snapshot);
            return actual.text ~ "[" ~ parts[0 .. $-1].join(", ") ~ "][" ~ parts[$-1] ~ "]";
        }
        return actual.text ~ "[" ~ expr(index, names, runtime, snapshot) ~ "]";
    }

    string refText(Reference operand, Name[string] names) {
        return selected(operand.name, operand.index, operand.span, names);
    }

    string[] wires(Reference[] operands, Name[string] names) {
        string[] result;
        foreach (operand; operands) result ~= refText(operand, names);
        return result;
    }

    // Literal, distinct scalar operands only. A leading ! marks a negative
    // control (not a legal identifier). Never reorder the source operands.
    struct Site {
        string gate, target;
        string[] controls;

        bool pauli() { return gate == "x" || gate == "y" || gate == "z"; }
        bool diagonal() { return ["z", "s", "sdg", "t", "tdg"].canFind(gate); }
        bool reads(string wire) { return controls.canFind(wire) || controls.canFind("!" ~ wire); }
        bool positive() { return !controls.canFind!(c => c[0] == '!'); }
    }

    Site site(Statement s) {
        if (s.op != Op.gate || s.annotations.length || s.arguments.length || s.size !is null ||
            s.name in definitions || !s.wires.length) return Site.init;
        auto gate = s.name;
        size_t arity = 1;
        switch (gate) {
            case "x", "y", "z", "h", "s", "sdg", "tdg", "t": break;
            case "cx", "cy", "cz", "ch": gate = gate[1 .. $]; arity = 2; break;
            case "ccx": gate = "x"; arity = 3; break;
            case "mcx":
                if (!lowerMCX) return Site.init;
                gate = "x"; arity = 2; break;
            default: return Site.init;
        }
        string[] literals;
        bool[string] seen;
        foreach (operand; s.wires) {
            auto w = pool.literal(operand);
            if (!w.length || w in seen) return Site.init;
            seen[w] = true;
            literals ~= w;
        }
        size_t first;
        auto mods = s.modifiers;
        if (s.modifier.length) mods = [GateModifier(s.span, s.modifier)];
        foreach (mod; mods) {
            if (mod.name != "ctrl" && mod.name != "negctrl") return Site.init;
            if (mod.parameter !is null && mod.parameter.kind != ExprKind.integer) return Site.init;
            auto count = integerModifier(mod, null);
            if (count <= 0 || count > literals.length - first) return Site.init;
            foreach (_; 0 .. count) {
                if (mod.name == "negctrl") literals[first] = "!" ~ literals[first];
                ++first;
            }
        }
        if (literals.length - first < arity || s.name != "mcx" && literals.length - first != arity)
            return Site.init;
        auto controls = literals[0 .. $-1];
        controls.sort();
        return Site(gate, literals[$-1], controls);
    }

    // RCCX differs from CCX by a diagonal on the three participating
    // wires. The two discrepancies cancel across any block preserving
    // their computational-basis values, even with an entangled target.
    size_t sandwich(Statement[] statements, Name[string] names, Site first, Statement previous) {
        if (!(optimizeControls || useMBU) || first.gate != "x" || first.controls.length != 2 || !first.positive) return 0;
        auto start = position;
        auto open = statements[0];
        bool used;
        foreach (i; 1 .. min(statements.length, 65)) {
            auto next = site(statements[i]);
            if (!next.gate.length) break;
            if (next == first) {
                auto target = open.wires[$-1];
                bool clean = useMBU && (pool.boundaryZero(target, start, true) ||
                    pool.boundaryZero(target, start + i, false) ||
                    previous !is null && previous.op == Op.reset && previous.wires.length == 1 &&
                    pool.literal(previous.wires[0]) == first.target);
                auto step = AndStep(first.controls[0], first.controls[1], first.target);
                void emit(bool undo) {
                    if (!used) return; // The pair commutes through and cancels.
                    if (clean) cleanAnd(step, open.span, undo);
                    else relativeX(step.a, step.b, step.target, open.span);
                }
                emit(false);
                block(statements[1 .. i], names, ReturnFrame.init, true, start);
                emit(true);
                return i + 1;
            }
            if (!next.diagonal && (next.target == first.target || first.reads(next.target))) break;
            used |= next.target == first.target || next.reads(first.target);
        }
        return 0;
    }

    // Gates with identical controls need only one nonlinear operation.
    // Conjugate additional Pauli targets into the X basis for CX fanout.
    size_t fanout(Statement[] statements, Name[string] names, Site root) {
        if (!root.pauli || root.controls.length < 2 ||
            !(optimizeControls || useMBU) && (root.gate != "x" || root.controls.length == 2)) return 0;
        auto first = root.controls ~ root.target;
        bool[string] targets;
        targets[first[$-1]] = true;
        Site[] others;
        Statement[] gaps;
        bool[string] touched;
        size_t consumed = 1, kept;
        foreach (i, s; statements[1 .. $]) {
            auto next = site(s);
            if (!next.gate.length) break;
            // Pull a later action forward only through primitive gates
            // that preserve its controls and never access its target.
            if (next.controls.length < 2) {
                if (gaps.length == 64 || s.modifier.length || s.modifiers.length ||
                    !next.diagonal && root.reads(next.target)) break;
                gaps ~= s;
                touched[next.target] = true;
                foreach (c; next.controls) touched[wireOf(c)] = true;
                continue;
            }
            if (!next.pauli || next.controls != root.controls || next.target in targets ||
                next.target in touched || !(optimizeControls || useMBU) && next.gate != "x") break;
            targets[next.target] = true;
            others ~= next;
            consumed = i + 2;
            kept = gaps.length;
        }
        void emitGaps() {
            foreach (s; gaps[0 .. kept]) emitGate(s, names);
        }
        // A positive control is unchanged by the whole group. Either
        // boundary can prove that the group acts as the identity.
        if (root.positive) foreach (ref control; statements[0].wires[0 .. $-1])
            if (pool.boundaryZero(control, position, true) ||
                pool.boundaryZero(control, position + consumed - 1, false)) {
                emitGaps();
                return consumed;
            }
        auto target = statements[0].wires[$-1];
        auto span = statements[0].span;
        bool compute = pool.boundaryZero(target, position, true);
        bool erase = !compute && pool.boundaryZero(target, position, false);
        if (!root.positive || root.gate != "x" || lowerMCX && first.length > 3) compute = erase = false;
        if (!others.length && !compute && !erase) return 0;
        countExpansion(span, (compute || erase ? 1 : 2) * others.length);
        // The outer CNOTs can dirty a previously clean suffix wire.
        if (!compute) reservedTargets = targets;
        scope(exit) reservedTargets = null;
        void basis(Site item, bool undo) {
            if (item.gate == "x") return;
            countExpansion(span, 1);
            writeGate(item.gate == "z" ? "h" : undo ? "s" : "sdg", [], [item.target]);
        }
        // Rotate the pivot only around each fanout, keeping the original
        // controlled action in its own basis.
        void spread() {
            basis(root, false);
            foreach (other; others) {
                basis(other, false);
                writeGate("cx", [], [root.target, other.target]);
                basis(other, true);
            }
            basis(root, true);
        }
        if (!compute) spread();

        // On a zero target RCCX computes i^(ab)|ab>. Correct the phase
        // with S-dagger or reverse that exact isometry for a clean exit.
        void logicalAnd(string[] pair) {
            cleanAnd(AndStep(pair[0], pair[1], first[$-1]), span, erase);
        }
        auto controls = first[0 .. $-1];
        if (!compute && !erase) emitGate(statements[0], names);
        else if (controls.length == 2) logicalAnd(controls);
        else if (controls.length == 3 && !(useMBU && reserveAncillas(1))) {
            // On target zero the relative C3X adds i^(ab + abc).
            // One controlled S-dagger and one S-dagger remove it.
            countExpansion(span, 2);
            if (erase) writeGate("s", [], [first[$-1]]);
            borrowedFlip(controls, "", first[$-1], span, erase);
            writeGate("cp", [(erase ? "" : "-") ~ piLiteral ~ "/2"], controls[0 .. 2]);
            if (compute) writeGate("sdg", [], [first[$-1]]);
        } else if (!withControls(controls, span, false, &logicalAnd)) {
            // H Rz(pi) H = -i X. On the promised subspace the target
            // itself records whether the conditional phase needs repair.
            auto wire = first[$-1 .. $];
            countExpansion(span, 3);
            if (erase) writeGate("sdg", [], wire);
            writeGate("h", [], wire);
            splitRotation(piLiteral, controls, wire[0], span, erase);
            writeGate("h", [], wire);
            if (compute) writeGate("s", [], wire);
        }

        if (!erase) spread();
        emitGaps();
        return consumed;
    }

    static string wireOf(string c) { return c[0] == '!' ? c[1 .. $] : c; }

    // Fuse exact symmetric controlled phases before allocating a flag or
    // splitting the angle. Keep the first occurrence of each pair, so that
    // earlier scratch decisions cannot invalidate a future wire's lifetime.
    struct PairPhase {
        string a, b;
        Angle angle;
        bool fused;
    }

    PairPhase pairPhase(Statement s, Name[string] names) {
        if (s.op != Op.gate || s.wires.length != 2 || s.annotations.length || s.size !is null ||
            s.name in definitions || s.name in names) return PairPhase.init;
        bool inverse, controlled;
        auto mods = s.modifiers;
        if (s.modifier.length) mods = [GateModifier(s.span, s.modifier)];
        foreach (m; mods) {
            if (m.name == "inv") inverse = !inverse;
            else if (m.name == "ctrl" && !controlled && (m.parameter is null ||
                     m.parameter.kind == ExprKind.integer && integerLiteral(m.parameter.text, m.span) == 1))
                controlled = true;
            else return PairPhase.init;
        }
        auto name = canonicalName(s.name);
        Angle angle;
        if (s.arguments.length == 1 && (controlled ? name == "p" || name == "u1" : name == "cp" || name == "cu1")) {
            if ("pi" in names || "π" in names || "tau" in names || "τ" in names) return PairPhase.init;
            angle = literalPhase(s.arguments[0]);
            if (!angle.exact) return PairPhase.init;
        } else if (!s.arguments.length && (controlled ? name == "z" : name == "cz"))
            angle = Angle(Rational(1));
        else if (controlled && !s.arguments.length && ["s", "sdg", "t", "tdg"].canFind(name))
            angle = Angle(Rational(name.length == 1 ? 1 : -1) / Rational(name[0] == 't' ? 4 : 2));
        else return PairPhase.init;
        auto a = pool.literal(s.wires[0]), b = pool.literal(s.wires[1]);
        if (!a.length || !b.length || a == b) return PairPhase.init;
        if (inverse) angle = angle.negated();
        return a < b ? PairPhase(a, b, angle) : PairPhase(b, a, angle);
    }

    size_t mergePhases(Statement[] statements, Name[string] names) {
        PairPhase[] terms;
        size_t[string] pairs;
        foreach (i, s; statements[0 .. min(64, $)]) {
            auto term = pairPhase(s, names);
            if (term.a.length) {
                // A positive controlled phase preserves both wire values.
                // Either zero boundary suffices, including a clean exit.
                foreach (ref w; s.wires) {
                    if (pool.boundaryZero(w, position + i, true) || pool.boundaryZero(w, position + i, false)) {
                        term.angle = Angle(Rational(0));
                        term.fused = true;
                        break;
                    }
                }
                auto key = term.a ~ "," ~ term.b;
                if (auto first = key in pairs) {
                    auto sum = terms[*first].angle.add(term.angle).reduced(2);
                    if (sum.turnsOfPi.denominator > long.max) break;
                    terms[*first].angle = sum;
                    terms[*first].fused = term.fused = true;
                    term.angle = Angle(Rational(0));
                } else pairs[key] = terms.length;
            } else {
                // Only diagonal primitive gaps. No state-changing calls,
                // dynamic indices, annotations or barrier crossings.
                if (!terms.length || s.wires.length != 1 || !site(s).diagonal) break;
            }
            terms ~= term;
        }
        // Consume each window once, even when every pair is distinct.
        auto start = position;
        foreach (i, term; terms) {
            position = start + i;
            borrowed = null;
            auto s = statements[i];
            if (!term.fused) { emitGate(s, names); continue; }
            auto r = term.angle.reduced(2).turnsOfPi;
            if (r.isZero()) continue;
            auto theta = format!"(%s * %s / %s)"(piLiteral, r.numerator, r.denominator);
            builtinGate("cp", [theta], [term.a, term.b], [], false, s.span, false, scaleOf(term.angle));
        }
        return terms.length;
    }

    // P is an involution. Two actions on the same target with predicates
    // A*u and A*v need just one action with predicate A*(u XOR v). A
    // missing literal denotes true. Accumulate the parity reversibly.
    size_t mergeParity(Statement[] statements, Site first) {
        if (statements.length < 2 || first.controls.length < 2 || !first.pauli) return 0;
        auto second = site(statements[1]);
        if (second.gate != first.gate || second.target != first.target) return 0;
        if (!(optimizeControls || useMBU) &&
            (first.gate != "x" || max(first.controls.length, second.controls.length) <= 2)) return 0;
        string[] common;
        string a, b;
        foreach (c; first.controls) {
            if (second.controls.canFind(c)) common ~= c;
            else if (a.length) return 0;
            else a = c;
        }
        foreach (c; second.controls) if (!first.controls.canFind(c)) {
            if (b.length) return 0;
            b = c;
        }
        if (!a.length && !b.length) return 2;
        string[] parity;
        if (!a.length || !b.length || wireOf(a) != wireOf(b)) {
            if (a.length && b.length) parity = [wireOf(a), wireOf(b)];
            auto dest = wireOf(b.length ? b : a);
            bool negative = (!a.length || a[0] == '!') != (!b.length || b[0] == '!');
            common ~= negative ? "!" ~ dest : dest;
        }
        auto span = statements[0].span;
        if (parity.length) {
            countExpansion(span, 2);
            writeGate("cx", [], parity);
        }
        // A control brought forward from the second statement might
        // otherwise look like an idle input at the first position.
        Control[] selected;
        foreach (c; common) {
            reservedTargets[wireOf(c)] = true;
            selected ~= Control(wireOf(c), c[0] == '!');
        }
        scope(exit) reservedTargets = null;
        builtinGate(first.gate, [], [first.target], selected, false, span);
        if (parity.length) writeGate("cx", [], parity);
        return 2;
    }

    // Compute one common product and preserve the order of its consumers.
    // The scratch reservation covers the entire window, including wires
    // first touched by a later consumer. A gap may read the common inputs,
    // so only use a full (unconditionally clean) tree for the shared part.
    size_t share(Statement[] statements, Name[string] names, Site first) {
        if (first.controls.length < 2 || !first.pauli) return 0;
        bool xOnly = !optimizeControls && !useMBU;
        if (xOnly && first.gate != "x") return 0;
        Site[] sites = [first];
        auto candidates = first.controls;
        string[] common;
        size_t end;
        bool larger = first.controls.length > 2;
        foreach (i; 1 .. min(statements.length, 65)) {
            auto next = site(statements[i]);
            if (!next.gate.length) break;
            if (next.controls.length == 1 && (next.gate == "t" || next.gate == "tdg")) break;
            bool consumer = next.controls.length >= 2;
            if (consumer && (!next.pauli || xOnly && next.gate != "x")) break;
            string[] kept;
            foreach (c; candidates) {
                if (!next.diagonal && wireOf(c) == next.target) continue;
                if (!consumer || next.controls.canFind(c)) kept ~= c;
            }
            if (kept.length < 2) break;
            candidates = kept;
            sites ~= next;
            if (consumer) {
                common = kept;
                end = i + 1;
                larger |= next.controls.length > 2;
            }
        }
        if (!end || xOnly && !larger) return 0;
        sites = sites[0 .. end];
        size_t residual;
        foreach (item; sites) {
            if (item.controls.length >= 2)
                residual = max(residual, item.controls.length - common.length);
            reservedTargets[item.target] = true;
            foreach (c; item.controls) reservedTargets[wireOf(c)] = true;
        }
        scope(exit) { reservedTargets = null; borrowed = null; }
        // A residual of r controls plus the shared flag needs at most r-1
        // more wires for a unitary action. Another wire enables MBU.
        auto treeSize = common.length - 1;
        auto extra = residual ? residual - 1 + (useMBU ? 1 : 0) : 0;
        if (!reserveAncillas(treeSize + extra)) {
            if (useMBU && extra && reserveAncillas(treeSize + extra - 1)) --extra;
            else {
                extra = residual > 1 ? 1 : 0;
                if (!reserveAncillas(treeSize + extra)) return 0;
            }
        }
        auto span = statements[0].span;
        string[] positive;
        foreach (c; common) positive ~= wireOf(c);
        void flip(string[] controls) {
            foreach (c; controls) if (c[0] == '!') {
                countExpansion(span, 1);
                writeGate("x", [], [wireOf(c)]);
            }
        }
        flip(common);
        auto ok = withControls(positive, span, true, (flag) {
            flip(common);
            foreach (i, item; sites) {
                if (item.controls.length < 2) {
                    // Only simple scalar Clifford/T operations here.
                    // Disable nested allocation while the flag is live.
                    auto insert = ancillaInsert;
                    ancillaInsert = 0;
                    scope(exit) ancillaInsert = insert;
                    emitGate(statements[i], names);
                    continue;
                }
                string[] rest;
                foreach (c; item.controls) if (!common.canFind(c)) rest ~= c;
                flip(rest);
                auto controls = flag.dup;
                foreach (c; rest) controls ~= wireOf(c);
                sharedAction(item, controls, treeSize, extra, statements[i].span);
                flip(rest);
            }
            flip(common);
        });
        assert(ok);
        flip(common);
        return end;
    }

    void sharedAction(Site item, string[] controls, size_t offset, size_t extra, Span span) {
        countExpansion(span, 1);
        if (controls.length == 1) {
            writeGate("c" ~ item.gate, [], controls ~ item.target);
            return;
        }
        string[] work;
        foreach (i; 0 .. min(extra, controls.length - 1)) work ~= ancilla(offset + i);
        bool measure = useMBU && work.length == controls.length - 1;
        auto pair = controls.length == 2 ? ControlPair(null, controls[0], controls[1]) :
            reduceControls(controls, work[0 .. $ - (measure ? 1 : 0)]);
        if (measure) pair.steps ~= AndStep(pair.left, pair.right, work[$-1]);
        applySteps(pair.steps, span, false, true);
        auto t = item.target;
        if (measure) writeGate("c" ~ item.gate, [], [work[$-1], t]);
        else {
            if (item.gate != "x") countExpansion(span, 2);
            if (item.gate == "z") writeGate("h", [], [t]);
            if (item.gate == "y") writeGate("sdg", [], [t]);
            writeGate("ccx", [], [pair.left, pair.right, t]);
            if (item.gate == "y") writeGate("s", [], [t]);
            if (item.gate == "z") writeGate("h", [], [t]);
        }
        applySteps(pair.steps, span, true, true);
    }

    void block(Statement[] statements, Name[string] active, ReturnFrame frame, bool top = false, size_t offset = 0) {
        Name[string] names = active.dup;
        bool[string] locals;
        size_t skip;
        foreach (idx, stmt; statements) {
            if (top) {
                if (idx < skip) continue;
                position = offset + idx + 1;
                borrowed = null;
                if (pool !is null && ancillaInsert && !remainingRegisters &&
                    stmt.op == Op.gate && stmt.wires.length >= 2) {
                    auto window = statements[idx .. $];
                    size_t groupSize;
                    if (stmt.wires.length == 2) {
                        if (optimizeControls) groupSize = mergePhases(window, names);
                    } else {
                        auto first = site(stmt);
                        groupSize = mergeParity(window, first);
                        if (!groupSize) groupSize = sandwich(window, names, first, idx ? statements[idx-1] : null);
                        if (!groupSize) groupSize = fanout(window, names, first);
                        if (!groupSize) groupSize = share(window, names, first);
                    }
                    if (groupSize) {
                        skip = idx + groupSize;
                        continue;
                    }
                }
            }
            spend(stmt.span);
            bool group;
            if (stmt.annotations.length) {
                group = [Op.assign, Op.gate, Op.expression_, Op.return_, Op.if_, Op.switch_, Op.for_, Op.while_].canFind(stmt.op);
                if (![Op.declare, Op.alias_, Op.subroutine, Op.gateDef].canFind(stmt.op)) annotate(stmt);
                if (group) line("{");
            }
            scope(exit) if (group) line("}");
            final switch (stmt.op) {
                case Op.include:
                    if (!legacyU || !["qelib1.inc", "stdgates.inc"].canFind(stmt.name[1 .. $-1]))
                        line("include " ~ stmt.name ~ ";");
                    break;
                case Op.subroutine, Op.gateDef:
                    if (!top || stmt.name in definitions || stmt.name in names)
                        throw new Diagnostic(stmt.span, "definition must have a unique global name");
                    validateDefinition(stmt);
                    Name[string] constants;
                    foreach (name, declaration; names)
                        if (declaration.constantDeclaration) constants[name] = declaration;
                    definitions[stmt.name] = Definition(stmt, constants, source.data.length);
                    break;
                case Op.extern_:
                    if (!top || stmt.name in definitions || stmt.name in names)
                        throw new Diagnostic(stmt.span, "extern requires a unique global name");
                    definitions[stmt.name] = Definition(stmt, names.dup);
                    goto case Op.grammar;
                case Op.grammar, Op.cal, Op.defcal, Op.pragma_:
                    line(program.source[stmt.span.begin .. stmt.span.end]);
                    break;
                case Op.declare:
                    if (stmt.name in locals || top && stmt.name in definitions)
                        throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
                    locals[stmt.name] = true;
                    auto binding = top ? stmt.name : fresh();
                    auto qualifier = stmt.direction == Direction.input ? "input " :
                                     stmt.direction == Direction.output ? "output " : stmt.constant ? "const " : "";
                    auto type = typeText(stmt.type, stmt.size, names);
                    if (stmt.dimensions.length) {
                        string[] shape;
                        foreach (dimension; stmt.dimensions) shape ~= expr(dimension, names);
                        type = "array[" ~ type ~ ", " ~ shape.join(", ") ~ "]";
                    }
                    auto declaration = qualifier ~ type ~ " " ~ binding;
                    if (stmt.value !is null) declaration ~= " = " ~ value(stmt.value, names);
                    if (stmt.quantumCall !is null) declaration ~= " = " ~ calibrationCall(stmt, names);
                    else if (stmt.wires.length) declaration ~= " = measure " ~ refText(stmt.wires[0], names);
                    annotate(stmt);
                    line(declaration ~ ";");
                    if (top && stmt.type == Type.qubit && remainingRegisters && --remainingRegisters == 0)
                        ancillaInsert = source.data.length;
                    auto declared = Name(binding, stmt.type, stmt.size !is null, false,
                                         stmt.constant || stmt.direction == Direction.input);
                    declared.constantDeclaration = stmt.constant;
                    if (stmt.constant && (stmt.type == Type.float_ || stmt.type == Type.angle))
                        declared.phaseScale = phaseScale(stmt.value, names);
                    if (stmt.constant && (stmt.type == Type.int_ || stmt.type == Type.uint_))
                        declared.constantInteger = integerConstant(stmt.value, names);
                    if ((stmt.type == Type.qubit || stmt.type == Type.bit) && stmt.size !is null)
                        declared.extent = registerExtent(stmt.size, names);
                    if (stmt.type == Type.qubit && (stmt.size is null || declared.extent))
                        declared.qubits = [QubitRegion(binding, IndexSpan(0, 1, declared.extent ? declared.extent : 1))];
                    if (stmt.dimensions.length) {
                        declared.arrayShape = arrayShape(stmt.dimensions, names);
                        declared.elementWidth = elementWidth(stmt.size, names);
                        declared.readonlyArray = stmt.constant || stmt.direction == Direction.input;
                    }
                    names[stmt.name] = declared;
                    break;
                case Op.alias_:
                    if (stmt.name in locals || top && stmt.name in definitions)
                        throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
                    locals[stmt.name] = true;
                    if (captureConcatAlias(stmt, names) || captureRangeAlias(stmt, names) ||
                        captureSetAlias(stmt, names) || captureScalarAlias(stmt, names)) break;
                    auto binding = top ? stmt.name : fresh();
                    annotate(stmt);
                    line("let " ~ binding ~ " = " ~ wires(stmt.wires, names).join(" ++ ") ~ ";");
                    auto first = stmt.wires[0];
                    auto source = names.get(first.name, Name.init);
                    auto array = stmt.wires.length > 1 ||
                        (first.index is null ? source.register :
                            first.index.kind == ExprKind.range || first.index.kind == ExprKind.set);
                    auto aliased = Name(binding, source.type, array);
                    if ((source.type == Type.qubit || source.type == Type.bit) && array) {
                        size_t length;
                        foreach (part; stmt.wires) {
                            auto width = selectedExtent(part, names);
                            if (!width) { length = 0; break; }
                            length += width;
                        }
                        aliased.extent = length;
                    }
                    if (source.type == Type.qubit) {
                        foreach (part; stmt.wires) {
                            auto region = quantumRegions(part, names);
                            if (!region.length) {
                                aliased.qubits = null;
                                break;
                            }
                            aliased.qubits ~= region;
                        }
                    }
                    names[stmt.name] = aliased;
                    break;
                case Op.assign:
                    if (names.get(stmt.target.name, Name.init).readonlyArray)
                        throw new Diagnostic(stmt.target.span, "cannot write a readonly array");
                    auto replacement = stmt.quantumCall is null ? value(stmt.value, names) : calibrationCall(stmt, names);
                    line(format!"%s %s %s;"(refText(stmt.target, names), stmt.name, replacement));
                    break;
                case Op.measure:
                    auto target = stmt.target.name.length ? refText(stmt.target, names) ~ " = " : "";
                    line(target ~ "measure " ~ refText(stmt.wires[0], names) ~ ";");
                    break;
                case Op.reset, Op.barrier:
                    line((stmt.op == Op.reset ? "reset " : "barrier ") ~ wires(stmt.wires, names).join(", ") ~ ";");
                    break;
                case Op.delay:
                    line("delay[" ~ expr(stmt.size, names) ~ "] " ~ wires(stmt.wires, names).join(", ") ~ ";");
                    break;
                case Op.nop:
                    line("nop " ~ wires(stmt.wires, names).join(", ") ~ ";");
                    break;
                case Op.box:
                    line("box" ~ (stmt.size is null ? "" : "[" ~ expr(stmt.size, names) ~ "]") ~ " {");
                    block(stmt.body, names, frame);
                    line("}");
                    break;
                case Op.gate: emitGate(stmt, names); break;
                case Op.expression_:
                    auto call = stmt.value;
                    if (call.kind == ExprKind.call) {
                        auto definition = visibleDefinition(call.text, call.span);
                        if (definition !is null && definition.node.op == Op.subroutine) {
                            expandSubroutine(call.span, *definition, call.arguments, names);
                            break;
                        }
                    }
                    line(value(call, names) ~ ";");
                    break;
                case Op.return_:
                    if (!frame.active) throw new Diagnostic(stmt.span, "return requires a subroutine");
                    if (frame.returnsValue != (stmt.value !is null || stmt.wires.length != 0))
                        throw new Diagnostic(stmt.span, "return value does not match subroutine signature");
                    if (stmt.value !is null) {
                        auto text = value(stmt.value, names);
                        line(frame.destination ~ " = " ~ text ~ ";");
                    }
                    if (stmt.quantumCall !is null)
                        line(frame.destination ~ " = " ~ calibrationCall(stmt, names) ~ ";");
                    else if (stmt.wires.length) line(frame.destination ~ " = measure " ~ refText(stmt.wires[0], names) ~ ";");
                    if (frame.finished.length) {
                        line(frame.finished ~ " = true;");
                        line("break;");
                    }
                    break;
                case Op.if_:
                    auto guard = value(stmt.value, names);
                    line("if (" ~ guard ~ ") {");
                    block(stmt.body, names, frame);
                    if (stmt.alternative.length) {
                        line("} else {");
                        block(stmt.alternative, names, frame);
                    }
                    line("}");
                    break;
                case Op.switch_:
                    auto selector = value(stmt.value, names);
                    line("switch (" ~ selector ~ ") {");
                    foreach (arm; stmt.cases) {
                        string[] labels;
                        foreach (label; arm.labels) labels ~= expr(label, names);
                        line("case " ~ labels.join(", ") ~ " {");
                        block(arm.body, names, frame);
                        line("}");
                    }
                    if (stmt.hasDefault) {
                        line("default {");
                        block(stmt.alternative, names, frame);
                        line("}");
                    }
                    line("}");
                    break;
                case Op.block:
                    line("{");
                    block(stmt.body, names, frame);
                    line("}");
                    break;
                case Op.for_:
                    auto iterator = fresh();
                    line(format!"for %s %s in %s {"(typeText(stmt.type, stmt.size, names), iterator, loopDomain(stmt, names)));
                    auto child = names.dup;
                    child[stmt.name] = Name(iterator, stmt.type, false, false, true);
                    block(stmt.body, child, frame);
                    line("}");
                    if (frame.finished.length && containsReturn(stmt.body)) line("if (" ~ frame.finished ~ ") { break; }");
                    break;
                case Op.while_:
                    if (hasCall(stmt.value)) {
                        line("while (true) {");
                        auto guard = value(stmt.value, names);
                        line("if (!(" ~ guard ~ ")) { break; }");
                    } else line("while (" ~ expr(stmt.value, names) ~ ") {");
                    block(stmt.body, names, frame);
                    line("}");
                    if (frame.finished.length && containsReturn(stmt.body)) line("if (" ~ frame.finished ~ ") { break; }");
                    break;
                case Op.break_: line("break;"); break;
                case Op.continue_: line("continue;"); break;
                case Op.end_: line("end;");
                    break;
            }
        }
    }

    static void validateDefinition(Statement stmt) {
        bool[string] names;
        foreach (formal; stmt.formals) {
            if (formal.name in names) throw new Diagnostic(stmt.span, "duplicate formal parameter");
            names[formal.name] = true;
        }
        if (stmt.op == Op.gateDef) validateGateBody(stmt.body);
        else {
            validateLoopScope(stmt.body);
            if (stmt.returnsValue && !alwaysReturns(stmt.body))
                throw new Diagnostic(stmt.span, "a value-returning subroutine needs a return on every path");
        }
    }

    static void validateLoopScope(Statement[] body, bool inLoop = false) {
        foreach (stmt; body) {
            if (!inLoop && (stmt.op == Op.break_ || stmt.op == Op.continue_))
                throw new Diagnostic(stmt.span, "loop control requires an enclosing loop in the same subroutine");
            validateLoopScope(stmt.body, inLoop || stmt.op == Op.for_ || stmt.op == Op.while_);
            validateLoopScope(stmt.alternative, inLoop);
            foreach (arm; stmt.cases) validateLoopScope(arm.body, inLoop);
        }
    }

    bool captureScalarAlias(Statement stmt, ref Name[string] names) {
        if (stmt.wires.length != 1) return false;
        auto operand = stmt.wires[0];
        auto base = names.get(operand.name, Name.init);
        if (operand.index is null && base.scalarSelection) {
            if (stmt.annotations.length) {
                annotate(stmt);
                line("{}");
            }
            names[stmt.name] = base;
            return true;
        }
        if ((base.type != Type.qubit && base.type != Type.bit) || !base.register || !scalarIndex(operand.index) ||
            !base.capturedRange.first.length && !base.capturedRegisterIndices.length &&
            integerConstant(operand.index, names) !is null) return false;
        // A reference must retain its selected element after the index variable changes.
        string address() {
            if (base.capturedRange.first.length) return capturedRangeIndex(base, value(operand.index, names));
            if (base.capturedRegisterIndices.length) return capturedRegisterIndex(base, operand.index, names, true, false);
            return value(operand.index, names);
        }
        auto snapshot = fresh();
        if (stmt.annotations.length) {
            line("int " ~ snapshot ~ ";");
            annotate(stmt);
            line("{");
            line(snapshot ~ " = " ~ address() ~ ";");
            line("}");
        } else {
            line("int " ~ snapshot ~ " = " ~ address() ~ ";");
        }
        auto alias_ = Name(base.text ~ "[" ~ snapshot ~ "]", base.type, false, true);
        alias_.scalarSelection = true;
        names[stmt.name] = alias_;
        return true;
    }

    static string capturedRangeIndex(Name view, string raw) {
        return capturedRangeIndex(view.capturedRange, view.capturedRegisterWidth, raw);
    }

    static string capturedRangeIndex(CapturedRange range, size_t extent, string raw) {
        auto index = "int(" ~ raw ~ ")";
        auto normalized = format!"(%s + %s*int(%s < 0))"(index, range.length, index);
        auto valid = format!"int(0 <= %s && %s < %s)"(normalized, normalized, range.length);
        return format!"((%s + %s*%s)*%s + %s*(1-%s))"(range.first, range.step, normalized, valid,
                                                     extent, valid);
    }

    bool captureRangeAlias(Statement stmt, ref Name[string] names) {
        if (stmt.wires.length != 1) return false;
        auto operand = stmt.wires[0];
        auto base = names.get(operand.name, Name.init);
        auto index = operand.index;
        if (index is null && base.capturedRange.first.length) {
            if (stmt.annotations.length) {
                annotate(stmt);
                line("{}");
            }
            names[stmt.name] = base;
            return true;
        }
        if (!base.register || !base.extent || base.capturedRegisterIndices.length ||
            index is null || index.kind != ExprKind.range ||
            !index.arguments.canFind!(item => item !is null && integerConstant(item, names) is null))
            return false;
        auto range = CapturedRange(fresh(), fresh(), fresh(), fresh());
        auto names_ = [range.first, range.step, range.last, range.length];
        if (stmt.annotations.length) {
            foreach (name; names_) line("int " ~ name ~ ";");
            annotate(stmt);
            line("{");
        }
        auto type = stmt.annotations.length ? "" : "int ";
        auto defaults = ["0", "1", format!"%s"(base.extent - 1)];
        foreach (i, part; index.arguments) {
            auto initializer = part is null ? defaults[i] : value(part, names);
            line(type ~ names_[i] ~ " = " ~ initializer ~ ";");
        }
        auto extent = format!"%s"(base.extent);
        auto end = defaults[2];
        if (index.arguments[0] is null) line(range.first ~ " = " ~ end ~ "*int(" ~ range.step ~ " < 0);");
        else line(range.first ~ " += " ~ extent ~ "*int(" ~ range.first ~ " < 0);");
        if (index.arguments[2] is null) line(range.last ~ " = " ~ end ~ "*int(" ~ range.step ~ " >= 0);");
        else line(range.last ~ " += " ~ extent ~ "*int(" ~ range.last ~ " < 0);");
        line(type ~ range.length ~ " = (" ~ range.last ~ " - " ~ range.first ~ ")/" ~ range.step ~ " + 1;");
        auto invalid = format!"(%s < 0 || %s >= %s || %s < 0 || %s >= %s || (%s > 0 && %s > %s) || (%s < 0 && %s < %s))"(
            range.first, range.first, extent, range.last, range.last, extent,
            range.step, range.first, range.last, range.step, range.first, range.last);
        line(range.length ~ " *= 1-int" ~ invalid ~ ";");
        if (stmt.annotations.length) line("}");
        base.capturedRegisterWidth = base.extent;
        base.capturedRange = range;
        base.extent = 0;
        base.qubits = [];
        names[stmt.name] = base;
        return true;
    }

    string capturedRegisterIndex(Name view, Expr index, Name[string] names, bool runtime, bool snapshot) {
        auto indices = view.capturedRegisterIndices;
        if (auto constant = integerConstant(index, names))
            return indices[normalizedIndex(*constant, indices.length, index.span)];
        auto address = "int(" ~ expr(index, names, runtime, snapshot) ~ ")";
        auto normalized = format!"(%s + %s*int(%s < 0))"(address, indices.length, address);
        string[] terms;
        foreach (i, original; indices)
            terms ~= format!"int(%s == %s)*int(%s)"(normalized, i, original);
        terms ~= format!"%s*int(%s < 0 || %s >= %s)"(view.capturedRegisterWidth, normalized, normalized, indices.length);
        auto sum = appender!string();
        void addTerms(string[] part) {
            if (part.length == 1) {
                sum.put(part[0]);
                return;
            }
            auto middle = part.length / 2;
            sum.put("(");
            addTerms(part[0 .. middle]);
            sum.put(" + ");
            addTerms(part[middle .. $]);
            sum.put(")");
        }
        addTerms(terms);
        return sum.data;
    }

    string[] capturedRegisterIndices(Name view, Expr index, Name[string] names, bool runtime, bool snapshot) {
        if (index is null) return view.capturedRegisterIndices;
        if (index.kind == ExprKind.range) {
            auto selected = staticArraySpan(index, view.extent, names);
            if (!selected.length) throw new Diagnostic(index.span, "empty bit or qubit selection");
            string[] result;
            foreach (i; 0 .. selected.length) result ~= view.capturedRegisterIndices[selected.at(i)];
            return result;
        }
        if (index.kind != ExprKind.set) throw new Diagnostic(index.span, "expected a register selection");
        string[] result;
        foreach (part; index.arguments) result ~= capturedRegisterIndex(view, part, names, runtime, snapshot);
        return result;
    }

    bool captureSetAlias(Statement stmt, ref Name[string] names) {
        if (stmt.wires.length != 1) return false;
        auto operand = stmt.wires[0];
        auto base = names.get(operand.name, Name.init);
        auto index = operand.index;
        if (!base.register || !base.extent || (base.type != Type.qubit && base.type != Type.bit)) return false;
        if (index is null || index.kind == ExprKind.range) {
            if (!base.capturedRegisterIndices.length) return false;
            base.capturedRegisterIndices = capturedRegisterIndices(base, index, names, true, false);
            base.extent = base.capturedRegisterIndices.length;
            if (stmt.annotations.length) {
                annotate(stmt);
                line("{}");
            }
            names[stmt.name] = base;
            return true;
        }
        if (index.kind != ExprKind.set || !base.capturedRegisterIndices.length &&
            !index.arguments.canFind!(item => integerConstant(item, names) is null)) return false;
        if (index.arguments.length > base.extent) throw new Diagnostic(index.span, "index set is larger than its register");
        countExpansion(stmt.span, index.arguments.length);
        string[] captured;
        foreach (item; index.arguments) captured ~= fresh();
        if (stmt.annotations.length) {
            foreach (name; captured) line("int " ~ name ~ ";");
            annotate(stmt);
            line("{");
        }
        foreach (i, item; index.arguments) {
            auto address = base.capturedRegisterIndices.length ?
                capturedRegisterIndex(base, item, names, true, false) : value(item, names);
            line((stmt.annotations.length ? "" : "int ") ~ captured[i] ~ " = " ~ address ~ ";");
        }
        if (stmt.annotations.length) line("}");
        if (!base.capturedRegisterIndices.length) base.capturedRegisterWidth = base.extent;
        base.capturedRegisterIndices = captured;
        base.extent = captured.length;
        base.qubits = [];
        names[stmt.name] = base;
        return true;
    }

    bool captureConcatAlias(Statement stmt, ref Name[string] names) {
        if (stmt.wires.length < 2) return false;
        auto type = names.get(stmt.wires[0].name, Name.init).type;
        if (type != Type.bit && type != Type.qubit) return false;
        struct Part {
            Name base;
            Reference operand;
            size_t offset, rootWidth;
        }
        Part[] parts;
        size_t[string] offsets;
        string[] roots;
        size_t width, entries;
        bool capture;
        foreach (operand; stmt.wires) {
            auto base = names.get(operand.name, Name.init);
            if (!base.text.length || base.type != type || base.arrayShape.length || base.scalarSelection ||
                base.capturedRange.first.length || operand.index !is null && !base.register) return false;
            auto count = selectedExtent(operand, names);
            if (!count) return false;
            auto rootWidth = base.capturedRegisterIndices.length ? base.capturedRegisterWidth :
                             base.register ? base.extent : 1;
            if (!rootWidth) return false;
            if (base.text !in offsets) {
                offsets[base.text] = width;
                roots ~= base.text;
                width += rootWidth;
            }
            entries += count;
            auto index = operand.index;
            capture |= base.capturedRegisterIndices.length != 0 ||
                scalarIndex(index) && integerConstant(index, names) is null ||
                index !is null && index.kind == ExprKind.set &&
                index.arguments.canFind!(item => integerConstant(item, names) is null);
            parts ~= Part(base, operand, offsets[base.text], rootWidth);
        }
        if (!capture) return false;
        if (width > 1_000_000) throw new Diagnostic(stmt.span, "alias exceeds one million entries");
        countExpansion(stmt.span, entries);
        auto root = fresh();
        line("let " ~ root ~ " = " ~ roots.join(" ++ ") ~ ";");

        string[] selected, annotated;
        if (stmt.annotations.length) {
            foreach (_; 0 .. entries) {
                auto slot = fresh();
                annotated ~= slot;
                line("int " ~ slot ~ ";");
            }
            annotate(stmt);
            line("{");
        }
        void append(string address, bool constant) {
            if (annotated.length) {
                auto slot = annotated[selected.length];
                line(slot ~ " = " ~ address ~ ";");
                selected ~= slot;
            } else if (constant) selected ~= address;
            else {
                auto slot = fresh();
                line("int " ~ slot ~ " = " ~ address ~ ";");
                selected ~= slot;
            }
        }
        void runtimeAddress(Part part, string expression) {
            auto captured = fresh();
            line("int " ~ captured ~ " = " ~ expression ~ ";");
            auto span = CapturedRange(format!"%s"(part.offset), "1", "", format!"%s"(part.rootWidth));
            append(capturedRangeIndex(span, width, captured), false);
        }
        foreach (part; parts) {
            auto base = part.base;
            auto index = part.operand.index;
            if (index is null || index.kind == ExprKind.range) {
                auto extent = base.register ? base.extent : 1;
                auto positions = index is null ? IndexSpan(0, 1, extent) : staticArraySpan(index, extent, names);
                foreach (i; 0 .. positions.length) {
                    auto ordinal = positions.at(i);
                    if (base.capturedRegisterIndices.length) runtimeAddress(part, base.capturedRegisterIndices[ordinal]);
                    else append(format!"%s"(part.offset + ordinal), true);
                }
                continue;
            }
            if (index.kind != ExprKind.set && !scalarIndex(index))
                throw new Diagnostic(index.span, "expected a register index or selection");
            foreach (item; index.kind == ExprKind.set ? index.arguments : [index]) {
                if (base.capturedRegisterIndices.length)
                    runtimeAddress(part, capturedRegisterIndex(base, item, names, true, false));
                else if (auto constant = integerConstant(item, names))
                    append(format!"%s"(part.offset + normalizedIndex(*constant, base.extent, item.span)), true);
                else runtimeAddress(part, value(item, names));
            }
        }
        if (annotated.length) line("}");
        auto alias_ = Name(root, type, true);
        alias_.extent = selected.length;
        alias_.capturedRegisterIndices = selected;
        alias_.capturedRegisterWidth = width;
        names[stmt.name] = alias_;
        return true;
    }

    static void validateGateBody(Statement[] body) {
        foreach (item; body) {
            if (![Op.gate, Op.barrier, Op.delay, Op.nop, Op.pragma_, Op.for_, Op.block].canFind(item.op))
                throw new Diagnostic(item.span, "a gate definition needs a unitary body");
            foreach (wire; item.wires)
                if (wire.name.isPhysical) throw new Diagnostic(wire.span, "a gate definition cannot use a physical qubit");
            validateGateBody(item.body);
        }
    }

    string loopDomain(Statement stmt, Name[string] names, bool inverse = false) {
        if (stmt.collection !is null) {
            if (inverse) throw new Diagnostic(stmt.span, "an inverse gate loop needs a range or a set");
            return value(stmt.collection, names);
        }
        if (stmt.loopValues.length) {
            auto items = expressionList(stmt.loopValues, names, true);
            if (inverse) items.reverse();
            return "{" ~ items.join(", ") ~ "}";
        }
        auto first = expr(stmt.first, names), last = expr(stmt.last, names);
        auto step = expr(stmt.step, names);
        if (!inverse) return "[" ~ first ~ ":" ~ (step.length ? step ~ ":" : "") ~ last ~ "]";
        if (!step.length) return "[" ~ last ~ ":-1:" ~ first ~ "]";
        // Move the final bound onto the original stride, including for empty ranges.
        auto stride = "int(" ~ step ~ ")";
        auto delta = "(int(" ~ last ~ ")-int(" ~ first ~ "))";
        auto remainder = "((" ~ delta ~ "%" ~ stride ~ "+" ~ stride ~ ")%" ~ stride ~ ")";
        return "[int(" ~ last ~ ")-" ~ remainder ~ ":-" ~ stride ~ ":" ~ first ~ "]";
    }

    static bool containsReturn(Statement[] statements) {
        foreach (stmt; statements) {
            if (stmt.op == Op.return_ || containsReturn(stmt.body) || containsReturn(stmt.alternative)) return true;
            foreach (arm; stmt.cases) if (containsReturn(arm.body)) return true;
        }
        return false;
    }

    static bool alwaysReturns(Statement[] statements) {
        foreach (stmt; statements) {
            if (stmt.op == Op.return_ || stmt.op == Op.end_) return true;
            if (stmt.op == Op.block && alwaysReturns(stmt.body)) return true;
            if (stmt.op == Op.if_ && alwaysReturns(stmt.body) && alwaysReturns(stmt.alternative)) return true;
            if (stmt.op == Op.switch_ && stmt.hasDefault && alwaysReturns(stmt.alternative)) {
                bool allArms = true;
                foreach (arm; stmt.cases) allArms &= alwaysReturns(arm.body);
                if (allArms) return true;
            }
            if (stmt.op == Op.break_ || stmt.op == Op.continue_) return false;
        }
        return false;
    }

    bool hasCall(Expr e) {
        if (e is null) return false;
        if (e.kind == ExprKind.call)
            if (auto definition = e.text in definitions)
                if (definition.node.op != Op.extern_ || captureExternValues && definition.node.returnsValue) return true;
        if (hasCall(e.left) || hasCall(e.right)) return true;
        foreach (argument; e.arguments)
            if (hasCall(argument)) return true;
        return false;
    }

    string value(Expr e, Name[string] names) {
        return expr(e, names, true);
    }

    void enter(Span span, string name) {
        if (callStack.length >= 32 || callStack.canFind(name))
            throw new Diagnostic(span, "recursive or excessively nested call to " ~ name);
        callStack ~= name;
    }

    PhaseScale phaseScale(Expr e, Name[string] names) {
        if (!optimizeControls || e is null) return PhaseScale.unknown;
        while (e.kind == ExprKind.unary && e.text == "-") e = e.left;
        if (e.kind == ExprKind.name && e.text in names) return names[e.text].phaseScale;
        if ("pi" in names || "π" in names || "tau" in names || "τ" in names) return PhaseScale.unknown;
        return scaleOf(literalPhase(e));
    }

    static PhaseScale scaleOf(Angle angle) {
        import std.math : isFinite;
        if (!angle.exact) return isFinite(angle.radians) ? PhaseScale.finer : PhaseScale.unknown;
        if ((angle.turnsOfPi * Rational(2)).isInteger()) return PhaseScale.half;
        if ((angle.turnsOfPi * Rational(4)).isInteger()) return PhaseScale.quarter;
        return PhaseScale.finer;
    }

    bool preferPhaseFlag(PhaseScale scale) const {
        // Halving odd quarters is exact on a sqrt(T) target. Three
        // sqrt(T)s tie a unitary flag on weighted cost, but MBU wins.
        return scale == PhaseScale.finer || scale == PhaseScale.quarter && (!sqrtT || useMBU);
    }

    BigInt* integerConstant(Expr value, Name[string] names) {
        if (value is null) return null;
        switch (value.kind) {
            case ExprKind.integer: return new BigInt(integerLiteral(value.text, value.span));
            case ExprKind.name: return names.get(value.text, Name.init).constantInteger;
            case ExprKind.call:
                if (value.arguments.length == 2 && (value.text == "pow" || value.text == "mod") &&
                    visibleDefinition(value.text, value.span) is null) {
                    auto lhs = integerConstant(value.arguments[0], names), rhs = integerConstant(value.arguments[1], names);
                    if (lhs is null || rhs is null) return null;
                    if (value.text == "mod") return *rhs == 0 ? null : new BigInt(*lhs % *rhs);
                    return *rhs < 0 ? null : new BigInt(integerPower(*lhs, *rhs));
                }
                if (value.text != "sizeof" || !value.arguments.length || value.arguments.length > 2 ||
                    value.arguments[0].kind != ExprKind.name) return null;
                auto actual = names.get(value.arguments[0].text, Name.init);
                auto axis = value.arguments.length == 1 ? new BigInt(0) : integerConstant(value.arguments[1], names);
                if (axis is null || *axis < 0 || *axis >= actual.arrayShape.length) return null;
                auto selected = cast(size_t)axis.toLong();
                if (actual.capturedArrayRanges.length) {
                    foreach (i, root; actual.arrayView) if (root.retained) {
                        if (selected-- != 0) continue;
                        if (actual.capturedArrayRanges[i].first.length) return null;
                        break;
                    }
                }
                return new BigInt(actual.arrayShape[cast(size_t)axis.toLong()]);
            case ExprKind.unary:
                if (value.text != "-") return null;
                auto operand = integerConstant(value.left, names);
                return operand is null ? null : new BigInt(-*operand);
            case ExprKind.binary:
                auto lhs = integerConstant(value.left, names), rhs = integerConstant(value.right, names);
                if (lhs is null || rhs is null) return null;
                switch (value.text) {
                    case "+": return new BigInt(*lhs + *rhs);
                    case "-": return new BigInt(*lhs - *rhs);
                    case "*": return new BigInt(*lhs * *rhs);
                    case "/": return *rhs == 0 ? null : new BigInt(*lhs / *rhs);
                    case "**": return *rhs < 0 ? null : new BigInt(integerPower(*lhs, *rhs));
                    default: return null;
                }
            default: return null;
        }
    }

    long integerModifier(GateModifier modifier, Name[string] names) {
        if (modifier.parameter is null) return 1;
        auto value = integerConstant(modifier.parameter, names);
        if (value is null || *value < -1_000_000 || *value > 1_000_000)
            throw new Diagnostic(modifier.span, modifier.name ~ " needs a bounded constant integer");
        return value.toLong();
    }

    bool integerExpression(Expr expression, Name[string] names) {
        bool integerType(Type type) { return type == Type.int_ || type == Type.uint_; }
        switch (expression.kind) {
            case ExprKind.integer: return true;
            case ExprKind.cast_: return !expression.castDimensions.length && integerType(expression.castType);
            case ExprKind.name:
                return integerType(names.get(expression.text, Name.init).type);
            case ExprKind.index:
                auto binding = names.get(expression.text, Name.init);
                return integerType(binding.type) && binding.arrayShape.length && axes(expression.right).length == binding.arrayShape.length &&
                    !axes(expression.right).canFind!(index => index.kind == ExprKind.range || index.kind == ExprKind.set);
            case ExprKind.unary:
                return expression.text != "!" && integerExpression(expression.left, names);
            case ExprKind.binary:
                return ["+", "-", "*", "/", "%", "**", "&", "|", "^", "<<", ">>"].canFind(expression.text) &&
                    integerExpression(expression.left, names) && integerExpression(expression.right, names);
            case ExprKind.call:
                if (expression.text == "sizeof" || expression.text == "popcount") return true;
                auto definition = visibleDefinition(expression.text, expression.span);
                return definition !is null && definition.node.returnsValue && integerType(definition.node.type);
            default: return false;
        }
    }

    static bool vectorOperand(Reference operand, Name[string] names) {
        if (operand.index is null) return names.get(operand.name, Name.init).register;
        return operand.index.kind == ExprKind.range || operand.index.kind == ExprKind.set;
    }

    size_t registerExtent(Expr expression, Name[string] names) {
        auto width = integerConstant(expression, names);
        return width is null || *width <= 0 || *width > int.max ? 0 : cast(size_t)width.toLong();
    }

    size_t[] arrayShape(Expr[] expressions, Name[string] names) {
        size_t[] shape;
        foreach (expression; expressions) {
            auto value = integerConstant(expression, names);
            if (value is null || *value < 0 || *value > 1_000_000) return null;
            shape ~= cast(size_t)value.toLong();
        }
        return shape;
    }

    size_t elementWidth(Expr expression, Name[string] names) {
        if (expression is null) return 0;
        auto width = registerExtent(expression, names);
        return width ? width : size_t.max;
    }

    static string arrayElementType(Name array) {
        return sizedTypeName(array.type, array.elementWidth ? format!"%s"(array.elementWidth) : "");
    }

    static ArrayAxis[] rootAxes(Name array) {
        if (array.arrayView.length) return array.arrayView;
        auto result = new ArrayAxis[array.arrayShape.length];
        foreach (i, extent; array.arrayShape) result[i] = ArrayAxis(extent, IndexSpan(0, 1, extent), true);
        return result;
    }

    static size_t normalizedIndex(BigInt value, size_t width, Span span) {
        if (value < 0) value += width;
        if (value < 0 || value >= width) throw new Diagnostic(span, "array view index out of range");
        return cast(size_t)value.toLong();
    }

    IndexSpan staticArraySpan(Expr item, size_t extent, Name[string] names) {
        if (item.kind == ExprKind.set) throw new Diagnostic(item.span, "classical arrays use integer indices or ranges");
        long endpoint(Expr value) {
            auto index = integerConstant(value, names);
            if (index is null) throw new Diagnostic(value.span, "array view bounds must be static integers");
            return cast(long)normalizedIndex(*index, extent, value.span);
        }
        if (item.kind != ExprKind.range) return IndexSpan(endpoint(item), 1, 1);
        auto parts = item.arguments;
        auto stride = parts[1] is null ? new BigInt(1) : integerConstant(parts[1], names);
        if (stride is null || *stride == 0 || *stride < long.min || *stride > long.max)
            throw new Diagnostic(item.span, "array view step must be a nonzero static integer");
        if (!extent && parts[0] is null && parts[2] is null) return IndexSpan.init;
        auto last = cast(long)extent - 1;
        auto firstIndex = parts[0] is null ? (*stride > 0 ? 0 : last) : endpoint(parts[0]);
        auto lastIndex = parts[2] is null ? (*stride > 0 ? last : 0) : endpoint(parts[2]);
        return IndexSpan.inclusive(firstIndex, stride.toLong(), lastIndex);
    }

    Name borrowArray(Expr argument, Name[string] names) {
        if (argument.kind != ExprKind.name && argument.kind != ExprKind.index)
            throw new Diagnostic(argument.span, "array parameter requires an array reference");
        auto array = visibleName(argument.text, argument.span, names);
        if (argument.kind == ExprKind.name || !array.arrayShape.length) return array;
        auto indices = axes(argument.right);
        if (indices.length > array.arrayShape.length)
            throw new Diagnostic(argument.span, "array parameter requires an array reference");
        ArraySection section;
        size_t nextAxis;
        auto captured = array.capturedArrayIndices.dup;
        auto ranges = array.capturedArrayRanges.dup;
        auto roots = rootAxes(array);
        foreach (i, axis; roots) {
            if (axis.retained && nextAxis < indices.length) {
                auto index = indices[nextAxis++];
                auto range = ranges.length ? ranges[i] : CapturedRange.init;
                if (index.kind == ExprKind.range && dynamicArrayRange(range, index, names)) {
                    if (!ranges.length) ranges.length = roots.length;
                    ranges[i] = captureArrayRange(array.text, i, roots.length, axis, range, index, names, true, false);
                } else if (scalarIndex(index) && (range.first.length || integerConstant(index, names) is null)) {
                    auto raw = value(index, names);
                    auto address = fresh();
                    line("int " ~ address ~ " = " ~ raw ~ ";");
                    if (!captured.length) captured.length = roots.length;
                    captured[i] = range.first.length ? capturedRangeIndex(range, axis.extent, address) :
                                                     arrayIndexText(axis, address);
                    if (ranges.length) ranges[i] = CapturedRange.init;
                    // Keep the possible root indices for overlap validation.
                } else axis.indices = axis.indices.within(staticArraySpan(index, axis.indices.length, names));
                axis.retained = index.kind == ExprKind.range;
            }
            section.append(axis);
        }
        array.arrayShape = section.shape;
        array.arrayView = section.axes;
        array.capturedArrayIndices = captured;
        array.capturedArrayRanges = ranges;
        return array;
    }

    bool dynamicArrayRange(CapturedRange parent, Expr selection, Name[string] names) {
        return parent.first.length ||
            selection.arguments.canFind!(item => item !is null && integerConstant(item, names) is null);
    }

    static string rangeText(CapturedRange range) {
        return range.first ~ ":" ~ range.step ~ ":" ~ range.last;
    }

    CapturedRange captureArrayRange(string root, size_t dimension, size_t rank, ArrayAxis axis,
                                   CapturedRange parent, Expr selection, Name[string] names,
                                   bool runtime, bool snapshot) {
        auto parts = selection.arguments;
        if (parent.first.length && !parts[0] && !parts[1] && !parts[2]) return parent;
        if (!parent.first.length) {
            auto base = axis.indices;
            parent = CapturedRange(format!"%s"(base.first), format!"%s"(base.step), "", format!"%s"(base.length));
        }
        auto first = fresh(), stride = fresh(), last = fresh();
        line("int " ~ first ~ " = " ~ (parts[0] is null ? "0" : expr(parts[0], names, runtime, snapshot)) ~ ";");
        line("int " ~ stride ~ " = " ~ (parts[1] is null ? "1" : expr(parts[1], names, runtime, snapshot)) ~ ";");
        line("int " ~ last ~ " = " ~ (parts[2] is null ? "0" : expr(parts[2], names, runtime, snapshot)) ~ ";");
        if (parts[0] is null) line(first ~ " = (" ~ parent.length ~ "-1)*int(" ~ stride ~ " < 0);");
        if (parts[2] is null) line(last ~ " = (" ~ parent.length ~ "-1)*int(" ~ stride ~ " > 0);");
        auto range = CapturedRange(fresh(), fresh(), fresh(), fresh());
        line("int " ~ range.first ~ " = " ~ capturedRangeIndex(parent, axis.extent, first) ~ ";");
        line("int " ~ range.last ~ " = " ~ capturedRangeIndex(parent, axis.extent, last) ~ ";");
        line("int " ~ range.step ~ " = " ~ parent.step ~ "*" ~ stride ~ ";");
        auto subscripts = new string[rank];
        subscripts[] = ":";
        subscripts[dimension] = rangeText(range);
        line(format!"int %s = int(sizeof(%s[%s], %s));"(range.length, root, subscripts.join(", "), dimension));
        return range;
    }

    static bool hasDynamicArrayRange(Name array) {
        return array.capturedArrayRanges.canFind!(range => range.first.length != 0);
    }

    static bool overlappingArrays(Name a, Name b) {
        auto right = rootAxes(b);
        foreach (i, axis; rootAxes(a))
            if (!axis.indices.overlaps(right[i].indices)) return false;
        return true;
    }

    static string rangeText(ArrayAxis axis) {
        auto range = axis.indices;
        if (range.first == 0 && range.step == 1 && range.length == axis.extent) return ":";
        if (!range.length) return "1:0";
        if (range.step == 1) return format!"%s:%s"(range.first, range.at(range.length - 1));
        return format!"%s:%s:%s"(range.first, range.step, range.at(range.length - 1));
    }

    static string arrayIndexText(ArrayAxis axis, string raw) {
        auto range = axis.indices;
        if (range.first == 0 && range.step == 1 && range.length == axis.extent) return raw;
        if (!range.length) return format!"%s"(axis.extent);
        // Move a runtime index outside the root array when it is outside the view.
        auto address = "int(" ~ raw ~ ")";
        auto normalized = format!"(%s + %s*int(%s < 0))"(address, range.length, address);
        return format!"(%s + %s*(%s %% %s) + %s*int(%s < -%s || %s >= %s))"(
            range.first, range.step, normalized, range.length, 2*axis.extent,
            address, range.length, address, range.length);
    }

    string renderArrayView(Name view, Expr index, Span span, Name[string] names, bool runtime, bool snapshot) {
        auto subscripts = axes(index);
        if (subscripts.length > view.arrayShape.length + 1)
            throw new Diagnostic(span, "array view has too many indices");
        string[] selected;
        size_t i;
        foreach (axisIndex, axis; view.arrayView) {
            auto dynamicRange = view.capturedArrayRanges.length ? view.capturedArrayRanges[axisIndex] : CapturedRange.init;
            if (!axis.retained) {
                auto captured = view.capturedArrayIndices.length ? view.capturedArrayIndices[axisIndex] : "";
                selected ~= captured.length ? captured : format!"%s"(axis.indices.first);
            }
            else if (i == subscripts.length)
                selected ~= dynamicRange.first.length ? rangeText(dynamicRange) : rangeText(axis);
            else {
                auto item = subscripts[i++];
                auto range = axis.indices;
                if (item.kind == ExprKind.range && dynamicArrayRange(dynamicRange, item, names)) {
                    auto slice = captureArrayRange(view.text, axisIndex, view.arrayView.length, axis, dynamicRange, item,
                                                   names, runtime, snapshot);
                    selected ~= rangeText(slice);
                } else if (dynamicRange.first.length && scalarIndex(item)) {
                    auto raw = expr(item, names, runtime, snapshot);
                    if (item.kind != ExprKind.name && integerConstant(item, names) is null) {
                        auto address = fresh();
                        line("int " ~ address ~ " = " ~ raw ~ ";");
                        raw = address;
                    }
                    selected ~= capturedRangeIndex(dynamicRange, axis.extent, raw);
                } else if (item.kind == ExprKind.range || item.kind == ExprKind.set) {
                    axis.indices = range.within(staticArraySpan(item, range.length, names));
                    selected ~= rangeText(axis);
                } else if (auto constant = integerConstant(item, names)) {
                    selected ~= format!"%s"(range.at(normalizedIndex(*constant, range.length, item.span)));
                } else selected ~= arrayIndexText(axis, expr(item, names, runtime, snapshot));
            }
        }
        auto elementBits = i == subscripts.length ? "" : "[" ~ expr(subscripts[i], names, runtime, snapshot) ~ "]";
        return view.text ~ "[" ~ selected.join(", ") ~ "]" ~ elementBits;
    }

    size_t selectedExtent(Reference operand, Name[string] names) {
        auto actual = names.get(operand.name, Name.init);
        auto index = operand.index;
        if (index is null) return actual.register ? actual.extent : 1;
        if (index.kind == ExprKind.set) return index.arguments.length;
        if (index.kind != ExprKind.range) return 1;
        if (!actual.extent) return 0;
        auto endpoints = index.arguments;
        auto step = endpoints[1] is null ? new BigInt(1) : integerConstant(endpoints[1], names);
        if (step is null || *step == 0) return 0;
        auto lastIndex = cast(long)actual.extent - 1;
        auto first = endpoints[0] is null ? new BigInt(*step > 0 ? 0 : lastIndex) :
                                           integerConstant(endpoints[0], names);
        auto last = endpoints[2] is null ? new BigInt(*step > 0 ? lastIndex : 0) :
                                          integerConstant(endpoints[2], names);
        if (first is null || last is null) return 0;
        auto a = *first < 0 ? *first + actual.extent : *first;
        auto b = *last < 0 ? *last + actual.extent : *last;
        if (a < 0 || a > lastIndex || b < 0 || b > lastIndex) return 0;
        if (*step < 0 ? b > a : b < a) return 0;
        return cast(size_t)((b - a) / *step + 1).toLong();
    }

    QubitRegion[] quantumRegions(Reference operand, Name[string] names) {
        if (operand.name.isPhysical) {
            auto address = integerLiteral(operand.name[1 .. $], operand.span);
            if (address < 0 || address >= int.max) throw new Diagnostic(operand.span, "physical qubit address is out of range");
            return [QubitRegion("$", IndexSpan(address.toLong(), 1, 1))];
        }
        auto actual = names.get(operand.name, Name.init);
        if (!actual.qubits.length || operand.index is null) return actual.qubits;
        auto width = actual.register ? actual.extent : 1;
        auto index = operand.index;
        if (!width) return null;
        if (index.kind == ExprKind.range) {
            foreach (endpoint; index.arguments)
                if (endpoint !is null && integerConstant(endpoint, names) is null) return null;
            return selectQubits(actual.qubits, staticArraySpan(index, width, names));
        }
        auto items = index.kind == ExprKind.set ? index.arguments : [index];
        QubitRegion[] result;
        foreach (item; items) {
            auto position = integerConstant(item, names);
            if (position is null) return null;
            auto selected = normalizedIndex(*position, width, item.span);
            result ~= selectQubits(actual.qubits, IndexSpan(cast(long)selected, 1, 1));
        }
        return result;
    }

    static QubitRegion[] selectQubits(QubitRegion[] view, IndexSpan selection) {
        if (!selection.length) return [];
        QubitRegion[] result;
        long start;
        auto direction = selection.step > 0 ? 1 : -1;
        auto stride = selection.step * direction;
        auto first = selection.first * direction;
        auto last = cast(long)selection.at(selection.length - 1) * direction;
        foreach (part; view) {
            auto end = start + cast(long)part.indices.length - 1;
            auto lo = direction > 0 ? start : -end;
            auto hi = direction > 0 ? end : -start;
            if (lo <= last && hi >= first) {
                auto from = (max(lo, first) - first + stride - 1) / stride;
                auto to = (min(hi, last) - first) / stride;
                if (from <= to) {
                    auto local = cast(long)selection.at(cast(size_t)from) - start;
                    auto length = cast(size_t)(to - from + 1);
                    result ~= QubitRegion(part.registerName, part.indices.within(IndexSpan(local, selection.step, length)));
                }
            }
            start = end + 1;
        }
        if (direction < 0) result.reverse();
        return result;
    }

    void emitGate(Statement stmt, Name[string] names, Control[] inherited = null, bool inverse = false) {
        auto definition = visibleDefinition(stmt.name, stmt.span);
        if (definition !is null && definition.node.op == Op.subroutine) {
            // Early OpenQASM examples separate classical arguments from
            // quantum operands even when calling a subroutine.
            if (inherited.length || inverse || stmt.modifier.length || stmt.modifiers.length || stmt.size !is null ||
                callStack.length && definitions[callStack[$-1]].node.op == Op.gateDef)
                throw new Diagnostic(stmt.span, "a subroutine call cannot use gate modifiers or timing syntax");
            auto arguments = stmt.arguments.dup;
            foreach (operand; stmt.wires) {
                auto name = new Expr(ExprKind.name, operand.span, operand.name);
                arguments ~= operand.index is null ? name :
                    new Expr(ExprKind.index, operand.span, operand.name, name, operand.index);
            }
            expandSubroutine(stmt.span, *definition, arguments, names);
            return;
        }
        auto controls = inherited.dup;
        size_t first;
        long repetitions = 1;
        auto modifiers = stmt.modifiers;
        if (stmt.modifier.length) modifiers = [GateModifier(stmt.span, stmt.modifier)];
        Expr[] exponents;
        foreach (modifier; modifiers) if (modifier.name == "pow") exponents ~= modifier.parameter;
        auto variablePower = exponents.canFind!(exponent => integerConstant(exponent, names) is null);
        auto repeatedPower = variablePower && !exponents.canFind!(exponent => !integerExpression(exponent, names));
        if (!variablePower) exponents = null;
        auto inheritedInverse = inverse;
        foreach (modifier; modifiers) {
            switch (modifier.name) {
                case "inv": inverse = !inverse; break;
                case "pow":
                    if (variablePower) break;
                    repetitions *= integerModifier(modifier, names);
                    if (repetitions < -1_000_000 || repetitions > 1_000_000)
                        throw new Diagnostic(modifier.span, "gate power exceeds one million repetitions");
                    break;
                case "ctrl", "negctrl":
                    auto count = integerModifier(modifier, names);
                    if (count <= 0 || cast(ulong)count > stmt.wires.length - first)
                        throw new Diagnostic(modifier.span, "invalid number of control operands");
                    foreach (operand; stmt.wires[first .. first + count]) {
                        auto vector = vectorOperand(operand, names);
                        controls ~= Control(refText(operand, names), modifier.name == "negctrl", vector,
                                            vector ? selectedExtent(operand, names) : 1);
                    }
                    first += count;
                    break;
                default: assert(0);
            }
        }
        if (repetitions < 0) {
            inverse = !inverse;
            repetitions = -repetitions;
        }
        // Accept the common variadic spelling only on explicit request.
        // A user-defined gate named mcx always takes precedence.
        bool variadic = lowerMCX && definition is null && stmt.name == "mcx";
        if (variadic) {
            if (stmt.arguments.length || stmt.wires.length - first < 2)
                throw new Diagnostic(stmt.span, "mcx needs controls followed by a target");
            foreach (operand; stmt.wires[first .. $-1]) {
                auto vector = vectorOperand(operand, names);
                controls ~= Control(refText(operand, names), false, vector,
                                    vector ? selectedExtent(operand, names) : 1);
            }
            first = stmt.wires.length - 1;
        }
        auto operands = stmt.wires[first .. $];
        bool runtime = !callStack.length || definitions[callStack[$-1]].node.op != Op.gateDef;
        string[] parameters;
        {
            auto prior = captureExternValues;
            captureExternValues = specializeExternAngles;
            scope(exit) captureExternValues = prior;
            parameters = expressionList(exponents ~ stmt.arguments, names, runtime);
        }
        auto arguments = parameters[exponents.length .. $];
        if (definition !is null && definition.node.op == Op.extern_)
            throw new Diagnostic(stmt.span, "an extern cannot be used as a quantum gate");
        auto gateName = variadic ? "x" : program.qasm2 && stmt.name == "cu1" ? "cp" : stmt.name;
        if (gateName == "U" && legacyU) gateName = "u3";
        if (optimizeControls && definition is null && arguments.length == 1 &&
            (controls.length || gateName == "cp" || gateName == "cu1" || gateName == "cphase") &&
            !("pi" in names) && !("π" in names)) {
            // Only recognize unshadowed literal constants. Other expressions
            // retain their normal evaluation, including parameter bindings.
            auto literal = arguments[0];
            if (literal == "pi" || literal == "π") arguments[0] = piLiteral;
            else foreach (divisor; ["2", "4", "8"]) {
                if (literal == "(pi / " ~ divisor ~ ")" || literal == "(π / " ~ divisor ~ ")")
                    arguments[0] = piLiteral ~ "/" ~ divisor;
            }
        }
        if (program.qasm2 && gateName == "cu3") {
            gateName = "cu";
            arguments ~= "0";
        }
        auto scale = definition is null && arguments.length == 1 &&
            ["cp", "cu1", "cphase", "p", "phase", "u1", "gphase"].canFind(gateName) ?
            phaseScale(stmt.arguments[0], names) : PhaseScale.unknown;
        auto duration = expr(stmt.size, names);
        if (duration.length && definition is null && !modifiers.length && !controls.length && !inverse) {
            writeGate(gateName, arguments, wires(operands, names), "", duration);
            return;
        }
        if (duration.length) {
            line("box[" ~ duration ~ "] {");
            if (stmt.wires.length) line("barrier " ~ wires(stmt.wires, names).join(", ") ~ ";");
        }
        scope(exit) if (duration.length) line("}");
        if (definition is null && (modifiers.length || controls.length || inverse)) {
            Signature spec;
            if (!signature(gateName, spec) || spec.wires != operands.length || spec.arguments != arguments.length)
                throw new Diagnostic(stmt.span, "invalid modified gate signature for " ~ gateName);
        }
        const vectorControl = controls.canFind!(control => control.vector);
        const vectorTarget = operands.canFind!(operand => vectorOperand(operand, names));
        const controlledMulti = definition is null && controls.length == 1 && operands.length > 1;
        // A scalar scratch flag cannot be broadcast along with a register.
        // Expand statically sized lanes only when they will use that flag.
        const phaseLanes = optimizeControls && (vectorControl || vectorTarget) && definition is null &&
            !variablePower && repetitions == 1 && isPhasePair(canonicalName(gateName), controls.length,
                operands.length, arguments.length, scale) &&
            !controls.canFind!(c => c.vector && !c.width) &&
            !operands.canFind!(op => vectorOperand(op, names) && !selectedExtent(op, names)) &&
            reserveAncillas(1);
        const symbolicBroadcast = controlledMulti &&
            (controls[0].vector && !controls[0].width ||
             operands.canFind!(operand => vectorOperand(operand, names) && !selectedExtent(operand, names)));
        void invoke(Reference[] actual, Control[] selected, Name[string] scope_) {
            if (variablePower && !repeatedPower) {
                auto name = canonicalName(gateName);
                auto exponents_ = parameters[0 .. exponents.length];
                if (definition !is null) {
                    retainPoweredGate(*definition, stmt.span, arguments.length, actual.length);
                    writeEulerPower(stmt.name, arguments, wires(actual, scope_), selected,
                                    modifiers, exponents_, inheritedInverse, stmt.span);
                } else {
                    auto targets = wires(actual, scope_);
                    if (name == "cu3") {
                        writeEulerPower("u3", arguments, targets[1 .. 2], selected ~ Control(targets[0]),
                                        modifiers, exponents_, inheritedInverse, stmt.span);
                    } else if (name == "cu") {
                        writeEulerPower(name, arguments, targets[1 .. 2], selected ~ Control(targets[0]),
                                        modifiers, exponents_, inheritedInverse, stmt.span);
                    } else if (eulerGate(name) || poweredMatrixGate(name)) {
                        writeEulerPower(name, arguments, targets, selected, modifiers, exponents_, inheritedInverse, stmt.span);
                    } else {
                        countExpansion(stmt.span, 1);
                        poweredGate(name, arguments, targets, selected, modifiers, exponents_, inheritedInverse, stmt.span);
                    }
                }
            } else if (repeatedPower) {
                repeatGate(parameters[0 .. exponents.length], inverse, stmt.span, (adjoint) {
                    if (definition !is null)
                        inlineGate(stmt, *definition, scope_, actual, arguments, selected, adjoint, 1);
                    else builtinGate(gateName, arguments, wires(actual, scope_), selected, adjoint, stmt.span, false, scale);
                });
            } else if (definition !is null) {
                inlineGate(stmt, *definition, scope_, actual, arguments, selected, inverse, repetitions);
            } else foreach (_; 0 .. repetitions) {
                if (stmt.modifiers.length) countExpansion(stmt.span, 1);
                builtinGate(gateName, arguments, wires(actual, scope_), selected, inverse, stmt.span, symbolicBroadcast || (vectorControl || vectorTarget) && !phaseLanes && !controlledMulti &&
                            controls.length <= 1 && !variablePower && repetitions == 1, scale);
            }
        }
        if ((vectorControl || vectorTarget) && (phaseLanes || variablePower || controls.length > 1 || repetitions != 1 ||
            definition !is null && vectorControl || controlledMulti && !symbolicBroadcast))
            broadcast(stmt.span, operands, controls, names, &invoke);
        else invoke(operands, controls, names);
    }

    void broadcast(Span span, Reference[] operands, Control[] controls, Name[string] names,
                   scope void delegate(Reference[], Control[], Name[string]) invoke) {
        auto child = names.dup;
        auto targetAliases = new string[operands.length];
        auto targets = new size_t[operands.length];
        auto controlAliases = new string[controls.length];
        size_t copies = 1;
        foreach (i, operand; operands) {
            auto vector = vectorOperand(operand, names);
            targets[i] = vector ? selectedExtent(operand, names) : 1;
            if (!targets[i]) throw new Diagnostic(operand.span, "gate broadcast needs a known nonempty register");
            copies = max(copies, targets[i]);
            if (vector) {
                auto alias_ = fresh();
                targetAliases[i] = alias_;
                child[alias_] = Name(alias_, Type.qubit, true);
                child[alias_].extent = targets[i];
                line("let " ~ alias_ ~ " = " ~ refText(operand, names) ~ ";");
            }
        }
        foreach (i, control; controls) {
            if (!control.vector) continue;
            if (!control.width) throw new Diagnostic(span, "gate broadcast needs a known nonempty control register");
            copies = max(copies, control.width);
            controlAliases[i] = fresh();
            line("let " ~ controlAliases[i] ~ " = " ~ control.wire ~ ";");
        }
        foreach (width; targets)
            if (width != 1 && width != copies) throw new Diagnostic(span, "gate broadcast widths do not match");
        foreach (control; controls)
            if (control.vector && control.width != 1 && control.width != copies)
                throw new Diagnostic(span, "gate broadcast widths do not match");

        countExpansion(span, copies);
        foreach (lane; 0 .. copies) {
            auto actual = operands.dup;
            auto selected = controls.dup;
            foreach (i, alias_; targetAliases) if (alias_.length) {
                auto index = format!"%s"(targets[i] == 1 ? 0 : lane);
                actual[i] = Reference(actual[i].span, alias_, new Expr(ExprKind.integer, actual[i].span, index));
            }
            foreach (i, alias_; controlAliases) if (alias_.length) {
                auto wire = format!"%s[%s]"(alias_, controls[i].width == 1 ? 0 : lane);
                selected[i] = Control(wire, controls[i].negative);
            }
            invoke(actual, selected, child);
        }
    }

    void repeatGate(string[] exponents, bool inverse, Span span, scope void delegate(bool) emit) {
        countExpansion(span, 6 * exponents.length + 3);
        line("{");
        auto adjoint = fresh();
        line("bool " ~ adjoint ~ (inverse ? " = true;" : " = false;"));
        string[] counts;
        foreach (expression; exponents) {
            auto factor = fresh(), count = fresh();
            line("int[4096] " ~ factor ~ " = " ~ expression ~ ";");
            line("uint[4096] " ~ count ~ ";");
            line("if (" ~ factor ~ " < 0) {");
            line(adjoint ~ " = !" ~ adjoint ~ ";");
            // Adding one before negating also works for the smallest signed exponent.
            line(count ~ " = uint[4096](-(" ~ factor ~ " + 1)) + 1;");
            line("} else {");
            line(count ~ " = uint[4096](" ~ factor ~ ");");
            line("}");
            counts ~= count;
        }
        foreach (count; counts) line("for uint[4096] " ~ fresh() ~ " in [1:" ~ count ~ "] {");
        line("if (" ~ adjoint ~ ") {");
        emit(true);
        line("} else {");
        emit(false);
        line("}");
        foreach (_; counts) line("}");
        line("}");
    }

    void poweredGate(string name, string[] args, string[] wires, Control[] controls,
                     GateModifier[] modifiers, string[] exponents, bool inverse, Span span) {
        // Literals preserve the built-in angles even when a source binding shadows pi.
        enum pi = piLiteral, tau = "6.283185307179586";
        if (name == "ecr") {
            // ECR is a conjugated X. Undo the basis change before powering
            // X, then restore it on the two target wires.
            writeGate("h", [], wires[1 .. 2]);
            writeGate("rzz", [pi ~ "/4"], wires);
            writeGate("h", [], wires[1 .. 2]);
            poweredGate("x", [], wires[0 .. 1], controls, modifiers, exponents, inverse, span);
            writeGate("h", [], wires[1 .. 2]);
            writeGate("rzz", ["-" ~ pi ~ "/4"], wires);
            writeGate("h", [], wires[1 .. 2]);
            return;
        }
        string zeroPhase = "0", onePhase = "0", extraPhase = "0";
        Eigenbasis basis;
        size_t internalControls;
        switch (name) {
            case "ccx": internalControls = 2; name = "x"; break;
            case "cu1": internalControls = 1; name = "p"; break;
            case "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "cswap":
                internalControls = 1; name = name[1 .. $]; break;
            default: break;
        }
        foreach (wire; wires[0 .. internalControls]) controls ~= Control(wire);
        wires = wires[internalControls .. $];
        switch (name) {
            case "id": return;
            case "gphase": zeroPhase = "float[64](" ~ args[0] ~ ")"; break;
            case "s": onePhase = pi ~ "/2"; break;
            case "sdg": onePhase = "-" ~ pi ~ "/2"; break;
            case "t": onePhase = pi ~ "/4"; break;
            case "tdg": onePhase = "-" ~ pi ~ "/4"; break;
            case "p", "u1": onePhase = "float[64](" ~ args[0] ~ ")"; break;
            case "z": onePhase = pi; break;
            case "x": basis = Eigenbasis.x; onePhase = pi; break;
            case "y": basis = Eigenbasis.y; onePhase = pi; break;
            case "h": basis = Eigenbasis.h; onePhase = pi; break;
            case "sx": basis = Eigenbasis.x; onePhase = pi ~ "/2"; break;
            case "sxdg": basis = Eigenbasis.x; onePhase = "-" ~ pi ~ "/2"; break;
            case "swap": basis = Eigenbasis.bell; extraPhase = pi; break;
            case "iswap": basis = Eigenbasis.bell; onePhase = pi ~ "/2"; extraPhase = "-" ~ pi ~ "/2"; break;
            case "rx", "ry", "rz", "rxx", "ryy", "rzz":
                switch (name) {
                    case "rx": basis = Eigenbasis.x; break;
                    case "ry": basis = Eigenbasis.y; break;
                    case "rxx": basis = Eigenbasis.xx; break;
                    case "ryy": basis = Eigenbasis.yy; break;
                    case "rzz": basis = Eigenbasis.zz; break;
                    default: break;
                }
                onePhase = "float[64](" ~ args[0] ~ ")/2";
                zeroPhase = "-(" ~ onePhase ~ ")";
                break;
            default: throw new Diagnostic(span, "real powers need a gate with a supported eigenspectrum");
        }

        string power(string phase) {
            if (phase == "0") return phase;
            size_t i = exponents.length;
            foreach_reverse (modifier; modifiers) {
                if (modifier.name == "inv") phase = "-(" ~ phase ~ ")";
                else if (modifier.name == "pow") {
                    // The principal phase is in (-pi, pi]. Each power uses the spectrum of its operand.
                    auto principal = format!"(%s-mod(mod(%s-(%s),%s)+%s,%s))"(pi, pi, phase, tau, tau, tau);
                    phase = "(" ~ exponents[--i] ~ ")*" ~ principal;
                }
            }
            return inverse ? "-(" ~ phase ~ ")" : phase;
        }

        auto zero = power(zeroPhase), one = power(onePhase);
        if (zero != "0") builtinGate("gphase", [zero], [], controls, false, span);
        if (!wires.length) return;
        auto difference = zero == "0" ? one : "(" ~ one ~ ")-(" ~ zero ~ ")";
        auto yAxis = basis == Eigenbasis.y || basis == Eigenbasis.yy;
        auto hadamards = yAxis || basis == Eigenbasis.x || basis == Eigenbasis.xx;
        auto parity = wires.length == 2;
        if (basis == Eigenbasis.h) writeGate("ry", ["-" ~ pi ~ "/4"], wires);
        if (yAxis) foreach (wire; wires) writeGate("sdg", [], [wire]);
        if (hadamards) foreach (wire; wires) writeGate("h", [], [wire]);
        if (parity) writeGate("cx", [], wires);
        if (basis == Eigenbasis.bell) writeGate("h", [], wires[0 .. 1]);

        if (difference != "0") builtinGate("p", [difference], wires[$-1 .. $], controls, false, span);
        if (basis == Eigenbasis.bell) {
            auto extra = "(" ~ power(extraPhase) ~ ")-(" ~ one ~ ")";
            builtinGate("p", [extra], wires[1 .. 2], controls ~ Control(wires[0]), false, span);
            writeGate("h", [], wires[0 .. 1]);
        }
        if (parity) writeGate("cx", [], wires);
        if (hadamards) foreach (wire; wires) writeGate("h", [], [wire]);
        if (yAxis) foreach (wire; wires) writeGate("s", [], [wire]);
        if (basis == Eigenbasis.h) writeGate("ry", [pi ~ "/4"], wires);
    }

    void writeEulerPower(string name, string[] args, string[] wires, Control[] controls,
                         GateModifier[] modifiers, string[] exponents, bool inverse, Span span) {
        if (controls.length > 1) {
            controlledPower(name, args, wires, controls, modifiers, exponents, inverse, span);
            return;
        }
        countExpansion(span, 1);
        string[] prefix;
        const flip = name == "cu" && controls.length && controls[0].negative;
        if (flip) {
            countExpansion(span, 2);
            writeGate("x", [], [controls[0].wire]);
        }
        scope(exit) if (flip) writeGate("x", [], [controls[0].wire]);
        if (controls.length) {
            if (name != "cu") prefix ~= controls[0].negative ? "negctrl" : "ctrl";
            wires = [controls[0].wire] ~ wires;
        }
        if (inverse) prefix ~= "inv";
        size_t exponent;
        foreach (modifier; modifiers) {
            if (modifier.name == "inv") prefix ~= "inv";
            else if (modifier.name == "pow") prefix ~= "pow(" ~ exponents[exponent++] ~ ")";
        }
        writeGate(name, args, wires, prefix.join(" @ "));
    }

    void controlledPower(string name, string[] args, string[] wires, Control[] controls,
                         GateModifier[] modifiers, string[] exponents, bool inverse, Span span) {
        string[] positive;
        bool[string] seen;
        foreach (control; controls) {
            if (control.wire in seen || wires.canFind(control.wire))
                throw new Diagnostic(span, "overlapping control and target operands");
            seen[control.wire] = true;
            positive ~= control.wire;
            if (control.negative) {
                countExpansion(span, 2);
                writeGate("x", [], [control.wire]);
            }
        }
        scope(exit) foreach_reverse (control; controls)
            if (control.negative) writeGate("x", [], [control.wire]);
        if (reserveAncillas(controls.length - 1)) {
            conjunction(positive, span, (control) =>
                writeEulerPower(name, args, wires, [Control(control)], modifiers, exponents, inverse, span));
            return;
        }
        auto half = [GateModifier(span, "pow")];
        if (inverse) half ~= GateModifier(span, "inv");
        half ~= modifiers;
        auto halfExponents = ["0.5"] ~ exponents;
        auto last = [Control(positive[$-1])];
        Control[] preceding;
        foreach (wire; positive[0 .. $-1]) preceding ~= Control(wire);
        // With W² = U, a controlled W, a conditional flip of the last
        // control, and the adjoint of that controlled W implement the
        // correction that leaves U only when all controls are set.
        countExpansion(span, 2);
        writeEulerPower(name, args, wires, last, half, halfExponents, false, span);
        builtinGate("x", [], [last[0].wire], preceding, false, span);
        writeEulerPower(name, args, wires, last, half, halfExponents, true, span);
        builtinGate("x", [], [last[0].wire], preceding, false, span);
        writeEulerPower(name, args, wires, preceding, half, halfExponents, false, span);
    }

    void retainPoweredGate(Definition definition, Span span, size_t parameters, size_t wires) {
        auto gate = definition.node;
        if (gate.op != Op.gateDef || !wires || gate.formals.length != parameters + wires ||
            gate.formals[parameters .. $].canFind!(formal => formal.type != Type.qubit) ||
            gate.formals[0 .. parameters].canFind!(formal => formal.type != Type.angle))
            throw new Diagnostic(span, "real powers of custom gates require a unitary definition");
        if (wires > 2 && !fitsUnitary(wires, limit))
            throw new Diagnostic(span, "powered unitary exceeds the matrix budget from --max-inline-statements");
        if (gate in retained) return;
        // Retained gate definitions cannot capture top-level workspace.
        auto insert = ancillaInsert;
        ancillaInsert = 0;
        scope(exit) ancillaInsert = insert;
        auto previous = source;
        source = appender!string();
        scope(exit) source = previous;
        auto names = definition.globals.dup;
        string[] arguments, operands;
        foreach (formal; gate.formals) {
            names[formal.name] = Name(formal.name, formal.type);
            if (formal.type == Type.angle) arguments ~= formal.name;
            else operands ~= formal.name;
        }
        annotate(gate);
        auto declaration = "gate " ~ gate.name;
        if (arguments.length) declaration ~= "(" ~ arguments.join(", ") ~ ")";
        line(declaration ~ " " ~ operands.join(", ") ~ " {");
        enter(span, gate.name);
        scope(exit) callStack.length -= 1;
        emitGateBody(gate.body, names, [], false);
        line("}");
        retained[gate] = true;
        retainedGates ~= RetainedGate(definition.position, gate.span.begin + 1, source.data);
    }

    void writeGate(string name, string[] args, string[] operands, string modifier = "", string duration = "") {
        auto prefix = modifier.length ? modifier ~ " @ " : "";
        auto params = args.length ? "(" ~ args.join(", ") ~ ")" : "";
        auto suffix = operands.length ? " " ~ operands.join(", ") : "";
        auto timing = duration.length ? "[" ~ duration ~ "]" : "";
        line(prefix ~ name ~ params ~ timing ~ suffix ~ ";");
    }

    bool isPhasePair(string name, size_t controls, size_t operands, size_t arguments, PhaseScale scale) const {
        if (controls == 1 && operands == 1 && !arguments && (name == "t" || name == "tdg"))
            return preferPhaseFlag(PhaseScale.quarter);
        return arguments == 1 && preferPhaseFlag(scale) && (
            !controls && operands == 2 && (name == "cp" || name == "cu1") ||
            controls == 1 && operands == 1 && (name == "p" || name == "u1"));
    }

    void builtinGate(string name, string[] args, string[] operands, Control[] controls,
                     bool inverse, Span span, bool symbolicBroadcast = false, PhaseScale scale = PhaseScale.unknown) {
        name = canonicalName(name);
        if (inverse) {
            string negate(string value) { return "-(" ~ value ~ ")"; }
            switch (name) {
                case "s": name = "sdg"; break;
                case "sdg": name = "s"; break;
                case "t": name = "tdg"; break;
                case "tdg": name = "t"; break;
                case "sx": name = "sxdg"; break;
                case "sxdg": name = "sx"; break;
                case "u2":
                    args = ["-" ~ piLiteral ~ "/2", negate(args[1]), negate(args[0])];
                    name = "u3";
                    break;
                case "U", "u3", "cu3":
                    args = [negate(args[0]), negate(args[2]), negate(args[1])];
                    break;
                case "cu":
                    args = [negate(args[0]), negate(args[2]), negate(args[1]), negate(args[3])];
                    break;
                case "p", "u1", "rx", "ry", "rz", "cp", "cu1", "crx", "cry", "crz", "rxx", "ryy", "rzz", "gphase":
                    args = [negate(args[0])]; break;
                case "dcx": operands = [operands[1], operands[0]]; break;
                case "iswap":
                    builtinGate("z", [], operands[0 .. 1], controls, false, span);
                    builtinGate("z", [], operands[1 .. 2], controls, false, span);
                    break;
                default: break; // The remaining supported built-ins are involutions.
            }
        }
        if (optimizeControls && !symbolicBroadcast &&
            isPhasePair(name, controls.length, operands.length, args.length, scale) && reserveAncillas(1)) {
            if (name == "t" || name == "tdg") scale = PhaseScale.quarter;
            auto flip = controls.length && controls[0].negative;
            auto pair = controls.length ? [controls[0].wire] ~ operands : operands;
            if (pair[0] == pair[1]) throw new Diagnostic(span, "overlapping control and target operands");
            if (flip) writeGate("x", [], [pair[0]]);
            auto theta = name == "t" ? piLiteral ~ "/4" : name == "tdg" ? "-" ~ piLiteral ~ "/4" : args[0];
            conditionalPhase(theta, pair, span, scale);
            if (flip) writeGate("x", [], [pair[0]]);
        } else if (!controls.length) {
            if (useMBU && name == "ccx" && !symbolicBroadcast && operands.length == 3 &&
                !args.length && operands[0] != operands[1] && !operands[0 .. 2].canFind(operands[2]) &&
                measuredPauli("x", operands[0 .. 2], operands[2], span)) return;
            writeGate(name, args, operands);
        } else if (controls.length == 1 && (operands.length <= 1 || symbolicBroadcast)) {
            auto control = controls[0];
            writeGate(name, args, [control.wire] ~ operands, control.negative ? "negctrl" : "ctrl");
        } else {
            string[] positive;
            foreach (control; controls) {
                if (positive.canFind(control.wire) || operands.canFind(control.wire))
                    throw new Diagnostic(span, "overlapping control and target operands");
                positive ~= control.wire;
                if (control.negative) {
                    countExpansion(span, 2);
                    writeGate("x", [], [control.wire]);
                }
            }
            positiveControls(name, args, operands, positive, span, scale);
            foreach_reverse (control; controls) if (control.negative) writeGate("x", [], [control.wire]);
        }
    }

    void countExpansion(Span span, size_t amount) {
        if (amount > limit - generated) throw new Diagnostic(span, "gate modifier expansion exceeds --max-inline-statements");
        generated += amount;
    }

    // Self-adjoint relative-phase Toffoli. The diagonal discrepancy cancels
    // only in matched compute/uncompute pairs around a control or phase.
    void relativeX(string a, string b, string target, Span span) {
        if (!cliffordT && (!useMBU || lowerMCX)) {
            countExpansion(span, 1);
            writeGate("ccx", [], [a, b, target]);
            return;
        }
        // Between H gates the phase polynomial, in units of pi/4, is
        // t - (a XOR t) + (a XOR b XOR t) - (b XOR t) = (4t-2)ab.
        // Use a as a second parity wire to run the T gates in two layers.
        // The last CX restores a, leaving t XOR b. After the final H
        // this contributes Z^b, giving i^ab on a clean target.
        countExpansion(span, 10);
        writeGate("h", [], [target]);
        writeGate("cx", [], [target, a]);
        writeGate("t", [], [target]);
        writeGate("tdg", [], [a]);
        writeGate("cx", [], [b, a]);
        writeGate("cx", [], [b, target]);
        writeGate("t", [], [a]);
        writeGate("tdg", [], [target]);
        writeGate("cx", [], [target, a]);
        writeGate("h", [], [target]);
    }

    // On |0>, RCCX produces i^(ab)|ab>. For X-basis outcome m,
    // projecting a true AND contributes (-1)^(mab), cancelled by CZ.
    // Inverted steps use only conditionally clean data and must stay unitary.
    void cleanAnd(AndStep step, Span span, bool undo) {
        auto t = step.target;
        if (undo && useMBU) {
            if (!mbuBit.length) mbuBit = prefix ~ "mbu";
            countExpansion(span, 5);
            writeGate("h", [], [t]);
            line(mbuBit ~ " = measure " ~ t ~ ";");
            line("reset " ~ t ~ ";");
            line("if (" ~ mbuBit ~ ") {");
            writeGate("cz", [], [step.a, step.b]);
            line("}");
            return;
        }
        bool correct = cliffordT || useMBU && !lowerMCX;
        if (correct) countExpansion(span, 1);
        if (correct && undo) writeGate("s", [], [t]);
        relativeX(step.a, step.b, t, span);
        if (correct && !undo) writeGate("sdg", [], [t]);
    }

    bool measuredPauli(string name, string[] controls, string target, Span span) {
        if (!useMBU || !ancillaInsert) return false;
        // Prefer a complete tree over an extra level of conditional
        // computation if there is space for all but the final AND.
        if (controls.length >= 4 && !reserveAncillas(controls.length - 1) &&
            reserveAncillas(controls.length - 2)) return false;
        return withControls(controls, span, true, (flag) => writeGate("c" ~ name, [], flag ~ target));
    }

    void applySteps(AndStep[] steps, Span span, bool undo, bool clean = false) {
        foreach (i; 0 .. steps.length) {
            auto step = steps[undo ? $ - 1 - i : i];
            if (clean && useMBU && !step.inverted) {
                cleanAnd(step, span, undo);
                continue;
            }
            if (step.inverted) countExpansion(span, 1);
            if (undo && step.inverted) writeGate("x", [], [step.target]);
            relativeX(step.a, step.b, step.target, span);
            if (!undo && step.inverted) writeGate("x", [], [step.target]);
        }
    }

    // For a final controlled operation use one extra clean wire to hold
    // the conjunction. A final Toffoli can consume the two flags directly.
    bool withControls(string[] controls, Span span, bool single,
                      scope void delegate(string[]) action) {
        assert(controls.length >= 2);
        auto extra = single ? 1 : 0;
        auto full = controls.length - 2 + extra;
        auto count = full;
        if (!reserveAncillas(count)) {
            count = 1 + extra;
            if (count >= full || !reserveAncillas(count)) return false;
        }
        string[] scratch;
        foreach (i; 0 .. count) scratch ~= ancilla(i);
        ControlPair pair;
        if (controls.length == 2) pair = ControlPair(null, controls[0], controls[1]);
        else pair = reduceControls(controls, scratch[0 .. $ - extra]);
        if (single) pair.steps ~= AndStep(pair.left, pair.right, scratch[$-1]);
        applySteps(pair.steps, span, false, true);
        action(single ? [scratch[$-1]] : [pair.left, pair.right]);
        applySteps(pair.steps, span, true, true);
        return true;
    }

    /// Compute a conjunction on a clean ancilla, let a gate consume it as a
    /// control, then reverse the computation.
    void conjunction(string[] controls, Span span, scope void delegate(string) controlledGate) {
        if (optimizeControls) {
            bool ok = withControls(controls, span, true, (wires) => controlledGate(wires[0]));
            assert(ok);
            return;
        }
        countExpansion(span, 2 * (controls.length - 1));
        writeGate("ccx", [], controls[0 .. 2] ~ [ancilla(0)]);
        foreach (i; 2 .. controls.length) writeGate("ccx", [], [ancilla(i-2), controls[i], ancilla(i-1)]);
        controlledGate(ancilla(controls.length - 2));
        foreach_reverse (i; 2 .. controls.length) writeGate("ccx", [], [ancilla(i-2), controls[i], ancilla(i-1)]);
        writeGate("ccx", [], controls[0 .. 2] ~ [ancilla(0)]);
    }

    // Toggle the target up to a diagonal phase. We only use this inside
    // V D V†, where D is diagonal. For >=4 controls the last rotation
    // control is available as a dirty flag and must be restored even on
    // superpositions. The two target toggles XOR out its initial value.
    void borrowedFlip(string[] controls, string borrowed, string target, Span span, bool undo, bool exact = false) {
        if (!exact && controls.length == 2) {
            relativeX(controls[0], controls[1], target, span);
            return;
        }
        if (!exact && controls.length == 3) {
            // Relative-phase C3X. The inner four phases are conjugated
            // by two H-T-CX-Tdg-H blocks. Reverse the whole word for V†.
            auto a = controls[0], b = controls[1], c = controls[2];
            string[] word = ["h","t","c","tdg","h","a","t","b","tdg",
                             "a","t","b","tdg","h","t","c","tdg","h"];
            countExpansion(span, word.length);
            foreach (i; 0 .. word.length) {
                auto gate = word[undo ? $ - 1 - i : i];
                if (gate == "a" || gate == "b" || gate == "c")
                    writeGate("cx", [], [gate == "a" ? a : gate == "b" ? b : c, target]);
                else writeGate(undo && gate != "h" ? (gate == "t" ? "tdg" : "t") : gate, [], [target]);
            }
            return;
        }
        auto pair = reduceControls(controls, [borrowed]);
        auto first = pair.steps[0];
        void toggle() {
            applySteps(pair.steps[1 .. $], span, false);
            if (exact) {
                countExpansion(span, 1);
                writeGate("ccx", [], [pair.left, pair.right, target]);
            } else relativeX(pair.left, pair.right, target, span);
            applySteps(pair.steps[1 .. $], span, true);
        }
        // When the first pair is not set the two toggles are identical,
        // even if the conditionally clean wires contain arbitrary values.
        if (undo) toggle();
        relativeX(first.a, first.b, first.target, span);
        toggle();
        relativeX(first.a, first.b, first.target, span);
        if (!undo) toggle();
    }

    // Halve in radians so integer and fixed-width angle arguments retain
    // their low bit. asFloat keeps symbolic multiples of pi exact. Leave
    // portable exports free of casts unsupported by some QASM readers.
    string radians(string theta) const {
        return (cliffordT ? "float[64](" : "(") ~ theta ~ ")";
    }

    string halfAngle(string theta) const { return radians(theta) ~ "/2"; }

    void conditionalRz(string theta, string[] controls, string target, Span span) {
        assert(controls.length >= 2);
        if (controls.length >= 3 && withControls(controls, span, true, (flag) =>
            writeGate("crz", [theta], flag ~ target))) return;

        // With a clean wire, reduce to two controls even when there is
        // insufficient space to compute the entire conjunction.
        void two(string[] pair) {
            auto half = halfAngle(theta);
            countExpansion(span, 2);
            writeGate("rz", [half], [target]);
            relativeX(pair[0], pair[1], target, span);
            writeGate("rz", ["-(" ~ half ~ ")"], [target]);
            relativeX(pair[0], pair[1], target, span);
        }
        if (controls.length == 2) { two(controls); return; }
        if (withControls(controls, span, false, &two)) return;

        // A pi rotation conjugated by H is X up to a control-only
        // phase. Use it and its adjoint to keep only two inexact angles
        // and to keep half-pi rotations exact even for many controls.
        if (controls.length >= 4 && theta != piLiteral) {
            auto half = halfAngle(theta);
            countExpansion(span, 6);
            foreach (undo; [false, true]) {
                writeGate("rz", [undo ? "-(" ~ half ~ ")" : half], [target]);
                writeGate("h", [], [target]);
                splitRotation(piLiteral, controls, target, span, undo);
                writeGate("h", [], [target]);
            }
            return;
        }
        splitRotation(theta, controls, target, span, false);
    }

    void splitRotation(string theta, string[] controls, string target, Span span, bool inverse) {
        // The half rotations cancel except when both the last control
        // and all preceding controls are set. Negating the angle gives
        // the adjoint because the conjugated rotations are diagonal.
        bool direct = controls.length == 3 && theta != piLiteral;
        auto selected = direct ? controls : controls[0 .. $-1];
        auto wires = direct ? [target] : [controls[$-1], target];
        auto gate = direct ? "rz" : "crz";
        auto half = (inverse ? "-" : "") ~ halfAngle(theta);
        countExpansion(span, 2);
        writeGate(gate, [half], wires);
        borrowedFlip(selected, controls[$-1], target, span, false);
        writeGate(gate, ["-(" ~ half ~ ")"], wires);
        borrowedFlip(selected, controls[$-1], target, span, true);
    }

    // With two clean wires expose all four parities in one layer.
    // Their signed sum is (2-4t)ab, hence H D H computes i^ab |ab>
    // on t=0. The extra parity wire returns to zero before the phase.
    void parallelAnd(string a, string b, string t, string extra, Span span, bool undo) {
        countExpansion(span, 14);
        writeGate("h", [], [t]);
        writeGate("cx", [], [b, extra]);
        writeGate("cx", [], [t, a]);
        writeGate("cx", [], [a, b]);
        writeGate("cx", [], [t, extra]);
        foreach (w; [a, extra]) writeGate(undo ? "tdg" : "t", [], [w]);
        foreach (w; [t, b]) writeGate(undo ? "t" : "tdg", [], [w]);
        writeGate("cx", [], [t, extra]);
        writeGate("cx", [], [a, b]);
        writeGate("cx", [], [t, a]);
        writeGate("cx", [], [b, extra]);
        writeGate("h", [], [t]);
    }

    void widePhase(string theta, string[] wires, Span span) {
        auto t = ancilla(0), extra = ancilla(1);
        parallelAnd(wires[0], wires[1], t, extra, span, false);
        writeGate("p", [theta], [t]);
        if (useMBU) {
            // The unitary inverse would cancel the i^ab factor itself.
            countExpansion(span, 1);
            writeGate("sdg", [], [t]);
            cleanAnd(AndStep(wires[0], wires[1], t), span, true);
        } else parallelAnd(wires[0], wires[1], t, extra, span, true);
    }

    // P(theta) = exp(i theta/2) Rz(theta). The scalar becomes a phase
    // on the controls, so peel one wire at a time down to a single CP.
    void conditionalPhase(string theta, string[] wires, Span span, PhaseScale scale = PhaseScale.unknown) {
        assert(wires.length >= 2);
        if (theta == piLiteral && (wires.length == 3 || wires.length > 3 && reserveAncillas(1))) {
            positiveControls("z", [], wires[$-1 .. $], wires[0 .. $-1], span);
            return;
        }
        bool cheapPair = scale != PhaseScale.unknown ? !preferPhaseFlag(scale) :
            theta == piLiteral || theta == piLiteral ~ "/2" || theta == "-" ~ piLiteral ~ "/2" ||
            sqrtT && !useMBU && (theta == piLiteral ~ "/4" || theta == "-" ~ piLiteral ~ "/4");
        if (!cheapPair && wires.length == 2 && reserveAncillas(2, !explicitWidth)) {
            widePhase(theta, wires, span);
            return;
        }
        if (!cheapPair && withControls(wires, span, true, (flag) => writeGate("p", [theta], flag))) return;
        if (wires.length > 2 && withControls(wires, span, false, (pair) => writeGate("cp", [theta], pair))) return;
        while (wires.length > 2) {
            conditionalRz(theta, wires[0 .. $-1], wires[$-1], span);
            theta = halfAngle(theta);
            wires = wires[0 .. $-1];
        }
        writeGate("cp", [theta], wires);
    }

    void phaseWhenAll(string angle, string[] wires, Span span, PhaseScale scale = PhaseScale.unknown) {
        if (wires.length == 1) { writeGate("p", [angle], wires); return; }
        if (optimizeControls) { conditionalPhase(angle, wires, span, scale); return; }
        if (wires.length == 2) { writeGate("cp", [angle], wires); return; }
        if (reserveAncillas(wires.length - 2)) {
            conjunction(wires[0 .. $-1], span, (control) => writeGate("cp", [angle], [control, wires[$-1]]));
            return;
        }
        if (wires.length > 10)
            throw new Diagnostic(span, "large multi-controlled phases require clean ancillas via --width");
        // For Boolean bits, their product is the alternating sum of nonempty
        // subset parities divided by 2^(n-1).
        auto unit = format!"%s/%s"(radians(angle), 1UL << (wires.length - 1));
        foreach (subset; 1UL .. (1UL << wires.length)) {
            import core.bitop : bsr, popcnt;
            auto target = bsr(subset);
            auto size = popcnt(subset);
            countExpansion(span, 2 * size - 1);
            foreach (i; 0 .. target)
                if (subset & (1UL << i)) writeGate("cx", [], [wires[i], wires[target]]);
            auto phase = size & 1 ? unit : "-(" ~ unit ~ ")";
            writeGate("p", [phase], [wires[target]]);
            foreach_reverse (i; 0 .. target)
                if (subset & (1UL << i)) writeGate("cx", [], [wires[i], wires[target]]);
        }
    }

    void positiveControls(string name, string[] args, string[] operands, string[] controls, Span span,
                          PhaseScale phaseScale = PhaseScale.unknown) {
        // The backends have primitives for a single control on a single
        // target. Reduce larger controlled gates through those primitives.
        if (controls.length == 1 && operands.length <= 1 && name != "id") {
            writeGate(name, args, controls ~ operands, "ctrl");
            return;
        }
        switch (name) {
            case "id": return;
            case "x", "y", "z":
                if (measuredPauli(name, controls, operands[0], span)) return;
                if ((optimizeControls || useMBU || lowerMCX && name == "x") && controls.length > 2 &&
                    withControls(controls, span, false, (pair) {
                        if (name == "y") writeGate("sdg", [], operands);
                        if (name == "z") writeGate("h", [], operands);
                        writeGate("ccx", [], pair ~ operands);
                        if (name == "z") writeGate("h", [], operands);
                        if (name == "y") writeGate("s", [], operands);
                    })) return;
                // Even an arbitrary (possibly entangled) spectator can
                // serve as a dirty flag. Two exact closing Toffolis remove
                // the dependence on its initial value and preserve phase.
                if ((optimizeControls || useMBU || lowerMCX && name == "x") && controls.length > 2 && pool !is null && ancillaInsert) {
                    // Other fanout targets may safely be dirty spectators.
                    // A merged parity can also introduce a new live control.
                    bool[string] active;
                    foreach (wire; controls) active[wire] = true;
                    active[operands[0]] = true;
                    auto dirty = pool.available(position, 1, true, active);
                    if (!dirty.length && lowerMCX && !remainingRegisters && position &&
                        site(program.statements[position-1]).gate.length) {
                        auto spectator = pool.spectator(active);
                        if (spectator.length) dirty = [spectator];
                    }
                    if (dirty.length) {
                        if (name == "y") writeGate("sdg", [], operands);
                        if (name == "z") writeGate("h", [], operands);
                        borrowedFlip(controls, dirty[0], operands[0], span, false, true);
                        if (name == "z") writeGate("h", [], operands);
                        if (name == "y") writeGate("s", [], operands);
                        return;
                    }
                }
                if (lowerMCX && name == "x" && controls.length > 2)
                    throw new Diagnostic(span, "--lower-mcx needs a spare wire for this gate (increase --width)");
                auto toffoli = controls.length == 2 || reserveAncillas(controls.length - 2);
                if (name == "y") writeGate("sdg", [], operands);
                auto conjugate = toffoli ? name == "z" : name != "z";
                if (conjugate) writeGate("h", [], operands);
                if (controls.length == 2) {
                    writeGate("ccx", [], controls ~ operands);
                } else if (toffoli) {
                    conjunction(controls[0 .. $-1], span,
                                (control) => writeGate("ccx", [], [control, controls[$-1]] ~ operands));
                } else {
                    phaseWhenAll(piLiteral, controls ~ operands, span);
                }
                if (conjugate) writeGate("h", [], operands);
                if (name == "y") writeGate("s", [], operands);
                return;
            case "gphase": phaseWhenAll(args[0], controls, span, phaseScale); return;
            case "p", "u1": phaseWhenAll(args[0], controls ~ operands, span, phaseScale); return;
            case "cp", "cu1": phaseWhenAll(args[0], controls ~ operands, span, phaseScale); return;
            case "s", "sdg", "t", "tdg":
                auto scale = name == "s" || name == "sdg" ? "/2" : "/4";
                auto sign = name == "sdg" || name == "tdg" ? "-" : "";
                auto angle = sign ~ piLiteral ~ scale;
                phaseWhenAll(angle, controls ~ operands, span);
                return;
            case "sx", "sxdg":
                writeGate("h", [], operands);
                auto sign = name == "sx" ? "" : "-";
                phaseWhenAll(sign ~ piLiteral ~ "/2", controls ~ operands, span);
                writeGate("h", [], operands);
                return;
            case "cx", "cy", "cz", "ch", "crx", "cry", "crz":
                positiveControls(name[1 .. $], args, operands[1 .. $], controls ~ operands[0 .. 1], span);
                return;
            case "ccx":
                positiveControls("x", args, operands[2 .. $], controls ~ operands[0 .. 2], span);
                return;
            case "h":
                writeGate("ry", ["-" ~ piLiteral ~ "/4"], operands);
                positiveControls("z", [], operands, controls, span);
                writeGate("ry", [piLiteral ~ "/4"], operands);
                return;
            case "rx", "ry", "rz":
                if (name == "ry") writeGate("sdg", [], operands);
                if (name != "rz") writeGate("h", [], operands);
                if (optimizeControls) conditionalRz(args[0], controls, operands[0], span);
                else {
                    phaseWhenAll("-" ~ halfAngle(args[0]), controls, span);
                    phaseWhenAll(args[0], controls ~ operands, span);
                }
                if (name != "rz") writeGate("h", [], operands);
                if (name == "ry") writeGate("s", [], operands);
                return;
            case "U", "u3", "u2":
                if (name == "U") phaseWhenAll(halfAngle(args[0]), controls, span);
                phaseWhenAll(args[$-1], controls ~ operands, span);
                positiveControls("ry", name == "u2" ? [piLiteral ~ "/2"] : args[0 .. 1], operands, controls, span);
                phaseWhenAll(args[$-2], controls ~ operands, span);
                return;
            case "cu", "cu3":
                auto condition = controls ~ operands[0 .. 1];
                if (name == "cu") phaseWhenAll(args[3], condition, span);
                positiveControls("u3", args[0 .. 3], operands[1 .. 2], condition, span);
                return;
            case "rzz", "rxx", "ryy":
                if (name == "ryy") foreach (wire; operands) writeGate("sdg", [], [wire]);
                if (name != "rzz") foreach (wire; operands) writeGate("h", [], [wire]);
                writeGate("cx", [], operands);
                positiveControls("rz", args, operands[1 .. 2], controls, span);
                writeGate("cx", [], operands);
                if (name != "rzz") foreach (wire; operands) writeGate("h", [], [wire]);
                if (name == "ryy") foreach (wire; operands) writeGate("s", [], [wire]);
                return;
            case "swap":
                writeGate("cx", [], [operands[1], operands[0]]);
                positiveControls("x", [], operands[1 .. 2], controls ~ operands[0 .. 1], span);
                writeGate("cx", [], [operands[1], operands[0]]);
                return;
            case "cswap":
                positiveControls("swap", [], operands[1 .. $], controls ~ operands[0 .. 1], span);
                return;
            case "dcx":
                positiveControls("cx", [], operands, controls, span);
                positiveControls("cx", [], [operands[1], operands[0]], controls, span);
                return;
            case "iswap":
                foreach (i; 0 .. 2) positiveControls("s", [], operands[i .. i+1], controls, span);
                positiveControls("cz", [], operands, controls, span);
                positiveControls("swap", [], operands, controls, span);
                return;
            case "ecr":
                phaseWhenAll("-" ~ piLiteral ~ "/4", controls, span);
                positiveControls("s", [], operands[0 .. 1], controls, span);
                positiveControls("sx", [], operands[1 .. 2], controls, span);
                positiveControls("cx", [], operands, controls, span);
                positiveControls("x", [], operands[0 .. 1], controls, span);
                return;
            default:
                if (controls.length == 1) {
                    writeGate(name, args, controls ~ operands, "ctrl");
                    return;
                }
                if (reserveAncillas(controls.length - 1)) {
                    conjunction(controls, span, (wire) => writeGate(name, args, [wire] ~ operands, "ctrl"));
                    return;
                }
                throw new Diagnostic(span, "multi-controlled " ~ name ~ " needs clean ancillas via --width");
        }
    }

    void inlineGate(Statement stmt, Definition definition, Name[string] names,
                    Reference[] operands, string[] arguments, Control[] controls, bool inverse, long repetitions) {
        auto gate = definition.node;
        if (gate.op != Op.gateDef)
            throw new Diagnostic(stmt.span, "expected a unitary gate definition");
        if (gate.formals.length != stmt.arguments.length + operands.length)
            throw new Diagnostic(stmt.span, "incorrect gate operand or parameter count");
        if (gate.annotations.length) {
            annotate(gate);
            line("{");
        }
        scope(exit) if (gate.annotations.length) line("}");
        foreach (control; controls)
            if (control.vector) throw new Diagnostic(stmt.span, "controls on gate definitions need scalar operands");
        size_t copies = 1;
        size_t[] widths;
        string[] aliases;
        string[][] capturedOperands;
        bool[string] seen;
        foreach (operand; operands) {
            auto declared = names.get(operand.name, Name.init);
            if (declared.type != Type.qubit && !operand.name.isPhysical)
                throw new Diagnostic(operand.span, "expected a quantum operand");
            auto text = refText(operand, names);
            if (text in seen) throw new Diagnostic(operand.span, "overlapping gate operands");
            seen[text] = true;
            if (!vectorOperand(operand, names)) {
                widths ~= 1;
                aliases ~= "";
                capturedOperands ~= cast(string[])null;
                continue;
            }
            auto width = selectedExtent(operand, names);
            if (!width) throw new Diagnostic(operand.span, "gate broadcast needs a known nonempty register");
            if (width > copies) copies = width;
            widths ~= width;
            if (declared.capturedRegisterIndices.length) {
                aliases ~= "";
                auto indices = capturedRegisterIndices(declared, operand.index, names, false, false).dup;
                foreach (ref index; indices) index = declared.text ~ "[" ~ index ~ "]";
                capturedOperands ~= indices;
            } else {
                auto alias_ = fresh();
                line("let " ~ alias_ ~ " = " ~ text ~ ";");
                aliases ~= alias_;
                capturedOperands ~= cast(string[])null;
            }
        }
        foreach (width; widths)
            if (width != 1 && width != copies) throw new Diagnostic(stmt.span, "gate broadcast widths do not match");
        auto child = definition.globals.dup;
        foreach (i, formal; gate.formals[0 .. arguments.length]) {
            if (formal.type == Type.qubit) throw new Diagnostic(stmt.span, "incorrect gate parameter count");
            child[formal.name] = Name("(" ~ arguments[i] ~ ")", formal.type);
            child[formal.name].constantInteger = integerConstant(stmt.arguments[i], names);
            child[formal.name].phaseScale = phaseScale(stmt.arguments[i], names);
        }
        enter(stmt.span, stmt.name);
        scope(exit) callStack.length -= 1;
        foreach (i; 0 .. copies) {
            if (copies > 1) countExpansion(stmt.span, 1);
            foreach (j, formal; gate.formals[stmt.arguments.length .. $]) {
                if (formal.type != Type.qubit) throw new Diagnostic(stmt.span, "incorrect gate operand count");
                auto operand = operands[j];
                auto lane = widths[j] == 1 ? 0 : i;
                string wire;
                if (capturedOperands[j].length) wire = capturedOperands[j][lane];
                else if (aliases[j].length) wire = format!"%s[%s]"(aliases[j], lane);
                else wire = refText(operand, names);
                child[formal.name] = Name(wire, Type.qubit, false,
                                          aliases[j].length || capturedOperands[j].length || operand.index !is null);
            }
            foreach (_; 0 .. repetitions) {
                if (stmt.modifiers.length) countExpansion(stmt.span, 1);
                emitGateBody(gate.body, child, controls, inverse);
            }
        }
    }

    void emitGateBody(Statement[] statements, Name[string] names, Control[] controls, bool inverse) {
        foreach (i; 0 .. statements.length) {
            auto item = statements[inverse ? statements.length - 1 - i : i];
            spend(item.span);
            annotate(item);
            if (item.op == Op.gate) {
                if (item.annotations.length) line("{");
                emitGate(item, names, controls, inverse);
                if (item.annotations.length) line("}");
            } else if (item.op == Op.for_) {
                auto iterator = fresh();
                line(format!"for %s %s in %s {"(typeText(item.type, item.size, names), iterator,
                                                loopDomain(item, names, inverse)));
                auto child = names.dup;
                child[item.name] = Name(iterator, item.type, false, false, true);
                emitGateBody(item.body, child, controls, inverse);
                line("}");
            } else if (item.op == Op.block) {
                line("{");
                emitGateBody(item.body, names, controls, inverse);
                line("}");
            } else if (item.op == Op.pragma_) line(program.source[item.span.begin .. item.span.end]);
            else {
                auto prefix = item.op == Op.barrier ? "barrier" :
                              item.op == Op.nop ? "nop" : "delay[" ~ expr(item.size, names) ~ "]";
                line(prefix ~ " " ~ wires(item.wires, names).join(", ") ~ ";");
            }
        }
    }

    bool isStable(Expr expression, Name[string] names) {
        if (expression is null) return true;
        if (expression.kind == ExprKind.call || expression.kind == ExprKind.index) return false;
        if (expression.kind == ExprKind.name && !names.get(expression.text, Name.init).stable) return false;
        foreach (argument; expression.arguments) if (!isStable(argument, names)) return false;
        return isStable(expression.left, names) && isStable(expression.right, names);
    }

    string expandSubroutine(Span span, Definition definition, Expr[] arguments, Name[string] names) {
        auto sub = definition.node;
        if (arguments.length != sub.formals.length)
            throw new Diagnostic(span, "incorrect subroutine argument count");
        auto child = definition.globals.dup;
        bool[string] actualWires;
        IndexSpan[][string] borrowedQubits;
        Name[][string] mutableArrays;
        auto destination = sub.returnsValue ? fresh() : "";
        if (destination.length) line(typeText(sub.type, sub.size, child) ~ " " ~ destination ~ ";");
        annotate(sub);
        line("{");
        foreach (i, formal; sub.formals) {
            auto argument = arguments[i];
            if (formal.access != ArrayAccess.none) {
                auto array = borrowArray(argument, names);
                if (!array.arrayShape.length || array.type != formal.type || array.elementWidth == size_t.max ||
                    array.elementWidth != elementWidth(formal.width, child))
                    throw new Diagnostic(argument.span, "array argument element type does not match its parameter");
                if (formal.rank !is null) {
                    auto rank = integerConstant(formal.rank, child);
                    if (rank is null || *rank != array.arrayShape.length)
                        throw new Diagnostic(argument.span, "array argument rank does not match its parameter");
                } else if (hasDynamicArrayRange(array) || array.arrayShape != arrayShape(formal.dimensions, child))
                    throw new Diagnostic(argument.span, "array argument shape does not match its parameter");
                if (formal.access == ArrayAccess.mutable_) {
                    if (array.readonlyArray) throw new Diagnostic(argument.span, "mutable parameter requires a writable array");
                    foreach (earlier; mutableArrays.get(array.text, []))
                        if (overlappingArrays(earlier, array)) throw new Diagnostic(argument.span, "overlapping mutable array arguments");
                    mutableArrays[array.text] ~= array;
                } else array.readonlyArray = true;
                child[formal.name] = array;
            } else if (formal.type == Type.qubit) {
                if (argument.kind != ExprKind.name && argument.kind != ExprKind.index)
                    throw new Diagnostic(argument.span, "expected a qubit argument");
                auto actual = names.get(argument.text, Name.init);
                auto index = argument.kind == ExprKind.index ? argument.right : null;
                auto operand = Reference(argument.span, argument.text, index);
                auto vector = vectorOperand(operand, names);
                auto stable = isStable(index, names);
                if ((actual.type != Type.qubit && !argument.text.isPhysical) || (!stable && !scalarIndex(index)) ||
                    (formal.width !is null) != vector)
                    throw new Diagnostic(argument.span, "quantum argument must have the requested shape and a stable register selection");
                string runtimeIndex;
                if (!stable) {
                    if (!actual.register) throw new Diagnostic(argument.span, "cannot index a scalar qubit");
                    runtimeIndex = value(index, names);
                }
                auto selection = stable ? selected(argument.text, index, argument.span, names) :
                                          actual.text ~ "[" ~ runtimeIndex ~ "]";
                if (selection in actualWires) throw new Diagnostic(argument.span, "overlapping subroutine arguments");
                actualWires[selection] = true;
                if (!stable) {
                    auto captured = fresh();
                    line("int " ~ captured ~ " = " ~ runtimeIndex ~ ";");
                    selection = actual.text ~ "[" ~ captured ~ "]";
                }
                auto regions = quantumRegions(operand, names);
                foreach (region; regions) {
                    foreach (earlier; borrowedQubits.get(region.registerName, []))
                        if (earlier.overlaps(region.indices))
                            throw new Diagnostic(argument.span, "overlapping subroutine arguments");
                    borrowedQubits[region.registerName] ~= region.indices;
                }
                if (vector) {
                    auto width = registerExtent(formal.width, child);
                    if (!width || width != selectedExtent(operand, names))
                        throw new Diagnostic(argument.span, "register argument width does not match subroutine parameter");
                    if (actual.capturedRegisterIndices.length) {
                        actual.capturedRegisterIndices = capturedRegisterIndices(actual, index, names, false, false);
                        actual.extent = width;
                        child[formal.name] = actual;
                    } else {
                        auto alias_ = fresh();
                        line("let " ~ alias_ ~ " = " ~ selection ~ ";");
                        child[formal.name] = Name(alias_, Type.qubit, true);
                        child[formal.name].extent = width;
                    }
                } else child[formal.name] = Name(selection, Type.qubit, false, index !is null);
                child[formal.name].qubits = regions;
            } else {
                auto initializer = value(argument, names);
                auto copy = fresh();
                line(typeText(formal.type, formal.width, child) ~ " " ~ copy ~ " = " ~ initializer ~ ";");
                child[formal.name] = Name(copy, formal.type, formal.width !is null);
            }
        }

        enter(span, sub.name);
        scope(exit) callStack.length -= 1;
        const early = sub.body.length && containsReturn(sub.body[0 .. $-1]) ||
                     sub.body.length && sub.body[$-1].op != Op.return_ && containsReturn(sub.body[$-1 .. $]);
        auto finished = early ? fresh() : "";
        if (early) {
            line("bool " ~ finished ~ " = false;");
            line("for int " ~ fresh() ~ " in [0:0] {");
        }
        block(sub.body, child, ReturnFrame(destination, finished, true, sub.returnsValue));
        if (early) line("}");
        line("}");
        return destination;
    }
}
