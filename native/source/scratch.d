module scratch;

import classical : integerLiteral;
import syntax : Expr, ExprKind, Op, Program, Reference, Statement;
import std.algorithm : min, max;
import std.format : format;

/// Logical wires are numbered in declaration order, before allocating
/// compiler scratch. Omitted widths promise nothing about either boundary.
struct Boundaries {
    size_t input = size_t.max, output = size_t.max;
    size_t[string] extents;

    bool specified() const { return input != size_t.max || output != size_t.max; }
}

private struct Lifetime {
    size_t first = size_t.max, last;
    void touch(size_t position) {
        first = min(first, position);
        last = max(last, position);
    }
}

private struct Register {
    string name;
    size_t start, size;
    bool indexed, aliased;
    Lifetime whole;
    Lifetime[size_t] element;
}

/// Use a single interval for each wire, conservatively enclosing branches,
/// calls and loop iterations in their entire top-level statement. Keep
/// storage proportional to source references even for wide registers.
final class ScratchPool {
    private Register[] registers;
    private size_t[string] lookup;
    private size_t input, output;
    private bool opaque;

    void add(string name, size_t start, size_t size, bool indexed) {
        lookup[name] = registers.length;
        registers ~= Register(name, start, size, indexed);
    }

    void analyze(Program program, Boundaries bounds) {
        input = bounds.input;
        output = bounds.output;
        foreach (i, stmt; program.statements) visit(stmt, i + 1);
    }

    private void touch(string name, Expr index, size_t position, bool aliasing = false) {
        auto id = name in lookup;
        if (id is null) return;
        auto reg = &registers[*id];
        // An alias can escape the statement that creates it. Do not
        // shorten the lifetime based on uses of the original name.
        if (aliasing) reg.aliased = true;
        if (index !is null && index.kind == ExprKind.integer) {
            auto n = integerLiteral(index.text, index.span);
            if (n >= 0 && n < reg.size) {
                reg.element.require(cast(size_t)n.toLong(), Lifetime.init).touch(position);
                return;
            }
        }
        reg.whole.touch(position);
    }

    private void expression(Expr e, size_t position) {
        if (e is null) return;
        if (e.kind == ExprKind.index && e.left.kind == ExprKind.name)
            touch(e.left.text, e.right, position);
        else {
            if (e.kind == ExprKind.name) touch(e.text, null, position);
            expression(e.left, position);
        }
        expression(e.right, position);
        expression(e.castWidth, position);
        foreach (a; e.arguments) expression(a, position);
        foreach (s; e.timingBody) visit(s, position);
    }

    private void visit(Statement s, size_t position) {
        if (s.op == Op.subroutine || s.op == Op.gateDef) return; // formals only
        if (s.op == Op.cal || s.op == Op.defcal || s.op == Op.pragma_) opaque = true;
        foreach (w; s.wires) {
            touch(w.name, w.index, position, s.op == Op.alias_);
            expression(w.index, position);
        }
        expression(s.target.index, position);
        foreach (e; [s.size, s.value, s.quantumCall, s.first, s.step, s.last, s.collection])
            expression(e, position);
        foreach (e; s.arguments) expression(e, position);
        foreach (e; s.loopValues) expression(e, position);
        foreach (m; s.modifiers) expression(m.parameter, position);
        foreach (child; s.body) visit(child, position);
        foreach (child; s.alternative) visit(child, position);
        foreach (arm; s.cases) {
            foreach (e; arm.labels) expression(e, position);
            foreach (child; arm.body) visit(child, position);
        }
    }

    string literal(Reference operand) {
        auto id = operand.name in lookup;
        if (id is null) return "";
        auto reg = &registers[*id];
        if (!reg.indexed) return operand.index is null ? reg.name : "";
        if (operand.index is null || operand.index.kind != ExprKind.integer) return "";
        auto n = integerLiteral(operand.index.text, operand.index.span);
        if (n < 0 || n >= reg.size) return "";
        return format!"%s[%s]"(reg.name, n.toLong());
    }

    // Only for a single, direct operation on a literal target. An
    // earlier (later) whole-register use also kills the entry (exit) fact.
    bool boundaryZero(Reference operand, size_t position, bool atEntry) {
        if (opaque || !literal(operand).length) return false;
        auto reg = &registers[lookup[operand.name]];
        if (reg.aliased) return false;
        auto i = reg.indexed ? cast(size_t)integerLiteral(operand.index.text, operand.index.span).toLong() : 0;
        auto use = reg.element.get(i, Lifetime.init);
        if (atEntry) return reg.start + i >= input && position <= min(reg.whole.first, use.first);
        return reg.start + i >= output && position >= max(reg.whole.last, use.last);
    }

    // Only for an isolated operation whose complete, literal operand set
    // is known. A dirty spectator is restored exactly, even in the middle
    // of its lifetime. Never infer cleanliness from this query.
    string spectator(bool[string] active) {
        if (opaque) return "";
        foreach (ref reg; registers) {
            if (reg.aliased) continue;
            foreach (i; 0 .. reg.size) {
                auto name = reg.indexed ? format!"%s[%s]"(reg.name, i) : reg.name;
                if (name !in active) return name;
            }
        }
        return "";
    }

    string[] available(size_t position, size_t count, bool dirty = false, bool[string] excluded = null) {
        string[] result;
        if (opaque || !count) return result;
        foreach (ref reg; registers) {
            if (reg.aliased) continue;
            auto entry = position < reg.whole.first ? (dirty ? 0 : input) : size_t.max;
            auto exitWidth = position > reg.whole.last ? (dirty ? 0 : output) : size_t.max;
            auto first = max(reg.start, min(entry, exitWidth));
            if (first >= reg.start + reg.size) continue;
            foreach (i; first - reg.start .. reg.size) {
                auto use = reg.element.get(i, Lifetime.init);
                if (reg.start + i >= entry && position < use.first ||
                    reg.start + i >= exitWidth && position > use.last) {
                    auto name = reg.indexed ? format!"%s[%s]"(reg.name, i) : reg.name;
                    if (name in excluded) continue;
                    result ~= name;
                    if (result.length == count) return result;
                }
            }
        }
        return result;
    }
}
