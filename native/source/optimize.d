module optimize;

import exact : Rational;
import gates : Angle, Wire;
import syntax : Program, Span, Statement;
import unitary : piLiteral;
import std.algorithm : canFind, map, sort;
import std.array : appender, join, replace;
import std.format : format;

struct Edit {
    Span span;
    string text;
}

bool before(Edit a, Edit b) {
    return a.span.begin < b.span.begin || a.span.begin == b.span.begin && a.span.end < b.span.end;
}

string applyEdits(string source, Edit[] edits) {
    edits.sort!before;
    auto output = appender!string();
    size_t cursor;
    foreach (edit; edits) {
        output.put(source[cursor .. edit.span.begin]);
        output.put(edit.text);
        cursor = edit.span.end;
    }
    output.put(source[cursor .. $]);
    return output.data;
}

struct GateSite {
    Statement statement;
    string name;
    Wire[] wires;
    Angle[] arguments;
    double phase = 0;

    bool sameOperands(GateSite other) const {
        if (wires.length != other.wires.length) return false;
        if (wires.length == 2 && name == other.name &&
            ["cz", "cp", "swap", "rxx", "ryy", "rzz"].canFind(name) &&
            wires[0].id == other.wires[1].id && wires[1].id == other.wires[0].id) return true;
        foreach (i, wire; wires) if (wire.id != other.wires[i].id) return false;
        return true;
    }

    string source(string original) {
        string[] actual, parameters;
        foreach (wire; statement.wires) actual ~= original[wire.span.begin .. wire.span.end];
        foreach (angle; arguments)
            parameters ~= angle.exact ? angle.turnsOfPi.piText().replace("pi", piLiteral) :
                                         format!"%.17g"(angle.radians);
        auto parameter = parameters.length ? "(" ~ parameters.join(", ") ~ ")" : "";
        auto gate = name ~ parameter ~ " " ~ actual.join(", ") ~ ";";
        if (phase) gate ~= format!"\ngphase(%.17g);"(phase);
        return gate;
    }
}

private bool inversePair(GateSite a, GateSite b) {
    if (a.name == b.name && !a.arguments.length &&
        ["h", "x", "y", "z", "cx", "cy", "cz", "ecr", "ccx", "swap"].canFind(a.name)) return true;
    switch (a.name) {
        case "t": return b.name == "tdg";
        case "tdg": return b.name == "t";
        case "s": return b.name == "sdg";
        case "sdg": return b.name == "s";
        case "sx": return b.name == "sxdg";
        case "sxdg": return b.name == "sx";
        default: return false;
    }
}

private bool asPhase(ref GateSite site) {
    long quarters;
    switch (site.name) {
        case "z": quarters = 4; break;
        case "s": quarters = 2; break;
        case "sdg": quarters = -2; break;
        case "t": quarters = 1; break;
        case "tdg": quarters = -1; break;
        case "p", "u1": site.name = "p"; return true;
        default: return false;
    }
    site.name = "p";
    site.arguments = [Angle(Rational(quarters) / Rational(4))];
    return true;
}

private bool merge(ref GateSite left, GateSite right, out bool identity) {
    identity = false;
    if (inversePair(left, right)) {
        identity = true;
        return true;
    }
    auto before = left;
    if (!(asPhase(before) && asPhase(right)) &&
        (before.name != right.name || !["rx", "ry", "rz", "p", "cp", "rzz", "rxx", "ryy"].canFind(before.name)))
        return false;
    if (before.arguments.length != 1 || right.arguments.length != 1) return false;
    auto a = before.arguments[0], b = right.arguments[0];
    if (!a.exact || !b.exact) return false;
    auto angle = a.turnsOfPi + b.turnsOfPi;
    // A phase gate has period 2pi. Pauli rotations have period 4pi when
    // their scalar phase is retained.
    auto period = angle.denominator * (before.name == "p" || before.name == "cp" ? 2 : 4);
    angle = Rational(angle.numerator % period, angle.denominator);
    identity = angle.isZero();
    left = before;
    left.arguments = [Angle(angle)];
    return true;
}

private bool tPhase(GateSite site, out Rational angle) {
    if (site.wires.length != 1 || !asPhase(site) || site.arguments.length != 1 || !site.arguments[0].exact)
        return false;
    angle = site.arguments[0].turnsOfPi;
    return angle.denominator == 4;
}

private final class GateEntry {
    GateSite site;
    size_t order;
    bool removed;

    this(GateSite site, size_t order) {
        this.site = site;
        this.order = order;
    }
}

private struct GateHistory {
    private struct Link {
        GateEntry gate;
        size_t prior; // One-based index of an earlier entry, or zero.
    }

    private Link[][size_t] byWire;

    void add(GateEntry gate) {
        foreach (wire; gate.site.wires) {
            auto history = &byWire.require(wire.id, []);
            *history ~= Link(gate, history.length);
        }
    }

    private GateEntry before(size_t wire, size_t cutoff) {
        auto entries = wire in byWire;
        if (entries is null) return null;
        auto history = *entries;
        size_t end = history.length;
        if (history[$-1].gate.order >= cutoff) {
            size_t start;
            while (start < end) {
                auto middle = start + (end - start) / 2;
                if (history[middle].gate.order < cutoff) start = middle + 1;
                else end = middle;
            }
        }
        auto live = end;
        while (live && history[live-1].gate.removed) live = history[live-1].prior;
        while (end != live) {
            auto earlier = history[end-1].prior;
            history[end-1].prior = live;
            end = earlier;
        }
        return live ? history[live-1].gate : null;
    }

    GateEntry latest(Wires)(Wires wires, size_t cutoff = size_t.max) {
        GateEntry result;
        foreach (wire; wires) {
            auto candidate = before(wire, cutoff);
            if (candidate !is null && (result is null || candidate.order > result.order)) result = candidate;
        }
        return result;
    }
}

private GateEntry foldTPhase(ref GateHistory history, GateSite current, out bool identity, out string scalar) {
    Rational angle;
    if (!tPhase(current, angle)) return null;

    // Track the later phase's qubit as a parity of the earlier qubits.
    // On a complemented parity, P(a) becomes P(-a) with scalar exp(i*a).
    bool[size_t] parity;
    parity[current.wires[0].id] = true;
    bool inverted;
    size_t cutoff = size_t.max;
    foreach (_; 0 .. 12) {
        auto entry = history.latest(parity.byKey, cutoff);
        if (entry is null) break;
        cutoff = entry.order;
        auto previous = entry.site;
        if (previous.name == "cx") {
            if (previous.wires[1].id in parity) {
                auto control = previous.wires[0].id;
                if (!parity.remove(control)) parity[control] = true;
            }
            continue;
        }
        if (previous.name == "x") {
            inverted = !inverted;
            continue;
        }
        Rational earlier;
        if (parity.length == 1 && tPhase(previous, earlier)) {
            auto combined = Angle(earlier + (inverted ? -angle : angle)).reduced(2);
            identity = combined.turnsOfPi.isZero();
            entry.site.name = "p";
            entry.site.arguments = [combined];
            if (inverted) scalar = "gphase(" ~ angle.piText().replace("pi", piLiteral) ~ ");";
            return entry;
        }
        if (!["p", "u1", "z", "s", "sdg", "t", "tdg", "rz", "cz", "cp", "cu1", "crz", "rzz"].canFind(previous.name))
            break;
    }
    return null;
}

Edit[] simplifyGates(Program program, uint level, scope GateSite delegate(Statement) site,
                     bool cliffordT,
                     scope bool delegate(ref GateSite, GateSite) rebase = null) {
    Edit[Statement] changes;
    void block(Statement[] body) {
        GateHistory history;
        GateEntry last;
        size_t order;
        foreach (stmt; body) {
            auto current = site(stmt);
            if (current.statement is null) {
                history = GateHistory.init;
                last = null;
                block(stmt.body);
                block(stmt.alternative);
                foreach (arm; stmt.cases) block(arm.body);
                continue;
            }
            if (current.name == "id") {
                changes[stmt] = Edit(stmt.span, stmt.needsBraces ? "{\n}" : "");
                continue;
            }
            bool identity;
            auto match = level == 1 ? last : history.latest(current.wires.map!(wire => wire.id));
            if (match !is null) {
                if (!current.sameOperands(match.site)) match = null;
                else {
                    identity = inversePair(match.site, current);
                    if (!identity && (level != 3 || !(merge(match.site, current, identity) ||
                        rebase !is null && current.wires.length == 1 && rebase(match.site, current))))
                        match = null;
                }
            }
            string scalar;
            if (match is null && cliffordT && level == 3)
                match = foldTPhase(history, current, identity, scalar);
            if (match !is null) {
                auto previous = match.site;
                auto earlier = previous.statement;
                changes[earlier] = Edit(earlier.span, identity ? "" : previous.source(program.source));
                changes[stmt] = Edit(stmt.span, scalar);
                if (identity) {
                    match.removed = true;
                    if (level == 1) last = null;
                }
                continue;
            }
            auto entry = new GateEntry(current, ++order);
            if (level == 1) last = entry;
            else history.add(entry);
        }
    }
    block(program.statements);
    return changes.values;
}
