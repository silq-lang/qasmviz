module basis;

import gates : Primitive, Wire;
import exact : Rational;
import unitary : Complex64, Matrix, cis, unitary;
import std.algorithm : canFind, reverse, sort;
import std.array : appender, split;
import std.complex : abs, arg;
import std.format : format;
import std.math : PI, round;
import std.string : strip;

immutable cliffordNames = ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx",
                          "cz", "cy", "swap", "iswap", "ecr", "dcx"];
immutable nonstandardCliffords = ["sxdg", "iswap", "ecr", "dcx"];

private struct Step {
    string name;
    size_t[] wires;
}

private struct Description {
    Step[] operations;
    int phase;
}

private struct CliffordWord {
    Matrix matrix;
    size_t parent; // Index in the breadth-first queue.
    size_t generator;
}

private size_t arity(string name) { return unitary(name).size == 4 ? 2 : 1; }

// A Clifford matrix has uniform magnitudes on its nonzero entries. Their
// ratios to the first nonzero entry are eighth roots of unity. Encode those
// ratios in four bits per entry, discarding only the common global phase.
private ulong projectiveKey(ref const Matrix matrix) {
    Complex64 first;
    foreach (value; matrix.data[0 .. matrix.size * matrix.size]) {
        if (abs(value) > 1e-10) {
            first = value;
            break;
        }
    }
    ulong key;
    foreach (i, value; matrix.data[0 .. matrix.size * matrix.size]) {
        if (abs(value) < 1e-10) continue;
        auto ratio = value / first;
        auto k = cast(int) round(arg(ratio) / (PI / 4));
        if (abs(ratio - cis(k * PI / 4)) > 1e-9)
            throw new Exception("internal Clifford group action is inconsistent");
        key |= (1UL + cast(ulong)((k + 8) % 8)) << (4 * i);
    }
    return key;
}

private Description[string] generate(string[] allowed, size_t width, string[] targets) {
    Step[] steps;
    Matrix[] matrices;
    bool[ulong] generatorKeys;
    void add(string name, size_t[] wires) {
        auto embedded = unitary(name).placed(width, wires);
        auto key = projectiveKey(embedded);
        if (key in generatorKeys) return;
        generatorKeys[key] = true;
        steps ~= Step(name, wires);
        matrices ~= embedded;
    }
    foreach (name; allowed) {
        if (arity(name) == 1) {
            foreach (wire; 0 .. width) add(name, [wire]);
        } else if (width == 2) {
            add(name, [0, 1]);
            add(name, [1, 0]);
        }
    }
    CliffordWord[] visited = [CliffordWord(Matrix.identity(1UL << width), 0, 0)];
    size_t[ulong] index;
    index[projectiveKey(visited[0].matrix)] = 0;
    bool[ulong] missing;
    foreach (name; targets) {
        auto matrix = unitary(name);
        auto key = projectiveKey(matrix);
        if (key !in index) missing[key] = true;
    }
    for (size_t cursor; cursor < visited.length && (width == 1 || missing.length); ++cursor) {
        foreach (i, generator; matrices) {
            auto next = generator * visited[cursor].matrix;
            auto key = projectiveKey(next);
            if (key in index) continue;
            index[key] = visited.length;
            missing.remove(key);
            visited ~= CliffordWord(next, cursor, i);
        }
    }
    if (width == 1 && visited.length != 24)
        throw new Exception(format!"Clifford generators are incomplete: %s of 24 single-qubit Cliffords"(visited.length));
    if (missing.length)
        throw new Exception("Clifford generators are incomplete: cannot synthesize CX");

    Description[string] result;
    foreach (name; targets) {
        auto want = unitary(name);
        auto position = index[projectiveKey(want)];
        const have = visited[position].matrix;
        int phase;
        foreach (i, value; have.data[0 .. have.size * have.size])
            if (abs(value) > 1e-10) {
                phase = cast(int) round(arg(want.data[i] / value) / (PI / 4));
                break;
            }
        foreach (i, value; have.data[0 .. have.size * have.size])
            if (abs(want.data[i] - cis(phase * PI / 4) * value) > 1e-9)
                throw new Exception("internal Clifford decomposition failed phase verification");
        Step[] word;
        while (position) {
            auto node = visited[position];
            word ~= steps[node.generator];
            position = node.parent;
        }
        word.reverse;
        result[name] = Description(word, phase);
    }
    return result;
}

final class CliffordBasis {
    private bool[string] supported;
    private Description[string] replacements;

    this(string[] requested, bool sqrtT = false) {
        string[] allowed;
        foreach (name; requested) {
            if (name == "t" || name == "tdg" || sqrtT && (name == "st" || name == "stdg")) continue;
            if (!cliffordNames.canFind(name)) throw new Exception("unsupported Clifford generator " ~ name);
            if (name !in supported) allowed ~= name;
            supported[name] = true;
        }
        supported["t"] = supported["tdg"] = true;
        if (sqrtT) supported["st"] = supported["stdg"] = true;
        string[] one, two;
        foreach (name; cliffordNames) {
            if (name in supported) continue;
            if (arity(name) == 1) one ~= name;
            else two ~= name;
        }
        foreach (name, word; generate(allowed, 1, one)) replacements[name] = word;
        if (two.length) foreach (name, word; generate(allowed, 2, two)) replacements[name] = word;
    }

    Primitive[] translate(Primitive primitive) {
        if (primitive.name == "gphase" || primitive.name in supported) return [primitive];
        auto description = replacements[primitive.name];
        Primitive[] result;
        if (description.phase)
            result ~= Primitive("gphase", null, (Rational(description.phase) / Rational(4)).piText(),
                                [description.phase * cast(double) PI / 4]);
        foreach (op; description.operations) {
            Wire[] wires;
            foreach (index; op.wires) wires ~= primitive.wires[index];
            result ~= Primitive(op.name, wires);
        }
        return result;
    }
}

CliffordBasis parseBasis(string specification, bool sqrtT = false) {
    if (specification == "all") return new CliffordBasis(cliffordNames.dup, sqrtT);
    specification = specification.strip();
    if (specification.length < 2 || specification[0] != '[' || specification[$-1] != ']')
        throw new Exception((sqrtT ? "--clifford-st-ext" : "--clifford-t-ext") ~ " expects a bracketed gate list");
    auto names = specification[1 .. $-1].split(",");
    if (names.length && !names[$-1].strip().length) names = names[0 .. $-1];
    foreach (ref name; names) {
        name = name.strip();
        if (name.length > 1 && (name[0] == '\'' || name[0] == '"') && name[$-1] == name[0])
            name = name[1 .. $-1];
    }
    return new CliffordBasis(names, sqrtT);
}

string cliffordDefinitions(string[] requested) {
    if (!requested.length) return "";
    auto canonical = new CliffordBasis(["h", "s", "cx"]);
    auto buffer = appender!string();
    requested.sort();
    foreach (name; requested) {
        auto wires = arity(name) == 1 ? [Wire(0, "a")] : [Wire(0, "a"), Wire(1, "b")];
        buffer.put("gate " ~ name ~ (wires.length == 1 ? " a {\n" : " a, b {\n"));
        foreach (operation; canonical.translate(Primitive(name, wires))) {
            if (operation.name == "gphase") buffer.put("  gphase(" ~ operation.phase ~ ");\n");
            else {
                buffer.put("  " ~ operation.name ~ " " ~ operation.wires[0].text);
                if (operation.wires.length == 2) buffer.put(", " ~ operation.wires[1].text);
                buffer.put(";\n");
            }
        }
        buffer.put("}\n");
    }
    return buffer.data;
}
