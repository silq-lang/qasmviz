module qasm2;

import basis : CliffordBasis, nonstandardCliffords;
import gates : Primitive, Wire, canonicalName;
import target : namedTargetGates, targetDefinitions;
import std.algorithm : canFind;
import std.array : appender, join;
import std.format : format;
import std.math : PI, remainder;

final class Qasm2ExportError : Exception {
    this(string detail) { super("--dump2 unavailable: " ~ detail); }
}

/// Strict qelib1 export. Every emitted line is one qop, optionally guarded.
final class Qasm2Writer {
    size_t width;
    private typeof(appender!string()) buffer;
    private CliffordBasis canonical;
    private bool[string] definitions;
    private size_t statements, work;

    this(size_t width, size_t[] bitWidths) {
        this.width = width;
        buffer = appender!string();
        if (width) buffer.put(format!"qreg q[%s];\n"(width));
        foreach (i, size; bitWidths) buffer.put(format!"creg %s[%s];\n"(classical(i), size));
    }

    static string classical(size_t index) {
        return index == 0 ? "c" : format!"c%s"(index);
    }

    static string condition(size_t register, string value) {
        return format!"if (%s == %s) "(classical(register), value);
    }

    void step() {
        if (++work > 2_000_000) throw new Qasm2ExportError("unrolling exceeds the export work budget");
    }

    void operation(string statement, string guard = "") {
        if (++statements > 1_000_000)
            throw new Qasm2ExportError("expanded output exceeds one million operations");
        buffer.put(guard ~ statement ~ ";\n");
    }

    string finish() {
        return "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
            ~ targetDefinitions(definitions.keys, true) ~ buffer.data;
    }

    string qubit(size_t wire) { return format!"q[%s]"(wire); }

    void phase(double angle, string guard) {
        angle = remainder(angle, 2 * cast(double) PI);
        if (angle == 0) return;
        if (!width) throw new Qasm2ExportError("nonzero global phase requires a qubit");
        gate("u1", [0], [angle], guard);
        gate("x", [0], [], guard);
        gate("u1", [0], [angle], guard);
        gate("x", [0], [], guard);
    }

    void gate(string name, size_t[] wires, double[] angles, string guard = "", string modifier = "") {
        if (name == "st" || name == "stdg") {
            angles = [cast(double)(name == "st" ? PI / 8 : -PI / 8)];
            name = "u1";
        }
        name = canonicalName(name);
        if (modifier.length) {
            auto open = modifier == "negctrl";
            if (open) gate("x", wires[0 .. 1], [], guard);
            switch (name) {
                case "id": break;
                case "gphase": gate("u1", wires, angles, guard); break;
                case "x", "y", "z": gate("c" ~ name, wires, [], guard); break;
                case "cx", "CX": gate("ccx", wires, [], guard); break;
                case "p", "u1": gate("cu1", wires, angles, guard); break;
                case "s": gate("cu1", wires, [PI / 2], guard); break;
                case "sdg": gate("cu1", wires, [-PI / 2], guard); break;
                case "t": gate("cu1", wires, [PI / 4], guard); break;
                case "tdg": gate("cu1", wires, [-PI / 4], guard); break;
                case "sx", "sxdg":
                    gate("h", wires[1 .. $], [], guard);
                    gate("cu1", wires, [name == "sx" ? PI / 2 : -PI / 2], guard);
                    gate("h", wires[1 .. $], [], guard);
                    break;
                case "h": gate("ch", wires, [], guard); break;
                case "rx", "ry", "rz": gate("c" ~ name, wires, angles, guard); break;
                case "swap": gate("cswap", wires, [], guard); break;
                case "U", "u3":
                    gate("cu3", wires, angles, guard);
                    if (name == "U") gate("u1", wires[0 .. 1], [angles[0] / 2], guard);
                    break;
                case "u2": gate("cu3", wires, [PI / 2, angles[0], angles[1]], guard); break;
                default: throw new Qasm2ExportError("unsupported controlled gate " ~ name);
            }
            if (open) gate("x", wires[0 .. 1], [], guard);
            return;
        }

        switch (name) {
            case "gphase": phase(angles[0], guard); return;
            case "CX": name = "cx"; break;
            case "U":
                gate("u3", wires, angles, guard);
                phase(angles[0] / 2, guard);
                return;
            case "p": name = "u1"; break;
            case "cp": name = "cu1"; break;
            case "crx":
                gate("h", wires[1 .. 2], [], guard);
                gate("crz", wires, angles, guard);
                gate("h", wires[1 .. 2], [], guard);
                return;
            case "cry":
                gate("cu3", wires, [angles[0], 0, 0], guard);
                return;
            case "cu":
                gate("u1", wires[0 .. 1], angles[3 .. 4], guard);
                gate("cu3", wires, angles[0 .. 3], guard);
                return;
            case "cswap":
                gate("cx", [wires[2], wires[1]], [], guard);
                gate("ccx", wires, [], guard);
                gate("cx", [wires[2], wires[1]], [], guard);
                return;
            case "swap":
                gate("cx", wires, [], guard);
                gate("cx", [wires[1], wires[0]], [], guard);
                gate("cx", wires, [], guard);
                return;
            case "sx":
                gate("h", wires, [], guard);
                gate("s", wires, [], guard);
                gate("h", wires, [], guard);
                return;
            default: break;
        }
        if (nonstandardCliffords.canFind(name)) {
            if (canonical is null) canonical = new CliffordBasis(["h", "s", "cx"]);
            Wire[] operands;
            foreach (wire; wires) operands ~= Wire(wire, "");
            foreach (primitive; canonical.translate(Primitive(name, operands))) {
                size_t[] actual;
                foreach (wire; primitive.wires) actual ~= wire.id;
                gate(primitive.name, actual, primitive.parameters, guard);
            }
            return;
        }
        if (namedTargetGates.canFind(name)) definitions[name] = true;
        else if (!["u3", "u2", "u1", "cx", "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
              "rx", "ry", "rz", "cz", "cy", "ch", "ccx", "crz", "cu1", "cu3"].canFind(name))
            throw new Qasm2ExportError("unsupported qelib1 gate " ~ name);
        string[] arguments, operands;
        foreach (angle; angles) arguments ~= format!"%.17g"(angle);
        foreach (wire; wires) operands ~= qubit(wire);
        auto params = arguments.length ? "(" ~ arguments.join(",") ~ ")" : "";
        operation(name ~ params ~ " " ~ operands.join(","), guard);
    }
}
