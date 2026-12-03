module routing;

import gates : Primitive, Wire;
import std.json : JSONType, parseJSON;
import std.format : format;

version (FakeFez) {
    enum hasFakeFez = true;
    private enum configuration = import("conf_fez.json");
    private enum properties = import("props_fez.json");
} else {
    enum hasFakeFez = false;
}

/// Keep a fixed starting layout across every branch and loop. Temporary moves
/// are undone after each nonlocal gate, so resets and measurements always use
/// the original physical addresses, including on paths that skip a gate.
final class FezLayout {
    private size_t[][] graph;
    private size_t[][][size_t] paths;
    private Wire[] wires;
    private bool[ulong] couplings;
    private long[ulong][string] durations;
    private bool timingsLoaded;
    private double sampleNs = 0;

    static ulong edge(size_t a, size_t b) { return (cast(ulong) a << 32) | b; }

    this(size_t logicalWidth, string ancillas, bool physical = false) {
        version (FakeFez) {
            auto config = parseJSON(configuration);
            auto size = cast(size_t) config["n_qubits"].integer;
            if (auto dt = "dt" in config) {
                if (dt.type == JSONType.float_) sampleNs = dt.floating;
                else if (dt.type == JSONType.integer) sampleNs = dt.integer;
                else if (dt.type == JSONType.uinteger) sampleNs = dt.uinteger;
            }
            if (logicalWidth > size)
                throw new Exception(format!"FakeFez has %s qubits but the circuit uses %s"(size, logicalWidth));
            graph.length = size;
            foreach (pair; config["coupling_map"].array) {
                auto a = cast(size_t) pair[0].integer;
                auto b = cast(size_t) pair[1].integer;
                graph[a] ~= b;
                couplings[edge(a, b)] = true;
            }
            foreach (i; 0 .. size) {
                auto name = physical ? format!"$%s"(i) : i < logicalWidth ? "" :
                    format!"%s[%s]"(ancillas, i - logicalWidth);
                wires ~= Wire(i, name);
            }
        } else {
            throw new Exception("--fez requires the qiskit-ibm-runtime submodule and a build with FEZ=1");
        }
    }

    size_t width() const { return wires.length; }
    void nameWire(size_t physical, string name) { wires[physical].text = name; }
    Wire wire(size_t physical) const { return wires[physical]; }
    bool adjacent(size_t a, size_t b) const { return (edge(a, b) in couplings) !is null; }
    double samplingNanoseconds() const { return sampleNs; }

    long durationNs(string instruction, size_t[] operands) {
        if (!operands.length || operands.length > 2) return -1;
        version (FakeFez) {
            if (!timingsLoaded) {
                auto backend = parseJSON(properties);
                foreach (gate; backend["gates"].array) {
                    auto qubits = gate["qubits"].array;
                    if (!qubits.length || qubits.length > 2) continue;
                    auto first = cast(size_t)qubits[0].integer;
                    auto second = qubits.length == 2 ? cast(size_t)qubits[1].integer : uint.max;
                    foreach (parameter; gate["parameters"].array)
                        if (parameter["name"].str == "gate_length" && parameter["unit"].str == "ns")
                            durations[gate["gate"].str][edge(first, second)] = parameter["value"].integer;
                }
                foreach (i, qubit; backend["qubits"].array)
                    foreach (parameter; qubit.array)
                        if (parameter["name"].str == "readout_length" && parameter["unit"].str == "ns")
                            durations["measure"][edge(i, uint.max)] = parameter["value"].integer;
                timingsLoaded = true;
            }
        }
        auto lengths = durations.get(instruction, null);
        auto second = operands.length == 2 ? operands[1] : uint.max;
        return lengths.get(edge(operands[0], second), -1L);
    }

    size_t[] path(size_t from, size_t to) {
        if (auto cached = from in paths) return (*cached)[to];
        size_t[] parents = new size_t[width];
        parents[] = size_t.max;
        size_t[] queue = [from];
        parents[from] = from;
        for (size_t i; i < queue.length; ++i) {
            auto previous = queue[i];
            foreach (next; graph[previous]) {
                if (parents[next] != size_t.max) continue;
                parents[next] = previous;
                queue ~= next;
            }
        }
        size_t[][] all = new size_t[][width];
        foreach (end; queue) {
            size_t[] reverse = [end];
            for (auto current = end; current != from;)
                reverse ~= (current = parents[current]);
            foreach_reverse (item; reverse) all[end] ~= item;
        }
        paths[from] = all;
        return all[to];
    }
}
