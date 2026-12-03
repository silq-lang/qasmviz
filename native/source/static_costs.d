module static_costs;

import gates : Primitive;
import schedule : Clock, Layer, LayerKind, ScheduleNode;
import target : PulseBasis;
import std.algorithm : canFind, sort;
import std.array : join;
import std.format : format;
import std.json : JSONValue;

struct StaticCosts {
    JSONValue[string] fields;
    ulong pulseDepth;
}

private enum rotations = ["rx", "ry", "rz", "p", "U", "u1", "u2", "u3", "s", "sdg", "t", "tdg"];
private enum virtualGates = ["rz", "p", "u1", "id"];

private string soleEntangler(ScheduleNode[] nodes) {
    string name;
    foreach (node; nodes)
        foreach (gate; node.selected) {
            if (gate.wires.length > 2) return "";
            if (gate.wires.length != 2) continue;
            if (name.length && name != gate.name) return "";
            name = gate.name;
        }
    return name;
}

StaticCosts staticCosts(ScheduleNode[] nodes, PulseBasis basis, bool cliffordT, long function(Primitive) tCost) {
    if (!basis.two.length) basis.two = cliffordT ? "cx" : soleEntangler(nodes);
    Clock pulses, rotationClock;
    ulong[string] physical, virtual_, instructions, breakdown;
    ulong physicalCount, virtualCount, instructionCount, oneCount, twoCount, rotationCount, knownT, unknownRotationCount;
    bool hasAngles;

    bool onePulse(string name) {
        if (!basis.one.length) return false;
        if (basis.one == "1q") return ["sx", "sxdg", "x", "rx"].canFind(name);
        if (basis.one == "gpi2") return name == "gpi" || name == "gpi2";
        return name == basis.one || name == basis.one ~ "dg" || basis.weightedX && name == "x";
    }

    bool twoPulse(string name, size_t width) {
        if (basis.two == "2q") return width == 2;
        return name == basis.two || basis.two == "sqrt_iswap" && name == "sqrt_iswap_inv";
    }

    void instruction(string name, ulong count = 1) {
        instructions[name] += count;
        instructionCount += count;
    }

    foreach (node; nodes) {
        switch (node.kind) {
            case LayerKind.gates:
                if (node.instruction.length) {
                    instruction(node.instruction);
                    foreach (layer; node.layers) {
                        pulses.apply(Layer(layer.wires, [1, 0, 0]));
                        rotationClock.apply(Layer(layer.wires));
                    }
                    break;
                }
                foreach (gate; node.selected) {
                    if (gate.name == "gphase") continue;
                    bool idle = basis.virtualZ && virtualGates.canFind(gate.name);
                    if (idle) { ++virtual_[gate.name]; ++virtualCount; }
                    else { ++physical[gate.name]; ++physicalCount; }
                    size_t[] wires;
                    foreach (wire; gate.wires) wires ~= wire.id;
                    auto one = onePulse(gate.name), two = twoPulse(gate.name, wires.length);
                    if (one) oneCount += basis.weightedX && gate.name == "x" ? 2 : 1;
                    if (two) ++twoCount;
                    pulses.apply(Layer(wires, [cast(ulong)!idle, cast(ulong)one, cast(ulong)two]));
                    auto rotation = !basis.virtualZ && !cliffordT && rotations.canFind(gate.name);
                    long cost;
                    if (rotation) {
                        ++rotationCount;
                        auto parameterized = !["s", "sdg", "t", "tdg"].canFind(gate.name);
                        hasAngles |= parameterized;
                        cost = parameterized && !gate.parameters.length ? -1 : tCost(gate);
                        auto key = cost < 0 ? "approx" : format!"%s"(cost);
                        ++breakdown[key];
                        if (cost < 0) ++unknownRotationCount;
                        else knownT += cost;
                    }
                    rotationClock.apply(Layer(wires, [cast(ulong)rotation, cost < 0 ? 0 : cast(ulong)cost, 0]));
                }
                break;
            case LayerKind.measure:
                instruction("measure", node.wires.length);
                foreach (i, wire; node.wires) {
                    auto keys = node.keys.length ? node.keys[i .. i+1] : [];
                    pulses.measure(wire, keys);
                    rotationClock.measure(wire, keys, 0);
                }
                break;
            case LayerKind.reset:
                instruction("reset", node.wires.length);
                foreach (wire; node.wires) pulses.apply(Layer([wire], [1, 0, 0]));
                break;
            case LayerKind.fence:
                if (node.instruction.length) instruction(node.instruction);
                pulses.apply(Layer(node.wires));
                rotationClock.apply(Layer(node.wires));
                break;
            default: break;
        }
    }

    string section(ulong[string] values) {
        auto names = values.keys;
        names.sort();
        string[] entries;
        foreach (name; names) entries ~= format!"%s=%s"(name, values[name]);
        return entries.join(", ");
    }

    string[] sections;
    foreach (group; [physical, instructions, virtual_])
        if (group.length) sections ~= section(group);
    auto total = physicalCount + virtualCount + instructionCount;
    auto display = virtualCount ? format!"%s[+%s]"(physicalCount, virtualCount) : format!"%s"(total);
    auto gates = ["display_count": JSONValue(display), "total_count": JSONValue(total),
                  "gates": JSONValue(physical), "ops": JSONValue(instructions),
                  "breakdown": JSONValue(sections.join("; "))];
    if (basis.virtualZ) {
        gates["virtual"] = JSONValue(virtual_);
        gates["virtual_count"] = JSONValue(virtualCount);
        gates["physical_count"] = JSONValue(physicalCount);
    }
    auto fields = ["gates": JSONValue(gates)];
    auto depth = pulses.peak();
    if (oneCount) {
        fields[basis.one ~ "-count"] = JSONValue(oneCount);
        fields[basis.one ~ "-depth"] = JSONValue(depth[1]);
    }
    if (twoCount) {
        fields[basis.two ~ "-count"] = JSONValue(twoCount);
        fields[basis.two ~ "-depth"] = JSONValue(depth[2]);
    }
    if (hasAngles) {
        auto depthOfRotations = rotationClock.peak();
        fields["rotations"] = JSONValue(["count": JSONValue(rotationCount), "depth": JSONValue(depthOfRotations[0]),
            "breakdown": JSONValue(breakdown), "t-count": JSONValue(knownT),
            "t-depth": unknownRotationCount ? JSONValue(null) : JSONValue(depthOfRotations[1])]);
    }
    return StaticCosts(fields, depth[0]);
}
