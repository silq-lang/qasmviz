module simulation_output;

import std.algorithm : max, sort;
import std.array : appender, replicate;
import std.complex : abs, arg;
import std.format : format;
import std.json : JSONType, JSONValue;
import std.math : PI, fabs = abs, log10, floor, pow;
import std.stdio : writeln;
import unitary : Complex64;

// Both simulation engines report wire zero on the left. Python orders
// sparse results lexicographically by that displayed label.
struct SparseOutput {
    private struct Entry { string basis; Complex64 value; }
    private Entry[] entries;

    void append(string basis, Complex64 value) {
        if (abs(value) > 1e-15) entries ~= Entry(basis, value);
    }

    JSONValue json() {
        entries.sort!((a, b) => a.basis < b.basis);
        auto result = new JSONValue[entries.length];
        foreach (i, entry; entries)
            result[i] = JSONValue(["basis": JSONValue(entry.basis), "re": JSONValue(entry.value.re),
                                   "im": JSONValue(entry.value.im)]);
        return JSONValue(result);
    }
}

private enum pi = cast(double)PI;
private double normalized(double angle) {
    if (angle <= -pi) return angle + 2 * pi;
    if (angle > pi) return angle - 2 * pi;
    return angle;
}

private Complex64 amplitude(JSONValue entry) {
    return Complex64(entry["re"].floating, entry["im"].floating);
}

// Match qasmviz.py's print_pretty_state, including the shared probability
// exponent and the half-open interval (-pi/2, pi/2] for signed terms.
void printState(JSONValue[] states) {
    if (!states.length) { writeln("0"); return; }
    auto origin = arg(amplitude(states[0]));
    auto opposite = normalized(origin + pi);
    bool angles;
    double largest = 0;
    foreach (entry; states) {
        auto v = amplitude(entry);
        largest = max(largest, abs(v));
        auto theta = arg(v);
        if (fabs(normalized(theta - origin)) >= 1e-5 &&
            fabs(normalized(theta - opposite)) >= 1e-5) angles = true;
    }
    if (angles) origin = 0;
    auto exponent = largest > 0 ? max(0, cast(int)floor(-log10(largest * largest))) : 0;
    auto suffix = exponent ? format!"e-%s"(exponent) : "";
    auto scale = pow(10.0, exponent);
    struct Row { string radius, angle; }
    auto rows = new Row[states.length];
    size_t left, right;
    foreach (i, entry; states) {
        auto value = amplitude(entry);
        auto radius = abs(value);
        auto theta = normalized(arg(value) - origin);
        bool negative = theta > pi/2 || theta <= -pi/2;
        if (negative) theta += theta > 0 ? -pi : pi;
        auto sign = negative ? "-" : i ? "+" : " ";
        auto a = sign ~ format!"√%.7f"(radius * radius * scale) ~ suffix;
        auto b = angles ? format!"∠%.7f"(theta) : "";
        left = max(left, a.length);
        right = max(right, b.length);
        rows[i] = Row(a, b);
    }
    foreach (i, row; rows)
        writeln(" ".replicate(left - row.radius.length), row.radius, " ", row.angle,
                " ".replicate(right - row.angle.length), " · |", states[i]["basis"].str, "⟩");
}

// Python's JSON encoder uses a short round-tripping representation for
// doubles and keeps a decimal point on integral floating-point values.
private string component(double value) {
    import std.conv : to;
    import std.algorithm : canFind;
    import std.math : isFinite;
    if (!isFinite(value)) return JSONValue(value).toString();
    if (value == 0) return "0.0";
    auto text = format!"%.15g"(value);
    if (to!double(text) != value) {
        text = format!"%.16g"(value);
        if (to!double(text) != value) text = format!"%.17g"(value);
    }
    if (!text.canFind('.') && !text.canFind('e')) text ~= ".0";
    return text;
}

// Keep the Python state schema and indentation for both standalone
// --run and nested results. Leave non-simulation CLI modes alone.
string simulationJson(JSONValue result) {
    auto out_ = appender!string();
    void render(JSONValue v, string indent) {
        if (v.type == JSONType.float_) { out_.put(component(v.floating)); return; }
        if (v.type != JSONType.object && v.type != JSONType.array) { out_.put(v.toString()); return; }
        auto child = indent ~ "  ";
        bool object = v.type == JSONType.object;
        out_.put(object ? "{" : "[");
        size_t n;
        void line() {
            if (n++) out_.put(",");
            out_.put("\n");
            out_.put(child);
        }
        if (object) {
            auto map = v.object;
            auto keys = map.keys;
            if (keys.length == 3 && "basis" in map && "re" in map && "im" in map)
                keys = ["basis", "re", "im"];
            else {
                int order(string key) {
                    if (key == "file") return 4;
                    if (key == "run") return 3;
                    if (key == "outputs") return 2;
                    if (key == "statevector") return 1;
                    return 0;
                }
                keys.sort!((a, b) => order(a) == order(b) ? a < b : order(a) < order(b));
            }
            foreach (key; keys) {
                line();
                out_.put(JSONValue(key).toString());
                out_.put(": ");
                render(map[key], child);
            }
        } else foreach (item; v.array) {
            line();
            render(item, child);
        }
        if (n) { out_.put("\n"); out_.put(indent); }
        out_.put(object ? "}" : "]");
    }
    render(result, "");
    return out_.data;
}
