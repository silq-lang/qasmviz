module main;

import frontend : Bound, Result, analyze;
import syntax : Diagnostic, parse;
import std.array : appender;
import std.file : readText;
import std.format : format;
import std.json : JSONValue;
import std.stdio : stdin, stderr, writeln, write;
import std.typecons : Yes;

int main(string[] args) {
    auto filename = "stdin";
    try {
        bool dump, json, cost, cliffordT, positional;
        string[] paths;
        foreach (arg; args[1 .. $]) {
            if (!positional && arg.length > 1 && arg[0] == '-') {
                switch (arg) {
                    case "--": positional = true; break;
                    case "-h", "--help":
                        writeln("Usage: qasmviz [--clifford-t] [--dump] [--cost] [--json] [FILE ...]");
                        writeln("Read OpenQASM 3 from FILE or stdin and report execution-count bounds.");
                        writeln("--clifford-t lowers supported operations to exact Clifford+T.");
                        return 0;
                    case "--clifford-t": cliffordT = true; break;
                    case "--dump": dump = true; break;
                    case "--cost": cost = true; break;
                    case "--json": json = true; break;
                    case "--no-cancel-swaps": break; // The exact lowering preserves all logical swaps.
                    default: throw new Exception("unsupported option " ~ arg);
                }
            } else paths ~= arg;
        }
        if (!paths.length) paths = ["-"];
        JSONValue[] results;
        foreach (path; paths) {
            filename = path == "-" ? "stdin" : path;
            string source;
            if (path == "-") {
                auto buffer = appender!string;
                foreach (line; stdin.byLine(Yes.keepTerminator)) buffer.put(line);
                source = buffer.data;
            } else source = readText(path);
            auto result = analyze(parse(source), cliffordT);
            if (json) {
                auto obj = result.json(cost || !dump, dump);
                if (paths.length > 1) obj["file"] = JSONValue(filename);
                results ~= obj;
                continue;
            }
            if (paths.length > 1) writeln("### ", filename);
            if (dump) {
                write(result.qasm);
                if (!result.qasm.length || result.qasm[$-1] != '\n') writeln();
            }
            if (cost || !dump) {
                writeln("width: ", result.width);
                foreach (metric; Result.metrics) {
                    auto bound = result.counts.get(metric, Bound.init);
                    write(metric, ": ", bound.lower);
                    if (bound.unknownUpper) write("..unknown");
                    else if (bound.lower != bound.upper) write("..", bound.upper);
                    auto mean = metric in result.expectations;
                    if (mean !is null && (bound.unknownUpper || bound.lower != bound.upper))
                        write(" (expected ", mixed(*mean), ", initially zero)");
                    writeln();
                }
                foreach (metric; ["depth", "t-depth", "2q-depth"]) {
                    auto bound = metric in result.depthBounds;
                    if (bound is null) continue;
                    write(metric, ": ", bound.lower);
                    if (bound.unknownUpper) write("..unknown");
                    else if (bound.lower != bound.upper) write("..", bound.upper);
                    if (auto mean = metric in result.expectedDepths)
                        write(" (expected ", mixed(*mean), ", initially zero)");
                    writeln();
                }
            }
        }
        if (json) writeln((paths.length == 1 ? results[0] : JSONValue(results)).toPrettyString());
        return 0;
    } catch (Exception exc) {
        stderr.writeln(filename, ":", exc.msg);
        return 2;
    }
}

private string mixed(JSONValue mean) {
    auto numerator = mean["numerator"].integer;
    auto denominator = mean["denominator"].integer;
    auto whole = numerator / denominator;
    auto remainder = numerator % denominator;
    return remainder ? format!"%s + %s/%s"(whole, remainder, denominator) : format!"%s"(whole);
}
