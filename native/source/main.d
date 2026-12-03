module main;

import approximation : hasGridSynth;
import basis : parseBasis;
import frontend : Bound, Options, Result, analyze;
import syntax : Diagnostic, parse;
import std.array : appender;
import std.file : readText;
import std.conv : to;
import std.string : indexOf;
import std.format : format;
import std.json : JSONType, JSONValue;
import std.math : isFinite;
import std.stdio : stdin, stderr, writeln, write;
import std.typecons : Yes;

int main(string[] args) {
    auto filename = "stdin";
    try {
        bool dump, json, cost, noCost, positional;
        Options options;
        bool loopLimit, epsilonSet;
        string[] paths;
        for (size_t i = 1; i < args.length; ++i) {
            auto arg = args[i];
            if (!positional && arg.length > 1 && arg[0] == '-') {
                auto split = arg.indexOf('=');
                auto flag = split < 0 ? arg : arg[0 .. split];
                string value() {
                    if (split >= 0) return arg[split + 1 .. $];
                    if (++i >= args.length) throw new Exception(flag ~ " requires a value");
                    return args[i];
                }
                size_t positive() {
                    try {
                        auto count = to!size_t(value());
                        if (count > 0) return count;
                    } catch (Exception) {}
                    throw new Exception(flag ~ " requires a positive integer");
                }
                switch (flag) {
                    case "--": positional = true; break;
                    case "-h", "--help":
                        writeln("Usage: qasmviz [--clifford-t] [--dump] [--cost] [--json] [FILE ...]");
                        writeln("Read OpenQASM 3 from FILE or stdin and report execution-count bounds.");
                        writeln("--clifford-t lowers supported operations to Clifford+T.");
                        writeln("--eps sets the error budget per approximated Rz rotation (default 1e-10).");
                        writeln("Approximate synthesis: ", hasGridSynth ? "available" : "build with GRIDSYNTH=1");
                        return 0;
                    case "--clifford-t":
                    case "--clifford-t-ext":
                        if (options.cliffordT) throw new Exception("at most one target may be specified");
                        options.cliffordT = true;
                        if (flag == "--clifford-t-ext") options.basis = parseBasis(split < 0 ? "all" : value());
                        break;
                    case "--opt":
                        auto level = to!uint(value());
                        if (level > 3) throw new Exception("--opt requires a level from 0 to 3");
                        options.optimization = level;
                        break;
                    case "--width": options.maxWidth = positive(); break;
                    case "--max-inline-statements": options.maxInlineStatements = positive(); break;
                    case "--eps":
                        auto epsilon = to!double(value());
                        if (!isFinite(epsilon) || epsilon < 0 || epsilon > 1)
                            throw new Exception("--eps must be finite and between 0 and 1 (0 uses the default)");
                        if (epsilon != 0) options.epsilon = epsilon;
                        epsilonSet = true;
                        break;
                    case "--max-loop-variants":
                        options.maxLoopVariants = positive();
                        loopLimit = true;
                        break;
                    case "--dump": dump = true; break;
                    case "--dump2": options.dump2 = true; break;
                    case "--run": options.simulate = true; break;
                    case "--cost": cost = true; break;
                    case "--no-cost": noCost = true; break;
                    case "--json": json = true; break;
                    case "--no-cancel-swaps": break; // The exact lowering preserves all logical swaps.
                    default: throw new Exception("unsupported option " ~ arg);
                }
            } else paths ~= arg;
        }
        if (epsilonSet && !options.cliffordT) throw new Exception("--eps requires --clifford-t");
        if (loopLimit && !options.cliffordT) throw new Exception("--max-loop-variants requires --clifford-t");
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
            auto result = analyze(parse(source), options);
            const withCosts = !noCost && (cost || !dump && !options.dump2 && !options.simulate);
            if (json) {
                auto obj = result.json(withCosts, dump);
                if (options.dump2) obj["qasm2"] = JSONValue(result.qasm2);
                if (options.simulate) {
                    if (withCosts || dump || options.dump2) obj["run"] = result.run;
                    else obj = result.run;
                }
                if (paths.length > 1) obj["file"] = JSONValue(filename);
                results ~= obj;
                continue;
            }
            if (paths.length > 1) writeln("### ", filename);
            if (dump) {
                write(result.qasm);
                if (!result.qasm.length || result.qasm[$-1] != '\n') writeln();
            }
            if (options.dump2) write(result.qasm2);
            if (withCosts) {
                writeln("width: ", result.width);
                foreach (metric; Result.metrics) {
                    auto bound = result.counts.get(metric, Bound.init);
                    write(metric, ": ", bound.lower);
                    if (bound.unknownUpper) write("..unknown");
                    else if (bound.lower != bound.upper) write("..", bound.upper);
                    auto mean = metric in result.expectations;
                    if (mean !is null && !mean.isNull && (bound.unknownUpper || bound.lower != bound.upper))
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
            if (options.simulate) {
                if (result.run["clbits"].type == JSONType.string)
                    writeln("classical bits: ", result.run["clbits"].str);
                foreach (entry; result.run["statevector"].array)
                    writeln(format!"%.12g %+.12gi |%s⟩"(entry["re"].floating,
                                                           entry["im"].floating, entry["basis"].str));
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
