module main;

import approximation : hasGridSynth, hasCycloSynth;
import basis : parseBasis;
import frontend : Bound, Options, Result, analyze;
import host : HostLibrary;
import includes : resolveIncludes;
import routing : hasFakeFez;
import simulation : Simulator, hasQBlaze;
import simulation_output : printState, simulationJson;
import syntax : Diagnostic, parse;
import target : parseTarget;
import std.algorithm : canFind, max, sort;
import std.array : appender, join;
import std.process : environment;
import std.file : readText;
import std.conv : to;
import std.string : indexOf, strip;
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
        string hostLibrary;
        bool loopLimit, epsilonSet;
        string[] paths, includeDirectories;
        for (size_t i = 1; i < args.length; ++i) {
            auto arg = args[i];
            if (!positional && arg.length > 1 && arg[0] == '-') {
                if (arg.length > 2 && arg[0 .. 2] == "-I" && arg[2] != '=') {
                    includeDirectories ~= arg[2 .. $];
                    continue;
                }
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
                        printHelp();
                        return 0;
                    case "--clifford-t", "--clifford-t-ext", "--clifford-st", "--clifford-st-ext":
                        if (options.cliffordT || options.hardware.flag.length) throw new Exception("at most one target may be specified");
                        options.cliffordT = true;
                        options.sqrtT = flag == "--clifford-st" || flag == "--clifford-st-ext";
                        if (flag == "--clifford-t-ext" || flag == "--clifford-st-ext") {
                            auto choices = "all";
                            if (split >= 0) choices = value();
                            else if (i + 1 < args.length) {
                                auto following = args[i + 1].strip();
                                if (following.length >= 2 && following[0] == '[' && following[$-1] == ']') {
                                    choices = following;
                                    ++i;
                                }
                            }
                            options.basis = parseBasis(choices, options.sqrtT);
                        }
                        break;
                    case "--cx-u", "--tk2", "--cx-sx", "--cz-sx", "--ecr-sx", "--iswap-rx", "--rzz-rx",
                         "--rxx-rx", "--cx-rx", "--cz-rx", "--ibm-eagle", "--ibm-heron",
                         "--ibm-heron-frac", "--rigetti", "--xxphase-rx", "--aqt", "--iqm",
                         "--quantinuum-h", "--sqrtiswap-phxz", "--google-sqrtiswap",
                         "--google-sycamore", "--quera-gemini", "--ionq-aria", "--ionq-forte", "--fez":
                        if (options.cliffordT || options.hardware.flag.length)
                            throw new Exception("at most one target may be specified");
                        options.hardware = parseTarget(flag);
                        break;
                    case "--opt":
                        auto level = to!uint(value());
                        if (level > 3) throw new Exception("--opt requires a level from 0 to 3");
                        options.optimization = level;
                        break;
                    case "--width": options.maxWidth = positive(); break;
                    case "--input-width", "--output-width":
                        auto argument = value();
                        size_t width;
                        try { width = to!size_t(argument); }
                        catch (Exception) { throw new Exception(flag ~ " requires a nonnegative integer"); }
                        if (width == size_t.max || !argument.length || argument[0] == '-')
                            throw new Exception(flag ~ " requires a nonnegative logical width");
                        if (flag == "--input-width") options.boundaries.input = width;
                        else options.boundaries.output = width;
                        break;
                    case "--max-inline-statements": options.maxInlineStatements = positive(); break;
                    case "-I", "--include-dir":
                        auto directory = value();
                        if (!directory.length) throw new Exception(flag ~ " requires an include directory");
                        includeDirectories ~= directory;
                        break;
                    case "--input":
                        auto assignment = value();
                        auto equals = assignment.indexOf('=');
                        if (equals <= 0 || equals == assignment.length - 1)
                            throw new Exception("--input requires NAME=VALUE");
                        auto name = assignment[0 .. equals];
                        if (name in options.inputs) throw new Exception("multiple bindings for input " ~ name);
                        options.inputs[name] = assignment[equals+1 .. $];
                        break;
                    case "--host-library":
                        if (hostLibrary.length) throw new Exception("only one --host-library may be supplied");
                        hostLibrary = value();
                        if (!hostLibrary.length) throw new Exception("--host-library requires a file path");
                        break;
                    case "--use-mbu":
                        if (split >= 0) throw new Exception("--use-mbu takes no value");
                        options.useMBU = true;
                        break;
                    case "--lower-mcx":
                        if (split >= 0) throw new Exception("--lower-mcx takes no value");
                        options.lowerMCX = true;
                        break;
                    case "--use-cyclosynth":
                        if (split >= 0) throw new Exception("--use-cyclosynth takes no value");
                        options.useCycloSynth = true;
                        break;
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
                    case "--show": options.show = true; break;
                    case "--compact": options.compact = true; break;
                    case "--fold":
                        if (split >= 0) options.folding = to!long(value());
                        else if (i + 1 < args.length) {
                            try { options.folding = to!long(args[i+1]); ++i; }
                            catch (Exception) { options.folding = 0; }
                        } else options.folding = 0;
                        if (options.folding < -1) throw new Exception("--fold must be positive, 0 or -1");
                        break;
                    case "--dump": dump = true; break;
                    case "--dump2": options.dump2 = true; break;
                    case "--use-qblaze", "--no-qblaze":
                        if (split >= 0) throw new Exception(flag ~ " takes no value");
                        auto choice = flag == "--use-qblaze" ? Simulator.qblaze : Simulator.native;
                        if (options.simulator != Simulator.automatic && choice != options.simulator)
                            throw new Exception("conflicting qblaze options");
                        options.simulator = choice;
                        break;
                    case "--qblaze-threads":
                        options.qblazeThreads = positive();
                        import std.parallelism : totalCPUs;
                        if (options.qblazeThreads > totalCPUs)
                            throw new Exception("--qblaze-threads exceeds the CPU count");
                        break;
                    case "--run": options.simulate = true; break;
                    case "--shots":
                        options.shots = positive();
                        options.simulate = true;
                        break;
                    case "--seed":
                        auto seed = value();
                        try { options.seed = to!uint(seed); }
                        catch (Exception) { throw new Exception("--seed requires an unsigned 32-bit integer"); }
                        break;
                    case "--cost": cost = true; break;
                    case "--no-cost": noCost = true; break;
                    case "--json": json = true; break;
                    case "--no-cancel-swaps": options.noCancelSwaps = true; break;
                    case "--legacy-u": options.legacyU = true; break;
                    default: throw new Exception("unsupported option " ~ arg);
                }
            } else paths ~= arg;
        }
        if (options.boundaries.specified && !options.cliffordT && !options.lowerMCX && !options.useMBU)
            throw new Exception("--input-width and --output-width require --clifford-t, --clifford-st, --lower-mcx or --use-mbu");
        if (options.useCycloSynth && !options.cliffordT)
            throw new Exception("--use-cyclosynth requires --clifford-t or --clifford-st");
        if (options.useCycloSynth && !hasCycloSynth)
            throw new Exception("--use-cyclosynth requires a build with CYCLOSYNTH=1");
        if (epsilonSet && !options.cliffordT) throw new Exception("--eps requires --clifford-t or --clifford-st");
        if (loopLimit && !options.cliffordT) throw new Exception("--max-loop-variants requires --clifford-t or --clifford-st");
        if (options.qblazeThreads) {
            if (options.simulator == Simulator.native)
                throw new Exception("--qblaze-threads conflicts with --no-qblaze");
            options.simulator = Simulator.qblaze;
        }
        if (options.simulator != Simulator.automatic && !options.simulate)
            throw new Exception("simulator selection requires --run or --shots");
        if (options.simulator == Simulator.qblaze && !hasQBlaze)
            throw new Exception("--use-qblaze requires a build with QBLAZE=1");
        if (!options.seed.isNull && !options.simulate) throw new Exception("--seed requires --run or --shots");
        if (hostLibrary.length) options.host = new HostLibrary(hostLibrary);
        scope(exit) if (options.host !is null) options.host.close();
        if (!paths.length) paths = ["-"];
        const selectedOutput = options.show || dump || options.dump2 || options.simulate || cost || json;
        options.defaultShow = !selectedOutput && paths.length == 1;
        const withCosts = !noCost && (cost || !selectedOutput ||
            (json ? !dump && !options.dump2 && !options.simulate && !options.show : options.show));
        options.skipCosts = !withCosts;
        options.skipQasm3 = !dump;
        if (options.folding == 0) {
            try { options.folding = to!long(environment.get("COLUMNS", "80")); }
            catch (Exception) { options.folding = 80; }
            if (options.folding <= 0) options.folding = 80;
        }
        JSONValue[] results;
        foreach (path; paths) {
            filename = path == "-" ? "stdin" : path;
            string source;
            if (path == "-") {
                auto buffer = appender!string;
                foreach (line; stdin.byLine(Yes.keepTerminator)) buffer.put(line);
                source = buffer.data;
            } else source = readText(path);
            auto result = analyze(resolveIncludes(parse(source), path, includeDirectories), options);
            if (json) {
                auto obj = result.json(withCosts, dump);
                if (options.show) obj["diagram"] = JSONValue(result.diagram);
                if (options.dump2) obj["qasm2"] = JSONValue(result.qasm2);
                if (options.simulate) {
                    if (withCosts || dump || options.dump2 || options.show) obj["run"] = result.run;
                    else obj = result.run;
                }
                if (paths.length > 1) obj["file"] = JSONValue(filename);
                results ~= obj;
                continue;
            }
            if (paths.length > 1) writeln("### ", filename);
            if (result.diagram.length) {
                write(result.diagram);
                if (result.diagram[$-1] != '\n') writeln();
            }
            if (dump) {
                write(result.qasm);
                if (!result.qasm.length || result.qasm[$-1] != '\n') writeln();
            }
            if (options.dump2) write(result.qasm2);
            if (withCosts) printCosts(result);
            if (options.simulate) {
                if (result.diagram.length || dump || options.dump2 || withCosts || paths.length > 1) writeln();
                printSimulation(result.run);
            }
        }
        if (json) {
            auto data = paths.length == 1 ? results[0] : JSONValue(results);
            writeln(options.simulate && !options.shots ? simulationJson(data) : data.toPrettyString());
        }
        return 0;
    } catch (Exception exc) {
        stderr.writeln(filename, ":", exc.msg);
        return 2;
    }
}

private void printHelp() {
    writeln("Usage: qasmviz [OPTIONS] [FILE ...]");
    writeln("Read OpenQASM 2 or 3. Omit FILE or use - to read from stdin.");
    writeln();
    writeln("Select at most one target");
    writeln("  --clifford-t  --clifford-t-ext[=GATES]  --cx-u  --tk2");
    writeln("  --clifford-st --clifford-st-ext[=GATES]  Clifford + sqrt(T)");
    writeln("  --cx-sx  --cz-sx  --ecr-sx  --iswap-rx  --rzz-rx  --rxx-rx  --cx-rx  --cz-rx");
    writeln("  --xxphase-rx  --sqrtiswap-phxz  --ibm-eagle  --ibm-heron  --ibm-heron-frac");
    writeln("  --rigetti  --aqt  --iqm  --quantinuum-h  --quera-gemini  --ionq-aria  --ionq-forte");
    writeln("  --google-sycamore  --google-sqrtiswap  --fez");
    writeln();
    writeln("Select output");
    writeln("  --show [--fold[=N]]    Draw the circuit, optionally folded to N columns.");
    writeln("  --compact             Use the one-line-per-qubit circuit drawing.");
    writeln("  --dump / --dump2      Emit OpenQASM 3 or strict OpenQASM 2.");
    writeln("  --cost / --no-cost    Include or suppress resource estimates.");
    writeln("  --run                 Simulate one trajectory and print its final state.");
    writeln("  --shots N             Count classical outcomes over N trajectories.");
    writeln("  --use-qblaze          Require qblaze for --run or --shots.");
    writeln("  --no-qblaze           Use the built-in simulator.");
    writeln("  --qblaze-threads N    Set the qblaze worker count.");
    writeln("  --seed N              Use an unsigned 32-bit simulation seed.");
    writeln("  --json                Emit the selected results as JSON.");
    writeln();
    writeln("Configure input and lowering");
    writeln("  -I DIR, --include-dir DIR    Add an OpenQASM include search directory.");
    writeln("  --input NAME=VALUE           Bind an OpenQASM input.");
    writeln("  --host-library FILE          Load extern implementations and ideal calibration models.");
    writeln("  --legacy-u                   Use the OpenQASM 2 phase convention for U.");
    writeln("  --use-mbu                    Erase clean temporary ANDs by measurement and conditional CZ.");
    writeln("  --lower-mcx                  Reduce larger controlled X gates to Toffolis, with or without a target.");
    writeln("  --use-cyclosynth             Opt into cyclosynth for Clifford+T (automatic for sqrt(T)).");
    writeln("  --eps E                      Per-rotation approximation budget (default 1e-10).");
    writeln("  --opt N                      Optimization level from 0 through 3 (default 3).");
    writeln("  --width N                    Limit circuit width including ancillas.");
    writeln("  --input-width N              Promise wires after the first N start in |0>.");
    writeln("  --output-width N             Promise wires after the first N finish in |0>.");
    writeln("  --max-loop-variants N        Limit generated specialization cases (default 256).");
    writeln("  --max-inline-statements N    Set the inlining work limit (default 10000).");
    writeln("  --no-cancel-swaps            Keep swaps in the all-zero initialization pre-pass.");
    writeln();
    writeln("Approximate synthesis: ", hasGridSynth ? "available (GridSynth, default for Clifford+T)" :
            "build with GRIDSYNTH=1 for default Clifford+T synthesis");
    writeln("qblaze: ", hasQBlaze ? "available (default)" : "build with QBLAZE=1");
    writeln("Cyclosynth: ", hasCycloSynth ? "available" : "build with CYCLOSYNTH=1");
    writeln("FakeFez routing: ", hasFakeFez ? "available" : "build with FEZ=1");
}

private void printSimulation(JSONValue result) {
    if (auto shots = "shots" in result) {
        writeln("shots: ", shots.uinteger);
        auto counts = result["counts"].object;
        auto outcomes = counts.keys;
        outcomes.sort();
        foreach (bits; outcomes) writeln(bits.length ? bits : "(no classical bits)", ": ", counts[bits].uinteger);
        if (auto outputs = "outcomes" in result) writeln(outputs.toPrettyString());
        return;
    }
    if (result["clbits"].type == JSONType.string)
        writeln("classical bits: ", result["clbits"].str);
    printState(result["statevector"].array);
    if (auto outputs = "outputs" in result) writeln(outputs.toPrettyString());
}

private string interval(Bound bounds) {
    if (bounds.unknownUpper) return format!"≥ %s"(bounds.lower);
    if (bounds.lower == bounds.upper) return format!"%s"(bounds.lower);
    return format!"%s..%s"(bounds.lower, bounds.upper);
}

private void printCosts(ref Result result) {
    struct Row { string name, value; }
    Row[] rows = [Row("width", format!"%s"(result.width)), Row("clbits", format!"%s"(result.clbits))];
    bool shown;
    Row metric(string name, Bound bounds, JSONValue* mean) {
        if (mean is null || mean.isNull || !bounds.unknownUpper && bounds.lower == bounds.upper)
            return Row(name, interval(bounds));
        shown = true;
        return Row("E[" ~ name ~ "]", mixed(*mean) ~ "  [" ~ interval(bounds) ~ "]");
    }
    auto gateSummary = "gates" in result.staticDetails;
    if (gateSummary !is null) {
        auto view = (*gateSummary)["display_count"].str;
        auto breakdown = (*gateSummary)["breakdown"].str;
        rows ~= Row("gates", breakdown.length ? view ~ "  (" ~ breakdown ~ ")" : view);
    }
    foreach (name; result.metrics)
        if ((name != "gate-count" || gateSummary is null) && (name != "delays" || name in result.counts))
            rows ~= metric(name, result.counts.get(name, Bound.init), name in result.expectations);
    if (auto value = "mcm-count" in result.counts) rows ~= metric("mcm-count", *value, null);
    foreach (name; ["depth", "t-depth", "2q-depth", "st-depth", "weighted-t-depth", "mcm-depth"])
        if (auto depth = name in result.depthBounds) rows ~= metric(name, *depth, name in result.expectedDepths);
    auto details = result.staticDetails.keys;
    details.sort();
    foreach (name; details) {
        auto value = result.staticDetails[name];
        if (value.type != JSONType.uinteger || result.metrics.canFind(name) || name in result.depthBounds) continue;
        rows ~= Row(name, format!"%s"(value.uinteger));
    }
    if (auto rotations = "rotations" in result.staticDetails) {
        auto display = rotationCount(*rotations);
        rows ~= Row("rot-count", display);
        auto depth = format!"%s"((*rotations)["depth"].uinteger);
        auto tDepth = (*rotations)["t-depth"];
        if (!tDepth.isNull && tDepth.uinteger) depth ~= format!"  (T-depth: %s)"(tDepth.uinteger);
        rows ~= Row("rot-depth", depth);
    }
    if (gateSummary is null) {
        string[] names;
        foreach (name; result.counts.keys)
            if (name.length > 5 && name[0 .. 5] == "gate:") names ~= name[5 .. $];
        names.sort();
        string[] gates;
        foreach (name; names) {
            auto bounds = result.counts["gate:" ~ name];
            JSONValue* mean;
            if (auto values = "gate-counts" in result.expectations) mean = name in *values;
            auto item = metric(name, bounds, mean);
            gates ~= item.name ~ "=" ~ item.value;
        }
        if (gates.length) rows ~= Row("gate-counts", gates.join(", "));
    }
    size_t left;
    foreach (row; rows) left = max(left, row.name.length);
    foreach (row; rows) writeln(format!"%*s: %s"(cast(int) left, row.name, row.value));
    if (shown) writeln("Expectations start with all qubits in |0⟩.");
}

private string rotationCount(JSONValue rotations) {
    auto counts = rotations["breakdown"];
    ulong read(string key) {
        auto entry = key in counts;
        return entry is null ? 0 : entry.uinteger;
    }
    auto total = rotations["count"].uinteger;
    auto clifford = read("0"), approximate = read("approx");
    auto nonClifford = total - clifford;
    auto display = clifford ? format!"%s[+%s]"(nonClifford, clifford) : format!"%s"(total);
    if (nonClifford == approximate) return display;

    ulong[] weights;
    foreach (key; counts.object.keys)
        if (key != "0" && key != "approx") weights ~= to!ulong(key);
    weights.sort();
    string[] labels;
    foreach (weight; weights) {
        auto digits = format!"%s"(weight);
        string label = "T";
        if (weight > 1) {
            enum superscripts = "⁰¹²³⁴⁵⁶⁷⁸⁹"d;
            foreach (digit; digits) label ~= to!string(superscripts[digit - '0']);
        }
        labels ~= format!"%s=%s"(label, read(digits));
    }
    if (approximate) labels ~= format!"approx=%s"(approximate);
    auto breakdown = labels.join(", ");
    if (clifford) breakdown ~= format!"; clifford=%s"(clifford);
    return display ~ "  (" ~ breakdown ~ ")";
}

private string mixed(JSONValue mean) {
    import std.bigint : BigInt;
    BigInt integer(JSONValue value) {
        return value.type == JSONType.string ? BigInt(value.str) : BigInt(value.integer);
    }
    auto numerator = integer(mean["numerator"]);
    auto denominator = integer(mean["denominator"]);
    auto whole = numerator / denominator;
    auto remainder = numerator % denominator;
    return remainder != 0 ? format!"%s + %s/%s"(whole, remainder, denominator) : format!"%s"(whole);
}
