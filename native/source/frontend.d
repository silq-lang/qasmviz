module frontend;

import approximation : Approximation;
import gates : sqrtTGate, sqrtTWeight;
import array_views : ArrayAxis, ArraySection, IndexSpan;
import basis_facts : diagonal;
import feedback : FeedbackResult, analyzeFeedback, traceReadouts;
import basis : CliffordBasis, cliffordDefinitions, cliffordNames, nonstandardCliffords;
import classical : bitPattern, decimalLiteral, digits, doubleRational, integerLiteral, integerPower, popcount, signedPattern;
import drawing : Drawing, DrawingUnavailable;
import exact : ArithmeticLimit, Rational, fixedPi;
import inlining : ControlPolicy, expandDefinitions, sizedTypeName, typeName;
import gates : Angle, Primitive, Signature, Synthesis, SynthesisError, Wire, canonicalName, rotationPeriod, signature;
import host : HostLibrary;
import matrix_lowering : lowerConditionalPhase, lowerMatrix;
import syntax;
import scratch : Boundaries;
import target : NativeTarget, ParametricGate, namedTargetGates, targetDefinitions;
import simulation : Simulator, Statevector, newStatevector;
import schedule : Clock, Layer, LayerKind, Metric, ScheduleNode, guardWidthLimit;
import qasm2 : Qasm2Writer, Qasm2ExportError;
import mean_depth : expectedDepth;
import optimize : Edit, GateSite, applyEdits, before, simplifyGates;
import probability : AnalysisUnavailable, ExactVector, ProofBudget, Quadratic;
import routing : FezLayout;
import static_costs : staticCosts;
import text_drawing : TextDrawing;
import timing_constraints : Constraint, minimize;
import unitary : Complex64, EigenphaseError, Matrix, cis, controlled, denseEigenbasis, euler, eulerGate, fitsUnitary, qubitEigenbasis,
                 piLiteral, poweredMatrixGate, transformEigenphases, unitary, withPhase;
import std.complex : arg;
import std.algorithm : canFind, countUntil, max, min, sort;
import std.array : appender, join, replace;
import std.bigint : BigInt;
import std.conv : to;
import std.format : format;
import std.json : JSONType, JSONValue;
import std.math : PI, abs, ceil, isFinite, isNaN, log2, round, signbit;
import std.random : unpredictableSeed;
import std.typecons : Nullable;

struct Bound {
    ulong lower, upper;
    bool unknownUpper;

    JSONValue json() const {
        return JSONValue(["lower": JSONValue(lower),
                          "upper": unknownUpper ? JSONValue(null) : JSONValue(upper)]);
    }
}

struct Result {
    string qasm, qasm2, diagram;
    size_t width, clbits;
    bool dynamic, sqrtT;
    JSONValue run;
    Bound[string] counts;
    JSONValue[string] expectations, expectedDepths;
    JSONValue[string] staticDetails;
    Bound[string] depthBounds;

    JSONValue json(bool withCosts, bool withDump) {
        JSONValue[string] result;
        if (withCosts) {
            result["analysis"] = JSONValue(dynamic ? "dynamic" : "static");
            result["bounds"] = JSONValue("conservative");
            result["width"] = JSONValue(width);
            result["clbits"] = JSONValue(clbits);
            JSONValue[string] depths;
            foreach (metric; ["depth", "t-depth", "2q-depth", "st-depth", "weighted-t-depth", "mcm-depth"]) {
                auto interval = metric in depthBounds;
                if (metric == "mcm-depth" && interval is null) continue;
                if (!sqrtT && (metric == "st-depth" || metric == "weighted-t-depth")) continue;
                const fixed = interval !is null && !interval.unknownUpper && interval.lower == interval.upper;
                result[metric] = fixed ? JSONValue(interval.lower) : JSONValue(null);
                if (interval !is null) depths[metric] = interval.json();
            }
            if (depths.length) result["depth-bounds"] = JSONValue(depths);
            if (expectations.length) result["expected-counts"] = JSONValue(expectations);
            if (expectedDepths.length) result["expected-depths"] = JSONValue(expectedDepths);
            foreach (metric; metrics)
                if (metric != "delays" || metric in counts)
                    result[metric] = counts.get(metric, Bound.init).json();
            if (auto mcm = "mcm-count" in counts) result["mcm-count"] = mcm.json();
            JSONValue[string] gateCounts;
            foreach (key, bound; counts)
                if (key.length > 5 && key[0 .. 5] == "gate:") gateCounts[key[5 .. $]] = bound.json();
            result["gate-counts"] = JSONValue(gateCounts);
            foreach (key, value; staticDetails)
                if (key !in result) result[key] = value;
        }
        if (withDump) result["qasm3"] = JSONValue(qasm);
        return JSONValue(result);
    }

    const(string)[] metrics() const {
        static immutable names = ["gate-count", "t-count", "cx-count", "2q-count", "measurements",
                                  "resets", "delays", "st-count", "weighted-t-count"];
        return sqrtT ? names : names[0 .. $-2];
    }
}

private enum TimingUnit { none, ns, dt }

private struct Number {
    Rational value;
    bool inPi;
    bool fractional; // Decimal division, even when its current value is integral.
    bool unsignedInt;
    size_t integerWidth;
    double floating;
    bool bits;
    TimingUnit timing;
    size_t floatWidth;
    size_t angleWidth;
    double imaginary = 0;
    bool complexValue;
    BigInt* initializedBits;

    bool zero() const { return (floatWidth ? floating == 0 : value.isZero()) && imaginary == 0; }

    bool finite() const { return (!floatWidth || isFinite(floating)) && isFinite(imaginary); }
}

private struct Domain {
    BigInt first, step;
    Number*[] values;
    ulong length;
    bool known;
    bool complete = true;
    size_t[][] dependencies;

    Number* at(ulong index) {
        if (values.length) return values[cast(size_t)index];
        return complete ? new Number(Rational(first + step * index, BigInt(1))) : null;
    }

    void add(Number* value, size_t[] keys) {
        values ~= value;
        dependencies ~= keys;
        complete &= value !is null;
    }
}

private enum Flow { normal = 1, break_ = 2, continue_ = 4, end_ = 8 }

private class SelectionShapeError : Diagnostic {
    this(Span span, string message) { super(span, message); }
}

private struct PoweredDefinition {
    Statement[] body;
    Binding[] parameters;
    string[] wires;
}

private struct GateArguments {
    Angle[] angles;
    Matrix matrix;
}

private struct ExternalParameter {
    Binding type;
    ArrayAccess access;
    size_t rank;
}

private struct ExternalSignature {
    ExternalParameter[] parameters;
    Binding result;
    bool writesArrays;
}

private struct ExternalArray {
    Binding source;
    ArraySection section;
}

private struct CalibrationSignature {
    Statement definition;
    Binding result;
    ExternalParameter[] parameters;
    Number*[] constants;
    size_t[] addresses;
}

private struct TimedBlock {
    Rational duration;
    TimingUnit unit;
    bool global;
    bool[size_t] wires;
}

private struct StretchTerm {
    Rational offset;
    Rational[size_t] coefficients;
    TimingUnit unit;
}

private struct StretchVariable {
    Statement declaration;
    size_t occurrence;
}

private struct StretchPlan {
    Number*[][Statement] values;
    Number*[][Statement] knownTimings;
    StretchTerm[][Statement] durations;
    bool[][Statement] dependentBoxes;
    StretchVariable[] variables;
    bool optimize;
}

private struct TimedEvent {
    StretchTerm amount;
    bool[size_t] wires;
    bool global;
    TimedEvent[] contents;
    bool useContentsDuration;
}

private struct GateOperands {
    size_t copies = 1, minimum = 1, maximum = 1;
    string loop;
    Wire[] lane;
}

private struct WireRange {
    string setup, first, step, last;

    string reference(string name) const {
        return format!"%s[%s:%s:%s]"(name, first, step, last);
    }

    string length() const {
        return format!"((%s - %s) / %s + 1)"(last, first, step);
    }
}

private enum GateScalar { invalid, integral, rational, exactAngle, floating, complex_ }

private struct PiAngleTerm {
    Expr coefficient;
    Rational scale;
}

private struct IntegerAngle {
    PiAngleTerm[] terms;
    Rational offset;
    BigInt denominator;
    size_t width, arithmeticWidth;
}

private struct RotationParameter {
    Angle constant;
    string runtime;
    size_t bits;
    int period;

    RotationParameter half() const {
        if (bits) return RotationParameter(Angle.init, runtime, bits, period / 2);
        if (runtime.length) return RotationParameter(Angle.init, "(" ~ runtime ~ ")/2");
        return RotationParameter(constant.half());
    }
}

private struct IntegerComparison {
    Binding variable;
    Number* limit;
    string relation;
}

private class Binding {
    Type type;
    size_t size = 1, first, valueWidth, readySlot, exportIndex;
    bool array, immutableValue, iterator;
    Domain domain;
    string name;
    Number* value;
    Number*[] inferred;
    double numeric;
    Wire[] wireView;
    Reference[] runtimeAliasParts;
    size_t minimumAliasSize;
    size_t aliasEnd;
    string runtimeWireExtent;
    BitAddress[] bitView;
    size_t[] dimensions;
    size_t cells;
    ArrayValue data;
    Number* initializer;
    size_t declarationLoop, writes;
}

private struct BitAddress {
    Binding register_;
    size_t offset;

    size_t key() const { return register_.readySlot + offset; }
}

private struct AliasView {
    size_t[] wires;
    BitAddress[] bits;
}

private struct ReadoutLane {
    size_t bit;
    size_t cell = size_t.max;
}

private struct Induction {
    Binding counter;
    Domain iterations;
}

private struct GateDomain {
    Binding binding;
    ulong length;
    string selector;
    bool loopValues, boolean;
    Number*[] inferred;
    bool residues;
}

private alias ValueDomains = Number*[][Binding];

private class ArrayValue {
    Number*[] elements;
    bool needsCopy;

    this(Number*[] elements) { this.elements = elements; }
}

private struct ArrayContents {
    Number*[] elements;
    size_t[][] dependencies;
}

private struct ArrayPart {
    Expr index;
    Binding source;
    ArraySection section;
    Expr cast_;
}

private struct ScalarOutcomes {
    size_t[] keys;
    Number*[] values;

    bool valid() const { return values.length != 0; }

    Number* at(scope const(size_t)[] inputs, size_t assignment) {
        size_t index;
        foreach (i, key; keys) {
            auto position = inputs.countUntil(key);
            if (position < 0) return null;
            index |= ((assignment >> position) & 1) << i;
        }
        return values[index];
    }
}

private class Shot {
    ExactVector exact;
    Quadratic weight;
    Rational[string] retryCosts;
    Statevector simulation;
    Clock clock;
    Flow flow;
    Number*[Binding] values;
    ArrayValue[Binding] arrays;
    AliasView[Binding] aliases;
    BigInt[Binding] knownBits;
    ulong[string] counts;
    ScalarOutcomes[Binding] integerOutcomes;
    ScalarOutcomes[size_t] bitOutcomes;

    this() { weight = Quadratic(1); }

    Shot fork() {
        auto result = new Shot();
        result.flow = flow;
        result.weight = weight;
        result.retryCosts = retryCosts.dup;
        result.values = values.dup;
        foreach (data; arrays) data.needsCopy = true;
        result.arrays = arrays.dup;
        result.aliases = aliases.dup;
        result.knownBits = knownBits.dup;
        result.clock = clock.copy();
        result.counts = counts.dup;
        return result;
    }
}

struct Options {
    bool cliffordT, sqrtT, useCycloSynth, simulate, dump2, show, defaultShow, noCancelSwaps, legacyU;
    bool skipCosts, skipQasm3, compact, lowerMCX, useMBU;
    string mbuBit;
    long folding = -1;
    CliffordBasis basis;
    NativeTarget hardware;
    size_t maxLoopVariants = 256;
    size_t maxInlineStatements = 10_000;
    size_t maxWidth;
    Boundaries boundaries;
    uint optimization = 3;
    size_t shots, qblazeThreads;
    Simulator simulator;
    Nullable!uint seed;
    double epsilon = 1e-10;
    string[string] inputs;
    HostLibrary host;
}

Result analyze(Program program, Options options) {
    auto policy = ControlPolicy(options.cliffordT, options.cliffordT && options.optimization != 0,
                                options.sqrtT, options.lowerMCX, options.useMBU, &Frontend.literalPhase);
    auto expanded = expandDefinitions(program, options.maxInlineStatements, options.maxWidth,
                                      options.legacyU, options.cliffordT || options.hardware.flag.length != 0,
                                      policy, options.boundaries, options.mbuBit);
    auto analysis = new Frontend(expanded, options);
    return analysis.run();
}

private class Frontend {
    Program program;
    Options options;
    Approximation approximation;
    bool stdgates, addedGates;
    bool opaquePulses, canTerminate, mutableExternCalls, dynamicAliases;
    bool inferGateValues;
    ValueDomains[] branchValues;
    string calibrationLanguage;
    string rangeIndexPrefix;
    size_t wireTemporaries;
    size_t includeEnd;
    bool[string] definitionsNeeded;
    CliffordBasis canonical;
    size_t emitted, variants, loopDepth, readySlots, scheduleWork;
    ProofBudget executionBudget, boxTimingBudget, activeTimingBudget;
    ProofBudget pulseLoweringBudget;
    size_t logicalWidth;
    size_t physicalWidth;
    size_t projectionSlots;
    ScheduleNode[][ScheduleNode] switchFeedback;
    Binding[string] physicalBindings;
    size_t lastQubitDeclaration;
    string fezDeclarations;
    bool cliffordT() const { return options.cliffordT; }
    bool targeted() const { return cliffordT || options.hardware.flag.length; }
    Binding[string][] scopes;
    Edit[] edits;
    Edit[] wireExtentEdits;
    Edit[] rotationEdits;
    size_t rotationOperations, rotationTemporaries;
    string rotationPrefix;
    BigInt[size_t] rotationPeriods;
    Approximation[double] rotationApproximations;
    Result result;
    Binding[Expr] reads;
    Binding[Expr] arrayCasts;
    Number*[Expr] fixedDurations;
    size_t[Expr] castWidths;
    Binding[Statement] destinations;
    Binding[size_t] operands;
    Wire[][size_t] selections;
    size_t[][size_t] bitSelections;
    Binding[] bitRegisters;
    Binding[] outputRegisters;
    bool[string] declaredInputs;
    size_t[][Statement] effectSets;
    bool[Statement] terminationPoints;
    size_t[BigInt][Statement] switchLabels;
    Induction[Statement] inductions;
    ExternalSignature[string] externs;
    CalibrationSignature[][string] calibrated;
    bool[Statement] pulseGates;
    Binding[string][Statement] pulseCaptures;
    Statement anyMeasureCalibration;
    Statement[size_t] physicalMeasureCalibrations;
    Statement[Statement] calibratedMeasurements;
    PoweredDefinition[string] poweredDefinitions;
    ParametricGate[][Statement] parametricGates;
    bool[string] localNames;


    this(Program program, Options options) {
        this.program = program;
        this.options = options;
        result.sqrtT = options.sqrtT;
        inferGateValues = usesClassicalGateValues(program.statements);
        if (options.cliffordT) approximation = new Approximation(options.epsilon, options.sqrtT, options.useCycloSynth, options.optimization != 0);
        scopes.length = 1;
        if (program.source.canFind('$')) collectPhysical(program.statements);
    }

    static bool usesClassicalGateValues(Statement[] body) {
        bool reference(Expr expression) {
            if (expression is null) return false;
            if (expression.kind == ExprKind.name)
                return !["pi", "π", "tau", "τ", "euler", "ℇ"].canFind(expression.text);
            if (reference(expression.left) || reference(expression.right)) return true;
            foreach (argument; expression.arguments) if (reference(argument)) return true;
            return false;
        }
        foreach (stmt; body) {
            if (stmt.op == Op.gate || stmt.quantumCall !is null) {
                auto arguments = stmt.quantumCall is null ? stmt.arguments : stmt.quantumCall.arguments;
                foreach (arg; arguments) if (reference(arg)) return true;
                foreach (mod; stmt.modifiers) if (reference(mod.parameter)) return true;
                foreach (wire; stmt.wires) if (reference(wire.index)) return true;
            }
            if (usesClassicalGateValues(stmt.body) || usesClassicalGateValues(stmt.alternative)) return true;
            foreach (arm; stmt.cases) if (usesClassicalGateValues(arm.body)) return true;
        }
        return false;
    }

    void collectPhysical(Statement[] statements) {
        foreach (stmt; statements) {
            if (stmt.op == Op.defcal) continue;
            foreach (operand; stmt.wires) {
                auto name = operand.name;
                if (!name.isPhysical || name in physicalBindings) continue;
                size_t address;
                try { address = to!size_t(name[1 .. $]); }
                catch (Exception) { throw new Diagnostic(operand.span, "invalid physical qubit address"); }
                if (address >= int.max) throw new Diagnostic(operand.span, "physical qubit address is out of range");
                auto binding = new Binding;
                binding.type = Type.qubit;
                binding.name = format!"$%s"(address);
                binding.first = address;
                physicalBindings[name] = binding;
                physicalWidth = max(physicalWidth, address + 1);
            }
            collectPhysical(stmt.body);
            collectPhysical(stmt.alternative);
            foreach (arm; stmt.cases) collectPhysical(arm.body);
        }
    }

    Result run(bool optimizedSource = false) {
        if (options.hardware.isFez) prepareFez();
        result.width = physicalWidth;
        block(program.statements, result.counts);
        if (rotationEdits.length) {
            auto source = applyEdits(program.source, rotationEdits ~ wireExtentEdits);
            if (!stdgates) {
                auto header = program.headerEnd;
                source = source[0 .. header] ~ "\ninclude \"stdgates.inc\";\n" ~ source[header .. $];
            }
            return new Frontend(parse(source), options).run(optimizedSource);
        }
        if (options.simulate || targeted) {
            auto timingEdits = resolveGlobalStretches();
            if (timingEdits.length)
                return new Frontend(parse(applyEdits(program.source, timingEdits)), options).run(optimizedSource);
        }
        foreach (name; options.inputs.keys)
            if (name !in declaredInputs) throw new Exception("--input refers to undeclared input " ~ name);
        if (options.maxWidth && result.width > options.maxWidth)
            throw new Exception(format!"circuit uses %s qubits, exceeding --width %s"(result.width, options.maxWidth));
        if (!options.noCancelSwaps && !physicalWidth && !canTerminate && !opaquePulses && !program.hasAnnotations) {
            auto optimized = cancelSwaps();
            if (optimized.length) {
                auto next = options;
                next.noCancelSwaps = true;
                next.hardware.layout = null;
                return new Frontend(parse(optimized), next).run();
            }
        }
        if (!optimizedSource && targeted && options.optimization) {
            auto statics = new Shot();
            auto changes = simplifyGates(program, options.optimization, (stmt) => gateSite(stmt, statics), cliffordT,
                                         options.hardware.flag.length ? &mergeHardwareSingles : null);
            if (changes.length) {
                auto next = options;
                next.noCancelSwaps = true;
                next.hardware.layout = null;
                return new Frontend(parse(applyEdits(program.source, changes)), next).run(true);
            }
        }
        logicalWidth = result.width;
        if (options.hardware.layout !is null) result.width = options.hardware.layout.width;
        if (!options.skipCosts && (result.width == 1 || canTerminate)) countBasedDepthBounds(result.width == 1);
        analyzeDepth();
        if (!options.skipCosts && result.dynamic && !options.hardware.flag.length && !opaquePulses && needsExpectationProof()) {
            auto footprint = result.width <= ExactVector.maxQubits ? size_t.max : quantumFootprint();
            if (result.width <= ExactVector.maxQubits || footprint <= ExactVector.maxQubits)
                analyzeExpectations(footprint);
        }
        if (options.simulate) result.run = simulate();
        if (!options.skipQasm3) result.qasm = exportQasm3();
        if (options.dump2) result.qasm2 = exportQasm2();
        if (options.show || options.defaultShow) {
            try { result.diagram = draw(); }
            catch (DrawingUnavailable exc) { if (options.show) throw exc; }
        }
        return result;
    }

    string exportQasm3() {
        auto buffer = appender!string;
        if (!program.headerEnd) buffer.put(program.versionHeader());
        size_t cursor;
        if (addedGates && !stdgates) {
            cursor = program.headerEnd;
            buffer.put(program.source[0 .. cursor]);
            buffer.put("\ninclude \"stdgates.inc\";\n");
            buffer.put(outputDefinitions());
        }
        if (includeEnd && definitionsNeeded.length) {
            buffer.put(program.source[cursor .. includeEnd]);
            buffer.put("\n");
            buffer.put(outputDefinitions());
            cursor = includeEnd;
        }
        if (fezDeclarations.length) {
            buffer.put(program.source[cursor .. program.headerEnd]);
            buffer.put(fezDeclarations);
            cursor = program.headerEnd;
        }
        foreach (edit; (edits ~ wireExtentEdits).sort!before) {
            buffer.put(program.source[cursor .. edit.span.begin]);
            buffer.put(edit.text);
            cursor = edit.span.end;
        }
        buffer.put(program.source[cursor .. $]);
        return buffer.data;
    }

    Wire scalarWire(Reference operand, Shot statics) {
        if (auto selected = operand.span.begin in selections) {
            if ((*selected).length == 1) return (*selected)[0];
            throw new AnalysisUnavailable();
        }
        auto binding = operands.get(operand.span.begin, null);
        if (binding is null) throw new AnalysisUnavailable();
        if (operand.index !is null) return boundWire(binding, offsetOf(operand, binding, statics));
        if (binding.size != 1) throw new AnalysisUnavailable();
        return boundWire(binding, 0);
    }

    GateSite gateSite(Statement stmt, Shot statics) {
        if (stmt.op != Op.gate || stmt.modifier.length || !stmt.wires.length || stmt.annotations.length ||
            stmt.modifiers.length || stmt.size !is null) return GateSite.init;
        try {
            Wire[] wires;
            foreach (operand; stmt.wires) wires ~= scalarWire(operand, statics);
            return GateSite(stmt, canonicalName(stmt.name), wires, gateArguments(stmt, statics).angles);
        } catch (AnalysisUnavailable) {
            return GateSite.init;
        } catch (SynthesisError) {
            return GateSite.init;
        }
    }

    bool mergeHardwareSingles(ref GateSite left, GateSite right) {
        Matrix matrix(GateSite site) {
            double[] angles;
            foreach (angle; site.arguments) angles ~= angle.numeric();
            return unitary(site.name, angles);
        }

        auto angles = euler(matrix(right) * matrix(left));
        auto candidate = left;
        candidate.name = stdgates ? "u3" : "U";
        candidate.arguments = [angleFromRadians(angles.theta), angleFromRadians(angles.phi),
                               angleFromRadians(angles.lambda)];
        candidate.phase += right.phase + angles.phase;
        if (!stdgates) candidate.phase -= angles.theta / 2;

        auto basis = options.hardware.pulses();
        struct Cost {
            size_t physical, total;
        }
        Cost cost(GateSite site) {
            Cost result;
            foreach (gate; options.hardware.lower(site.name, "", site.arguments, site.wires, site.statement.span)) {
                if (gate.name == "gphase") continue;
                ++result.total;
                if (!basis.isVirtual(gate.name))
                    result.physical += basis.weightedX && gate.name == "x" ? 2 : 1;
            }
            return result;
        }
        auto a = cost(left), b = cost(right), fused = cost(candidate);
        auto physical = a.physical + b.physical;
        if (fused.physical > physical || fused.physical == physical && fused.total >= a.total + b.total)
            return false;
        left = candidate;
        return true;
    }

    string cancelSwaps() {
        // Only unconditional swaps can be propagated to the all-zero entry
        // state. Remap the earlier branch bodies while leaving their classical
        // operands and scopes intact.
        Wire[size_t] permutation;
        Edit[] changes;
        auto statics = new Shot();

        void remap(Statement stmt) {
            if (stmt.op == Op.gateDef || stmt.op == Op.defcal) return;
            if (stmt.op != Op.alias_) {
                foreach (operand; stmt.wires) {
                    auto original = scalarWire(operand, statics);
                    if (auto wire = original.id in permutation) {
                        import std.string : indexOf;
                        auto subscript = wire.text.indexOf('[');
                        auto name = subscript < 0 ? wire.text : wire.text[0 .. subscript];
                        if (name in localNames) throw new AnalysisUnavailable();
                        if (operand.span.begin < lastQubitDeclaration) throw new AnalysisUnavailable();
                        changes ~= Edit(operand.span, wire.text);
                    }
                }
            }
            foreach (child; stmt.body) remap(child);
            foreach (child; stmt.alternative) remap(child);
            foreach (arm; stmt.cases) foreach (child; arm.body) remap(child);
        }

        try {
            foreach_reverse (stmt; program.statements) {
                if (stmt.op == Op.gate && stmt.name == "swap" && !stmt.modifier.length && stmt.size is null) {
                    auto a = scalarWire(stmt.wires[0], statics), b = scalarWire(stmt.wires[1], statics);
                    auto left = permutation.get(a.id, a), right = permutation.get(b.id, b);
                    if (right.id == a.id) permutation.remove(a.id);
                    else permutation[a.id] = right;
                    if (left.id == b.id) permutation.remove(b.id);
                    else permutation[b.id] = left;
                    changes ~= Edit(stmt.span, "");
                } else if (permutation.length) remap(stmt);
            }
        } catch (AnalysisUnavailable) {
            return "";
        }
        // A nontrivial entry permutation is safe only inside a promised
        // zero suffix. Full Clifford circuits have arbitrary inputs by default.
        if (options.cliffordT || options.lowerMCX || options.useMBU)
            foreach (id, wire; permutation)
                if (id != wire.id && id < options.boundaries.input) return "";
        return changes.length ? applyEdits(program.source, changes) : "";
    }

    void prepareFez() {
        if (physicalWidth) {
            foreach (stmt; program.statements)
                if (stmt.op == Op.declare && stmt.type == Type.qubit)
                    throw new Diagnostic(stmt.span, "--fez needs either virtual or physical qubits in a circuit");
            options.hardware.layout = new FezLayout(physicalWidth, "", true);
            return;
        }
        Statement[] registers;
        foreach (stmt; program.statements) {
            if (stmt.op != Op.declare || !(stmt.type == Type.qubit || stmt.constant)) continue;
            declare(stmt, result.counts);
            if (stmt.type == Type.qubit) registers ~= stmt;
        }
        string ancillas = "qv_routing";
        while (program.source.canFind(ancillas)) ancillas ~= "_";
        auto layout = new FezLayout(result.width, ancillas);
        auto declarations = appender!string();
        declarations.put("\n");
        foreach (stmt; registers) {
            auto binding = destinations[stmt];
            foreach (annotation; stmt.annotations) {
                declarations.put(program.source[annotation.begin .. annotation.end]);
                declarations.put("\n");
            }
            if (binding.array) declarations.put(format!"qubit[%s] %s;\n"(binding.size, binding.name));
            else declarations.put("qubit " ~ binding.name ~ ";\n");
            foreach (i; 0 .. binding.size)
                layout.nameWire(binding.first + i, binding.array ? format!"%s[%s]"(binding.name, i) : binding.name);
        }
        if (layout.width > result.width)
            declarations.put(format!"qubit[%s] %s;\n"(layout.width - result.width, ancillas));
        fezDeclarations = declarations.data;
        scopes[0] = null;
        destinations = null;
        operands = null;
        reads = null;
        fixedDurations = null;
        result = Result.init;
        readySlots = 0;
        bitRegisters.length = 0;
        options.hardware.layout = layout;
    }

    string outputDefinitions() {
        string[] named;
        foreach (name; definitionsNeeded.keys) if (nonstandardCliffords.canFind(name)) named ~= name;
        return cliffordDefinitions(named) ~ targetDefinitions(definitionsNeeded.keys);
    }

    static long primitiveT(Primitive primitive) {
        if (primitive.name == "t" || primitive.name == "tdg") return 1;
        if (sqrtTGate(primitive.name)) return 0;
        if (primitive.name == "gphase" || cliffordNames.canFind(primitive.name)) return 0;
        double[] angles;
        auto p = primitive.parameters;
        switch (primitive.name) {
            case "rx", "ry", "rz", "p", "U", "u1", "u3", "u2", "rxx", "ryy", "rzz", "tk2":
                angles = p; break;
            case "xxphase", "zzphase": angles = [p[0]*PI]; break;
            case "zz": angles = [p[0]*2*PI]; break;
            case "phasedx", "prx", "r": angles = [p[0]*PI, p[1]*PI, -p[1]*PI]; break;
            case "phxz": angles = [p[1]*PI, -p[0]*PI, (p[0]+p[2])*PI]; break;
            case "gpi", "gpi2": angles = [p[0]*2*PI, -p[0]*2*PI]; break;
            case "ms": angles = [p[0]*2*PI, -p[0]*2*PI, p[1]*2*PI, -p[1]*2*PI]; break;
            case "sqrt_iswap", "sqrt_iswap_inv": return 2;
            default: return -1;
        }
        long total;
        foreach (angle; angles) {
            double step = cast(double) PI / 4;
            auto turns = angle / step;
            if (!isFinite(turns) || abs(turns) > 1_000_000) return -1;
            auto k = cast(long) round(turns);
            if (angle != k * step) return -1;
            total += k & 1;
        }
        return total;
    }

    string primitiveLabel(Primitive primitive) {
        if (sqrtTGate(primitive.name))
            return "p(" ~ unshadowedPhase(primitive.name == "st" ? "pi / 8" : "-pi / 8") ~ ")";
        if (!primitive.parameters.length) return primitive.name;
        string[] arguments;
        foreach (value; primitive.parameters) arguments ~= format!"%.17g"(value);
        return primitive.name ~ "(" ~ arguments.join(", ") ~ ")";
    }

    static string parametricLabel(ParametricGate gate) {
        return gate.name ~ (gate.arguments.length ? "(" ~ gate.arguments.join(", ") ~ ")" : "");
    }

    Binding lookup(string name) {
        foreach_reverse (ref scope_; scopes)
            if (auto p = name in scope_) return *p;
        return null;
    }

    Binding requireBinding(Reference ref_) {
        if (auto binding = ref_.name in physicalBindings) return *binding;
        auto binding = lookup(ref_.name);
        if (binding is null) throw new Diagnostic(ref_.span, format!"undeclared identifier '%s'"(ref_.name));
        return binding;
    }

    void checkExpr(Expr expression, Binding[]* runtime = null) {
        if (expression is null) return;
        if (expression.kind == ExprKind.durationOf) {
            if (activeTimingBudget is null && expression !in fixedDurations)
                fixedDurations[expression] = probeDuration(expression);
            return;
        }
        if (expression.kind == ExprKind.name) {
            auto binding = lookup(expression.text);
            if (binding is null) {
                if (expression.text == "pi" || expression.text == "π" ||
                    expression.text == "tau" || expression.text == "τ" ||
                    expression.text == "euler" || expression.text == "ℇ") return;
                throw new Diagnostic(expression.span, format!"undeclared identifier '%s'"(expression.text));
            }
            reads[expression] = binding;
            if (binding.type == Type.qubit)
                throw new Diagnostic(expression.span, "a quantum wire cannot be read as a classical expression");
            if (runtime !is null && binding.value is null && binding.data is null &&
                !(binding.immutableValue && binding.bitView.length) &&
                !isFinite(binding.numeric) && !canFind(*runtime, binding)) *runtime ~= binding;
        }
        if (expression.kind == ExprKind.cast_ && (expression.castType == Type.qubit ||
            expression.castType == Type.duration || expression.castType == Type.stretch))
            throw new Diagnostic(expression.span, "invalid classical cast to " ~ typeName(expression.castType));
        if (expression.kind == ExprKind.call) {
            if (auto foreign = expression.text in externs) {
                if (foreign.result is null)
                    throw new Diagnostic(expression.span, "extern expression requires a return value");
                checkExternArguments(expression, *foreign, runtime);
                return;
            } else {
                auto arity = functionArity(expression.text);
                if (arity == 0) throw new Diagnostic(expression.span, "unknown classical function " ~ expression.text);
                auto count = expression.arguments.length;
                if (expression.text == "sizeof" ? count < 1 || count > 2 : count != arity)
                    throw new Diagnostic(expression.span, "incorrect argument count for " ~ expression.text);
            }
        }
        foreach (i, arg; expression.arguments)
            checkExpr(arg, expression.kind == ExprKind.call && expression.text == "sizeof" && i == 0 ? null : runtime);
        checkExpr(expression.left, runtime);
        checkExpr(expression.right, runtime);
        checkExpr(expression.castWidth, runtime);
        if (expression.castWidth !is null) {
            auto width = integer(expression.castWidth, "cast width must be a constant integer");
            if (width <= 0 || width > 4096) throw new Diagnostic(expression.castWidth.span, "cast width is out of range");
            castWidths[expression] = cast(size_t) width;
        }
        if (expression.castDimensions.length && expression !in arrayCasts) {
            auto array = new Binding;
            array.type = expression.castType;
            array.valueWidth = castWidths.get(expression, 0);
            arrayShape(array, expression.castDimensions, expression.span);
            auto source = arrayValueType(expression.left);
            try { validateArrayValue(expression.left, source, array.dimensions); }
            catch (AnalysisUnavailable) {}
            arrayCasts[expression] = array;
        }
    }

    static Number* decimalNumber(Expr e) {
        // Recognize the same serialized pi/4 values as the Python baseline.
        // Other decimal angles reach the approximate-synthesis diagnostic.
        double value;
        try { value = to!double(e.text.replace("_", "")); }
        catch (Exception) { throw new Diagnostic(e.span, "invalid numeric literal"); }
        double step = cast(double) PI / 4;
        double scaled = value / step;
        if (!isFinite(scaled) || abs(scaled) > 1_000_000) return floatingNumber(value);
        auto k = cast(long) round(scaled);
        if (value == 0) return new Number(Rational(0), false, true);
        if (value != k * step) return floatingNumber(value);
        return new Number(Rational(k) / Rational(4), true, true);
    }

    // Reuse the normal numeric semantics for pure expressions (including
    // integer division and strict equality for serialized quarter turns).
    // Calls and names needing a binding must wait for normal evaluation.
    static Angle literalPhase(Expr expression) {
        Number* constant(Expr e) {
            switch (e.kind) {
                case ExprKind.integer: return new Number(Rational(integerLiteral(e.text, e.span), BigInt(1)));
                case ExprKind.decimal: return decimalNumber(e);
                case ExprKind.name:
                    if (e.text == "pi" || e.text == "π") return new Number(Rational(1), true, true);
                    if (e.text == "tau" || e.text == "τ") return new Number(Rational(2), true, true);
                    return null;
                case ExprKind.unary:
                    auto a = constant(e.left);
                    return e.text == "-" && a !is null ? unaryNumber("-", a) : null;
                case ExprKind.binary:
                    if (!["+", "-", "*", "/"].canFind(e.text)) return null;
                    auto a = constant(e.left), b = constant(e.right);
                    if (a is null || b is null || e.text == "/" && b.zero) return null;
                    return binary(e.span, e.text, a, b);
                default: return null;
            }
        }
        auto value = constant(expression);
        if (value is null || !value.finite) return Angle.init;
        return value.inPi ? Angle(value.value) : angleFromRadians(asDouble(value));
    }

    Number* known(Expr e, Shot shot = null) {
        if (e is null) return null;
        final switch (e.kind) {
            case ExprKind.integer:
                return new Number(Rational(integerLiteral(e.text, e.span), BigInt(1)));
            case ExprKind.imaginary:
                auto magnitude = known(e.left, shot);
                return magnitude is null ? null : complexNumber(0, asDouble(magnitude), 64);
            case ExprKind.timing:
                auto magnitude = e.left.kind == ExprKind.integer ?
                    Rational(integerLiteral(e.left.text, e.span), BigInt(1)) : decimalLiteral(e.left.text, e.span);
                auto factor = e.text == "s" ? 1_000_000_000L : e.text == "ms" ? 1_000_000L :
                              e.text == "us" || e.text == "µs" || e.text == "μs" ? 1000L : 1L;
                return duration(magnitude * Rational(factor), e.text == "dt" ? TimingUnit.dt : TimingUnit.ns);
            case ExprKind.bits:
                return new Number(Rational(digits(e.text, 2, e.span), BigInt(1)), false, false, true,
                    e.text.replace("_", "").length, double.nan, true);
            case ExprKind.boolean:
                return new Number(Rational(e.text == "true" ? 1 : 0));
            case ExprKind.decimal:
                return decimalNumber(e);
            case ExprKind.name:
                auto binding = shot is null ? lookup(e.text) : reads.get(e, null);
                if (binding !is null) {
                    if (binding.type == Type.bit && binding.runtimeAliasParts.length && !hasBitView(binding, shot))
                        return null;
                    if ((binding.bitView.length || binding.type == Type.bit && binding.runtimeAliasParts.length) &&
                        (shot !is null || binding.value is null))
                        return readBits(binding, readoutOffsets(Reference.init, binding, shot), binding.array, shot);
                    auto value = bindingValue(binding, shot);
                    if (shot !is null && binding.type == Type.bit && binding.array && !binding.immutableValue &&
                        (binding.size > 4096 || shot.knownBits.get(binding, BigInt(0)) != (BigInt(1) << binding.size) - 1)) return null;
                    if (value !is null) return value.initializedBits is null ? value : null;
                    return isFinite(binding.numeric) ? floatingNumber(binding.numeric, binding.valueWidth) : null;
                }
                if (e.text == "pi" || e.text == "π") return new Number(Rational(1), true, true);
                if (e.text == "tau" || e.text == "τ") return new Number(Rational(2), true, true);
                if (e.text == "euler" || e.text == "ℇ") return floatingNumber(2.718281828459045);
                return null;
            case ExprKind.index:
                if (e.left.kind != ExprKind.name) {
                    if (auto array = arrayCasts.get(e.left, null)) return readElement(e, array, shot, e.left);
                    return computedIndex(e, shot);
                }
                auto binding = shot is null ? lookup(e.text) : reads.get(e.left, null);
                if (binding is null) return null;
                if (binding.dimensions.length) {
                    return readElement(e, binding, shot);
                }
                if (slice(e.right)) return readBitSlice(e, binding, shot);
                auto at = known(e.right, shot);
                if (at is null || at.inPi || at.timing || at.fractional || !at.value.isInteger()) return null;
                if (binding.type == Type.bit && binding.runtimeAliasParts.length && !hasBitView(binding, shot))
                    return null;
                auto width = binding.array ? bitExtent(binding, shot) : binding.valueWidth;
                if (!width || width > 4096) return null;
                auto value = at.value.numerator;
                if (value < 0) value += width;
                if (value < 0 || value >= width) throw new Diagnostic(e.span, "classical index out of range");
                if (binding.type == Type.bit)
                    return readBits(binding, [cast(size_t)value.toLong()], false, shot);
                if (!bitAddressable(binding.type)) return null;
                auto whole = bindingValue(binding, shot);
                if (whole is null) return null;
                if (whole.initializedBits !is null && ((*whole.initializedBits >> value.toLong()) & 1) == 0) return null;
                auto pattern = whole.angleWidth ? angleBits(whole) : whole.value.numerator;
                return new Number(Rational(((pattern >> value.toLong()) & 1) == 1));
            case ExprKind.call:
                if (auto foreign = e.text in externs) {
                    if (shot !is null && shot.exact !is null && foreign.writesArrays) throw new AnalysisUnavailable();
                    return shot !is null && shot.simulation !is null ? invokeExtern(e, *foreign, shot) : null;
                }
                if (e.text == "sizeof") return arraySize(e, shot);
                if (e.text == "mod" || e.text == "pow") {
                    if (e.arguments.length != 2) return null;
                    auto first = known(e.arguments[0], shot), second = known(e.arguments[1], shot);
                    return first is null || second is null ? null :
                        binary(e.span, e.text == "mod" ? "%" : "**", first, second);
                }
                auto complex = complexBuiltin(e, shot);
                if (complex !is null) return complex;
                auto bitwise = bitBuiltin(e, shot);
                return bitwise is null ? mathematical(e, shot) : bitwise;
            case ExprKind.durationOf:
                return activeTimingBudget is null ? fixedDurations.get(e, null) : probeDuration(e, activeTimingBudget);
            case ExprKind.range, ExprKind.set, ExprKind.aggregate, ExprKind.subscripts:
                return null;
            case ExprKind.unary:
                auto a = known(e.left, shot);
                if (a is null) return null;
                return unaryNumber(e.text, a);
            case ExprKind.cast_:
                return e.castDimensions.length ? null : castValue(e, shot);
            case ExprKind.binary:
                auto a = known(e.left, shot);
                if (a is null) return null;
                if (e.text == "&&" && a.zero) return new Number(Rational(0));
                if (e.text == "||" && !a.zero) return new Number(Rational(1));
                auto b = known(e.right, shot);
                if (b is null) return null;
                if (e.text == "++") return concatenateBits(e, a, b);
                harmonizeDurations(a, b);
                return binary(e.span, e.text, a, b);
        }
        assert(0);
    }

    static Number* unaryNumber(string operation, Number* a) {
        switch (operation) {
            case "-":
                if (a.timing) return duration(-a.value, a.timing);
                if (a.complexValue) return complexNumber(-a.floating, -a.imaginary, a.floatWidth);
                if (a.angleWidth) return fromAngleBits(-angleBits(a), a.angleWidth);
                if (a.floatWidth) return floatingNumber(-a.floating, a.floatWidth);
                if (a.fractional && a.zero) return floatingNumber(-0.0);
                if (a.unsignedInt || (a.integerWidth &&
                        a.value.numerator == -(BigInt(1) << (a.integerWidth - 1)))) return null;
                return new Number(-a.value, a.inPi, a.fractional, false, a.integerWidth);
            case "!": return new Number(Rational(a.zero));
            case "~":
                if (a.angleWidth) return fromAngleBits(~angleBits(a), a.angleWidth);
                if (a.inPi || a.fractional || !a.integerWidth) return null;
                auto flipped = a.unsignedInt ? bitPattern(~a.value.numerator, a.integerWidth) : ~a.value.numerator;
                return new Number(Rational(flipped, BigInt(1)), false, false, a.unsignedInt,
                                  a.integerWidth, double.nan, a.bits);
            default: return null;
        }
    }

    static Number* bindingValue(Binding binding, Shot shot) {
        return shot is null || binding.immutableValue && !binding.iterator ? binding.value : shot.values.get(binding, null);
    }

    Number* bitBuiltin(Expr call, Shot shot) {
        auto name = call.text;
        auto arity = name == "popcount" ? 1 : name == "rotl" || name == "rotr" ? 2 : 0;
        if (!arity) return null;
        if (call.arguments.length != arity) throw new Diagnostic(call.span, "incorrect argument count for " ~ name);
        auto a = known(call.arguments[0], shot);
        if (a is null || a.inPi || a.fractional) return null;
        return bitOperation(name, a, arity == 1 ? null : known(call.arguments[1], shot));
    }

    static Number* bitOperation(string name, Number* a, Number* b = null) {
        if (a.inPi || a.fractional) return null;
        if (name == "popcount") {
            if (a.value.numerator < 0) return null;
            return new Number(Rational(cast(long)popcount(a.value.numerator)), false, false, true);
        }
        if (b is null || b.inPi || b.fractional) return null;
        if (!a.unsignedInt || !a.integerWidth) return null;
        auto width = cast(long) a.integerWidth;
        auto distance = b.value.numerator % width;
        if (name == "rotr") distance = -distance;
        if (distance < 0) distance += width;
        auto value = a.value.numerator;
        auto rotated = bitPattern((value << distance) | (value >> (width - distance)), a.integerWidth);
        return new Number(Rational(rotated, BigInt(1)), false, false, true, a.integerWidth, double.nan, a.bits);
    }

    Number* castValue(Expr expression, Shot shot) {
        auto a = known(expression.left, shot);
        auto type = expression.castType;
        if (a is null) {
            if (type != Type.int_ && type != Type.uint_ && type != Type.bool_) return null;
            import std.math : trunc;
            auto number = trunc(numericValue(expression.left, shot));
            if (!isFinite(number) || abs(number) >= 9007199254740992.0) return null;
            if (type == Type.bool_)
                return new Number(Rational(numericValue(expression.left, shot) != 0 ? 1 : 0));
            a = new Number(Rational(cast(long)number));
        }
        return castNumber(a, type, castWidths.get(expression, 0));
    }

    static Number* castNumber(Number* a, Type type, size_t width) {
        if (a.timing || a.initializedBits !is null) return null;
        switch (type) {
            case Type.bool_: return new Number(Rational(!a.zero));
            case Type.bit:
                if (a.complexValue) return null;
                if (!width) return new Number(Rational(!a.zero), false, false, true, 1);
                if (a.angleWidth) {
                    if (width != a.angleWidth) return null;
                    return new Number(Rational(angleBits(a), BigInt(1)), false, false, true, width, double.nan, true);
                }
                if (a.inPi || a.fractional || a.integerWidth && a.integerWidth != width) return null;
                return new Number(Rational(bitPattern(a.value.numerator, width), BigInt(1)),
                                  false, false, true, width, double.nan, true);
            case Type.int_, Type.uint_:
                if (a.angleWidth || !a.finite) return null;
                if (width && a.bits && width != a.integerWidth) return null;
                auto numeric = a.inPi ? asDouble(a) : 0;
                if (!isFinite(numeric)) return null;
                auto rational = a.inPi ? doubleRational(numeric) : a.value;
                auto raw = rational.numerator / rational.denominator;
                auto unsigned = type == Type.uint_;
                if (width) raw = unsigned ? bitPattern(raw, width) : signedPattern(raw, width);
                else if (unsigned && raw < 0) return null;
                return new Number(Rational(raw, BigInt(1)), false, false, unsigned, width);
            case Type.float_: return asFloat(a, width);
            case Type.complex_: return asComplex(a, width);
            case Type.angle: return asAngle(a, width);
            default: return null;
        }
    }

    static Number* binary(Span span, string operation, Number* a, Number* b) {
    if (a.initializedBits !is null || b.initializedBits !is null) return null;
    if (a.timing || b.timing) return timingBinary(span, operation, a, b);
    if (a.complexValue || b.complexValue)
        return max(a.floatWidth, b.floatWidth) == 32 && !a.inPi && !b.inPi ?
            complexBinary!float(operation, a, b) : complexBinary!double(operation, a, b);
    if (a.angleWidth || b.angleWidth) return angleBinary(span, operation, a, b);
    if (a.floatWidth || b.floatWidth)
        return floatingBinary(operation, a, b);
    auto sameUnit = a.inPi == b.inPi || a.value.isZero() || b.value.isZero();
    auto pi = (a.inPi && !a.value.isZero()) || (b.inPi && !b.value.isZero());
    auto fractional = a.fractional || b.fractional;
    if (operation != "<<" && operation != ">>" && a.unsignedInt != b.unsignedInt &&
            (a.value.numerator < 0 || b.value.numerator < 0)) return null;
    if (a.integerWidth || b.integerWidth) {
        if (!a.inPi && !b.inPi && !a.fractional && !b.fractional &&
            (operation == "+" || operation == "-" || operation == "*" || operation == "/" ||
             operation == "%" || operation == "**" || operation == "&" || operation == "|" || operation == "^" ||
             operation == "<<" || operation == ">>"))
            return integerOperation(span, operation, a, b);
    }
    bool test;
    switch (operation) {
        case "+": return sameUnit ? new Number(a.value + b.value, pi, fractional) : floatingBinary(operation, a, b);
        case "-": return sameUnit ? new Number(a.value - b.value, pi, fractional) : floatingBinary(operation, a, b);
        case "*": return (a.inPi && b.inPi) ? floatingBinary(operation, a, b) :
                          new Number(a.value * b.value, pi, fractional);
        case "/":
            if (b.value.isZero()) {
                if (fractional) return floatingBinary(operation, a, b);
                throw new Diagnostic(span, "division by zero");
            }
            if (b.inPi) return a.inPi ? new Number(a.value / b.value, false, true) : floatingBinary(operation, a, b);
            if (!fractional)
                return new Number(Rational(a.value.numerator / b.value.numerator, BigInt(1)));
            return new Number(a.value / b.value, pi, true);
        case "%":
            if (b.value.isZero()) {
                if (fractional) return floatingBinary(operation, a, b);
                throw new Diagnostic(span, "division by zero");
            }
            if (!sameUnit) return floatingBinary(operation, a, b);
            auto quotient = a.value / b.value;
            auto truncated = Rational(quotient.numerator / quotient.denominator, BigInt(1));
            return new Number(a.value - b.value * truncated, pi, fractional);
        case "**":
            if (pi || fractional || b.value.numerator < 0) return floatingBinary(operation, a, b);
            return new Number(Rational(integerPower(a.value.numerator, b.value.numerator), BigInt(1)));
        case "&", "|", "^":
            // Indexed bits and popcount results can both lack a fixed width.
            auto x = a.value.numerator, y = b.value.numerator;
            if (pi || fractional || !a.value.isInteger() || !b.value.isInteger() || x < 0 || y < 0) return null;
            auto value = operation == "&" ? x & y : operation == "|" ? x | y : x ^ y;
            return new Number(Rational(value, BigInt(1)));
        case "==": if (!sameUnit) return null; test = a.value == b.value; break;
        case "!=": if (!sameUnit) return null; test = a.value != b.value; break;
        case "<": if (!sameUnit) return null; test = a.value < b.value; break;
        case "<=": if (!sameUnit) return null; test = a.value <= b.value; break;
        case ">": if (!sameUnit) return null; test = a.value > b.value; break;
        case ">=": if (!sameUnit) return null; test = a.value >= b.value; break;
        case "&&", "||": test = !b.value.isZero(); break;
        default: return null;
    }
    return new Number(Rational(test ? 1 : 0));
    }

    static double asDouble(Number* value) {
        if (value.floatWidth) return value.floating;
        auto fraction = cast(real) value.value.numerator / cast(real) value.value.denominator;
        return cast(double)(value.inPi ? fraction * PI : fraction);
    }

    static Number* floatingNumber(double value, size_t width = 64) {
        if (width == 32) value = cast(float)value;
        auto exact = isFinite(value) ? doubleRational(value) : Rational(0);
        return new Number(exact, false, true, false, 0, value, false, TimingUnit.none,
                          width == 32 ? 32 : 64);
    }

    Binding scalarType(Type type, Expr declaration, Span span, bool arrayElement = false) {
        auto binding = new Binding;
        binding.type = type;
        if (declaration is null) return binding;
        checkExpr(declaration);
        auto width = integer(declaration, "type width must be a constant integer");
        if (width <= 0 || width > 4096 || type == Type.bool_ || type == Type.duration || type == Type.stretch)
            throw new Diagnostic(span, "invalid type width");
        if ((type == Type.float_ || type == Type.complex_) && width != 32 && width != 64)
            throw new Diagnostic(span, "floating-point width must be 32 or 64");
        if (type == Type.bit && !arrayElement) {
            binding.array = true;
            binding.size = cast(size_t)width;
        } else binding.valueWidth = cast(size_t)width;
        return binding;
    }

    ExternalParameter externParameter(Formal formal, Span span) {
        auto type = scalarType(formal.type, formal.width, span, formal.access != ArrayAccess.none);
        ExternalParameter result = ExternalParameter(type, formal.access);
        if (formal.access == ArrayAccess.none) return result;
        if (formal.rank is null) {
            arrayShape(type, formal.dimensions, span);
            result.rank = type.dimensions.length;
        } else {
            checkExpr(formal.rank);
            auto rank = integer(formal.rank, "extern array rank must be a constant integer");
            if (rank <= 0 || rank > 7 || formal.type == Type.stretch)
                throw new Diagnostic(span, "invalid extern array element type or rank");
            result.rank = cast(size_t)rank;
        }
        return result;
    }

    ExternalArray externArray(Expr expression, ExternalParameter parameter, Shot shot) {
        auto source = arraySource(expression);
        auto type = parameter.type;
        if (source is null || !source.dimensions.length || source.type != type.type || source.valueWidth != type.valueWidth)
            throw new Diagnostic(expression.span, "extern array argument must match its declared element type");
        if (parameter.access == ArrayAccess.mutable_ && (source.immutableValue || arrayProducer(expression) !is null))
            throw new Diagnostic(expression.span, "mutable extern array argument requires writable storage");
        auto region = arraySection(expression.right, source, shot, shot is null);
        if (region.shape.length != parameter.rank || type.dimensions.length && type.dimensions != region.shape)
            throw new Diagnostic(expression.span, "extern array argument has the wrong shape or rank");
        return ExternalArray(source, region);
    }

    void checkExternArguments(Expr call, ExternalSignature signature, Binding[]* runtime = null) {
        if (call.arguments.length != signature.parameters.length)
            throw new Diagnostic(call.span, "incorrect extern argument count");
        foreach (i, argument; call.arguments) {
            checkExpr(argument, runtime);
            auto parameter = signature.parameters[i];
            if (parameter.access != ArrayAccess.none) {
                try { externArray(argument, parameter, null); }
                catch (AnalysisUnavailable) {}
            }
        }
        result.dynamic = true;
        mutableExternCalls |= signature.writesArrays;
    }

    static BigInt externInteger(JSONValue value) {
        if (value.type == JSONType.integer) return BigInt(value.integer);
        if (value.type == JSONType.uinteger) return BigInt(value.uinteger);
        if (value.type == JSONType.string && value.str.length && value.str.length <= 1235) return BigInt(value.str);
        throw new AnalysisUnavailable();
    }

    static double externReal(JSONValue value) {
        switch (value.type) {
            case JSONType.float_: return value.floating;
            case JSONType.integer: return cast(double)value.integer;
            case JSONType.uinteger: return cast(double)value.uinteger;
            case JSONType.string:
                if (value.str == "NaN") return double.nan;
                if (value.str == "Infinity") return double.infinity;
                if (value.str == "-Infinity") return -double.infinity;
                break;
            default: break;
        }
        throw new AnalysisUnavailable();
    }

    static BigInt externBits(JSONValue value, size_t width, Span span) {
        if (value.type != JSONType.string || value.str.length != width) throw new AnalysisUnavailable();
        foreach (digit; value.str) if (digit != '0' && digit != '1') throw new AnalysisUnavailable();
        return digits(value.str, 2, span);
    }

    static Number* externResult(Binding type, JSONValue value, Span span) {
        if (type is null) {
            if (!value.isNull) throw new AnalysisUnavailable();
            return null;
        }
        switch (type.type) {
            case Type.bool_:
                if (value.type != JSONType.true_ && value.type != JSONType.false_) throw new AnalysisUnavailable();
                return new Number(Rational(value.type == JSONType.true_));
            case Type.uint_, Type.int_:
                return stored(type, new Number(Rational(externInteger(value), BigInt(1))));
            case Type.bit:
                auto width = type.dimensions.length ? type.valueWidth : type.array ? type.size : 0;
                auto bits = width ? externBits(value, width, span) : externInteger(value);
                return stored(type, new Number(Rational(bits, BigInt(1))));
            case Type.float_: return floatingNumber(externReal(value), type.valueWidth);
            case Type.complex_: return complexNumber(externReal(value["re"]), externReal(value["im"]), type.valueWidth);
            case Type.angle:
                if (!type.valueWidth) return floatingNumber(externReal(value));
                return fromAngleBits(externBits(value, type.valueWidth, span), type.valueWidth);
            case Type.duration, Type.stretch:
                auto unit = value["unit"].str;
                auto amount = value["value"];
                auto denominator = externInteger(amount["denominator"]);
                if (denominator <= 0 || unit != "dt" && unit != "ns") throw new AnalysisUnavailable();
                return duration(Rational(externInteger(amount["numerator"]), denominator),
                                unit == "dt" ? TimingUnit.dt : TimingUnit.ns);
            default: throw new AnalysisUnavailable();
        }
    }

    static JSONValue externScalar(Binding type, Number* value) {
        if (type.type == Type.angle && type.valueWidth && value !is null)
            return JSONValue(bitString(angleBits(value), type.valueWidth));
        return scalarOutput(type, value);
    }

    JSONValue externArrayInput(Expr expression, ExternalArray array, Shot shot) {
        auto source = array.source;
        auto region = array.section;
        executionBudget.spend(region.cells);
        auto producer = arrayProducer(expression);
        auto storage = arrayData(source, shot);
        auto data = producer !is null ? castContents(producer, shot).elements :
                    storage is null ? null : storage.elements;
        size_t index;
        JSONValue values(size_t depth) {
            if (depth == region.shape.length) {
                auto offset = region.offset(index++);
                auto value = data is null ? null : data[offset];
                return externScalar(source, value);
            }
            executionBudget.spend(region.shape[depth]);
            auto row = new JSONValue[region.shape[depth]];
            foreach (ref item; row) item = values(depth + 1);
            return JSONValue(row);
        }
        return JSONValue(["shape": JSONValue(region.shape), "values": values(0)]);
    }

    Number*[] externArrayUpdate(ExternalArray array, JSONValue value, Span span) {
        auto region = array.section;
        executionBudget.spend(region.cells);
        auto result = new Number*[](region.cells);
        size_t index;
        void collect(JSONValue row, size_t depth) {
            if (depth == region.shape.length) {
                result[index++] = row.isNull ? null : externResult(array.source, row, span);
                return;
            }
            if (row.type != JSONType.array || row.array.length != region.shape[depth]) throw new AnalysisUnavailable();
            executionBudget.spend(row.array.length);
            foreach (item; row.array) collect(item, depth + 1);
        }
        collect(value, 0);
        return result;
    }

    Number* invokeExtern(Expr call, ExternalSignature foreign, Shot shot) {
        if (options.host is null)
            throw new Diagnostic(call.span, "extern " ~ call.text ~ " requires a host implementation");
        auto args = new JSONValue[foreign.parameters.length];
        ExternalArray[] borrowed;
        bool[size_t][Binding] written;
        if (foreign.writesArrays) borrowed.length = args.length;
        foreach (i, parameter; foreign.parameters) {
            try {
                auto expression = call.arguments[i];
                if (parameter.access == ArrayAccess.none) {
                    args[i] = externScalar(parameter.type, scalarValue(known(expression, shot), parameter.type));
                } else {
                    auto array = externArray(expression, parameter, shot);
                    args[i] = externArrayInput(expression, array, shot);
                    if (parameter.access == ArrayAccess.mutable_) {
                        borrowed[i] = array;
                        auto offsets = written.get(array.source, null);
                        foreach (j; 0 .. array.section.cells) {
                            auto offset = array.section.offset(j);
                            if (offset in offsets) throw new Diagnostic(expression.span, "overlapping mutable extern array arguments");
                            offsets[offset] = true;
                        }
                        written[array.source] = offsets;
                    }
                }
            } catch (AnalysisUnavailable) {
                throw new Diagnostic(call.arguments[i].span, "extern argument does not match its declared type or width");
            }
        }
        try {
            auto reply = options.host.call(call.text, args);
            if (!foreign.writesArrays) return externResult(foreign.result, reply, call.span);
            auto value = externResult(foreign.result, reply["result"], call.span);
            auto updates = reply["updates"].array;
            if (updates.length != args.length) throw new AnalysisUnavailable();
            auto staged = new Number*[][updates.length];
            foreach (i, update; updates) {
                if (update.isNull) continue;
                if (borrowed[i].source is null) throw new AnalysisUnavailable();
                staged[i] = externArrayUpdate(borrowed[i], update, call.span);
            }
            foreach (i, values; staged) {
                if (!values.length) continue;
                auto array = borrowed[i];
                auto storage = writableArray(array.source, shot);
                foreach (j, item; values) storage.elements[array.section.offset(j)] = item;
            }
            return value;
        } catch (AnalysisUnavailable) {
            throw new Diagnostic(call.span, "extern " ~ call.text ~ " returned a value outside its declared type");
        } catch (Exception exc) {
            throw new Diagnostic(call.span, "extern " ~ call.text ~ ": " ~ exc.msg);
        }
    }

    static Number* asFloat(Number* value, size_t width) {
        if (value is null || value.timing || value.initializedBits !is null || width && width != 32 && width != 64)
            return null;
        if (value.inPi && width != 32) return new Number(value.value, true, true);
        return floatingNumber(asDouble(value), width);
    }

    static Number* complexNumber(double re, double im, size_t width) {
        if (width == 32) im = cast(float)im;
        auto number = floatingNumber(re, width);
        number.imaginary = im;
        number.complexValue = true;
        return number;
    }

    static Number* asComplex(Number* value, size_t width) {
        if (value is null || value.timing || value.initializedBits !is null || width && width != 32 && width != 64)
            return null;
        return complexNumber(asDouble(value), value.imaginary, width ? width : 64);
    }

    static Number* complexBinary(T)(string operation, Number* a, Number* b) {
        import std.complex : complex, pow;
        auto x = complex(cast(T)asDouble(a), cast(T)a.imaginary);
        auto y = complex(cast(T)asDouble(b), cast(T)b.imaginary);
        typeof(x) result;
        switch (operation) {
            case "+": result = x + y; break;
            case "-": result = x - y; break;
            case "*": result = x * y; break;
            case "/": result = x / y; break;
            case "**": result = pow(x, y); break;
            case "==": return new Number(Rational(x == y));
            case "!=": return new Number(Rational(x != y));
            case "&&", "||": return new Number(Rational(!b.zero));
            default: return null;
        }
        return complexNumber(result.re, result.im, T.sizeof * 8);
    }

    Number* complexBuiltin(Expr expression, Shot shot) {
        auto name = expression.text;
        if (expression.arguments.length != 1 || !["real", "imag", "exp", "log", "sqrt"].canFind(name)) return null;
        auto number = known(expression.arguments[0], shot);
        if (number is null || number.timing) return null;
        if (name == "real") return asFloat(number, number.floatWidth);
        if (name == "imag") return floatingNumber(number.imaginary, number.floatWidth);
        if (!number.complexValue) return null;
        Number* evaluate(T)() {
            import std.complex : complex, exp, log, sqrt;
            auto z = complex(cast(T)number.floating, cast(T)number.imaginary);
            auto result = name == "exp" ? exp(z) : name == "log" ? log(z) : sqrt(z);
            return complexNumber(result.re, result.im, T.sizeof * 8);
        }
        return number.floatWidth == 32 ? evaluate!float() : evaluate!double();
    }

    static BigInt angleBits(Number* value) {
        return (value.value.numerator << (value.angleWidth - 1)) / value.value.denominator;
    }

    static Number* fromAngleBits(BigInt bits, size_t width) {
        auto value = new Number(Rational(bitPattern(bits, width), BigInt(1) << (width - 1)), true, true);
        value.angleWidth = width;
        return value;
    }

    static Number* asAngle(Number* value, size_t width) {
        if (value is null || value.timing || value.complexValue || !value.finite || value.initializedBits !is null)
            return null;
        if (!width) return asFloat(value, 0);
        if (width > 4096) return null;
        if (value.angleWidth == width) return value;
        if (value.bits)
            return value.integerWidth == width ? fromAngleBits(value.value.numerator, width) : null;

        double pi = cast(double)PI;
        if (value.floatWidth == 32) pi = cast(float)pi;
        auto angle = value.inPi ? value.value : value.value / doubleRational(pi);
        auto scaled = angle.numerator << (width - 1);
        auto whole = scaled / angle.denominator;
        auto remainder = scaled % angle.denominator;
        auto distance = (remainder < 0 ? -remainder : remainder) << 1;
        if (distance > angle.denominator || distance == angle.denominator && (whole & 1) != 0)
            whole += scaled < 0 ? -1 : 1;
        return fromAngleBits(whole, width);
    }

    static Number* angleBinary(Span span, string operation, Number* a, Number* b) {
        if (operation == "<<" || operation == ">>") {
            if (!a.angleWidth || b.inPi || b.fractional || b.value.numerator < 0) return null;
            auto shift = b.value.numerator;
            if (shift >= a.angleWidth) return fromAngleBits(BigInt(0), a.angleWidth);
            auto bits = angleBits(a);
            return fromAngleBits(operation == "<<" ? bits << shift.toLong() : bits >> shift.toLong(), a.angleWidth);
        }
        if (operation == "/" && !a.angleWidth) return null;
        if (operation == "*" || operation == "/" && !b.angleWidth && !b.inPi && !b.fractional) {
            auto angular = a.angleWidth ? a : b;
            auto integer = a.angleWidth ? b : a;
            if (integer.angleWidth || integer.inPi || integer.fractional || integer.value.numerator < 0) return null;
            auto amount = integer.value.numerator;
            if (operation == "/" && amount == 0) throw new Diagnostic(span, "division by zero");
            auto bits = angleBits(angular);
            return fromAngleBits(operation == "*" ? bits * amount : bits / amount, angular.angleWidth);
        }

        auto width = max(a.angleWidth, b.angleWidth);
        auto left = asAngle(a, width), right = asAngle(b, width);
        if (left is null || right is null) return null;
        auto x = angleBits(left), y = angleBits(right);
        switch (operation) {
            case "+": return fromAngleBits(x + y, width);
            case "-": return fromAngleBits(x - y, width);
            case "&": return fromAngleBits(x & y, width);
            case "|": return fromAngleBits(x | y, width);
            case "^": return fromAngleBits(x ^ y, width);
            case "/":
                if (y == 0) throw new Diagnostic(span, "division by zero");
                return new Number(Rational(x / y, BigInt(1)), false, false, true, width);
            case "==", "!=", "<", "<=", ">", ">=":
                a = new Number(left.value);
                b = new Number(right.value);
                return binary(span, operation, a, b);
            default: return null;
        }
    }

    static Number* floatingBinary(string operation, Number* a, Number* b) {
        auto x = asDouble(a), y = asDouble(b);
        auto width = a.inPi || b.inPi ? 64 : max(a.floatWidth, b.floatWidth);
        bool test;
        switch (operation) {
            case "+": return floatingNumber(x + y, width);
            case "-": return floatingNumber(x - y, width);
            case "*": return floatingNumber(x * y, width);
            case "/": return floatingNumber(x / y, width);
            case "%": return floatingNumber(x % y, width);
            case "**": return floatingNumber(x ^^ y, width);
            case "==": test = x == y; break;
            case "!=": test = x != y; break;
            case "<": test = x < y; break;
            case "<=": test = x <= y; break;
            case ">": test = x > y; break;
            case ">=": test = x >= y; break;
            case "&&": test = x != 0 && y != 0; break;
            case "||": test = x != 0 || y != 0; break;
            default: return null;
        }
        return new Number(Rational(test ? 1 : 0));
    }

    static Number* duration(Rational value, TimingUnit unit) {
        auto result = new Number(value);
        result.timing = unit;
        return result;
    }

    Rational* sampleDurationNs() {
        auto layout = options.hardware.layout;
        if (layout is null) return null;
        auto nanos = layout.samplingNanoseconds();
        return nanos > 0 && isFinite(nanos) ? doubleRational(nanos).boxed() : null;
    }

    void harmonizeDurations(ref Number* a, ref Number* b) {
        if (a is null || b is null || !a.timing || !b.timing || a.timing == b.timing) return;
        if (a.zero) a = duration(a.value, b.timing);
        else if (b.zero) b = duration(b.value, a.timing);
        else if (auto sample = sampleDurationNs()) {
            if (a.timing == TimingUnit.dt) a = duration(a.value * *sample, TimingUnit.ns);
            else b = duration(b.value * *sample, TimingUnit.ns);
        }
    }

    static Number* timingBinary(Span span, string operation, Number* a, Number* b) {
        if (a.inPi || b.inPi || !a.finite || !b.finite) return null;
        auto same = a.timing && a.timing == b.timing;
        switch (operation) {
            case "+": return same ? duration(a.value + b.value, a.timing) : null;
            case "-": return same ? duration(a.value - b.value, a.timing) : null;
            case "*":
                if (a.timing && b.timing) return null;
                return duration(a.value * b.value, a.timing ? a.timing : b.timing);
            case "/":
                if (b.value.isZero()) throw new Diagnostic(span, "division by zero");
                if (same) return new Number(a.value / b.value, false, true);
                if (a.timing && !b.timing) return duration(a.value / b.value, a.timing);
                return null;
            default: return null;
        }
    }

    static Number* integerOperation(Span span, string operation, Number* a, Number* b) {
        auto x = a.value.numerator, y = b.value.numerator;
        const shift = operation == "<<" || operation == ">>";
        auto width = shift ? a.integerWidth : max(a.integerWidth, b.integerWidth);
        if (!width) return null;
        const signed = shift || !b.integerWidth ? !a.unsignedInt :
                       !a.integerWidth ? !b.unsignedInt : !a.unsignedInt && !b.unsignedInt;
        if (width > 4096) return null;
        if (!shift && (!a.integerWidth || !b.integerWidth)) {
            auto literal = !a.integerWidth ? x : y;
            auto bound = BigInt(1) << (width - signed);
            if (literal >= bound || literal < (signed ? -bound : BigInt(0))) width = max(width, 64);
        }
        BigInt value;
        switch (operation) {
            case "+": value = x + y; break;
            case "-": value = x - y; break;
            case "*": value = x * y; break;
            case "**":
                if (y < 0) return null;
                value = integerPower(x, y, signed ? 0 : width);
                break;
            case "/", "%":
                if (y == 0) throw new Diagnostic(span, "division by zero");
                value = operation == "/" ? x / y : x % y;
                break;
            case "&": value = x & y; break;
            case "|": value = x | y; break;
            case "^": value = x ^ y; break;
            case "<<", ">>":
                if (y < 0) return null;
                if (y >= width) value = BigInt(operation == ">>" && signed && x < 0 ? -1 : 0);
                else value = operation == "<<" ? x << y.toLong() : x >> y.toLong();
                break;
            default: assert(0);
        }
        if (signed) {
            auto upper = BigInt(1) << (width - 1);
            if (value < -upper || value >= upper) return null;
        } else value = bitPattern(value, width);
        return new Number(Rational(value, BigInt(1)), false, false, !signed, width,
                          double.nan, shift ? a.bits : a.bits || b.bits);
    }

    double numericValue(Expr expression, Shot shot = null) {
        if (expression is null) return double.nan;
        auto proven = known(expression, shot);
        if (proven !is null) {
            if (proven.timing || proven.complexValue) return double.nan;
            return asDouble(proven);
        }
        switch (expression.kind) {
            case ExprKind.decimal:
                return to!double(expression.text.replace("_", ""));
            case ExprKind.name:
                auto binding = shot is null ? lookup(expression.text) : reads.get(expression, null);
                if (binding !is null) {
                    if (shot !is null) {
                        auto value = shot.values.get(binding, null);
                        if (value !is null && isFinite(value.floating)) return value.floating;
                    }
                    return binding.numeric;
                }
                if (expression.text == "euler" || expression.text == "ℇ") return 2.718281828459045;
                return double.nan;
            case ExprKind.unary:
                return expression.text == "-" ? -numericValue(expression.left, shot) : double.nan;
            case ExprKind.index:
                auto array = shot is null ? lookup(expression.text) : reads.get(expression.left, null);
                if (array is null || !array.dimensions.length) return double.nan;
                auto value = readElement(expression, array, shot);
                return value is null ? double.nan : value.floating;
            case ExprKind.cast_:
                if (expression.castType != Type.float_) return double.nan;
                auto numerical = numericValue(expression.left, shot);
                return castWidths.get(expression, 64) == 32 ? cast(float) numerical : numerical;
            case ExprKind.binary:
                auto a = numericValue(expression.left, shot);
                auto b = numericValue(expression.right, shot);
                switch (expression.text) {
                    case "+": return a + b;
                    case "-": return a - b;
                    case "*": return a * b;
                    case "/": return a / b;
                    case "%": return a % b;
                    case "**": return a ^^ b;
                    default: return double.nan;
                }
            default:
                return double.nan;
        }
    }

    static size_t functionArity(string name) {
        switch (name) {
            case "arccos", "arcsin", "arctan", "ceiling", "cos", "exp", "floor", "imag", "log",
                 "popcount", "real", "sin", "sqrt", "tan", "sizeof": return 1;
            case "mod", "pow", "rotl", "rotr": return 2;
            default: return 0;
        }
    }

    Number* mathematical(Expr expression, Shot shot) {
        import std.math : acos, asin, atan, ceil, cos, exp, floor, log, sin, sqrt, tan;
        if (expression.arguments.length != 1) return null;
        auto argument = known(expression.arguments[0], shot);
        if (argument is null || argument.timing || argument.complexValue) return null;
        auto x = asDouble(argument);
        double result;
        switch (expression.text) {
            case "arccos": result = acos(x); break;
            case "arcsin": result = asin(x); break;
            case "arctan": result = atan(x); break;
            case "ceiling": result = ceil(x); break;
            case "cos": result = cos(x); break;
            case "exp": result = exp(x); break;
            case "floor": result = floor(x); break;
            case "log": result = log(x); break;
            case "sin": result = sin(x); break;
            case "sqrt": result = sqrt(x); break;
            case "tan": result = tan(x); break;
            default: return null;
        }
        return floatingNumber(result);
    }

    long integer(Expr expression, string message) {
        auto value = known(expression);
        if (value is null || value.inPi || value.timing || value.fractional || !value.value.isInteger() ||
            value.value.numerator < long.min || value.value.numerator > long.max)
            throw new SynthesisError(expression.span, message);
        return value.value.numerator.toLong();
    }

    size_t index(Reference operand, Binding binding) {
        if (!binding.array)
            throw new Diagnostic(operand.span, format!"'%s' is not an indexed register"(operand.name));
        return staticOffset(operand.index, binding.size);
    }

    size_t staticOffset(Expr expr, size_t width) {
        auto value = integer(expr, "register index must resolve to an integer");
        if (value < 0) value += width;
        if (value < 0 || cast(ulong) value >= width)
            throw new Diagnostic(expr.span, "register index out of range");
        return cast(size_t) value;
    }

    static bool slice(Expr expr) {
        return expr !is null && (expr.kind == ExprKind.set || expr.kind == ExprKind.range);
    }

    size_t arrayIndex(Expr expression, size_t width, Shot shot, bool shapeOnly = false) {
        auto value = known(expression, shot);
        if (value is null) {
            if (shapeOnly && width) return 0;
            throw new AnalysisUnavailable();
        }
        if (value.inPi || value.timing || value.fractional || !value.value.isInteger())
            throw new Diagnostic(expression.span, "array index must be an integer");
        auto index = value.value.numerator;
        if (index < 0) index += width;
        if (index < 0 || index >= width) throw new Diagnostic(expression.span, "array index out of range");
        return cast(size_t) index.toLong();
    }

    IndexSpan arrayRange(Expr range, size_t width, Shot shot) {
        auto parts = range.arguments;
        auto step = parts[1] is null ? new Number(Rational(1)) : known(parts[1], shot);
        if (!exactInteger(step) || step.value.numerator < long.min || step.value.numerator > long.max)
            throw new AnalysisUnavailable();
        auto stride = step.value.numerator.toLong();
        if (!stride) throw new Diagnostic(range.span, "array slice step must be nonzero");
        if (!width && parts[0] is null && parts[2] is null) return IndexSpan.init;
        auto lastIndex = cast(long)width - 1;
        auto first = parts[0] is null ? (stride > 0 ? 0 : lastIndex) : cast(long)arrayIndex(parts[0], width, shot);
        auto last = parts[2] is null ? (stride > 0 ? lastIndex : 0) : cast(long)arrayIndex(parts[2], width, shot);
        return IndexSpan.inclusive(first, stride, last);
    }

    ArraySection arraySection(Expr subscript, Binding array, Shot shot, bool shapeOnly = false) {
        auto subscripts = axes(subscript);
        if (subscripts.length > array.dimensions.length)
            throw new Diagnostic(subscript.span, "array selection has too many dimensions");
        ArraySection result;
        foreach (i, extent; array.dimensions) {
            auto item = i < subscripts.length ? subscripts[i] : null;
            if (item is null) result.append(ArrayAxis(extent, IndexSpan(0, 1, extent), true));
            else if (item.kind == ExprKind.range) result.append(ArrayAxis(extent, arrayRange(item, extent, shot), true));
            else {
                if (item.kind == ExprKind.set)
                    throw new Diagnostic(item.span, "classical arrays use integer indices or ranges");
                auto index = arrayIndex(item, extent, shot, shapeOnly);
                result.append(ArrayAxis(extent, IndexSpan(cast(long)index, 1, 1)));
            }
        }
        return result;
    }

    static bool arraySlice(Expr[] subscripts, size_t rank) {
        if (subscripts.length < rank) return true;
        foreach (axis; subscripts[0 .. rank]) if (slice(axis)) return true;
        return false;
    }

    size_t elementAddress(Expr[] subscripts, Binding array, Shot shot) {
        if (subscripts.length < array.dimensions.length) throw new AnalysisUnavailable();
        size_t offset;
        foreach (i, size; array.dimensions) {
            if (slice(subscripts[i]))
                throw new Diagnostic(subscripts[i].span, "a scalar array element requires integer indices");
            offset = offset * size + arrayIndex(subscripts[i], size, shot);
        }
        return offset;
    }

    ArrayValue arrayData(Binding array, Shot shot) {
        return array.immutableValue ? array.data : shot is null ? null : shot.arrays.get(array, null);
    }

    Number* readElement(Expr expression, Binding array, Shot shot, Expr cast_ = null) {
        auto subscripts = axes(expression.right);
        auto rank = array.dimensions.length;
        if (subscripts.length < rank || subscripts.length > rank + 1)
            throw new Diagnostic(expression.span, "array index rank does not match its dimensions");
        try {
            auto offset = elementAddress(subscripts, array, shot);
            Number* number;
            if (cast_ !is null) number = castContents(cast_, shot).elements[offset];
            else {
                auto data = arrayData(array, shot);
                if (data is null) return null;
                number = data.elements[offset];
            }
            if (number is null) return null;
            if (subscripts.length == rank) return number.initializedBits is null ? number : null;
            if (!bitAddressable(array.type) || !array.valueWidth)
                throw new Diagnostic(expression.span, "bit indexing requires a sized bit, integer or angle array element");
            if (slice(subscripts[$-1]) && array.valueWidth <= 4096)
                return selectedBits(number, selectionOffsets(subscripts[$-1], array.valueWidth, shot));
            auto bit = arrayIndex(subscripts[$-1], array.valueWidth, shot);
            if (number.initializedBits !is null && ((*number.initializedBits >> bit) & 1) == 0) return null;
            auto encoded = number.angleWidth ? angleBits(number) : number.value.numerator;
            return new Number(Rational(((encoded >> bit) & 1) == 1));
        } catch (AnalysisUnavailable) {
            return null;
        }
    }

    Number* arraySize(Expr expression, Shot shot) {
        if (!expression.arguments.length || expression.arguments.length > 2)
            throw new Diagnostic(expression.span, "sizeof needs an array and an optional dimension");
        auto name = expression.arguments[0];
        auto array = arraySource(name);
        if (array is null || !array.dimensions.length)
            throw new Diagnostic(expression.span, "sizeof needs a classical array");
        try {
            auto shape = name.kind == ExprKind.name ? array.dimensions : arraySection(name.right, array, shot, true).shape;
            auto axis = expression.arguments.length == 2 ? arrayIndex(expression.arguments[1], shape.length, shot) : 0;
            if (!shape.length) throw new Diagnostic(name.span, "sizeof needs an array, not a scalar element");
            return new Number(Rational(cast(long)shape[axis]));
        } catch (AnalysisUnavailable) {
            return null;
        }
    }

    Binding arraySource(Expr e) {
        if (e.kind == ExprKind.index) e = e.left;
        if (e.kind == ExprKind.name) return reads.get(e, null);
        return arrayCasts.get(e, null);
    }

    static Expr arrayProducer(Expr expression) {
        auto producer = expression.kind == ExprKind.index ? expression.left : expression;
        return producer.kind == ExprKind.cast_ && producer.castDimensions.length ? producer : null;
    }

    Binding arrayValueType(Expr expression) {
        while (expression.kind == ExprKind.binary && expression.text == "++") expression = expression.left;
        if (expression.kind == ExprKind.aggregate) return null;
        auto source = arraySource(expression);
        if (source is null || !source.dimensions.length)
            throw new Diagnostic(expression.span, "array cast requires an array value");
        return source;
    }

    Number* concatenateBits(Expr e, Number* a, Number* b) {
        auto leftWidth = bitConcatWidth(e.left, a), rightWidth = bitConcatWidth(e.right, b);
        if (!leftWidth || !rightWidth || leftWidth + rightWidth > 4096) return null;
        auto joined = a.value.numerator | (b.value.numerator << leftWidth);
        return new Number(Rational(joined, BigInt(1)), false, false, true, leftWidth + rightWidth, double.nan, true);
    }

    size_t bitConcatWidth(Expr e, Number* value) {
        if (value.bits) return value.integerWidth;
        if (e.kind == ExprKind.cast_ && e.castType == Type.bit) return 1;
        if (e.kind == ExprKind.index && e.left.kind != ExprKind.name) return 1;
        auto binding = arraySource(e);
        if (binding is null) return 0;
        if (binding.type == Type.bit || e.kind == ExprKind.index && bitAddressable(binding.type) && binding.valueWidth &&
            axes(e.right).length == binding.dimensions.length + 1) return 1;
        return 0;
    }

    Wire boundWire(Binding binding, size_t offset) {
        if (binding.runtimeAliasParts.length) throw new AnalysisUnavailable();
        if (binding.wireView.length) return binding.wireView[offset];
        auto text = binding.array ? format!"%s[%s]"(binding.name, offset) : binding.name;
        return Wire(binding.first + offset, text);
    }

    Wire[] selectedWires(Reference operand, Binding binding, Shot shot, bool budgeted = false) {
        Wire[] selected;
        foreach (offset; selectionOffsets(operand.index, binding.size, shot, budgeted)) selected ~= boundWire(binding, offset);
        return selected;
    }

    size_t[] selectionOffsets(Expr subscript, size_t width, Shot shot, bool budgeted = false) {
        if (!width) throw new Diagnostic(subscript.span, "cannot slice an object without a bit width");
        size_t[] selected;
        if (subscript.kind == ExprKind.set) {
            if (budgeted) spendSchedule(subscript.arguments.length);
            bool[size_t] seen;
            foreach (item; subscript.arguments) {
                auto index = arrayIndex(item, width, shot);
                if (index in seen) throw new Diagnostic(item.span, "duplicate index in bit or qubit selection");
                seen[index] = true;
                selected ~= index;
            }
        } else {
            auto range = arrayRange(subscript, width, shot);
            if (budgeted) spendSchedule(range.length);
            if (range.length > 1_000_000) throw new Diagnostic(subscript.span, "selection exceeds one million elements");
            selected.length = range.length;
            foreach (i, ref index; selected) index = range.at(i);
        }
        if (!selected.length) throw new SelectionShapeError(subscript.span, "empty bit or qubit selection");
        return selected;
    }

    size_t[] readoutOffsets(Reference operand, Binding binding, Shot shot) {
        if (binding is null) return [];
        if (auto offsets = operand.span.begin in bitSelections) return *offsets;
        auto width = bitExtent(binding, shot);
        if (slice(operand.index)) return selectionOffsets(operand.index, width, shot);
        if (operand.index !is null) return [arrayIndex(operand.index, width, shot)];
        auto offsets = new size_t[width];
        foreach (i, ref offset; offsets) offset = i;
        return offsets;
    }

    static bool hasBitView(Binding binding, Shot shot) {
        return shot !is null && shot.aliases.get(binding, AliasView.init).bits.length != 0;
    }

    static size_t bitExtent(Binding binding, Shot shot) {
        if (!binding.runtimeAliasParts.length) return binding.size;
        if (!hasBitView(binding, shot)) throw new AnalysisUnavailable();
        return shot.aliases[binding].bits.length;
    }

    static BitAddress bitAddress(Binding binding, size_t offset, Shot shot = null) {
        if (binding.runtimeAliasParts.length) {
            if (!hasBitView(binding, shot)) throw new AnalysisUnavailable();
            return shot.aliases[binding].bits[offset];
        }
        return binding.bitView.length ? binding.bitView[offset] : BitAddress(binding, offset);
    }

    Number* readBits(Binding view, size_t[] offsets, bool vector, Shot shot) {
        if (offsets.length > 4096) return null;
        BigInt value = BigInt(0);
        auto specialized = shot is null && view.bitView.length && view.value !is null;
        foreach (i, offset; offsets) {
            auto address = bitAddress(view, offset, shot);
            auto source = address.register_;
            auto number = specialized ? view.value : shot is null || source.immutableValue ? source.value : shot.values.get(source, null);
            if (number is null) return null;
            if (shot !is null && !source.immutableValue &&
                ((shot.knownBits.get(source, BigInt(0)) >> address.offset) & 1) == 0) return null;
            value |= ((number.value.numerator >> (specialized ? offset : address.offset)) & 1) << i;
        }
        auto result = Rational(value, BigInt(1));
        return vector ? new Number(result, false, false, true, offsets.length, double.nan, true) : new Number(result);
    }

    Number* readBitSlice(Expr expression, Binding binding, Shot shot) {
        try {
            auto width = binding.type == Type.bit ? (binding.array ? bitExtent(binding, shot) : 0) :
                         bitAddressable(binding.type) ? binding.valueWidth : 0;
            if (!width || width > 4096) return null;
            auto offsets = selectionOffsets(expression.right, width, shot);
            if (binding.type == Type.bit) return readBits(binding, offsets, true, shot);
            auto storedValue = bindingValue(binding, shot);
            return selectedBits(storedValue, offsets);
        } catch (AnalysisUnavailable) {
            return null;
        }
    }

    static Number* selectedBits(Number* value, size_t[] offsets) {
        if (value is null || offsets.length > 4096) return null;
        auto raw = value.angleWidth ? angleBits(value) : value.value.numerator;
        BigInt result = BigInt(0);
        foreach (i, index; offsets) {
            if (value.initializedBits !is null && ((*value.initializedBits >> index) & 1) == 0) return null;
            result |= ((raw >> index) & 1) << i;
        }
        return new Number(Rational(result, BigInt(1)), false, false, true, offsets.length, double.nan, true);
    }

    Number* computedIndex(Expr expression, Shot shot) {
        auto value = known(expression.left, shot);
        try {
            foreach (part; axes(expression.right)) {
                if (value is null) return null;
                auto width = value.angleWidth ? value.angleWidth : value.integerWidth;
                if (!width || width > 4096 || value.complexValue || value.timing)
                    throw new Diagnostic(part.span, "indexing a computed value requires a sized bit, integer or angle expression");
                if (slice(part)) value = selectedBits(value, selectionOffsets(part, width, shot));
                else {
                    auto index = arrayIndex(part, width, shot);
                    auto pattern = value.angleWidth ? angleBits(value) : value.value.numerator;
                    value = new Number(Rational(((pattern >> index) & 1) == 1));
                }
            }
            return value;
        } catch (AnalysisUnavailable) {
            return null;
        }
    }

    Bound operandWidth(Reference operand, Type type) {
        auto binding = requireBinding(operand);
        operands[operand.span.begin] = binding;
        if (binding.type != type || binding.dimensions.length)
            throw new Diagnostic(operand.span, "operand has the wrong register type");
        checkExpr(operand.index);
        if (binding.runtimeAliasParts.length) {
            if (operand.index is null) return Bound(binding.minimumAliasSize, binding.size);
            if (!binding.array) throw new Diagnostic(operand.span, "scalar operand cannot be indexed");
            if (operand.index.kind == ExprKind.set) {
                auto count = operand.index.arguments.length;
                if (count > binding.size) throw new Diagnostic(operand.span, "index set is larger than its register");
                return Bound(count, count);
            }
            return Bound(1, slice(operand.index) ? binding.size : 1);
        }
        if (operand.index !is null) {
            if (slice(operand.index)) {
                if (!binding.array) throw new Diagnostic(operand.span, "cannot slice a scalar operand");
                try {
                    if (type == Type.qubit) {
                        if (auto cached = operand.span.begin in selections) return Bound(cached.length, cached.length);
                        auto wires = selectedWires(operand, binding, null);
                        selections[operand.span.begin] = wires;
                        return Bound(wires.length, wires.length);
                    } else {
                        if (auto cached = operand.span.begin in bitSelections) return Bound(cached.length, cached.length);
                        auto offsets = selectionOffsets(operand.index, binding.size, null);
                        bitSelections[operand.span.begin] = offsets;
                        return Bound(offsets.length, offsets.length);
                    }
                } catch (AnalysisUnavailable) {
                    result.dynamic = true;
                    if (operand.index.kind == ExprKind.set) {
                        auto size = operand.index.arguments.length;
                        if (size > binding.size) throw new Diagnostic(operand.span, "index set is larger than its register");
                        return Bound(size, size);
                    }
                    return Bound(1, binding.size);
                }
            }
            if (known(operand.index) !is null) index(operand, binding);
            else if (!binding.array) throw new Diagnostic(operand.span, "scalar operand cannot be indexed");
            return Bound(1, 1);
        }
        return Bound(binding.size, binding.size);
    }

    Wire wireAt(Reference operand, size_t element) {
        auto binding = requireBinding(operand);
        if (auto selected = operand.span.begin in selections) {
            return (*selected)[(*selected).length == 1 ? 0 : element];
        }
        auto i = operand.index is null ? (binding.size == 1 ? 0 : element) : index(operand, binding);
        return boundWire(binding, i);
    }

    void aliasDeclaration(Statement stmt) {
        if (stmt.name in scopes[$-1] || recognizedGate(stmt.name))
            throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
        auto binding = new Binding;
        binding.name = stmt.name;
        binding.type = requireBinding(stmt.wires[0]).type;
        if (binding.type != Type.qubit && binding.type != Type.bit)
            throw new Diagnostic(stmt.span, "an alias must refer to qubits or bits");
        binding.immutableValue = binding.type == Type.bit;
        binding.array = stmt.wires.length > 1;
        Bound[] sizes;
        bool runtime;
        ulong lower, upper;
        foreach (operand; stmt.wires) {
            if (operand.name.isPhysical) throw new Diagnostic(operand.span, "a physical qubit cannot be aliased");
            auto size = operandWidth(operand, binding.type);
            auto underlying = requireBinding(operand);
            binding.array |= operand.index is null ? underlying.array : slice(operand.index);
            runtime |= underlying.runtimeAliasParts.length != 0 ||
                operand.index !is null && (slice(operand.index) ?
                    operand.span.begin !in selections && operand.span.begin !in bitSelections : known(operand.index) is null);
            lower += size.lower;
            upper += size.upper;
            if (upper > 1_000_000) throw new Diagnostic(stmt.span, "alias exceeds one million entries");
            sizes ~= size;
        }
        if (runtime) {
            binding.runtimeAliasParts = stmt.wires;
            binding.minimumAliasSize = cast(size_t)lower;
            binding.size = cast(size_t)upper;
            binding.aliasEnd = stmt.span.end;
            destinations[stmt] = binding;
            dynamicAliases = result.dynamic = true;
            if (binding.type == Type.bit)
                foreach (operand; stmt.wires) binding.immutableValue &= operands[operand.span.begin].immutableValue;
        }
        bool[size_t] already;
        if (!runtime) foreach (part, operand; stmt.wires) {
            auto size = sizes[part].upper;
            auto underlying = requireBinding(operand);
            if (binding.type == Type.qubit) {
                foreach (i; 0 .. size) {
                    auto wire = wireAt(operand, i);
                    if (wire.id in already) throw new Diagnostic(operand.span, "overlapping quantum alias parts");
                    already[wire.id] = true;
                    binding.wireView ~= wire;
                }
            } else {
                foreach (offset; readoutOffsets(operand, underlying, null)) {
                    auto actual = bitAddress(underlying, offset);
                    if (actual.key in already) throw new Diagnostic(operand.span, "overlapping classical bit alias parts");
                    already[actual.key] = true;
                    binding.immutableValue &= actual.register_.immutableValue;
                    binding.bitView ~= actual;
                }
            }
        }
        if (!runtime) binding.size = binding.wireView.length + binding.bitView.length;
        scopes[$-1][stmt.name] = binding;
        if (scopes.length > 1) localNames[stmt.name] = true;
    }

    Bound checkMeasurement(Statement stmt, Reference target, ref Bound[string] counts) {
        auto operand = stmt.wires[0];
        auto measured = operandWidth(operand, Type.qubit);
        auto pulse = operand.name.isPhysical ?
            physicalMeasureCalibrations.get(requireBinding(operand).first, anyMeasureCalibration) : anyMeasureCalibration;
        if (pulse !is null) {
            if (targeted || options.simulate && !hasPulseModel())
                throw new Diagnostic(stmt.span, "calibrated measurement requires its pulse backend");
            opaquePulses = result.dynamic = true;
            calibratedMeasurements[stmt] = pulse;
            add(counts, "t-count", Bound(0, 0, true));
            if (!target.name.length) return measured;
            auto binding = requireBinding(target);
            if (binding.immutableValue || binding.type != pulse.type)
                throw new Diagnostic(target.span, "measurement target must match its calibration return type");
            if (pulse.type != Type.bit) {
                if (measured.lower != 1 || target.index !is null && !binding.dimensions.length ||
                    binding.dimensions.length && (target.index is null || arraySlice(axes(target.index), binding.dimensions.length)))
                    throw new Diagnostic(target.span, "measurement calibration needs a scalar result");
                checkExpr(target.index);
                if (binding.dimensions.length) validateArrayAddress(target, binding);
                return Bound(1, 1);
            }
            if (pulse.size !is null) {
                measurementTargetWidth(target, binding);
                return measured;
            }
        }
        if (!target.name.length) return measured;
        auto binding = requireBinding(target);
        auto writable = measurementTargetWidth(target, binding);
        auto width = Bound(max(measured.lower, writable.lower), min(measured.upper, writable.upper));
        if (binding.immutableValue || width.lower > width.upper)
            throw new Diagnostic(target.span, "measurement needs a writable bit target of the same width");
        return width;
    }

    Bound measurementTargetWidth(Reference target, Binding binding) {
        auto position = axes(target.index);
        auto rank = binding.dimensions.length;
        if (binding.type != Type.bit) {
            if (!bitAddressable(binding.type) || !binding.valueWidth || position.length != rank + 1 ||
                arraySlice(position, rank))
                throw new Diagnostic(target.span, "measurement needs a bit or a selected bit field");
            checkExpr(target.index);
            if (rank) validateArrayAddress(target, binding);
            return measurementFieldWidth(position[$-1], binding.valueWidth);
        }
        if (!binding.dimensions.length) {
            auto width = operandWidth(target, Type.bit);
            validateBitTargets(target, binding);
            return width;
        }
        checkExpr(target.index);
        if (arraySlice(position, rank)) {
            if (binding.valueWidth || position.length > rank)
                throw new Diagnostic(target.span, "array measurement needs one bit-register element or a vector of scalar bits");
            size_t[] retained;
            foreach (i, extent; binding.dimensions) {
                if (i < position.length && position[i].kind == ExprKind.set)
                    throw new Diagnostic(position[i].span, "classical arrays use integer indices or ranges");
                if (i >= position.length || slice(position[i])) retained ~= extent;
            }
            if (retained.length != 1)
                throw new Diagnostic(target.span, "array measurement needs a one-dimensional bit selection");
            try {
                auto region = arraySection(target.index, binding, null, true);
                return Bound(region.cells, region.cells);
            } catch (AnalysisUnavailable) {
                return Bound(0, retained[0]);
            }
        }
        if (position.length > rank + 1)
            throw new Diagnostic(target.span, "array measurement requires one bit or bit-register element");
        validateArrayAddress(target, binding);
        auto width = max(1, binding.valueWidth);
        return position.length > rank ? measurementFieldWidth(position[$-1], width) : Bound(width, width);
    }

    Bound measurementFieldWidth(Expr index, size_t width) {
        if (!slice(index)) {
            try { arrayIndex(index, width, null); }
            catch (AnalysisUnavailable) {}
            return Bound(1, 1);
        }
        try {
            auto offsets = selectionOffsets(index, width, null);
            return Bound(offsets.length, offsets.length);
        } catch (AnalysisUnavailable) {
            auto lower = index.kind == ExprKind.set ? index.arguments.length : 1;
            return Bound(lower, index.kind == ExprKind.set ? min(lower, width) : width);
        }
    }

    void registerCalibration(Statement stmt) {
        if (scopes.length != 1) throw new Diagnostic(stmt.span, "calibration definitions require global scope");
        CalibrationSignature calibration;
        calibration.definition = stmt;
        bool[string] declared;
        foreach (parameter; stmt.calibrationParameters) {
            if (parameter.pattern !is null) {
                checkExpr(parameter.pattern);
                auto value = known(parameter.pattern);
                if (value is null || !value.finite)
                    throw new Diagnostic(parameter.pattern.span, "calibration pattern must be a finite constant");
                calibration.constants ~= value;
                calibration.parameters ~= ExternalParameter.init;
            } else {
                auto formal = parameter.formal;
                if (formal.type == Type.qubit || formal.name in declared)
                    throw new Diagnostic(stmt.span, "invalid or duplicate calibration parameter " ~ formal.name);
                declared[formal.name] = true;
                calibration.constants ~= cast(Number*)null;
                calibration.parameters ~= externParameter(formal, stmt.span);
            }
        }
        foreach (wire; stmt.wires) {
            if (wire.name.isPhysical) {
                auto address = integerLiteral(wire.name[1 .. $], wire.span);
                if (address >= int.max) throw new Diagnostic(wire.span, "physical qubit address is out of range");
                auto id = cast(size_t)address.toLong();
                if (calibration.addresses.canFind(id))
                    throw new Diagnostic(wire.span, "duplicate physical calibration operand");
                calibration.addresses ~= id;
            } else {
                if (wire.name in declared) throw new Diagnostic(wire.span, "duplicate calibration operand " ~ wire.name);
                declared[wire.name] = true;
                calibration.addresses ~= size_t.max;
            }
        }
        if (stmt.returnsValue) calibration.result = scalarType(stmt.type, stmt.size, stmt.span);
        calibrated[stmt.name] ~= calibration;
        if (stmt.name == "measure" && stmt.returnsValue && stmt.wires.length == 1 &&
            !stmt.calibrationParameters.length) {
            auto address = calibration.addresses[0];
            if (address == size_t.max) anyMeasureCalibration = stmt;
            else physicalMeasureCalibrations[address] = stmt;
        }
    }

    CalibrationSignature*[] matchingCalibrations(string name, Expr[] arguments, Reference[] wires, bool returnsValue,
                                                  bool preferSpecific = false, Shot shot = null) {
        auto candidates = calibrated.get(name, []);
        if (!candidates.length) return [];
        Number*[] values;
        foreach (arg; arguments) values ~= known(arg, shot);
        size_t[] physical;
        foreach (wire; wires)
            physical ~= wire.name.isPhysical ? cast(size_t)integerLiteral(wire.name[1 .. $], wire.span).toLong() : size_t.max;

        bool samePattern(Number* pattern, Number* value) {
            harmonizeDurations(pattern, value);
            return pattern.timing == value.timing && pattern.complexValue == value.complexValue &&
                (!pattern.complexValue || pattern.imaginary == value.imaginary) &&
                (sameClassicalValue(pattern, value) || pattern.zero && value.zero ||
                 pattern.inPi != value.inPi && (pattern.floatWidth || value.floatWidth) &&
                 asDouble(pattern) == asDouble(value));
        }

        bool matches(ref CalibrationSignature calibration, out bool settled) {
            settled = true;
            if ((calibration.result !is null) != returnsValue ||
                calibration.parameters.length != arguments.length || calibration.addresses.length != wires.length) return false;
            foreach (i, actual; physical) {
                auto address = calibration.addresses[i];
                if (address == size_t.max) continue;
                if (actual == size_t.max) settled = false;
                else if (actual != address) return false;
            }
            foreach (i, argument; arguments) {
                auto value = values[i];
                if (auto pattern = calibration.constants[i]) {
                    if (value is null) settled = false;
                    else if (!samePattern(pattern, value)) return false;
                } else {
                    auto parameter = calibration.parameters[i];
                    try {
                        if (parameter.access != ArrayAccess.none) externArray(argument, parameter, shot);
                        else if (value !is null) scalarValue(value, parameter.type);
                    } catch (Diagnostic) { return false; }
                    catch (AnalysisUnavailable) {
                        if (parameter.access == ArrayAccess.none) return false;
                    }
                }
            }
            return true;
        }
        bool moreSpecific(CalibrationSignature* child, CalibrationSignature* parent) {
            bool tighter;
            foreach (i, address; parent.addresses) {
                auto narrowed = child.addresses[i];
                if (address != size_t.max && narrowed != address) return false;
                tighter |= address != narrowed;
            }
            foreach (i, pattern; parent.constants) {
                auto narrowed = child.constants[i];
                if (pattern !is null && (narrowed is null || !samePattern(pattern, narrowed))) return false;
                tighter |= pattern is null && narrowed !is null;
            }
            return tighter;
        }
        CalibrationSignature*[] found, settled;
        foreach (ref candidate; candidates) {
            bool complete;
            if (!matches(candidate, complete)) continue;
            found ~= &candidate;
            if (!preferSpecific) return found;
            if (complete) settled ~= &candidate;
        }
        CalibrationSignature*[] selected;
        foreach (candidate; found)
            if (!settled.canFind!(other => other !is candidate && moreSpecific(other, candidate))) selected ~= candidate;
        return selected;
    }

    void checkCalibrationResult(Statement stmt, ref Bound[string] counts) {
        auto call = stmt.quantumCall;
        const lowering = targeted && hasPulseModel();
        Binding[] runtime;
        Bound copies = Bound(1, 1);
        foreach (operand; stmt.wires) {
            auto width = operandWidth(operand, Type.qubit);
            copies.lower = max(copies.lower, width.lower);
            copies.upper = max(copies.upper, width.upper);
            if (lowering) checkExpr(operand.index, &runtime);
        }
        foreach (argument; call.arguments) checkExpr(argument, lowering ? &runtime : null);
        auto matches = matchingCalibrations(call.text, call.arguments, stmt.wires, true, true);
        if (!matches.length)
            throw new Diagnostic(call.span, "undefined value-returning calibration " ~ call.text);
        auto type = stmt.type;
        if (stmt.op == Op.assign) {
            auto target = destinations[stmt];
            type = axes(stmt.target.index).length > target.dimensions.length && bitAddressable(target.type) ?
                Type.bit : target.type;
        }
        foreach (match; matches)
            if (type != match.result.type)
                throw new Diagnostic(call.span, "assignment target must match its calibration return type");
        if (lowering) {
            auto span = stmt.span;
            if (stmt.op == Op.declare && stmt.annotations.length) span.begin = stmt.annotations[0].begin;
            rotationEdits ~= Edit(span, compilePulseReadout(stmt, runtime));
            return;
        }
        if (targeted || options.simulate && !hasPulseModel())
            throw new Diagnostic(call.span, "calibration " ~ call.text ~ " requires its pulse backend");
        opaquePulses = result.dynamic = true;
        add(counts, "measurements", copies);
        add(counts, "t-count", 0);
        counts["t-count"].unknownUpper = true;
    }

    void validateBitTargets(Reference operand, Binding binding) {
        if (!binding.bitView.length) return;
        size_t[] offsets;
        try { offsets = readoutOffsets(operand, binding, null); }
        catch (AnalysisUnavailable) { offsets = readoutOffsets(Reference.init, binding, null); }
        foreach (offset; offsets)
            if (bitAddress(binding, offset).register_.immutableValue)
                throw new Diagnostic(operand.span, "cannot write a constant bit through an alias");
    }

    Number* checkTiming(Expr expression) {
        if (expression is null) return null;
        checkExpr(expression);
        auto value = known(expression);
        if (value !is null && (!value.timing || value.value < Rational(0)))
            throw new Diagnostic(expression.span, "timing constraint requires a nonnegative duration");
        return value;
    }

    Number* probeDuration(Expr expression, ProofBudget budget = null) {
        if (budget is null) {
            auto bytes = expression.span.end - expression.span.begin;
            budget = new ProofBudget(proportionalWork(bytes, 256, 16));
        }
        try {
            auto timing = timedBlock(expression.timingBody, budget, true, true);
            return duration(timing.duration, timing.unit);
        } catch (AnalysisUnavailable) {
            return null;
        } catch (SynthesisError) {
            return null;
        } catch (ArithmeticLimit) {
            return null;
        }
    }

    void checkBoxDuration(Statement box) {
        auto declared = checkTiming(box.size);
        if (declared is null) return;
        if (boxTimingBudget is null) boxTimingBudget = new ProofBudget(sourceWork(256, 16));
        try {
            // Explicit durations constrain the box even when the optimizer can
            // remove or fuse unqualified gates inside it.
            auto timing = timedBlock(box.body, boxTimingBudget, false, true);
            auto required = duration(timing.duration, timing.unit);
            harmonizeDurations(required, declared);
            if ((declared.value.isZero() || required.timing == declared.timing) &&
                required.value > declared.value)
                throw new Diagnostic(box.size.span, "box duration is shorter than its required schedule");
        } catch (AnalysisUnavailable) {
        } catch (ArithmeticLimit) {
        }
    }

    static bool localTimingValue(Statement stmt) {
        return stmt.op == Op.declare && (stmt.type == Type.duration || stmt.type == Type.stretch) &&
            stmt.direction == Direction.local && stmt.value !is null && !stmt.dimensions.length &&
            stmt.size is null && !stmt.wires.length && stmt.quantumCall is null;
    }

    Binding timingConstant(Statement stmt) {
        if ((!stmt.constant && !localTimingValue(stmt)) || stmt.direction != Direction.local || stmt.type == Type.qubit ||
            stmt.dimensions.length || stmt.wires.length || stmt.quantumCall !is null)
            throw new AnalysisUnavailable();
        auto binding = scalarType(stmt.type, stmt.size, stmt.span);
        checkExpr(stmt.value);
        binding.value = scalarValue(known(stmt.value), binding);
        binding.immutableValue = true;
        return binding;
    }

    static bool freeStretch(Statement stmt) {
        return stmt.op == Op.declare && stmt.type == Type.stretch && stmt.direction == Direction.local &&
            !stmt.constant && stmt.size is null && stmt.value is null && !stmt.wires.length && stmt.quantumCall is null;
    }

    Edit[] resolveGlobalStretches() {
        if (!program.statements.canFind!freeStretch) return [];
        Statement[] timeline;
        foreach (stmt; program.statements) {
            switch (stmt.op) {
                case Op.include, Op.grammar, Op.extern_, Op.defcal, Op.gateDef:
                    break;
                case Op.declare:
                    if (stmt.wires.length || stmt.quantumCall !is null) return [];
                    if (freeStretch(stmt) || localTimingValue(stmt)) timeline ~= stmt;
                    break;
                case Op.assign:
                    if (stmt.quantumCall !is null || !outputRegisters.canFind(destinations.get(stmt, null)) ||
                        !symbolicIndex(stmt.value) || !symbolicIndex(stmt.target.index)) return [];
                    break;
                default:
                    timeline ~= stmt;
                    break;
            }
        }

        // Timing probes use temporary scopes and must preserve the bindings
        // the ordinary frontend has recorded for subsequent passes.
        auto planner = new Frontend(program, options);
        planner.scopes[0] = scopes[0];
        planner.externs = externs;
        planner.calibrated = calibrated;
        planner.calibrationLanguage = calibrationLanguage;
        Number*[][Statement] values;
        try {
            auto budget = new ProofBudget(sourceWork(256, 16));
            planner.timedBlock(timeline, budget, true, true, &values);
        } catch (AnalysisUnavailable) {
            return [];
        } catch (SynthesisError) {
            return [];
        } catch (ArithmeticLimit) {
            return [];
        }
        Edit[] resolved;
        foreach (stmt; program.statements) {
            auto choices = values.get(stmt, []);
            if (!choices.length) continue;
            auto chosen = choices[0];
            auto unit = chosen.timing == TimingUnit.dt ? "dt" : "ns";
            auto text = format!"%s%s"(chosen.value.numerator, unit);
            if (chosen.value.denominator != 1) text = format!"%s / %s"(text, chosen.value.denominator);
            resolved ~= Edit(stmt.span, format!"const duration %s = %s;"(stmt.name, text));
        }
        return resolved;
    }

    void eachTimingIteration(Statement stmt, ProofBudget budget, scope void delegate() visit) {
        budget.spend(stmt.loopValues.length);
        auto iterator = loopIterator(stmt, false);
        auto values = domain(stmt, null, max(1, budget.remaining));
        if (!values.known || !values.complete || values.length > budget.remaining)
            throw new AnalysisUnavailable();
        foreach (i; 0 .. values.length) {
            budget.spend(1);
            scopes.length += 1;
            scope(exit) scopes.length -= 1;
            scopes[$-1][stmt.name] = iterator;
            iterator.value = iteratorValue(iterator, values.at(i), stmt.span);
            visit();
        }
    }

    Statement[] timingBranch(Statement stmt, ProofBudget budget) {
        if (stmt.op == Op.switch_) {
            budget.spend(stmt.cases.length);
            foreach (arm; stmt.cases) budget.spend(arm.labels.length);
            auto labels = checkedSwitchLabels(stmt);
            auto selector = known(stmt.value);
            if (selector is null) throw new AnalysisUnavailable();
            auto chosen = labels.get(selector.value.numerator, stmt.cases.length);
            return chosen < stmt.cases.length ? stmt.cases[chosen].body : stmt.alternative;
        }
        checkExpr(stmt.value);
        auto guard = known(stmt.value);
        if (guard is null || stmt.op == Op.while_ && !guard.zero) throw new AnalysisUnavailable();
        return stmt.op == Op.while_ ? null : guard.zero ? stmt.alternative : stmt.body;
    }

    StretchPlan planLocalStretches(Statement[] body, ProofBudget budget) {
        StretchPlan plan;
        bool hasStretch(Statement[] statements) {
            foreach (stmt; statements) {
                budget.spend(1);
                if (freeStretch(stmt)) return true;
                if ([Op.block, Op.if_, Op.while_, Op.for_, Op.box, Op.switch_].canFind(stmt.op) &&
                    (hasStretch(stmt.body) || hasStretch(stmt.alternative))) return true;
                foreach (arm; stmt.cases) if (hasStretch(arm.body)) return true;
            }
            return false;
        }
        if (!hasStretch(body)) return plan;
        size_t[Binding] variables;
        StretchTerm[Binding] derived;
        Number*[size_t] lower, upper;

        Number* scalar(Expr expr) {
            auto value = known(expr);
            return value !is null && value.finite && !value.timing && !value.inPi && !value.complexValue ? value : null;
        }

        StretchTerm scaled(StretchTerm term, Rational factor) {
            term.offset = term.offset * factor;
            if (factor.isZero()) {
                term.coefficients = null;
            } else {
                budget.spend(term.coefficients.length);
                term.coefficients = term.coefficients.dup;
                foreach (ref coefficient; term.coefficients) coefficient = coefficient * factor;
            }
            return term;
        }

        StretchTerm affine(Expr expr) {
            budget.spend(1);
            if (auto value = known(expr)) {
                if (!value.timing) throw new AnalysisUnavailable();
                return StretchTerm(value.value, null, value.timing);
            }
            if (expr.kind == ExprKind.name) {
                auto binding = lookup(expr.text);
                if (auto variable = binding in variables)
                    return StretchTerm(Rational(0), [*variable: Rational(1)]);
                if (auto term = binding in derived) return *term;
            }
            if (expr.kind == ExprKind.unary && expr.text == "-") return scaled(affine(expr.left), Rational(-1));
            if (expr.kind == ExprKind.binary) {
                if (expr.text == "*" || expr.text == "/") {
                    auto factor = scalar(expr.right);
                    auto timed = expr.left;
                    if (factor is null && expr.text == "*") {
                        factor = scalar(expr.left);
                        timed = expr.right;
                    }
                    if (factor is null || expr.text == "/" && factor.zero) throw new AnalysisUnavailable();
                    auto scale = expr.text == "/" ? Rational(1) / factor.value : factor.value;
                    return scaled(affine(timed), scale);
                }
                if (expr.text == "+" || expr.text == "-") {
                    auto a = affine(expr.left), b = affine(expr.right);
                    if (expr.text == "-") b = scaled(b, Rational(-1));
                    if (a.unit && b.unit && a.unit != b.unit) {
                        auto sample = sampleDurationNs();
                        if (a.offset.isZero()) a.unit = b.unit;
                        else if (b.offset.isZero()) b.unit = a.unit;
                        else {
                            if (sample is null) throw new AnalysisUnavailable();
                            if (a.unit == TimingUnit.dt) a.offset = a.offset * *sample;
                            else b.offset = b.offset * *sample;
                            a.unit = b.unit = TimingUnit.ns;
                        }
                    }
                    budget.spend(a.coefficients.length + b.coefficients.length);
                    auto coefficients = a.coefficients.dup;
                    foreach (slot, coefficient; b.coefficients) {
                        auto sum = coefficients.get(slot, Rational(0)) + coefficient;
                        if (sum.isZero()) coefficients.remove(slot);
                        else coefficients[slot] = sum;
                    }
                    return StretchTerm(a.offset + b.offset, coefficients, a.unit ? a.unit : b.unit);
                }
            }
            throw new AnalysisUnavailable();
        }

        void tighten(ref Number*[size_t] bounds, size_t variable, Number* limit, bool minimum) {
            auto prior = bounds.get(variable, null);
            if (prior !is null) {
                if (!prior.timing) prior = duration(prior.value, limit.timing);
                if (!limit.timing) limit = duration(limit.value, prior.timing);
                harmonizeDurations(prior, limit);
                if (prior.timing != limit.timing) throw new AnalysisUnavailable();
                if (minimum ? prior.value >= limit.value : prior.value <= limit.value) limit = prior;
            }
            bounds[variable] = limit;
        }

        // Independent stretch variables each have one feasible interval.
        // Its minimum solves nondecreasing delays. A decreasing delay
        // needs an objective unless its stretch is fixed by the bounds.
        bool collect(Statement[] statements, bool openScope = true) {
            if (openScope) scopes.length += 1;
            scope(exit) if (openScope) scopes.length -= 1;
            bool dependent;
            foreach (stmt; statements) {
                budget.spend(1);
                if (stmt.op == Op.block) {
                    dependent |= collect(stmt.body);
                    continue;
                }
                if (stmt.op == Op.for_) {
                    eachTimingIteration(stmt, budget, () { dependent |= collect(stmt.body, false); });
                    continue;
                }
                if ([Op.if_, Op.while_, Op.switch_].canFind(stmt.op)) {
                    dependent |= collect(timingBranch(stmt, budget));
                    continue;
                }
                if (stmt.op == Op.declare) {
                    if (stmt.name in scopes[$-1]) throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
                    Binding binding;
                    if (freeStretch(stmt)) {
                        binding = new Binding;
                        binding.type = Type.stretch;
                        variables[binding] = plan.variables.length;
                        auto occurrence = plan.values.get(stmt, []).length;
                        plan.variables ~= StretchVariable(stmt, occurrence);
                        plan.values[stmt] ~= cast(Number*)null;
                    } else if (localTimingValue(stmt)) {
                        binding = new Binding;
                        binding.type = stmt.type;
                        checkExpr(stmt.value);
                        auto term = affine(stmt.value);
                        if (!term.coefficients.length && term.unit)
                            binding.value = duration(term.offset, term.unit);
                        plan.knownTimings[stmt] ~= binding.value;
                        derived[binding] = term;
                    } else binding = timingConstant(stmt);
                    scopes[$-1][stmt.name] = binding;
                    continue;
                }
                if (![Op.delay, Op.gate, Op.measure, Op.reset, Op.box, Op.barrier, Op.nop, Op.alias_, Op.pragma_].canFind(stmt.op))
                    throw new AnalysisUnavailable();
                StretchTerm term;
                if (stmt.size !is null) {
                    checkExpr(stmt.size);
                    term = affine(stmt.size);
                    plan.durations[stmt] ~= term;
                }
                bool variableDuration = term.coefficients.length != 0;
                if (stmt.op == Op.box) {
                    auto boxDependent = collect(stmt.body) | variableDuration;
                    plan.dependentBoxes[stmt] ~= boxDependent;
                    plan.optimize |= boxDependent;
                    dependent |= boxDependent;
                }
                if (!term.coefficients.length) continue;
                dependent = true;
                if (term.coefficients.length > 1) {
                    plan.optimize = true;
                    continue;
                }
                foreach (variable, coefficient; term.coefficients) {
                    auto limit = -term.offset / coefficient;
                    if (coefficient > Rational(0))
                        tighten(lower, variable, duration(max(Rational(0), limit), term.unit), true);
                    else tighten(upper, variable, duration(limit, term.unit), false);
                }
            }
            return dependent;
        }
        collect(body);
        foreach (variable, item; plan.variables) {
            auto minimum = lower.get(variable, null);
            auto maximum = upper.get(variable, null);
            if (maximum !is null) {
                if (minimum is null || !minimum.timing) minimum = duration(Rational(0), maximum.timing);
                if (!maximum.timing) maximum = duration(maximum.value, minimum.timing);
                harmonizeDurations(minimum, maximum);
                if (minimum.timing != maximum.timing) throw new AnalysisUnavailable();
                if (minimum.value > maximum.value)
                    throw new Diagnostic(item.declaration.span, "stretch constraints have no nonnegative schedule");
                plan.optimize |= minimum.value < maximum.value;
            }
            plan.values[item.declaration][item.occurrence] = minimum !is null && minimum.timing ?
                minimum : duration(Rational(0), TimingUnit.ns);
        }
        return plan;
    }

    TimedBlock optimizeStretchSchedule(StretchPlan plan, TimedEvent[] events, ProofBudget budget,
                                       Number*[][Statement]* chosen) {
        bool samples, nanoseconds;
        void collectUnits(TimedEvent[] timeline) {
            foreach (ref event; timeline) {
                budget.spend(1);
                if (!event.amount.offset.isZero()) {
                    samples |= event.amount.unit == TimingUnit.dt;
                    nanoseconds |= event.amount.unit == TimingUnit.ns;
                }
                if (event.contents.length) collectUnits(event.contents);
            }
        }
        collectUnits(events);
        auto sample = samples && nanoseconds ? sampleDurationNs() : null;
        if (samples && nanoseconds && sample is null) throw new AnalysisUnavailable();
        auto unit = samples && !nanoseconds ? TimingUnit.dt : TimingUnit.ns;

        Constraint[] rows;
        enum initial = size_t.max;
        auto column = plan.variables.length;

        void constrainEnd(size_t end, size_t before, StretchTerm term) {
            budget.spend(1 + term.coefficients.length);
            auto coefficients = term.coefficients.dup;
            if (before != initial) coefficients[before] = Rational(1);
            coefficients[end] = Rational(-1);
            rows ~= Constraint(coefficients, -term.offset);
        }

        void constrainMinimum(StretchTerm term, size_t required = initial) {
            if (!term.coefficients.length && required == initial) return;
            budget.spend(1 + term.coefficients.length);
            auto coefficients = term.coefficients.dup;
            foreach (ref coefficient; coefficients) coefficient = -coefficient;
            if (required != initial) coefficients[required] = Rational(1);
            rows ~= Constraint(coefficients, term.offset);
        }

        size_t constrainSchedule(TimedEvent[] timeline, StretchTerm* limit = null) {
            auto floor = initial;
            size_t[size_t] clocks;
            size_t[] unwired;
            foreach (ref event; timeline) {
                auto term = event.amount;
                if (sample !is null && term.unit == TimingUnit.dt) term.offset = term.offset * *sample;
                constrainMinimum(term);
                // The nested schedule has its own origin but shares the stretch variables.
                if (event.useContentsDuration && event.contents.length)
                    term = StretchTerm(Rational(0), [constrainSchedule(event.contents): Rational(1)]);
                else if (event.contents.length)
                    constrainSchedule(event.contents, &term);
                auto end = column++;
                bool[size_t] before;
                if (floor != initial) before[floor] = true;
                if (event.global) {
                    budget.spend(clocks.length + unwired.length);
                    foreach (previous; clocks) before[previous] = true;
                    foreach (previous; unwired) before[previous] = true;
                    unwired = null;
                    clocks = null;
                    floor = end;
                } else {
                    budget.spend(event.wires.length);
                    if (!event.wires.length) unwired ~= end;
                    foreach (wire, _; event.wires) {
                        if (auto previous = wire in clocks) before[*previous] = true;
                        clocks[wire] = end;
                    }
                }
                if (!before.length) constrainEnd(end, initial, term);
                else foreach (previous; before.keys.sort()) constrainEnd(end, previous, term);
            }
            auto total = limit is null ? column++ : initial;
            auto zero = StretchTerm(Rational(0));
            void finishBy(size_t finish) {
                if (limit is null) constrainEnd(total, finish, zero);
                else constrainMinimum(*limit, finish);
            }
            if (floor != initial) finishBy(floor);
            bool[size_t] finishes;
            budget.spend(clocks.length);
            foreach (finish; clocks) finishes[finish] = true;
            foreach (finish; finishes.keys.sort()) finishBy(finish);
            foreach (finish; unwired) finishBy(finish);
            return total;
        }

        auto total = constrainSchedule(events);
        Rational length;
        auto selected = chosen is null ? null : new Rational[](plan.variables.length);
        if (!minimize(rows, column, total, budget, length, selected))
            throw new Diagnostic(plan.variables[0].declaration.span, "stretch constraints have no nonnegative schedule");
        if (chosen !is null) {
            foreach (i, item; plan.variables) plan.values[item.declaration][item.occurrence] = duration(selected[i], unit);
            *chosen = plan.values;
        }
        TimedBlock result = TimedBlock(length, unit);
        foreach (ref event; events) {
            if (event.global) {
                result.global = true;
                result.wires = null;
                break;
            }
            budget.spend(event.wires.length);
            foreach (wire, _; event.wires) result.wires[wire] = true;
        }
        return result;
    }

    TimedBlock timedBlock(Statement[] statements, ProofBudget budget, bool useCalibrations = true,
                          bool solveStretches = false, Number*[][Statement]* chosen = null) {
        auto outerBudget = activeTimingBudget;
        activeTimingBudget = budget;
        scope(exit) activeTimingBudget = outerBudget;
        StretchPlan stretches;
        if (solveStretches) {
            try { stretches = planLocalStretches(statements, budget); }
            catch (AnalysisUnavailable) {} // A statically dead arm may contain unused stretches.
        }
        TimedEvent[] events;
        size_t[Statement] declarationOccurrences, durationOccurrences, boxOccurrences;
        auto floor = Rational(0), peak = floor;
        TimingUnit unit;
        bool global_ = false;
        Rational[size_t] clocks;
        enum physicalTag = cast(size_t)1 << (size_t.sizeof * 8 - 1);

        void eachAddress(Reference operand, scope void delegate(size_t) use) {
            if (operand.name.isPhysical) {
                auto raw = integerLiteral(operand.name[1 .. $], operand.span);
                if (raw >= int.max) throw new Diagnostic(operand.span, "physical qubit address is out of range");
                budget.spend(1);
                use(physicalTag | cast(size_t)raw.toLong());
                return;
            }
            auto binding = requireBinding(operand);
            if (binding.type != Type.qubit) throw new Diagnostic(operand.span, "timing operand must be a qubit");
            if (operand.index is null) {
                budget.spend(binding.size);
                foreach (offset; 0 .. binding.size) use(boundWire(binding, offset).id);
            } else {
                checkExpr(operand.index);
                if (slice(operand.index)) {
                    if (binding.size > budget.remaining) throw new AnalysisUnavailable();
                    auto offsets = selectionOffsets(operand.index, binding.size, null);
                    budget.spend(offsets.length);
                    foreach (offset; offsets) use(boundWire(binding, offset).id);
                } else {
                    budget.spend(1);
                    use(boundWire(binding, index(operand, binding)).id);
                }
            }
        }

        void footprint(Statement stmt, ref bool[size_t] set, ref bool global) {
            budget.spend(1);
            if ([Op.alias_, Op.declare, Op.expression_, Op.for_, Op.while_, Op.if_, Op.switch_, Op.cal].canFind(stmt.op))
                throw new AnalysisUnavailable();
            if ((stmt.op == Op.barrier || stmt.op == Op.delay) && !stmt.wires.length) global = true;
            foreach (operand; stmt.wires) eachAddress(operand, (wire) { set[wire] = true; });
            foreach (child; stmt.body) footprint(child, set, global);
            foreach (child; stmt.alternative) footprint(child, set, global);
            foreach (arm; stmt.cases) foreach (child; arm.body) footprint(child, set, global);
        }

        void eachGateLane(Statement stmt, scope void delegate(size_t[]) use) {
            size_t copies = 1;
            auto positions = new size_t[][stmt.wires.length];
            foreach (i, operand; stmt.wires) {
                eachAddress(operand, (wire) { positions[i] ~= wire; });
                auto width = positions[i].length;
                if (!width || width > 1 && copies > 1 && width != copies)
                    throw new Diagnostic(operand.span, "broadcast gate operands need matching widths");
                copies = max(copies, width);
            }
            auto lane = new size_t[positions.length];
            foreach (i; 0 .. copies) {
                budget.spend(positions.length);
                foreach (j, addresses; positions) {
                    auto wire = addresses.length == 1 ? addresses[0] : addresses[i];
                    if (lane[0 .. j].canFind(wire)) throw new Diagnostic(stmt.span, "overlapping gate operands");
                    lane[j] = wire;
                }
                use(lane);
            }
        }

        void place(Rational amount, TimingUnit localUnit, bool[size_t] wires, bool global = false,
                   StretchTerm* symbolic = null) {
            budget.spend(wires.length);
            if (stretches.optimize) {
                auto term = symbolic is null ? StretchTerm(amount, null, localUnit) : *symbolic;
                if (!term.coefficients.length && term.offset < Rational(0))
                    throw new AnalysisUnavailable();
                events ~= TimedEvent(term, wires, global);
                return;
            }
            if (!amount.isZero()) {
                if (unit && localUnit != unit) {
                    auto sample = sampleDurationNs();
                    if (sample is null) throw new AnalysisUnavailable();
                    if (unit == TimingUnit.dt) {
                        budget.spend(clocks.length);
                        floor = floor * *sample;
                        peak = peak * *sample;
                        foreach (ref time; clocks) time = time * *sample;
                    } else amount = amount * *sample;
                    localUnit = TimingUnit.ns;
                }
                unit = localUnit;
            }
            if (global) {
                global_ = true;
                floor = peak + amount;
                peak = floor;
            } else {
                auto start = floor;
                foreach (wire, _; wires) start = max(start, clocks.get(wire, floor));
                auto finish = start + amount;
                foreach (wire, _; wires) clocks[wire] = finish;
                peak = max(peak, finish);
            }
        }

        void calibratedSchedule(Statement stmt) {
            if (stmt.modifiers.length) throw new AnalysisUnavailable();
            auto call = stmt.quantumCall;
            auto name = call !is null ? call.text : stmt.op == Op.measure ? "measure" :
                stmt.op == Op.reset ? "reset" : canonicalName(stmt.name);
            auto expressions = call !is null ? call.arguments : stmt.arguments;
            if (!stmt.modifier.length) {
                auto calibrationName = stmt.op == Op.gate ? stmt.name : name;
                if (calibrationName in calibrated) {
                    foreach (expr; expressions) checkExpr(expr);
                    auto matches = matchingCalibrations(calibrationName, expressions, stmt.wires,
                                                        stmt.op == Op.measure || call !is null, true);
                    if (matches.length) {
                        if (!hasPulseModel() || matches.length != 1) throw new AnalysisUnavailable();
                        auto calibration = matches[0];
                        eachGateLane(stmt, (lane) {
                            size_t[] ids;
                            bool[size_t] touched;
                            foreach (wire; lane) {
                                ids ~= wire & ~physicalTag;
                                touched[wire] = true;
                            }
                            auto value = pulseDuration(calibrationName, calibration, expressions, ids, stmt.span);
                            place(value.value, value.timing, touched);
                        });
                        return;
                    }
                }
            }
            auto layout = options.hardware.layout;
            if (layout is null || call !is null) throw new AnalysisUnavailable();
            if (stmt.op != Op.gate) {
                eachAddress(stmt.wires[0], (wire) {
                    auto id = wire & ~physicalTag;
                    if (id >= layout.width) throw new AnalysisUnavailable();
                    auto nanos = layout.durationNs(name, [id]);
                    if (nanos < 0) throw new AnalysisUnavailable();
                    place(Rational(nanos), TimingUnit.ns, [wire: true]);
                });
                return;
            }
            Signature spec;
            if (!signature(name, spec) || stmt.wires.length != spec.wires + (stmt.modifier.length ? 1 : 0) ||
                stmt.arguments.length != spec.arguments) throw new AnalysisUnavailable();
            foreach (argument; expressions) checkExpr(argument);
            GateArguments arguments;
            bool haveArguments;
            eachGateLane(stmt, (lane) {
                const tag = lane.length ? lane[0] & physicalTag : 0;
                size_t[] operands;
                Wire[] wires;
                bool[size_t] touched;
                foreach (wire; lane) {
                    auto id = wire & ~physicalTag;
                    if ((wire & physicalTag) != tag || id >= layout.width) throw new AnalysisUnavailable();
                    operands ~= id;
                    wires ~= layout.wire(id);
                    touched[wire] = true;
                }
                auto direct = stmt.modifier.length ? -1 : layout.durationNs(name, operands);
                if (direct >= 0) {
                    place(Rational(direct), TimingUnit.ns, touched);
                    return;
                }
                if (!haveArguments) {
                    arguments = gateArguments(stmt);
                    haveArguments = true;
                }
                auto gates = options.hardware.lower(name, stmt.modifier, arguments.angles, wires, stmt.span);
                budget.spend(gates.length);
                foreach (gate; gates) {
                    if (gate.name == "gphase") continue;
                    size_t[] ids;
                    bool[size_t] active;
                    foreach (wire; gate.wires) {
                        ids ~= wire.id;
                        active[tag | wire.id] = true;
                    }
                    auto nanos = layout.durationNs(gate.name, ids);
                    if (nanos < 0) throw new AnalysisUnavailable();
                    place(Rational(nanos), TimingUnit.ns, active);
                }
            });
        }

        void schedule(Statement[] body, bool openScope = true) {
            if (openScope) scopes.length += 1;
            scope(exit) if (openScope) scopes.length -= 1;
            foreach (stmt; body) {
                budget.spend(1);
                if (stmt.quantumCall !is null) {
                    if (!useCalibrations) throw new AnalysisUnavailable();
                    calibratedSchedule(stmt);
                    continue;
                }
                if (stmt.op == Op.declare || stmt.op == Op.alias_) {
                    if (stmt.name in scopes[$-1]) throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
                    Binding binding;
                    if (stmt.op == Op.declare) {
                        auto values = stretches.values.get(stmt, []);
                        if (values.length || stretches.optimize && localTimingValue(stmt)) {
                            size_t occurrence = declarationOccurrences[stmt]++;
                            if (stretches.optimize) values = stretches.knownTimings.get(stmt, []);
                            binding = new Binding;
                            binding.type = stmt.type;
                            if (occurrence < values.length) binding.value = values[occurrence];
                            else if (!stretches.optimize) throw new AnalysisUnavailable();
                            binding.immutableValue = true;
                        } else binding = timingConstant(stmt);
                    } else {
                        binding = new Binding;
                        binding.type = Type.qubit;
                        binding.array = stmt.wires.length > 1;
                        bool[size_t] used;
                        foreach (operand; stmt.wires) {
                            if (operand.name.isPhysical) throw new Diagnostic(operand.span, "a physical qubit cannot be aliased");
                            auto source = requireBinding(operand);
                            if (source.type != Type.qubit) throw new AnalysisUnavailable();
                            binding.array |= operand.index is null ? source.array : slice(operand.index);
                            eachAddress(operand, (wire) {
                                if (wire in used) throw new Diagnostic(operand.span, "overlapping quantum alias parts");
                                used[wire] = true;
                                binding.wireView ~= Wire(wire, "");
                            });
                        }
                        binding.size = binding.wireView.length;
                    }
                    scopes[$-1][stmt.name] = binding;
                    continue;
                }
                if (stmt.op == Op.block) {
                    schedule(stmt.body);
                    continue;
                }
                if (stmt.op == Op.for_) {
                    eachTimingIteration(stmt, budget, () => schedule(stmt.body, false));
                    continue;
                }
                if ([Op.if_, Op.while_, Op.switch_].canFind(stmt.op)) {
                    schedule(timingBranch(stmt, budget));
                    continue;
                }
                if (stmt.op == Op.nop) {
                    foreach (operand; stmt.wires)
                        eachAddress(operand, (wire) => place(Rational(0), TimingUnit.init, [wire: true]));
                    continue;
                }
                if (stmt.op == Op.pragma_) continue;
                if (stmt.op != Op.barrier && ![Op.delay, Op.gate, Op.box, Op.measure, Op.reset].canFind(stmt.op))
                    throw new AnalysisUnavailable();
                auto amount = Rational(0);
                TimingUnit localUnit;
                bool global;
                bool[size_t] wires;
                StretchTerm* symbolic;
                if (stretches.optimize) {
                    auto terms = stretches.durations.get(stmt, []);
                    if (terms.length) {
                        size_t occurrence = durationOccurrences[stmt]++;
                        if (occurrence >= terms.length) throw new AnalysisUnavailable();
                        symbolic = &terms[occurrence];
                    }
                }
                auto boxes = stretches.dependentBoxes.get(stmt, []);
                if (stretches.optimize && boxes.length && boxes[boxOccurrences[stmt]++]) {
                    auto outer = events;
                    events = null;
                    schedule(stmt.body);
                    auto contents = events;
                    events = outer;
                    foreach (ref event; contents) {
                        global |= event.global;
                        budget.spend(event.wires.length);
                        foreach (wire, _; event.wires) wires[wire] = true;
                    }
                    auto term = symbolic is null ? StretchTerm(Rational(0)) : *symbolic;
                    if (!term.coefficients.length && term.offset < Rational(0))
                        throw new Diagnostic(stmt.size.span, "timing constraint requires a nonnegative duration");
                    events ~= TimedEvent(term, wires, global, contents, stmt.size is null);
                    continue;
                }
                if (stmt.op == Op.box && stmt.size is null) {
                    auto inner = timedBlock(stmt.body, budget, useCalibrations, solveStretches);
                    amount = inner.duration;
                    localUnit = inner.unit;
                    global = inner.global;
                    wires = inner.wires;
                } else {
                    if (stmt.op != Op.barrier) {
                        if (stmt.size is null) {
                            if (stmt.op == Op.gate && stmt.name == "gphase" && !stmt.wires.length) {
                                foreach (argument; stmt.arguments) checkExpr(argument);
                                continue;
                            }
                            if (!useCalibrations) throw new AnalysisUnavailable();
                            calibratedSchedule(stmt);
                            continue;
                        }
                        if (symbolic is null) {
                            auto knownTime = checkTiming(stmt.size);
                            if (knownTime is null) throw new AnalysisUnavailable();
                            amount = knownTime.value;
                            localUnit = knownTime.timing;
                        } else if (!symbolic.coefficients.length && symbolic.offset < Rational(0))
                            throw new Diagnostic(stmt.size.span, "timing constraint requires a nonnegative duration");
                        if (stmt.op == Op.gate) {
                            eachGateLane(stmt, (lane) {
                                bool[size_t] selected;
                                foreach (wire; lane) selected[wire] = true;
                                place(amount, localUnit, selected, false, symbolic);
                            });
                            continue;
                        }
                    }
                    footprint(stmt, wires, global);
                }
                place(amount, localUnit, wires, global, symbolic);
            }
        }

        schedule(statements);
        if (stretches.optimize) return optimizeStretchSchedule(stretches, events, budget, chosen);
        if (chosen !is null) *chosen = stretches.values;
        TimedBlock result = TimedBlock(peak, unit ? unit : TimingUnit.ns, global_);
        if (!global_) {
            budget.spend(clocks.length);
            foreach (wire, _; clocks) result.wires[wire] = true;
        }
        return result;
    }

    static bool integerType(Type type) { return type == Type.int_ || type == Type.uint_; }
    static bool bitAddressable(Type type) { return integerType(type) || type == Type.angle || type == Type.bit; }

    bool integerExpression(Expr value) {
        switch (value.kind) {
            case ExprKind.integer: return true;
            case ExprKind.name:
                auto binding = reads.get(value, null);
                return binding !is null && integerType(binding.type);
            case ExprKind.cast_: return integerType(value.castType);
            case ExprKind.unary: return value.text != "!" && integerExpression(value.left);
            case ExprKind.binary:
                return ["+", "-", "*", "/", "%", "**", "&", "|", "^", "<<", ">>"].canFind(value.text) &&
                    integerExpression(value.left) && integerExpression(value.right);
            case ExprKind.call:
                if (auto foreign = value.text in externs) return foreign.result !is null && integerType(foreign.result.type);
                return value.text == "popcount" || value.text == "sizeof";
            default: return false;
        }
    }

    Statement[] selectArm(Statement stmt, BigInt key) {
        auto arm = switchLabels[stmt].get(key, stmt.cases.length);
        return arm == stmt.cases.length ? stmt.alternative : stmt.cases[arm].body;
    }

    private enum valueProofLimit = 8;

    static bool trackValue(Binding binding) {
        if (binding.immutableValue || binding.dimensions.length || binding.bitView.length || binding.runtimeAliasParts.length)
            return false;
        return integerType(binding.type) || binding.type == Type.bit || binding.type == Type.bool_ ||
            binding.type == Type.float_ || binding.type == Type.angle;
    }

    void setInferred(Binding binding, Number*[] values) {
        if (binding.inferred is values) return;
        if (branchValues.length && binding !in branchValues[$-1])
            branchValues[$-1][binding] = binding.inferred;
        binding.inferred = values;
    }

    void forgetValues(Binding binding) {
        if (binding is null) return;
        setInferred(binding, null);
        foreach (address; binding.bitView) setInferred(address.register_, null);
    }

    static BigInt gateValue(Binding binding, Number* value) {
        if (floatingGateValue(binding)) {
            // Order IEEE encodings, keeping the two signed zeros distinct.
            union DoubleBits {
                double number;
                ulong bits;
            }
            DoubleBits key;
            key.number = asDouble(value);
            if (isNaN(key.number)) return BigInt(1) << 64;
            enum sign = 1UL << 63;
            return BigInt(key.bits & sign ? ~key.bits : key.bits | sign);
        }
        return binding.type == Type.angle ? angleBits(value) : value.value.numerator;
    }

    static bool floatingGateValue(Binding binding) {
        return binding.type == Type.float_ || binding.type == Type.angle && !binding.valueWidth;
    }

    static bool sameClassicalValue(Number* a, Number* b) {
        if (!a.finite || !b.finite) {
            auto first = asDouble(a), second = asDouble(b);
            return first == second || isNaN(first) && isNaN(second);
        }
        if ((a.floatWidth || b.floatWidth) && a.zero && b.zero && signbit(asDouble(a)) != signbit(asDouble(b)))
            return false;
        return a.inPi == b.inPi && a.value == b.value;
    }

    string gateLiteral(Binding binding, Number* number, BigInt ordered) {
        if (!floatingGateValue(binding)) return format!"%s"(ordered);
        if (number.inPi) return unshadowedPhase(number.value.piText());
        if (!number.finite) return asDouble(number) < 0 ? "(-1.0/0.0)" : "(1.0/0.0)";
        return format!"%.17g"(asDouble(number));
    }

    string gateCutoff(Binding binding, string selector, Number* number, BigInt ordered) {
        if (floatingGateValue(binding) && number.zero && signbit(asDouble(number)))
            return format!"%s < 0.0 || (%s == 0.0 && 1.0/%s < 0.0)"(selector, selector, selector);
        return format!"%s <= %s"(selector, gateLiteral(binding, number, ordered));
    }

    string unshadowedPhase(string phase) {
        return lookup("pi") is null ? phase : phase.replace("pi", piLiteral);
    }

    static Number*[] joinValues(Number*[] left, Number*[] right) {
        if (!left.length || !right.length) return null;
        if (left is right) return left;
        auto joined = left;
        foreach (value; right) {
            if (joined.canFind!(item => sameClassicalValue(item, value))) continue;
            if (joined.length == valueProofLimit) return null;
            joined ~= value;
        }
        return joined;
    }

    static ValueDomains joinDomains(ValueDomains left, ValueDomains right) {
        foreach (binding, ref values; left) values = joinValues(values, right.get(binding, binding.inferred));
        foreach (binding, values; right)
            if (binding !in left) left[binding] = joinValues(binding.inferred, values);
        return left;
    }

    ValueDomains branch(Statement[] body, ref Bound[string] counts, out uint exits,
                        Expr condition = null, bool positive = true) {
        if (!inferGateValues) {
            exits = nested(body, counts);
            return null;
        }
        struct PreviousDomain {
            Binding binding;
            Domain domain;
            Number*[] inferred;
        }
        PreviousDomain[] narrowed;
        scope(exit) foreach_reverse (change; narrowed) {
            change.binding.domain = change.domain;
            change.binding.inferred = change.inferred;
        }

        void remember(Binding binding) {
            narrowed ~= PreviousDomain(binding, binding.domain, binding.inferred);
        }

        bool scalarBitBinding(Binding binding) {
            return binding !is null && !binding.array && !binding.bitView.length &&
                   (binding.type == Type.bit || binding.type == Type.bool_);
        }

        void assume(Expr test, bool whenTrue) {
            if (test is null) return;
            if (test.kind == ExprKind.unary && test.text == "!") {
                assume(test.left, !whenTrue);
                return;
            }
            if (test.kind == ExprKind.binary && (whenTrue && test.text == "&&" || !whenTrue && test.text == "||")) {
                assume(test.left, whenTrue);
                assume(test.right, whenTrue);
                return;
            }
            if (test.kind == ExprKind.name) {
                auto bit = reads.get(test, null);
                if (scalarBitBinding(bit) && !bit.immutableValue && !bit.iterator) {
                    remember(bit);
                    bit.inferred = [new Number(Rational(whenTrue))];
                }
                return;
            }
            IntegerComparison relation;
            try { relation = integerComparison(test); }
            catch (Diagnostic) { return; }
            catch (ArithmeticLimit) { return; }
            auto binding = relation.variable;
            if (binding is null || binding.immutableValue || binding.dimensions.length) return;
            if (binding.iterator) {
                auto original = binding.domain;
                if (!original.known || !original.complete || !original.length || original.values.length) return;
                auto reduced = restrictDomain(original, relation, whenTrue);
                if (reduced.length != original.length) {
                    remember(binding);
                    binding.domain = reduced;
                }
                return;
            }
            auto prior = binding.inferred;
            if (!prior.length && scalarBitBinding(binding))
                prior = [new Number(Rational(0)), new Number(Rational(1))];
            Number*[] allowed;
            foreach (value; prior) {
                auto condition = binary(test.span, relation.relation, value, relation.limit);
                if (condition is null) return;
                if (condition.zero != whenTrue) allowed ~= value;
            }
            if (allowed.length && allowed.length < prior.length) {
                remember(binding);
                binding.inferred = allowed;
            }
        }
        assume(condition, positive);

        // Snapshot only bindings written by this arm.
        branchValues ~= cast(ValueDomains)null;
        exits = nested(body, counts);
        auto previous = branchValues[$-1];
        branchValues.length -= 1;
        ValueDomains transformed;
        foreach (binding, values; previous) {
            transformed[binding] = binding.inferred;
            binding.inferred = values;
        }
        return transformed;
    }

    Binding[] loopWrites(Statement[] body) {
        bool[Binding] written;
        void visit(Statement[] block) {
            foreach (stmt; block) {
                if ((stmt.op == Op.assign || stmt.op == Op.measure) && stmt.target.name.length) {
                    if (auto binding = lookup(stmt.target.name)) written[binding] = true;
                } else if (stmt.op == Op.alias_) {
                    foreach (wire; stmt.wires)
                        if (auto binding = lookup(wire.name)) written[binding] = true;
                }
                visit(stmt.body);
                visit(stmt.alternative);
                foreach (arm; stmt.cases) visit(arm.body);
            }
        }
        if (inferGateValues) visit(body);
        return written.keys;
    }

    void inferAssignment(Statement stmt, Binding target, Binding[] inputs) {
        if (!trackValue(target) || stmt.target.index !is null || stmt.value is null) {
            forgetValues(target);
            return;
        }
        auto compound = stmt.op == Op.assign && stmt.name != "=";
        if (compound && !inputs.canFind(target)) inputs ~= target;
        Number*[] values;
        try {
            GateDomain[] domains;
            size_t combinations = 1;
            foreach (input; inputs) {
                auto domain = gateDomain(input, stmt.span);
                if (!domain.length || domain.length > valueProofLimit / combinations) throw new AnalysisUnavailable();
                combinations *= cast(size_t)domain.length;
                domains ~= domain;
            }
            void enumerate(size_t level) {
                if (level == domains.length) {
                    auto number = known(stmt.value);
                    if (number is null) throw new AnalysisUnavailable();
                    if (compound) number = binary(stmt.span, stmt.name[0 .. $-1], target.value, number);
                    auto stored = iteratorValue(target, number, stmt.span);
                    if (stored is null) throw new AnalysisUnavailable();
                    if (!values.canFind!(value => sameClassicalValue(value, stored))) values ~= stored;
                    return;
                }
                auto domain = domains[level];
                auto previous = domain.binding.value;
                scope(exit) domain.binding.value = previous;
                foreach (i; 0 .. domain.length) {
                    domain.binding.value = gateNumber(domain, i, stmt.span);
                    enumerate(level + 1);
                }
            }
            enumerate(0);
        } catch (AnalysisUnavailable) { values = null; }
          catch (ArithmeticLimit) { values = null; }
          catch (SynthesisError) { values = null; }
          catch (Diagnostic) { values = null; }
        setInferred(target, values);
    }

    size_t[BigInt] checkedSwitchLabels(Statement stmt) {
        checkExpr(stmt.value);
        if (!integerExpression(stmt.value)) throw new Diagnostic(stmt.value.span, "switch selector must be an integer");
        size_t[BigInt] labels;
        foreach (i, arm; stmt.cases) {
            foreach (item; arm.labels) {
                checkExpr(item);
                auto label = known(item);
                if (!integerExpression(item) || label is null || label.inPi || label.fractional || !label.value.isInteger())
                    throw new Diagnostic(item.span, "case label must be a constant integer");
                auto key = label.value.numerator;
                if (key in labels) throw new Diagnostic(item.span, "duplicate switch case value");
                labels[key] = i;
            }
        }
        return labels;
    }

    uint switchBounds(Statement stmt, ref Bound[string] counts) {
        result.dynamic = true;
        auto labels = checkedSwitchLabels(stmt);
        switchLabels[stmt] = labels;
        if (!stmt.cases.length) return nested(stmt.alternative, counts);
        Bound[string] selected;
        ValueDomains inferred;
        auto selector = known(stmt.value);
        auto chosen = selector is null ? stmt.cases.length : labels.get(selector.value.numerator, stmt.cases.length);
        bool first = stmt.hasDefault;
        uint exits;
        foreach (i, arm; stmt.cases) {
            Bound[string] current;
            uint flow;
            auto values = branch(arm.body, current, flow);
            if (selector is null) {
                selected = first ? current : join(selected, current);
                inferred = first ? values : joinDomains(inferred, values);
                exits |= flow;
            } else if (i == chosen) {
                selected = current;
                inferred = values;
                exits = flow;
            }
            first = false;
        }
        Bound[string] fallback;
        uint fallbackFlow;
        auto fallbackValues = branch(stmt.alternative, fallback, fallbackFlow);
        if (selector is null) {
            selected = join(selected, fallback);
            inferred = joinDomains(inferred, fallbackValues);
            exits |= fallbackFlow;
        } else if (chosen == stmt.cases.length) {
            selected = fallback;
            inferred = fallbackValues;
            exits = fallbackFlow;
        }
        foreach (binding, values; inferred) setInferred(binding, values);
        append(counts, selected);
        return exits;
    }

    uint block(Statement[] statements, ref Bound[string] counts) {
        uint exits = Flow.normal;
        foreach (stmt; statements) {
            uint next;
            if (exits == Flow.normal) next = compileStatement(stmt, counts);
            else {
                Bound[string] optional;
                next = compileStatement(stmt, optional);
                if (exits & Flow.normal) {
                    foreach (ref bound; optional) bound.lower = 0;
                    append(counts, optional);
                }
            }
            if (next & Flow.end_) terminationPoints[stmt] = true;
            if (exits & Flow.normal) exits = (exits & ~Flow.normal) | next;
        }
        return exits;
    }

    uint compileStatement(Statement stmt, ref Bound[string] counts) {
        final switch (stmt.op) {
            case Op.pragma_: break;
            case Op.include:
                if (scopes.length != 1 || stmt.name[1 .. $-1] != "stdgates.inc" || stdgates)
                    throw new Diagnostic(stmt.span, "expected a single global stdgates.inc include");
                stdgates = true;
                includeEnd = stmt.span.end;
                break;
            case Op.grammar:
                if (scopes.length != 1 || calibrationLanguage.length)
                    throw new Diagnostic(stmt.span, "defcalgrammar requires one global declaration");
                calibrationLanguage = stmt.name;
                break;
            case Op.defcal: registerCalibration(stmt); break;
            case Op.cal:
                if (targeted || options.simulate && !hasPulseModel())
                    throw new Diagnostic(stmt.span, "executing or lowering a calibration block requires a pulse backend");
                opaquePulses = true;
                if (options.simulate) {
                    Binding[string] visible;
                    foreach (scope_; scopes) foreach (name, binding; scope_) {
                        if (binding.type == Type.qubit || binding.dimensions.length ||
                            binding.bitView.length || binding.runtimeAliasParts.length) visible.remove(name);
                        else visible[name] = binding;
                    }
                    pulseCaptures[stmt] = visible;
                }
                if (inferGateValues)
                    foreach (scope_; scopes) foreach (binding; scope_) forgetValues(binding);
                add(counts, "t-count", 0);
                counts["t-count"].unknownUpper = true;
                break;
            case Op.extern_:
                if (scopes.length != 1 || stmt.name in externs || lookup(stmt.name) !is null || recognizedGate(stmt.name))
                    throw new Diagnostic(stmt.span, "extern requires a unique global name");
                ExternalSignature foreign;
                foreach (argument; stmt.formals) {
                    foreign.parameters ~= externParameter(argument, stmt.span);
                    foreign.writesArrays |= argument.access == ArrayAccess.mutable_;
                }
                if (stmt.returnsValue) foreign.result = scalarType(stmt.type, stmt.size, stmt.span);
                externs[stmt.name] = foreign;
                break;
            case Op.expression_:
                auto expression = stmt.value;
                auto foreign = expression.kind == ExprKind.call ? expression.text in externs : null;
                if (foreign !is null && foreign.result is null) checkExternArguments(expression, *foreign);
                else checkExpr(expression);
                break;
            case Op.declare: declare(stmt, counts); break;
            case Op.alias_: aliasDeclaration(stmt); break;
            case Op.assign:
                auto target = requireBinding(stmt.target);
                destinations[stmt] = target;
                if (target.type == Type.qubit || target.immutableValue)
                    throw new Diagnostic(stmt.span, "assignment requires a mutable classical variable");
                ++target.writes;
                checkExpr(stmt.target.index);
                if (stmt.quantumCall !is null) checkCalibrationResult(stmt, counts);
                Binding[] inputs;
                checkExpr(stmt.value, inferGateValues && trackValue(target) ? &inputs : null);
                if (target.bitView.length && !slice(stmt.target.index))
                    validateBitTargets(stmt.target, target);
                if (target.dimensions.length) {
                    if (stmt.target.index !is null && !arraySlice(axes(stmt.target.index), target.dimensions.length))
                        validateArrayAddress(stmt.target, target);
                    else {
                        if (stmt.name != "=") throw new Diagnostic(stmt.span, "array assignment requires '='");
                        if (stmt.quantumCall !is null)
                            throw new Diagnostic(stmt.span, "a calibration result requires a scalar or bit target");
                        try {
                            auto shape = stmt.target.index is null ? target.dimensions :
                                arraySection(stmt.target.index, target, null, true).shape;
                            validateArrayValue(stmt.value, target, shape);
                        } catch (AnalysisUnavailable) {}
                    }
                } else if (slice(stmt.target.index)) {
                    auto width = target.type == Type.bit ? (target.array ? target.size : 0) :
                                 bitAddressable(target.type) ? target.valueWidth : 0;
                    try {
                        auto offsets = selectionOffsets(stmt.target.index, width, null);
                        if (target.bitView.length)
                            foreach (offset; offsets)
                                if (bitAddress(target, offset).register_.immutableValue)
                                    throw new Diagnostic(stmt.target.span, "cannot write a constant bit through an alias");
                    }
                    catch (AnalysisUnavailable) {}
                } else if (stmt.target.index !is null && known(stmt.target.index) !is null) {
                    if (bitAddressable(target.type) && target.valueWidth)
                        staticOffset(stmt.target.index, target.valueWidth);
                    else index(stmt.target, target);
                }
                if (inferGateValues) {
                    if (stmt.quantumCall is null) inferAssignment(stmt, target, inputs);
                    else forgetValues(target);
                }
                result.dynamic = true;
                break;
            case Op.measure:
                auto measured = checkMeasurement(stmt, stmt.target, counts);
                add(counts, "measurements", measured);
                if (stmt.target.name.length) {
                    auto target = requireBinding(stmt.target);
                    destinations[stmt] = target;
                    if (inferGateValues) forgetValues(target);
                }
                break;
            case Op.reset, Op.barrier:
                foreach (operand; stmt.wires) {
                    auto size = operandWidth(operand, Type.qubit);
                    if (stmt.op == Op.reset) add(counts, "resets", size);
                }
                if (stmt.op == Op.reset) selectPulseFallback(stmt, "reset", [], counts);
                break;
            case Op.delay, Op.nop:
                foreach (operand; stmt.wires) operandWidth(operand, Type.qubit);
                if (stmt.op == Op.delay) {
                    checkTiming(stmt.size);
                    add(counts, "delays", 1);
                    selectPulseFallback(stmt, "delay", [stmt.size], counts);
                }
                break;
            case Op.box:
                checkBoxDuration(stmt);
                return nested(stmt.body, counts);
            case Op.gate: gate(stmt, counts); break;
            case Op.if_:
                result.dynamic = true;
                checkExpr(stmt.value);
                Bound[string] yes, no;
                uint yesFlow, noFlow;
                auto yesValues = branch(stmt.body, yes, yesFlow, stmt.value);
                auto noValues = branch(stmt.alternative, no, noFlow, stmt.value, false);
                auto guard = known(stmt.value);
                auto inferred = guard is null ? joinDomains(yesValues, noValues) : (guard.zero ? noValues : yesValues);
                foreach (binding, values; inferred) setInferred(binding, values);
                append(counts, guard is null ? join(yes, no) : (guard.zero ? no : yes));
                return guard is null ? yesFlow | noFlow : (guard.zero ? noFlow : yesFlow);
            case Op.switch_: return switchBounds(stmt, counts);
            case Op.block:
                return nested(stmt.body, counts);
            case Op.for_, Op.while_:
                return loop(stmt, counts);
            case Op.gateDef:
                declarePoweredGate(stmt);
                break;
            case Op.subroutine, Op.return_:
                throw new Diagnostic(stmt.span, "unresolved user-defined operation");
            case Op.break_, Op.continue_:
                if (!loopDepth) throw new Diagnostic(stmt.span, "loop control requires an enclosing loop");
                return stmt.op == Op.break_ ? Flow.break_ : Flow.continue_;
            case Op.end_:
                canTerminate = result.dynamic = true;
                return Flow.end_;
        }
        return Flow.normal;
    }

    uint nested(Statement[] body, ref Bound[string] counts) {
        scopes.length += 1;
        scope(exit) scopes.length -= 1;
        return block(body, counts);
    }

    Domain domain(Statement stmt, Shot shot = null, size_t materialize = 0) {
        if (stmt.collection !is null)
            return collectionDomain(stmt, shot, materialize ? materialize : max(options.maxLoopVariants, 64));
        BigInt get(Expr expr) {
            auto number = known(expr, shot);
            if (number is null || number.inPi || number.fractional || !number.value.isInteger())
                throw new AnalysisUnavailable();
            return number.value.numerator;
        }

        Domain result;
        try {
            if (stmt.loopValues.length) {
                foreach (value; stmt.loopValues)
                    result.add(known(value, shot), shot !is null && shot.exact !is null ? guardBits(value, shot) : null);
                result.length = stmt.loopValues.length;
            } else {
                result.first = get(stmt.first);
                result.step = stmt.step is null ? BigInt(1) : get(stmt.step);
                auto last = get(stmt.last);
                if (result.step == 0) throw new Diagnostic(stmt.span, "loop step must be nonzero");
                auto length = (result.step < 0 && last > result.first) ||
                              (result.step > 0 && last < result.first) ? BigInt(0) :
                              (last - result.first) / result.step + 1;
                if (length > ulong.max) return Domain.init;
                result.length = cast(ulong) length.getDigit!ulong(0);
            }
            result.known = true;
        } catch (AnalysisUnavailable) {}
        return result;
    }

    Domain collectionDomain(Statement stmt, Shot shot, size_t limit) {
        auto input = stmt.collection;
        auto source = arraySource(input);
        auto timed = shot !is null && shot.exact !is null;
        Domain domain;
        domain.known = true;
        if (source !is null && source.dimensions.length) {
            ArraySection area;
            try { area = arraySection(input.right, source, shot, shot is null); }
            catch (AnalysisUnavailable) { return Domain.init; }
            if (area.shape.length != 1) throw new Diagnostic(input.span, "for requires a one-dimensional collection");
            domain.length = area.cells;
            auto producer = arrayProducer(input);
            auto data = arrayData(source, shot);
            if (producer is null && data is null || domain.length > limit) {
                domain.complete = false;
                return domain;
            }
            if (shot is null && input.right !is null) {
                try { area = arraySection(input.right, source, null); }
                catch (AnalysisUnavailable) {
                    domain.complete = false;
                    return domain;
                }
            }
            ArrayContents computed;
            if (producer !is null) {
                try { computed = castContents(producer, shot); }
                catch (AnalysisUnavailable) {
                    domain.complete = false;
                    return domain;
                }
            }
            auto keys = timed ? guardBits(input.right, shot) : null;
            foreach (i; 0 .. area.cells) {
                auto offset = area.offset(i);
                if (producer !is null)
                    domain.add(computed.elements[offset], timed ? keys ~ computed.dependencies[offset] : null);
                else domain.add(data.elements[offset], timed && !source.immutableValue ? keys ~ (source.readySlot + offset) : keys);
            }
        } else if (source !is null && source.type == Type.bit && (source.array || source.bitView.length)) {
            IndexSpan range;
            size_t[] offsets;
            try {
                auto width = bitExtent(source, shot);
                range = IndexSpan(0, 1, width);
                if (input.right !is null && input.right.kind == ExprKind.range) range = arrayRange(input.right, width, shot);
                else if (input.right !is null && input.right.kind == ExprKind.set)
                    offsets = selectionOffsets(input.right, width, shot);
                else if (input.right !is null) throw new Diagnostic(input.span, "for needs a bit register or slice");
            } catch (AnalysisUnavailable) { return Domain.init; }
            domain.length = offsets.length ? offsets.length : range.length;
            if (domain.length > limit || shot is null && !source.immutableValue) {
                domain.complete = false;
                return domain;
            }
            auto keys = timed ? guardBits(input.right, shot) : null;
            foreach (i; 0 .. cast(size_t)domain.length) {
                auto offset = offsets.length ? offsets[i] : range.at(i);
                auto address = bitAddress(source, offset, shot);
                domain.add(readBits(source, [offset], false, shot),
                           timed && !address.register_.immutableValue ? keys ~ address.key : keys);
            }
        } else {
            auto value = known(input, shot);
            if (value is null) return Domain.init;
            if (!value.bits) throw new Diagnostic(input.span, "for requires a one-dimensional collection");
            domain.length = value.integerWidth;
            if (domain.length > limit) {
                domain.complete = false;
                return domain;
            }
            auto keys = timed ? guardBits(input, shot) : null;
            foreach (i; 0 .. value.integerWidth) {
                auto bit = ((value.value.numerator >> i) & 1) == 1;
                domain.add(new Number(Rational(bit)), keys);
            }
        }
        return domain;
    }

    Binding loopIterator(Statement stmt, bool reserveSlots = true) {
        checkExpr(stmt.first);
        checkExpr(stmt.step);
        checkExpr(stmt.last);
        checkExpr(stmt.collection);
        foreach (value; stmt.loopValues) checkExpr(value);

        auto iterator = new Binding;
        iterator.name = stmt.name;
        if (reserveSlots) iterator.readySlot = readySlots++;
        iterator.type = stmt.type;
        if (stmt.size !is null) {
            checkExpr(stmt.size);
            auto width = integer(stmt.size, "loop index width must be a static integer");
            if (width <= 0 || width > 4096) throw new Diagnostic(stmt.size.span, "invalid loop index width");
            if (stmt.type == Type.bool_ || stmt.type == Type.duration)
                throw new Diagnostic(stmt.size.span, "loop variable type does not have a width");
            if (iterator.type == Type.bit) {
                iterator.array = true;
                iterator.size = cast(size_t)width;
                if (reserveSlots) readySlots += iterator.size - 1;
            } else iterator.valueWidth = cast(size_t)width;
        }
        return iterator;
    }

    uint loop(Statement stmt, ref Bound[string] counts) {
        result.dynamic = true;
        ++loopDepth;
        scopes.length += 1;
        scope(exit) {
            --loopDepth;
            scopes.length -= 1;
        }
        // A later iteration and an early exit can observe different writes.
        auto written = loopWrites(stmt.body);
        foreach (binding; written) forgetValues(binding);
        scope(exit) foreach (binding; written) forgetValues(binding);
        Bound[string] body;
        uint flow;
        bool certainEntry, finite;
        ulong visits;
        if (stmt.op == Op.while_) {
            checkExpr(stmt.value);
            auto guard = known(stmt.value);
            auto affine = induction(stmt);
            if (affine.counter !is null) {
                inductions[stmt] = affine;
                auto counter = affine.counter;
                scope(exit) {
                    counter.iterator = false;
                    counter.domain = Domain.init;
                }
                counter.iterator = true;
                counter.domain = affine.iterations;
                if (!affine.iterations.length && targeted) {
                    edits ~= Edit(stmt.span, stmt.needsBraces || stmt.annotations.length ? "{}" : "");
                    return Flow.normal;
                }
                flow = block(stmt.body, body);
                visits = affine.iterations.length;
                if (!visits) return Flow.normal;
                certainEntry = finite = true;
            } else {
                flow = block(stmt.body, body);
                if (guard !is null && guard.zero) return Flow.normal;
                certainEntry = guard !is null;
            }
        } else {
            auto iterator = loopIterator(stmt);
            localNames[stmt.name] = true;
            iterator.iterator = !writesName(stmt.body, stmt.name);
            iterator.domain = domain(stmt);
            if (iterator.domain.known && iterator.domain.length) {
                immutable auto length = iterator.domain.length;
                if (iterator.domain.values.length) {
                    foreach (value; iterator.domain.values) iteratorValue(iterator, value, stmt.span);
                } else if (iterator.domain.complete) {
                    iteratorValue(iterator, iterator.domain.at(0), stmt.span);
                    iteratorValue(iterator, iterator.domain.at(length - 1), stmt.span);
                }
            }
            // A zero-trip loop still has syntax and lexical scope. A dummy
            // iteration is unnecessary because no gate can execute.
            if (iterator.domain.known && iterator.domain.length == 0 && targeted) {
                edits ~= Edit(stmt.span, stmt.needsBraces || stmt.annotations.length ? "{}" : "");
                return Flow.normal;
            }
            scopes[$-1][stmt.name] = iterator;
            destinations[stmt] = iterator;
            if (inferGateValues && trackValue(iterator) && !iterator.iterator && iterator.domain.known &&
                iterator.domain.complete && iterator.domain.length <= valueProofLimit) {
                Number*[] values;
                foreach (i; 0 .. iterator.domain.length) values ~= iteratorValue(iterator, iterator.domain.at(i), stmt.span);
                setInferred(iterator, values);
            }
            flow = block(stmt.body, body);
            finite = iterator.domain.known;
            visits = iterator.domain.length;
            if (finite && !visits) return Flow.normal;
            certainEntry = finite;
        }
        const repeats = (flow & (Flow.normal | Flow.continue_)) != 0;
        if (!repeats) {
            finite = true;
            visits = 1;
        }
        auto exitsEarly = (flow & (Flow.break_ | Flow.end_)) != 0;
        auto first = certainEntry && (!finite || exitsEarly) ? body.dup : null;
        multiplyCounts(body, visits, !finite, !certainEntry || exitsEarly);
        foreach (key, interval; first) body[key].lower = max(body[key].lower, interval.lower);
        append(counts, body);
        uint exits = flow & Flow.end_;
        if (!certainEntry || flow & Flow.break_ || finite && repeats) exits |= Flow.normal;
        return exits;
    }

    static bool writesName(Statement[] statements, string name) {
        foreach (stmt; statements) {
            if ((stmt.op == Op.assign || stmt.op == Op.measure) && stmt.target.name == name) return true;
            if ((stmt.op == Op.declare || stmt.op == Op.alias_ || stmt.op == Op.for_) && stmt.name == name) return true;
            if (stmt.op == Op.alias_) foreach (wire; stmt.wires) if (wire.name == name) return true;
            if (writesName(stmt.body, name) || writesName(stmt.alternative, name)) return true;
            foreach (arm; stmt.cases) if (writesName(arm.body, name)) return true;
        }
        return false;
    }

    static bool exactInteger(Number* number) {
        return number !is null && !number.inPi && !number.timing && !number.fractional && number.value.isInteger();
    }

    IntegerComparison integerComparison(Expr guard) {
        if (guard.kind != ExprKind.binary) return IntegerComparison.init;
        auto relation = guard.text;
        if (!["==", "!=", "<", "<=", ">", ">="].canFind(relation)) return IntegerComparison.init;
        auto variable = guard.left;
        auto limit = known(guard.right);
        if (limit is null) {
            variable = guard.right;
            limit = known(guard.left);
            switch (relation) {
                case "<": relation = ">"; break;
                case ">": relation = "<"; break;
                case "<=": relation = ">="; break;
                case ">=": relation = "<="; break;
                default: break;
            }
        }
        if (variable.kind != ExprKind.name || !exactInteger(limit)) return IntegerComparison.init;
        auto counter = reads.get(variable, null);
        return counter !is null && (integerType(counter.type) ||
               !counter.array && (counter.type == Type.bit || counter.type == Type.bool_)) ?
            IntegerComparison(counter, limit, relation) : IntegerComparison.init;
    }

    static Domain restrictDomain(Domain original, IntegerComparison comparison, bool positive) {
        auto last = original.first + original.step * (original.length - 1);
        auto base = min(original.first, last);
        auto lower = base, upper = max(original.first, last);
        auto bound = comparison.limit.value.numerator;
        if (comparison.limit.unsignedInt && lower < 0 || comparison.variable.type == Type.uint_ && bound < 0)
            return original;
        switch (comparison.relation) {
            case "<":
                if (positive) upper = min(upper, bound - 1);
                else lower = max(lower, bound);
                break;
            case "<=":
                if (positive) upper = min(upper, bound);
                else lower = max(lower, bound + 1);
                break;
            case ">":
                if (positive) lower = max(lower, bound + 1);
                else upper = min(upper, bound);
                break;
            case ">=":
                if (positive) lower = max(lower, bound);
                else upper = min(upper, bound - 1);
                break;
            case "==", "!=":
                if ((comparison.relation == "==") == positive) {
                    lower = max(lower, bound);
                    upper = min(upper, bound);
                } else if (bound == lower) ++lower;
                else if (bound == upper) --upper;
                break;
            default: assert(0);
        }
        if (upper < lower) {
            original.length = 0;
            return original;
        }
        auto stride = original.step > 0 ? original.step : -original.step;
        auto from = (lower - base + stride - 1) / stride;
        auto until = (upper - base) / stride;
        if (until < from) original.length = 0;
        else {
            auto count = until - from + 1;
            original.length = count.getDigit!ulong(0);
            original.first = base + stride * (original.step > 0 ? from : until);
        }
        return original;
    }

    Induction induction(Statement stmt) {
        if (!stmt.body.length || mayExit(stmt.body)) return Induction.init;
        auto comparison = integerComparison(stmt.value);
        auto counter = comparison.variable;
        if (counter is null || counter.writes || counter.declarationLoop + 1 != loopDepth ||
            !exactInteger(counter.initializer)) return Induction.init;
        auto update = stmt.body[$-1];
        if (update.op != Op.assign || update.target.name != counter.name || update.target.index !is null ||
            writesName(stmt.body[0 .. $-1], counter.name)) return Induction.init;
        auto stepExpression = update.value;
        auto operation = update.name;
        if (operation == "=") {
            if (stepExpression.kind != ExprKind.binary) return Induction.init;
            operation = stepExpression.text ~ "=";
            auto base = stepExpression.left;
            auto step = stepExpression.right;
            if (operation == "+=" && (base.kind != ExprKind.name || base.text != counter.name)) {
                base = stepExpression.right;
                step = stepExpression.left;
            }
            if (base.kind != ExprKind.name || base.text != counter.name) return Induction.init;
            stepExpression = step;
        }
        if (operation != "+=" && operation != "-=") return Induction.init;
        auto constant = known(stepExpression);
        if (!exactInteger(constant) || constant.value.isZero()) return Induction.init;
        auto step = operation == "+=" ? constant.value.numerator : -constant.value.numerator;
        auto first = counter.initializer.value.numerator, stop = comparison.limit.value.numerator;
        BigInt count = BigInt(0);
        switch (comparison.relation) {
            case "<", "<=":
                if (comparison.relation == "<=") ++stop;
                if (first < stop) {
                    if (step < 0) return Induction.init;
                    count = (stop - first + step - 1) / step;
                }
                break;
            case ">", ">=":
                if (comparison.relation == ">=") --stop;
                if (first > stop) {
                    if (step > 0) return Induction.init;
                    count = (first - stop - step - 1) / -step;
                }
                break;
            case "!=":
                if ((stop - first) % step != 0) return Induction.init;
                count = (stop - first) / step;
                break;
            case "==":
                count = BigInt(first == stop ? 1 : 0);
                break;
            default: assert(0);
        }
        if (count < 0 || count > ulong.max) return Induction.init;
        auto signed = counter.type == Type.int_;
        auto width = counter.valueWidth ? counter.valueWidth : 64;
        if (width > 4096) return Induction.init;
        auto bound = BigInt(1) << (width - signed);
        auto minimum = signed ? -bound : BigInt(0);
        auto finalValue = first + count * step;
        if (first < minimum || first >= bound || finalValue < minimum || finalValue >= bound)
            return Induction.init;
        return Induction(counter, Domain(first, step, [], count.getDigit!ulong(0), true));
    }

    static Number* iteratorValue(Binding binding, Number* value, Span span) {
        if (value is null) return null;
        if (binding.type == Type.duration) {
            if (value.timing) return value;
        } else if (binding.type == Type.float_) {
            if (auto converted = asFloat(value, binding.valueWidth)) return converted;
        } else if (binding.type == Type.angle) {
            if (auto converted = asAngle(value, binding.valueWidth)) return converted;
        } else if (binding.type == Type.complex_) {
            if (auto converted = asComplex(value, binding.valueWidth)) return converted;
        } else {
            try { return stored(binding, value); }
            catch (AnalysisUnavailable) {}
        }
        throw new Diagnostic(span, "loop value is outside the declared type or width");
    }

    static void setIteration(Shot shot, Binding iterator, Domain domain, ulong index, Span span) {
        auto value = iteratorValue(iterator, domain.at(index), span);
        shot.values[iterator] = value;
        if (iterator.type == Type.bit)
            shot.knownBits[iterator] = value is null ? BigInt(0) : (BigInt(1) << iterator.size) - 1;
        if (shot.exact !is null) {
            auto sources = domain.dependencies.length ? domain.dependencies[cast(size_t)index] : null;
            auto targets = new size_t[iterator.size];
            foreach (i, ref target; targets) target = iterator.readySlot + i;
            shot.clock.copyBits(sources, targets, true);
        }
    }

    static bool mayExit(Statement[] body, bool includeEnd = true) {
        foreach (stmt; body) {
            if (stmt.op == Op.break_ || stmt.op == Op.continue_ || (includeEnd && stmt.op == Op.end_)) return true;
            if (mayExit(stmt.body, includeEnd) || mayExit(stmt.alternative, includeEnd)) return true;
            foreach (arm; stmt.cases) if (mayExit(arm.body, includeEnd)) return true;
        }
        return false;
    }

    void declare(Statement stmt, ref Bound[string] counts) {
        if (stmt.name in scopes[$-1] || scopes.length == 1 && stmt.name in externs ||
            ((stdgates || targeted) && recognizedGate(stmt.name)))
            throw new Diagnostic(stmt.span, "duplicate declaration of " ~ stmt.name);
        if (stmt.direction != Direction.local && (scopes.length != 1 || stmt.type == Type.qubit))
            throw new Diagnostic(stmt.span, "input and output require global classical declarations");
        if (stmt.quantumCall !is null) {
            if (stmt.constant || stmt.direction == Direction.input || stmt.dimensions.length || stmt.type == Type.qubit)
                throw new Diagnostic(stmt.span, "a calibration result requires a mutable scalar or bit target");
            checkCalibrationResult(stmt, counts);
        }
        if (stmt.direction == Direction.input) {
            declaredInputs[stmt.name] = true;
            if (auto literal = stmt.name in options.inputs) bindInput(stmt, *literal);
            else if (options.simulate) throw new Diagnostic(stmt.span, "--run requires --input " ~ stmt.name ~ "=VALUE");
        }
        auto binding = new Binding;
        binding.type = stmt.type;
        binding.name = stmt.name;
        binding.declarationLoop = loopDepth;
        binding.array = stmt.size !is null && !stmt.dimensions.length &&
                        (stmt.type == Type.qubit || stmt.type == Type.bit);
        binding.immutableValue = stmt.constant || stmt.direction == Direction.input;
        if (stmt.size !is null) {
            checkExpr(stmt.size);
            auto size = integer(stmt.size, "size must be a positive constant integer");
            if (size <= 0 || size > int.max) throw new Diagnostic(stmt.size.span, "size is out of range");
            if (binding.array) binding.size = cast(size_t) size;
            else binding.valueWidth = cast(size_t) size;
            if (stmt.type == Type.bool_) throw new Diagnostic(stmt.size.span, "bool does not have a width");
        }
        if (stmt.dimensions.length) {
            declareArray(stmt, binding, counts);
            return;
        }
        if (stmt.type == Type.qubit) {
            if (scopes.length != 1 || stmt.constant || stmt.value !is null || stmt.wires.length)
                throw new Diagnostic(stmt.span, "qubits require uninitialized global declarations");
            if (auto expected = stmt.name in options.boundaries.extents)
                if (*expected != binding.size) throw new Diagnostic(stmt.span, "inconsistent logical register size");
            binding.first = result.width;
            result.width += binding.size;
            lastQubitDeclaration = stmt.span.end;
            if (options.hardware.layout !is null) {
                auto original = stmt.span;
                if (stmt.annotations.length) original.begin = stmt.annotations[0].begin;
                edits ~= Edit(original, "");
            }
        } else {
            binding.readySlot = readySlots;
            readySlots += binding.type == Type.bit ? binding.size : 1;
            if (stmt.type == Type.bit && !binding.immutableValue) {
                binding.first = result.clbits;
                result.clbits += binding.size;
                if (options.simulate && result.clbits > 4096) throw new Diagnostic(stmt.span, "simulation classical width exceeds 4096 bits");
                binding.exportIndex = bitRegisters.length;
                bitRegisters ~= binding;
            }
            if (stmt.direction == Direction.output) outputRegisters ~= binding;
            Binding[] inputs;
            auto track = inferGateValues && trackValue(binding);
            checkExpr(stmt.value, track ? &inputs : null);
            if (track && stmt.value !is null) inferAssignment(stmt, binding, inputs);
            if (!stmt.constant && integerType(stmt.type)) binding.initializer = known(stmt.value);
            if (stmt.constant) {
                if (stmt.value is null) throw new Diagnostic(stmt.span, "const declaration requires an initializer");
                binding.value = known(stmt.value);
                if (stmt.type == Type.float_ && (!binding.valueWidth || binding.valueWidth == 32 || binding.valueWidth == 64)) {
                    auto value = numericValue(stmt.value);
                    binding.numeric = binding.valueWidth == 32 ? cast(float) value : value;
                }
                // A numeric constant that cannot be represented here can still
                // be carried through the preserved classical source.
                if (stmt.type == Type.float_) {
                    if (binding.value !is null) binding.value = asFloat(binding.value, binding.valueWidth);
                    else if (isFinite(binding.numeric)) binding.value = floatingNumber(binding.numeric, binding.valueWidth);
                } else if (stmt.type == Type.angle) {
                    binding.value = asAngle(binding.value, binding.valueWidth);
                } else if (stmt.type == Type.complex_) {
                    binding.value = asComplex(binding.value, binding.valueWidth);
                }
                if (stmt.type == Type.int_ || stmt.type == Type.uint_) {
                    if (binding.value !is null && (binding.value.inPi || binding.value.fractional))
                        throw new Diagnostic(stmt.span, "integer constant requires an integer initializer");
                    if (binding.value !is null && stmt.type == Type.uint_ && binding.value.value.numerator < 0)
                        throw new Diagnostic(stmt.span, "unsigned constant cannot be negative");
                    if (binding.value !is null && binding.valueWidth && binding.valueWidth <= 4096) {
                        auto limit = BigInt(1) << (binding.valueWidth - (stmt.type == Type.int_));
                        auto number = binding.value.value.numerator;
                        auto minimum = stmt.type == Type.int_ ? -limit : BigInt(0);
                        if (number < minimum || number >= limit)
                            throw new Diagnostic(stmt.span, "constant is outside its declared integer width");
                    }
                } else if (binding.value !is null && stmt.type == Type.bool_) {
                    binding.value = new Number(Rational(!binding.value.zero));
                } else if (binding.value !is null && stmt.type == Type.bit) {
                    auto value = binding.value;
                    if (value.inPi || value.fractional || !value.value.isInteger() || binding.size > 4096 ||
                        value.value.numerator < 0 || value.value.numerator >= (BigInt(1) << binding.size) ||
                        (binding.array && (!value.bits || value.integerWidth != binding.size)))
                        throw new Diagnostic(stmt.span, "unsupported const bit initializer");
                    binding.value = new Number(value.value, false, false, true, binding.size, double.nan, binding.array);
                }
            }
            if (stmt.direction == Direction.input && stmt.constant &&
                binding.value is null && !isFinite(binding.numeric))
                throw new Diagnostic(stmt.span, "--input value is incompatible with " ~ stmt.name);
        }
        scopes[$-1][stmt.name] = binding;
        if (scopes.length > 1) localNames[stmt.name] = true;
        destinations[stmt] = binding;
        if (stmt.wires.length && stmt.quantumCall is null) {
            auto measured = checkMeasurement(stmt, Reference(stmt.span, stmt.name), counts);
            add(counts, "measurements", measured);
        }
    }

    void bindInput(Statement stmt, string literal) {
        auto source = parse("const int qv_input_value = " ~ literal ~ ";");
        if (source.statements.length != 1 || source.statements[0].value is null)
            throw new Diagnostic(stmt.span, "--input requires one constant expression");
        stmt.value = source.statements[0].value;
        stmt.constant = true;
        auto width = stmt.size is null ? "" : program.source[stmt.size.span.begin .. stmt.size.span.end];
        auto value = source.source[stmt.value.span.begin .. stmt.value.span.end];
        auto type = sizedTypeName(stmt.type, width);
        if (stmt.dimensions.length) {
            string[] dimensions;
            foreach (dimension; stmt.dimensions)
                dimensions ~= program.source[dimension.span.begin .. dimension.span.end];
            type = "array[" ~ type ~ ", " ~ dimensions.join(", ") ~ "]";
        }
        edits ~= Edit(stmt.span, "const " ~ type ~ " " ~ stmt.name ~ " = " ~ value ~ ";");
    }

    void validateArrayAddress(Reference target, Binding array) {
        auto subscripts = axes(target.index);
        auto rank = array.dimensions.length;
        if (subscripts.length != rank && (subscripts.length != rank + 1 ||
             !bitAddressable(array.type) || !array.valueWidth))
            throw new Diagnostic(target.span, "assignment requires an array element or a sized element bit");
        try {
            elementAddress(subscripts, array, null);
            if (subscripts.length > rank) {
                auto bit = subscripts[$-1];
                if (slice(bit)) selectionOffsets(bit, array.valueWidth, null);
                else arrayIndex(bit, array.valueWidth, null);
            }
        } catch (AnalysisUnavailable) {}
    }

    void arrayShape(Binding binding, Expr[] dimensions, Span span) {
        if (dimensions.length > 7 || binding.type == Type.qubit || binding.type == Type.stretch)
            throw new Diagnostic(span, "invalid array element type or rank");
        binding.cells = 1;
        foreach (extent; dimensions) {
            checkExpr(extent);
            auto size = integer(extent, "array dimensions must be constant integers");
            if (size < 0 || size > 1_000_000 || binding.cells * size > 1_000_000)
                throw new Diagnostic(extent.span, "array storage exceeds one million elements");
            binding.cells *= cast(size_t) size;
            binding.dimensions ~= cast(size_t) size;
        }
    }

    void declareArray(Statement stmt, Binding binding, ref Bound[string] counts) {
        if (scopes.length != 1)
            throw new Diagnostic(stmt.span, "array storage requires a global declaration");
        arrayShape(binding, stmt.dimensions, stmt.span);
        binding.readySlot = readySlots;
        readySlots += binding.cells;
        if (stmt.value !is null) {
            checkExpr(stmt.value);
            try { validateArrayValue(stmt.value, binding, binding.dimensions); }
            catch (AnalysisUnavailable) {}
            if (stmt.constant) {
                try { binding.data = copyArray(stmt.value, binding, null); }
                catch (AnalysisUnavailable) {
                    throw new Diagnostic(stmt.span, "const array requires constant initializers");
                }
            }
        } else if (stmt.constant) throw new Diagnostic(stmt.span, "const array requires an initializer");
        scopes[$-1][stmt.name] = binding;
        destinations[stmt] = binding;
        if (stmt.direction == Direction.output) outputRegisters ~= binding;
        if (stmt.wires.length) {
            auto measured = checkMeasurement(stmt, Reference(stmt.span, stmt.name), counts);
            add(counts, "measurements", measured);
        }
    }

    static void walkArray(Expr expression, size_t[] shape, scope void delegate(Expr) element) {
        if (!shape.length) {
            if (expression.kind == ExprKind.aggregate)
                throw new Diagnostic(expression.span, "array initializer nesting does not match its shape");
            element(expression);
            return;
        }
        if (expression.kind != ExprKind.aggregate || expression.arguments.length != shape[0])
            throw new Diagnostic(expression.span, "array initializer does not match its shape");
        foreach (item; expression.arguments) walkArray(item, shape[1 .. $], element);
    }

    void validateArrayValue(Expr expression, Binding target, size_t[] shape) {
        if (expression.kind == ExprKind.aggregate) walkArray(expression, shape, (item) {});
        else arrayParts(expression, target, shape, null, true);
    }

    ArrayPart[] arrayParts(Expr expression, Binding target, size_t[] shape, Shot shot, bool shapeOnly = false) {
        ArrayPart[] parts;
        size_t rows;
        void collect(Expr part) {
            if (part.kind == ExprKind.binary && part.text == "++") {
                collect(part.left);
                collect(part.right);
                return;
            }
            auto source = arraySource(part);
            if (source is null || source.type != target.type || source.valueWidth != target.valueWidth)
                throw new Diagnostic(part.span, "array value must have the same shape and element type");
            auto region = arraySection(part.right, source, shot, shapeOnly);
            if (region.shape.length != shape.length || region.shape[1 .. $] != shape[1 .. $] || region.shape[0] > shape[0] - rows)
                throw new Diagnostic(part.span, "array value must have the same shape and element type");
            rows += region.shape[0];
            parts ~= ArrayPart(part.right, source, region, arrayProducer(part));
        }
        collect(expression);
        if (rows != shape[0]) throw new Diagnostic(expression.span, "array value must have the same shape and element type");
        return parts;
    }

    Number* arrayElement(Expr expression, Binding type, Shot shot) {
        return scalarValue(known(expression, shot), type);
    }

    static Number* scalarValue(Number* value, Binding type) {
        if (type.type == Type.duration || type.type == Type.stretch) {
            if (value is null || !value.timing) throw new AnalysisUnavailable();
            return value;
        }
        if (type.type == Type.float_ || type.type == Type.angle) {
            auto converted = type.type == Type.angle ? asAngle(value, type.valueWidth) : asFloat(value, type.valueWidth);
            if (converted is null) throw new AnalysisUnavailable();
            return converted;
        }
        if (type.type == Type.complex_) {
            if (auto converted = asComplex(value, type.valueWidth)) return converted;
            throw new AnalysisUnavailable();
        }
        return stored(type, value);
    }

    ArrayValue copyArray(Expr expression, Binding target, Shot shot) {
        if (expression.kind == ExprKind.name) {
            auto source = reads[expression];
            auto value = arrayData(source, shot);
            if (value is null) throw new AnalysisUnavailable();
            value.needsCopy = true;
            if (shot !is null && shot.exact !is null) {
                if (target.cells > 4096) throw new AnalysisUnavailable();
                foreach (i; 0 .. target.cells)
                    shot.clock.copyBits([source.readySlot + i], [target.readySlot + i]);
            }
            return value;
        }
        auto content = gatherArray(expression, target, target.dimensions, target.cells, shot);
        if (shot !is null && shot.exact !is null) {
            auto keys = new size_t[target.cells];
            foreach (i, ref key; keys) key = target.readySlot + i;
            shot.clock.copyCells(content.dependencies, keys);
        }
        return new ArrayValue(content.elements);
    }

    ArrayContents castContents(Expr expression, Shot shot) {
        auto target = arrayCasts[expression];
        auto source = arrayValueType(expression.left);
        ArrayContents result;
        if (source is null) {
            auto timed = shot !is null && shot.exact !is null;
            if (timed && target.cells > 4096) throw new AnalysisUnavailable();
            walkArray(expression.left, target.dimensions, (item) {
                result.elements ~= known(item, shot);
                if (timed) result.dependencies ~= guardBits(item, shot);
            });
        } else result = gatherArray(expression.left, source, target.dimensions, target.cells, shot);
        foreach (ref item; result.elements) {
            if (item is null) throw new AnalysisUnavailable();
            item = castNumber(item, target.type, target.valueWidth);
            if (item is null) throw new AnalysisUnavailable();
        }
        return result;
    }

    ArrayContents gatherArray(Expr expression, Binding target, size_t[] shape, size_t cells, Shot shot) {
        auto timed = shot !is null && shot.exact !is null;
        if (timed && cells > 4096) throw new AnalysisUnavailable();
        ArrayContents result;
        result.elements.length = cells;
        if (timed) result.dependencies.length = cells;
        size_t index;
        if (expression.kind == ExprKind.aggregate) {
            walkArray(expression, shape, (item) {
                result.elements[index] = arrayElement(item, target, shot);
                if (timed) result.dependencies[index] = guardBits(item, shot);
                ++index;
            });
        } else {
            foreach (part; arrayParts(expression, target, shape, shot)) {
                if (!part.section.cells) continue;
                ArrayContents computed;
                auto data = arrayData(part.source, shot);
                if (part.cast_ !is null) computed = castContents(part.cast_, shot);
                else if (data is null) throw new AnalysisUnavailable();
                auto selectionKeys = timed ? guardBits(part.index, shot) : null;
                foreach (i; 0 .. part.section.cells) {
                    auto offset = part.section.offset(i);
                    result.elements[index] = part.cast_ is null ? data.elements[offset] : computed.elements[offset];
                    if (timed) {
                        auto keys = selectionKeys;
                        if (part.cast_ !is null) keys ~= computed.dependencies[offset];
                        else if (!part.source.immutableValue) keys ~= part.source.readySlot + offset;
                        result.dependencies[index] = keys;
                    }
                    ++index;
                }
            }
        }
        return result;
    }

    bool recognizedGate(string name) {
        Signature spec;
        return signature(name, spec) || name in poweredDefinitions;
    }

    void normalizeGateModifiers(Statement stmt) {
        if (stmt.modifiers.length) {
            auto first = stmt.modifiers[0];
            if (!stmt.modifier.length && first.parameter is null && (first.name == "ctrl" || first.name == "negctrl")) {
                stmt.modifier = first.name;
                stmt.modifiers = stmt.modifiers[1 .. $];
            }
            if (!(eulerGate(stmt.name) || stmt.name == "cu" || poweredMatrixGate(stmt.name) || stmt.name in poweredDefinitions) ||
                stmt.modifiers.canFind!(mod => mod.name != "pow" && mod.name != "inv"))
                throw new Diagnostic(stmt.span, "unresolved gate modifier");
            if (stmt.name == "cu") {
                if (stmt.modifier.length) throw new Diagnostic(stmt.span, "a fractional cu gate already has one control");
                stmt.modifier = "ctrl";
            }
        }
    }

    void declarePoweredGate(Statement stmt) {
        if (scopes.length != 1 || lookup(stmt.name) !is null || stmt.name in externs ||
            stmt.name in poweredDefinitions)
            throw new Diagnostic(stmt.span, "powered gate requires a unique global definition");
        scopes.length += 1;
        scope(exit) scopes.length -= 1;
        Binding[] parameters;
        string[] wires;
        foreach (formal; stmt.formals) {
            if (formal.type == Type.qubit && !wires.canFind(formal.name) && formal.name !in scopes[$-1]) {
                wires ~= formal.name;
                continue;
            }
            if (formal.type != Type.angle || wires.length || formal.name in scopes[$-1])
                throw new Diagnostic(stmt.span, "invalid parameter in a powered gate");
            auto binding = new Binding;
            binding.type = Type.angle;
            binding.name = formal.name;
            scopes[$-1][formal.name] = binding;
            parameters ~= binding;
        }
        if (!wires.length) throw new Diagnostic(stmt.span, "powered gate requires formal qubits");
        if (wires.length > 2 && !fitsUnitary(wires.length, options.maxInlineStatements))
            throw new Diagnostic(stmt.span, "powered unitary exceeds the matrix budget from --max-inline-statements");
        void validate(Statement[] body) {
            foreach (item; body) {
                if (item.op == Op.block) {
                    validate(item.body);
                    continue;
                }
                if (item.op == Op.for_) {
                    auto iterator = loopIterator(item);
                    scopes.length += 1;
                    scope(exit) scopes.length -= 1;
                    scopes[$-1][item.name] = iterator;
                    destinations[item] = iterator;
                    validate(item.body);
                    continue;
                }
                if ([Op.barrier, Op.nop, Op.delay, Op.pragma_].canFind(item.op)) continue;
                if (item.op != Op.gate)
                    throw new Diagnostic(item.span, "real powers of custom gates need a bounded unitary");
                normalizeGateModifiers(item);
                Signature spec;
                if (auto other = item.name in poweredDefinitions) spec = Signature(other.wires.length, other.parameters.length);
                else if (!signature(item.name, spec) || (!stdgates && item.name != "U" && item.name != "gphase"))
                    throw new Diagnostic(item.span, "undefined gate in powered definition " ~ item.name);
                auto width = spec.wires + (item.modifier.length ? 1 : 0);
                if (item.name == "cu" && item.modifiers.length) --width;
                if (width > wires.length || item.wires.length != width || item.arguments.length != spec.arguments)
                    throw new Diagnostic(item.span, "incorrect signature inside a powered gate");
                string[] used;
                foreach (operand; item.wires) {
                    if (!wires.canFind(operand.name) || used.canFind(operand.name) || operand.index !is null)
                        throw new Diagnostic(operand.span, "a powered gate must act on distinct formal qubits");
                    used ~= operand.name;
                }
                foreach (argument; item.arguments) checkExpr(argument);
                foreach (modifier; item.modifiers) checkExpr(modifier.parameter);
            }
        }
        validate(stmt.body);
        poweredDefinitions[stmt.name] = PoweredDefinition(stmt.body, parameters, wires);
        if (targeted) {
            auto original = stmt.span;
            if (stmt.annotations.length) original.begin = stmt.annotations[0].begin;
            edits ~= Edit(original, "");
        }
    }

    void gate(Statement stmt, ref Bound[string] counts) {
        checkTiming(stmt.size);
        Signature spec;
        auto standard = signature(stmt.name, spec);
        auto custom = stmt.name in poweredDefinitions;
        if (custom !is null) spec = Signature(custom.wires.length, custom.parameters.length);
        normalizeGateModifiers(stmt);
        if (stmt.name == "cu" && stmt.modifiers.length) spec.wires = 1;
        const logical = custom !is null || standard && (stdgates || stmt.name == "U" || stmt.name == "gphase");
        const hasCalibration = (stmt.name in calibrated) !is null;
        const pulseRequired = hasCalibration && (!logical || stmt.size !is null);
        if (!logical && !hasCalibration || lookup(stmt.name) !is null)
            throw new Diagnostic(stmt.span, format!"unsupported or undefined gate '%s'"(stmt.name));
        const controlled = stmt.modifier == "ctrl" || stmt.modifier == "negctrl";
        if (stmt.modifier.length && !controlled)
            throw new Diagnostic(stmt.span, "only one ctrl or negctrl modifier is supported");
        const validLogical = logical && stmt.wires.length == spec.wires + controlled && stmt.arguments.length == spec.arguments;
        if (!validLogical && (!pulseRequired || controlled))
            throw new Diagnostic(stmt.span, "incorrect gate operand or parameter count");

        Bound copies = Bound(1, 1);
        ulong fixedWidth = 1;
        Binding[] runtime, parameters;
        bool dynamicAddresses;
        foreach (operand; stmt.wires) {
            auto width = operandWidth(operand, Type.qubit);
            dynamicAddresses |= requireBinding(operand).runtimeAliasParts.length != 0;
            if (width.lower == width.upper && width.lower > 1) {
                if (fixedWidth != 1 && fixedWidth != width.lower)
                    throw new Diagnostic(stmt.span, "gate broadcast widths do not match");
                fixedWidth = width.lower;
            }
            copies.lower = max(copies.lower, width.lower);
            copies.upper = max(copies.upper, width.upper);
            checkExpr(operand.index, &runtime);
        }
        if (fixedWidth != 1) copies = Bound(fixedWidth, fixedWidth);
        const runtimeWires = dynamicAddresses || runtime.length != 0;
        foreach (mod; stmt.modifiers) checkExpr(mod.parameter, &parameters);
        foreach (arg; stmt.arguments) checkExpr(arg, &parameters);
        foreach (binding; parameters) if (!runtime.canFind(binding)) runtime ~= binding;

        const unmodified = !stmt.modifier.length && !stmt.modifiers.length;
        const optionalPulse = options.simulate && !targeted && hasPulseModel() && hasCalibration;
        const matched = unmodified && (pulseRequired || optionalPulse) &&
            matchingCalibrations(stmt.name, stmt.arguments, stmt.wires, false).length != 0;
        if (matched) {
            if (targeted && hasPulseModel()) {
                if (dynamicAddresses)
                    throw new Diagnostic(stmt.span, "pulse unitary lowering requires fixed qubit aliases");
                Bound[string] ignored;
                auto replacement = runtime.length ?
                    "{\n" ~ specialize(stmt, runtime, parameters, ignored, () => compilePulseUnitary(stmt)) ~ "}" :
                    compilePulseUnitary(stmt);
                rotationEdits ~= Edit(stmt.span, replacement);
                return;
            }
            if (targeted || options.simulate && !hasPulseModel())
                throw new Diagnostic(stmt.span, "gate " ~ stmt.name ~ " requires its pulse backend");
            pulseGates[stmt] = pulseRequired;
            if (!runtimeWires) validateBroadcast(stmt, cast(size_t)copies.upper);
            opaquePulses = true;
            addGate(counts, stmt.name, stmt.wires.length, copies);
            add(counts, "t-count", Bound(0, 0, true));
            return;
        }
        if (!validLogical)
            throw new Diagnostic(stmt.span, "no calibration matches " ~ stmt.name ~ " operands and parameters");
        if (!stmt.wires.length && stmt.name == "gphase" && (!targeted || runtime.length)) return;

        Bound[string] loweredCounts;
        string replacement;
        try {
            if (!runtime.length) {
                replacement = lower(stmt, loweredCounts, targeted && !options.hardware.isFez && symbolicOperands(stmt));
            } else {
                result.dynamic = true;
                replacement = specialize(stmt, runtime, parameters, loweredCounts);
            }
        } catch (SynthesisError exc) {
            if (targeted) throw exc;
            // Known addresses must still be checked when the gate angle is unknown.
            if (!runtimeWires && !stmt.wires.canFind!(wire => slice(wire.index) && wire.span.begin !in selections))
                validateBroadcast(stmt, cast(size_t)copies.upper);
            loweredCounts = null;
            countRawGate(stmt, copies, loweredCounts);
        }

        if (targeted) {
            if (stmt.size !is null) {
                auto time = program.source[stmt.size.span.begin .. stmt.size.span.end];
                string[] operands;
                foreach (wire; stmt.wires) operands ~= program.source[wire.span.begin .. wire.span.end];
                auto fence = operands.length ? "barrier " ~ operands.join(", ") ~ ";\n" : "";
                replacement = "box[" ~ time ~ "] {\n" ~ fence ~ replacement ~ "}\n";
            } else if (stmt.needsBraces || stmt.annotations.length) replacement = "{\n" ~ replacement ~ "}";
            // Indent generated lines relative to the beginning of the source line.
            auto start = stmt.span.begin - (stmt.span.column - 1);
            size_t indent;
            while (start + indent < stmt.span.begin &&
                   (program.source[start + indent] == ' ' || program.source[start + indent] == '\t')) ++indent;
            if (replacement.length && replacement[$-1] == '\n') replacement = replacement[0 .. $-1];
            auto prefix = program.source[start .. start + indent];
            if (prefix.length) replacement = replacement.replace("\n", "\n" ~ prefix);
            edits ~= Edit(stmt.span, replacement);
        }
        append(counts, loweredCounts);
    }

    bool symbolicIndex(Expr expression) {
        if (expression is null) return true;
        if (expression.kind == ExprKind.call && expression.text in externs) return false;
        foreach (argument; expression.arguments) if (!symbolicIndex(argument)) return false;
        return symbolicIndex(expression.left) && symbolicIndex(expression.right);
    }

    bool runtimeAliasVector(Reference operand) {
        auto binding = requireBinding(operand);
        return binding.runtimeAliasParts.length &&
            (operand.index is null ? binding.array : operand.index.kind == ExprKind.range);
    }

    bool symbolicOperands(Statement stmt) {
        if (stmt.wires.canFind!(operand => runtimeAliasVector(operand)))
            return !stmt.wires.canFind!(operand => !symbolicIndex(operand.index));
        string sharedRange;
        size_t registerWidth;
        bool vector;
        foreach (operand; stmt.wires) {
            if (!symbolicIndex(operand.index)) return false;
            if (auto selected = operand.span.begin in selections) vector |= selected.length > 1;
            else if (slice(operand.index)) {
                if (operand.index.kind == ExprKind.set) vector |= operand.index.arguments.length > 1;
                else {
                    auto span = operand.index.span;
                    auto source = program.source[span.begin .. span.end];
                    auto width = requireBinding(operand).size;
                    if (sharedRange.length && (registerWidth != width || sharedRange != source)) return false;
                    sharedRange = source;
                    registerWidth = width;
                }
            } else if (operand.index is null) vector |= requireBinding(operand).size > 1;
        }
        return !sharedRange.length || !vector;
    }

    bool affineSignedIndex(Expr expression, Binding iterator, out bool depends) {
        if (expression.kind == ExprKind.name && reads.get(expression, null) is iterator) {
            depends = true;
            return iterator.type == Type.int_;
        }
        if (expression.kind == ExprKind.unary && expression.text == "-")
            return affineSignedIndex(expression.left, iterator, depends);
        if (expression.kind == ExprKind.binary && ["+", "-", "*"].canFind(expression.text)) {
            bool left, right;
            if (!affineSignedIndex(expression.left, iterator, left) ||
                !affineSignedIndex(expression.right, iterator, right)) return false;
            depends = left || right;
            return expression.text != "*" || !left || !right;
        }
        auto value = known(expression);
        return exactInteger(value) && !value.unsignedInt;
    }

    bool loopOperandsInRange(Reference[] operands_, Binding iterator) {
        auto domain = iterator.domain;
        if (!iterator.iterator || !integerType(iterator.type) || !domain.known || !domain.complete ||
            !domain.length || domain.values.length) return false;
        auto start = new Shot(), end = new Shot();
        setIteration(start, iterator, domain, 0, operands_[0].span);
        setIteration(end, iterator, domain, domain.length - 1, operands_[0].span);
        struct Address {
            Binding root;
            BigInt first, last;
        }
        Address[] previous;
        foreach (operand; operands_) {
            auto root = requireBinding(operand);
            if (root.runtimeAliasParts.length) return false;
            auto width = BigInt(root.size);
            Address address = Address(root, BigInt(0), BigInt(0));
            if (auto index = operand.index) {
                bool depends;
                auto direct = index.kind == ExprKind.name && reads.get(index, null) is iterator;
                if (!direct && !affineSignedIndex(index, iterator, depends)) return false;
                // Signed affine intermediates have extrema at the endpoints.
                // Evaluation at both endpoints also checks width and overflow.
                auto first = known(index, start), last = known(index, end);
                if (!root.array || !exactInteger(first) || !exactInteger(last)) return false;
                address.first = first.value.numerator;
                address.last = last.value.numerator;
                if (min(address.first, address.last) < -width || max(address.first, address.last) >= width)
                    return false;
            } else if (root.size != 1) return false;
            foreach (other; previous) {
                if (other.root !is root) {
                    if (other.root.wireView.length || root.wireView.length ||
                        (root.first < other.root.first + other.root.size && other.root.first < root.first + root.size))
                        return false;
                    continue;
                }
                auto first = address.first - other.first;
                auto last = address.last - other.last;
                auto step = domain.length == 1 ? BigInt(0) : (last - first) / (domain.length - 1);
                foreach (shift; [BigInt(0), -width, width]) {
                    // Equal normalized addresses can differ by one register
                    // width before negative indices are normalized.
                    if (shift >= min(first, last) && shift <= max(first, last) &&
                        (step == 0 || (shift - first) % step == 0)) return false;
                }
            }
            previous ~= address;
        }
        return true;
    }

    string specialize(Statement stmt, Binding[] runtime, Binding[] parameters, ref Bound[string] counts,
                       scope string delegate() calibration = null) {
        if (calibration is null && !options.hardware.isFez && !parameters.length && runtime.length == 1 && stmt.wires.length &&
            loopOperandsInRange(stmt.wires, runtime[0]))
            return lower(stmt, counts, true);

        GateDomain[] plan(Binding[] inputs) {
            GateDomain[] domains;
            ulong total = 1;
            auto allowed = min(options.maxLoopVariants, 1_000_000);
            foreach (binding; inputs) {
                const canUseResidues = calibration is null && !options.hardware.flag.length && runtime.length == 1 &&
                    parameters.length == 1 && binding is parameters[0];
                GateDomain domain;
                try { domain = gateDomain(binding, stmt.span); }
                catch (SynthesisError exc) {
                    if (canUseResidues) domain = periodicGateDomain(stmt, binding);
                    if (!domain.length) throw exc;
                }
                if (canUseResidues && !domain.residues && domain.length > (allowed - min(allowed, variants)) / total) {
                    auto periodic = periodicGateDomain(stmt, binding);
                    if (periodic.length && periodic.length < domain.length) domain = periodic;
                }
                if (!domain.length) return null;
                if (!(inputs.length == 1 && domain.boolean) && (variants >= allowed || domain.length > (allowed - variants) / total))
                    throw new SynthesisError(stmt.span, "gate specialization exceeds --max-loop-variants or one million cases");
                total *= domain.length;
                domains ~= domain;
            }
            if (domains.length && !(domains.length == 1 && domains[0].boolean)) variants += cast(size_t)total;
            return domains;
        }

        const savedVariants = variants, savedEmitted = emitted;
        const savedAddedGates = addedGates;
        auto savedDefinitions = definitionsNeeded.dup;
        const addressChoices = runtime.length != parameters.length;
        bool canKeepAddresses() {
            return calibration is null && addressChoices && !options.hardware.isFez && symbolicOperands(stmt);
        }
        GateDomain[] domains;
        bool symbolic;
        try {
            domains = plan(runtime);
            if (!domains.length) return "";
        } catch (SynthesisError exc) {
            if (calibration !is null) throw exc;
            if (auto recipe = parametricRecipe(stmt)) {
                bool indirect = stmt.wires.canFind!(wire => wire.index !is null &&
                    wire.span.begin !in selections && known(wire.index) is null);
                if (!indirect || !options.hardware.isFez && symbolicOperands(stmt)) {
                    auto output = lower(stmt, counts, indirect, recipe);
                    parametricGates[stmt] = recipe;
                    return output;
                }
            }
            if (!targeted || !canKeepAddresses()) {
                if (cliffordT && captureAngleRotation(stmt)) return "";
                throw exc;
            }
            // The portable gate identities also hold on a runtime-selected
            // wire. Only values that change the operation need specialization.
            symbolic = true;
            try { domains = plan(parameters); }
            catch (SynthesisError parameterError) {
                if (cliffordT && captureAngleRotation(stmt)) return "";
                throw parameterError;
            }
            if (!domains.length && parameters.length) return "";
        }

        string compile(size_t level, ref Bound[string] combined) {
            if (level == domains.length) return calibration is null ? lower(stmt, combined, symbolic) : calibration();
            auto domain = domains[level];
            auto binding = domain.binding;
            auto previous = binding.value;
            scope(exit) binding.value = previous;
            if (domain.boolean) {
                Bound[string] yes, no;
                binding.value = new Number(Rational(1));
                auto on = compile(level + 1, yes);
                binding.value = new Number(Rational(0));
                auto off = compile(level + 1, no);
                combined = join(yes, no);
                return format!"if (%s) {\n%s} else {\n%s}\n"(binding.name, on, off);
            }

            struct Variant { BigInt order; string cutoff; string source; }
            Variant[] cases;
            Number*[BigInt] seen;
            bool hasNaN;
            string nanCase;
            foreach (i; 0 .. domain.length) {
                auto number = gateNumber(domain, i, stmt.span);
                auto value = gateValue(binding, number);
                if (auto prior = value in seen) {
                    if (!sameClassicalValue(*prior, number))
                        throw new SynthesisError(stmt.span, "gate specialization cannot distinguish two rounded values");
                    continue;
                }
                seen[value] = number;
                binding.value = number;
                Bound[string] current;
                auto text = compile(level + 1, current);
                combined = seen.length == 1 ? current : join(combined, current);
                if (floatingGateValue(binding) && isNaN(asDouble(number))) {
                    hasNaN = true;
                    nanCase = text;
                } else cases ~= Variant(value, gateCutoff(binding, domain.selector, number, value), text);
            }
            if (!cases.length) return nanCase;
            cases.sort!((a, b) => a.order < b.order);
            string dispatch(Variant[] choices) {
                if (choices.length == 1) return choices[0].source;
                auto middle = choices.length / 2;
                return format!"if (%s) {\n%s} else {\n%s}\n"(
                    choices[middle - 1].cutoff,
                    dispatch(choices[0 .. middle]), dispatch(choices[middle .. $]));
            }
            auto numeric = dispatch(cases);
            if (!hasNaN) return numeric;
            return format!"if (%s != %s) {\n%s} else {\n%s}\n"(
                domain.selector, domain.selector, nanCase, numeric);
        }

        try { return compile(0, counts); }
        catch (SelectionShapeError exc) {
            if (symbolic || !addressChoices ||
                !domains.canFind!(domain => domain.length > 1) || targeted && !canKeepAddresses()) throw exc;
            // Independently inferred domains can include combinations that
            // cannot occur together, such as mismatched bounds of a slice.
            variants = savedVariants;
            emitted = savedEmitted;
            addedGates = savedAddedGates;
            definitionsNeeded = savedDefinitions;
            counts = null;
            if (!targeted) throw new SynthesisError(stmt.span, "gate addresses depend on correlated runtime values");
            symbolic = true;
            domains = plan(parameters);
            if (!domains.length && parameters.length) return "";
            return compile(0, counts);
        }
    }

    string rotationTemporary() {
        if (!rotationPrefix.length) {
            rotationPrefix = "__qasmviz_rotation_";
            while (program.source.canFind(rotationPrefix)) rotationPrefix ~= "_";
        }
        return format!"%s%s_"(rotationPrefix, rotationTemporaries++);
    }

    string quantizedRotation(ref typeof(appender!string()) source, string argument, size_t precision, int period) {
        auto stem = rotationTemporary();
        auto sample = stem ~ "value", modulus = stem ~ "period", remainder = stem ~ "remainder";
        auto result = stem ~ "bits";
        // A finite IEEE double has magnitude below 2^1024. The period
        // carries enough extra bits that even that many wraps cost less
        // than one bit of the fractional input quantization.
        auto fractionalBits = precision + 4;
        auto periodBits = 1024 + fractionalBits + 8;
        auto integerType = format!"int[%s]"(periodBits + 1024 + 3);
        auto piValue = periodBits in rotationPeriods;
        if (piValue is null) {
            rotationPeriods[periodBits] = fixedPi(periodBits);
            piValue = periodBits in rotationPeriods;
        }
        source.put(format!"float[64] %s = float[64](%s);\n"(sample, argument));
        source.put(format!"const %s %s = %s;\n"(integerType, modulus, *piValue * period));
        auto scaled = writeScaledFloat(source, sample, stem, integerType, fractionalBits, periodBits);
        source.put(format!"%s %s = ((%s %% %s) + %s) %% %s;\n"(
            integerType, remainder, scaled, modulus, modulus, modulus));
        source.put(format!"uint[%s] %s = uint[%s]((%s << %s) / %s);\n"(
            precision, result, precision, remainder, precision, modulus));
        return result;
    }

    string writeScaledFloat(ref typeof(appender!string()) source, string sample, string stem,
                            string integerType, size_t fractionalBits, size_t scaleBits) {
        auto integer = stem ~ "integer", fractional = stem ~ "fraction", scaled = stem ~ "scaled";
        source.put(format!"%s %s = %s(%s);\n"(integerType, integer, integerType, sample));
        source.put(format!"%s %s = %s((%s - float[64](%s)) * float[64](%s));\n"(
            integerType, fractional, integerType, sample, integer, BigInt(1) << fractionalBits));
        source.put(format!"%s %s = (%s << %s) + (%s << %s);\n"(
            integerType, scaled, integer, scaleBits, fractional, scaleBits - fractionalBits));
        return scaled;
    }

    string quantizedPiPower(ref typeof(appender!string()) source, Span span, string exponent,
                            Rational phase, size_t precision) {
        auto fractionalBits = precision + 4;
        auto phaseBits = cast(size_t)phase.denominator.uintLength * 32;
        auto width = max(1024UL, max(2 * phaseBits, phaseBits + precision)) + fractionalBits + 3;
        if (width > 4096) throw new SynthesisError(span, "runtime power needs more than 4096 bits of classical precision");
        auto stem = rotationTemporary();
        auto integerType = format!"int[%s]"(width);
        auto modulus = stem ~ "period", remainder = stem ~ "remainder", result = stem ~ "bits";
        source.put(format!"const %s %s = %s;\n"(integerType, modulus, (2 * phase.denominator) << fractionalBits));
        auto scaled = writeScaledFloat(source, exponent, stem, integerType, fractionalBits, fractionalBits);
        source.put(format!"%s %s = (((%s %% %s) * %s) %% %s + %s) %% %s;\n"(
            integerType, remainder, scaled, modulus, phase.numerator, modulus, modulus, modulus));
        source.put(format!"uint[%s] %s = uint[%s]((%s << %s) / %s);\n"(
            precision, result, precision, remainder, precision, modulus));
        return result;
    }

    void writeRotationPrimitives(ref typeof(appender!string()) source, Span span, Primitive[] operations) {
        if (operations.length > 1_000_000 - rotationOperations)
            throw new SynthesisError(span, "compiled output exceeds one million operations");
        rotationOperations += operations.length;
        foreach (gate; operations) {
            if (gate.name == "gphase") source.put("gphase(" ~ unshadowedPhase(gate.phase) ~ ");\n");
            else {
                string[] selected;
                foreach (wire; gate.wires) selected ~= wire.text;
                source.put(primitiveLabel(gate) ~ " " ~ selected.join(", ") ~ ";\n");
            }
        }
    }

    Approximation rotationApproximation(double epsilon) {
        if (auto cached = epsilon in rotationApproximations) return *cached;
        auto synthesis = new Approximation(epsilon, options.sqrtT, options.useCycloSynth, options.optimization != 0);
        rotationApproximations[epsilon] = synthesis;
        return synthesis;
    }

    static size_t rotationPrecision(double epsilon) {
        return cast(size_t)ceil(log2(16 * cast(double)PI) - log2(epsilon));
    }

    void writeSelectedRotation(ref typeof(appender!string()) source, Span span, string name, string modifier,
                               Wire[] wires, int period, double epsilon, string argument, size_t fixedWidth = 0,
                               bool multiControlledPhase = false) {
        auto precision = rotationPrecision(epsilon);
        if (!fixedWidth && precision > 1000)
            throw new SynthesisError(span, "--eps is too small for runtime angle reduction");
        auto width = fixedWidth ? fixedWidth : precision;
        auto retained = min(width, precision);
        auto selector = fixedWidth ? argument : quantizedRotation(source, argument, precision, period);
        // Reserve one share per bit for quantization in addition to
        // the rotations used by its exact gate identity.
        auto shares = multiControlledPhase ? 1UL << wires.length : 4;
        auto approximation = rotationApproximation(epsilon / (shares * retained));
        foreach (index; width - retained .. width) {
            auto theta = Angle(Rational(BigInt(period), BigInt(1) << (width - index)));
            auto synthesis = Synthesis([], span, approximation);
            if (multiControlledPhase)
                lowerConditionalPhase(theta, wires, (gate, control, angles, operands) =>
                    synthesis.lower(gate, control, angles, operands));
            else synthesis.lower(name, modifier, [theta], wires);
            if (!synthesis.operations.length) continue;
            source.put(format!"if (%s[%s]) {\n"(selector, index));
            writeRotationPrimitives(source, span, synthesis.operations);
            source.put("}\n");
        }
    }

    size_t fixedAngleWidth(Expr expression) {
        if (expression.kind == ExprKind.cast_)
            return expression.castType == Type.angle && !expression.castDimensions.length ?
                castWidths.get(expression, 0) : 0;
        if (expression.kind == ExprKind.name || expression.kind == ExprKind.index) {
            auto source = arraySource(expression);
            if (source !is null && source.type == Type.angle &&
                (expression.kind == ExprKind.name ? !source.dimensions.length :
                 axes(expression.right).length == source.dimensions.length &&
                 !axes(expression.right).canFind!slice && symbolicIndex(expression)))
                return source.valueWidth;
        }
        if (expression.kind == ExprKind.unary && ["-", "~"].canFind(expression.text))
            return fixedAngleWidth(expression.left);
        if (expression.kind == ExprKind.binary) {
            if (["<<", ">>"].canFind(expression.text)) return fixedAngleWidth(expression.left);
            if (["+", "-", "&", "|", "^"].canFind(expression.text))
                return max(fixedAngleWidth(expression.left), fixedAngleWidth(expression.right));
        }
        return 0;
    }

    string writeFixedSelector(ref typeof(appender!string()) source, Expr expression, size_t width) {
        if (expression.kind == ExprKind.name) return expression.text;
        auto selector = rotationTemporary() ~ "angle";
        auto value = program.source[expression.span.begin .. expression.span.end];
        source.put(format!"angle[%s] %s = %s;\n"(width, selector, value));
        return selector;
    }

    RotationParameter[] captureEulerArguments(ref typeof(appender!string()) source, Statement stmt, string name,
                                               IntegerAngle[] angles) {
        RotationParameter[] values;
        foreach (i, argument; stmt.arguments) {
            if (auto number = known(argument)) {
                values ~= RotationParameter(number.inPi || number.zero ? Angle(number.value) : angleFromRadians(asDouble(number)));
            } else if (auto width = fixedAngleWidth(argument)) {
                values ~= RotationParameter(Angle.init, writeFixedSelector(source, argument, width), width, 2);
            } else if (angles[i].width) {
                auto period = i == 0 && name != "u2" ? 4 : 2;
                values ~= RotationParameter(Angle.init, writeIntegerSelector(source, angles[i], period),
                                            angles[i].width, period);
            } else {
                auto variable = rotationTemporary() ~ "argument";
                auto expression = program.source[argument.span.begin .. argument.span.end];
                source.put(format!"float[64] %s = float[64](%s);\n"(variable, expression));
                values ~= RotationParameter(Angle.init, variable);
            }
        }
        return values;
    }

    void writeEulerRotation(ref typeof(appender!string()) source, Statement stmt, string name, Wire[] wires,
                            RotationParameter[] values) {
        auto theta = name == "u2" ? RotationParameter(Angle(Rational(1) / Rational(2))) : values[0];
        auto phi = values[name == "u2" ? 0 : 1], lambda = values[name == "u2" ? 1 : 2];
        const controlled = wires.length == 2;
        const epsilon = options.epsilon / 4;

        void emit(string gate, RotationParameter value, Wire[] operands, int period = 2) {
            if (value.runtime.length) {
                if (value.bits)
                    writeSelectedRotation(source, stmt.span, gate, "", operands, value.period, epsilon,
                                          value.runtime, value.bits);
                else if (gate == "gphase") source.put("gphase(" ~ value.runtime ~ ");\n");
                else writeSelectedRotation(source, stmt.span, gate, "", operands, period, epsilon, value.runtime);
            } else {
                auto synthesis = Synthesis([], stmt.span, rotationApproximation(epsilon));
                synthesis.lower(gate, "", [value.constant.reduced(period)], operands);
                writeRotationPrimitives(source, stmt.span, synthesis.operations);
            }
        }
        void flipControl() {
            auto synthesis = Synthesis([], stmt.span, null);
            synthesis.lower("x", "", [], wires[0 .. 1]);
            writeRotationPrimitives(source, stmt.span, synthesis.operations);
        }
        if (stmt.modifier == "negctrl") flipControl();
        emit(controlled ? "cp" : "p", lambda, wires);
        emit(controlled ? "cry" : "ry", theta, wires, 4);
        emit(controlled ? "cp" : "p", phi, wires);
        if (name == "cu") emit("p", values[3], wires[0 .. 1]);
        if (name == "U") {
            if (controlled) emit("p", theta.half(), wires[0 .. 1]);
            else emit("gphase", theta.half(), []);
        }
        if (stmt.modifier == "negctrl") flipControl();
    }

    IntegerAngle integerAngle(Expr argument, int period, double epsilon) {
        auto result = IntegerAngle(null, Rational(0));
        bool constantReal(Number* value) {
            return value !is null && value.finite && !value.timing && !value.complexValue && !value.floatWidth;
        }
        bool gather(Expr expr, Rational weight) {
            if (auto value = known(expr)) {
                if (!constantReal(value) || !value.inPi && !value.zero) return false;
                result.offset = result.offset + value.value * weight;
                return true;
            }
            if (expr.kind == ExprKind.unary && expr.text == "-") return gather(expr.left, -weight);
            if (expr.kind != ExprKind.binary) return false;
            if (expr.text == "+" || expr.text == "-")
                return gather(expr.left, weight) && gather(expr.right, expr.text == "+" ? weight : -weight);
            if (expr.text != "*" && expr.text != "/") return false;
            auto right = known(expr.right);
            if (expr.text == "/")
                return constantReal(right) && !right.inPi && !right.zero &&
                       gather(expr.left, weight / right.value);
            auto left = known(expr.left);
            foreach (i, coefficient; [expr.left, expr.right]) {
                auto factor = i ? left : right;
                if (!constantReal(factor)) continue;
                if (!factor.inPi) return gather(coefficient, weight * factor.value);
                if (gateScalar(coefficient) != GateScalar.integral) continue;
                result.terms ~= PiAngleTerm(coefficient, weight * factor.value);
                return true;
            }
            return false;
        }

        try {
            if (!gather(argument, Rational(1)) || !result.terms.length) return IntegerAngle.init;
            auto denominator = result.offset.denominator;
            foreach (term; result.terms) {
                auto a = denominator, b = term.scale.denominator;
                while (b != 0) {
                    auto remainder = a % b;
                    a = b;
                    b = remainder;
                }
                denominator = (denominator / a) * term.scale.denominator;
                if (denominator.uintLength > 128) return IntegerAngle.init;
            }
            result.denominator = denominator;
            auto modulus = denominator * period;
            size_t residueBits;
            for (auto remaining = modulus - 1; remaining > 0; remaining >>= 1) ++residueBits;
            if ((modulus & (modulus - 1)) == 0) {
                result.width = residueBits;
                return result.width <= 4096 ? result : IntegerAngle.init;
            }
            result.width = rotationPrecision(epsilon);
            // The largest intermediates are a product of two residues and
            // a residue scaled to the binary angle grid before division.
            result.arithmeticWidth = max(2 * residueBits, residueBits + result.width) + 2;
            return result.arithmeticWidth <= 4096 ? result : IntegerAngle.init;
        } catch (ArithmeticLimit) {
            return IntegerAngle.init;
        }
    }

    string writeIntegerSelector(ref typeof(appender!string()) source, IntegerAngle angle, int period) {
        auto modulus = angle.denominator * period;
        auto type = format!"uint[%s]"(angle.width);
        auto stem = rotationTemporary();
        auto selector = stem ~ "bits";
        BigInt residue(Rational fraction) {
            auto integer = fraction.numerator * (angle.denominator / fraction.denominator);
            auto remainder = integer % modulus;
            return remainder < 0 ? remainder + modulus : remainder;
        }
        string operand(PiAngleTerm term) {
            auto span = term.coefficient.span;
            return program.source[span.begin .. span.end];
        }
        if (!angle.arithmeticWidth) {
            auto terms = [format!"%s(%s)"(type, residue(angle.offset))];
            foreach (term; angle.terms)
                terms ~= format!"%s(int(%s)) * %s(%s)"(type, operand(term), type, residue(term.scale));
            source.put(format!"%s %s = %s;\n"(type, selector, terms.join(" + ")));
            return selector;
        }
        auto accumulator = stem ~ "residue";
        auto signedType = format!"int[%s]"(angle.arithmeticWidth);
        source.put(format!"%s %s = %s;\n"(signedType, accumulator, residue(angle.offset)));
        foreach (term; angle.terms)
            source.put(format!"%s = (%s + %s(int(%s) %% %s) * %s) %% %s;\n"(
                accumulator, accumulator, signedType, operand(term), modulus, residue(term.scale), modulus));
        source.put(format!"%s %s = %s(((((%s + %s) %% %s) << %s) / %s));\n"(
            type, selector, type, accumulator, modulus, modulus, angle.width, modulus));
        return selector;
    }

    void openRotationBlock(ref typeof(appender!string()) source, Statement stmt) {
        if (stmt.size is null) {
            source.put("{\n");
            return;
        }
        auto size = program.source[stmt.size.span.begin .. stmt.size.span.end];
        string[] addresses;
        foreach (wire; stmt.wires) addresses ~= program.source[wire.span.begin .. wire.span.end];
        source.put("box[" ~ size ~ "] {\nbarrier " ~ addresses.join(", ") ~ ";\n");
    }

    bool capturePoweredRotation(Statement stmt) {
        auto modifiers = stmt.modifiers;
        bool invert;
        while (modifiers.length && modifiers[0].name == "inv") {
            invert = !invert;
            modifiers = modifiers[1 .. $];
        }
        if (!modifiers.length || modifiers[0].name != "pow") return false;
        auto exponent = modifiers[0].parameter;
        if (gateScalar(exponent) != GateScalar.floating || known(exponent) !is null || !symbolicOperands(stmt))
            return false;
        auto inner = modifiers[1 .. $];
        if (inner.canFind!(mod => mod.name == "pow" && known(mod.parameter) is null) ||
            stmt.arguments.canFind!(arg => known(arg) is null)) return false;
        auto name = canonicalName(stmt.name);
        auto arguments = gateAngles(stmt);
        Matrix base;
        if (auto custom = stmt.name in poweredDefinitions) {
            if (!fitsUnitary(custom.wires.length, options.maxInlineStatements)) return false;
            try { base = gateMatrix(*custom, arguments, new ProofBudget(options.maxInlineStatements)); }
            catch (AnalysisUnavailable) { return false; }
        } else {
            if (!eulerGate(name) && name != "cu" && !poweredMatrixGate(name)) return false;
            double[] radians;
            foreach (argument; arguments) radians ~= argument.numeric();
            base = name == "cu" ? withPhase(unitary("u3", radians[0 .. 3]), radians[3]) : unitary(name, radians);
        }
        size_t targets;
        for (auto dimension = base.size; dimension > 1; dimension >>= 1) ++targets;
        Angle[] phases;
        Matrix basis;
        if (targets == 1) {
            phases = diagonalPhases(stmt, arguments, stmt.name in poweredDefinitions ? base : Matrix.init);
            if (!phases.length) {
                double[2] spectrum;
                basis = qubitEigenbasis(base, spectrum);
                foreach (phase; spectrum) phases ~= Angle(phase);
            }
        } else {
            double[] spectrum;
            try { basis = denseEigenbasis(base, spectrum); }
            catch (EigenphaseError exc) { throw new SynthesisError(stmt.span, exc.msg); }
            foreach (phase; spectrum) phases ~= Angle(phase);
        }
        auto replacement = appender!string;
        openRotationBlock(replacement, stmt);
        auto sample = rotationTemporary() ~ "power";
        replacement.put(format!"float[64] %s = float[64](%s);\n"(
            sample, program.source[exponent.span.begin .. exponent.span.end]));
        const epsilon = options.epsilon / (2 * phases.length);
        auto precision = rotationPrecision(epsilon);
        if (precision > 1000) throw new SynthesisError(stmt.span, "--eps is too small for runtime angle reduction");
        auto selectors = new string[phases.length];
        auto transform = phaseTransform(inner);
        foreach (i, phase; phases) {
            auto principal = principalAngle(transform(phase));
            if (invert) principal = principal.negated();
            if (principal.exact ? principal.turnsOfPi.isZero() : principal.radians == 0) continue;
            selectors[i] = principal.exact ? quantizedPiPower(replacement, stmt.span, sample, principal.turnsOfPi, precision) :
                quantizedRotation(replacement, format!"(%.17g) * %s"(principal.radians, sample), precision, 2);
        }

        size_t[] temporary;
        scope(exit) foreach (offset; temporary) selections.remove(offset);
        auto operands = planGateOperands(stmt, true, temporary);
        replacement.put(operands.loop);
        foreach (lane; 0 .. operands.copies) {
            auto wires = operands.lane;
            if (!wires.length) foreach (operand; stmt.wires) wires ~= wireAt(operand, lane);
            auto target = wires[$-targets .. $];
            void fixedGate(string gate, Angle[] args, Wire[] operands, string modifier = "", Approximation approx = null) {
                auto synthesis = Synthesis([], stmt.span, approx);
                synthesis.lower(gate, modifier, args, operands);
                writeRotationPrimitives(replacement, stmt.span, synthesis.operations);
            }
            void changeBasis(Matrix matrix) {
                if (matrix.size == 2) {
                    auto angles = euler(matrix);
                    fixedGate("u3", [angleFromRadians(angles.theta), angleFromRadians(angles.phi),
                                     angleFromRadians(angles.lambda)], target, "",
                              rotationApproximation(options.epsilon / 16));
                    fixedGate("gphase", [angleFromRadians(angles.phase)], []);
                    return;
                }
                struct Call { string name, modifier; Angle[] angles; Wire[] wires; }
                Call[] operations;
                lowerMatrix(matrix, "", target, options.maxInlineStatements, stmt.span,
                    (gate, modifier, angles, selected) { operations ~= Call(gate, modifier, angles, selected); });
                // A controlled Euler step can require up to six Rz rotations.
                auto approx = rotationApproximation(options.epsilon / (32 * max(1, operations.length)));
                foreach (operation; operations)
                    fixedGate(operation.name, operation.angles, operation.wires, operation.modifier, approx);
            }
            if (stmt.modifier == "negctrl") fixedGate("x", [], wires[0 .. 1]);
            if (basis.size) changeBasis(basis.conjugateTranspose());
            foreach (i, selector; selectors) {
                if (!selector.length) continue;
                if (wires.length > 1)
                    foreach (j; 0 .. targets)
                        if (!(i & (1UL << j))) fixedGate("x", [], target[j .. j+1]);
                writeSelectedRotation(replacement, stmt.span, wires.length == 2 ? "cp" : "gphase",
                    wires.length > 1 ? "" : i == 0 ? "negctrl" : "ctrl", wires, 2, epsilon, selector, precision,
                    wires.length > 2);
                if (wires.length > 1)
                    foreach_reverse (j; 0 .. targets)
                        if (!(i & (1UL << j))) fixedGate("x", [], target[j .. j+1]);
            }
            if (basis.size) changeBasis(basis);
            if (stmt.modifier == "negctrl") fixedGate("x", [], wires[0 .. 1]);
        }
        if (operands.loop.length) replacement.put("}\n}\n");
        replacement.put("}");
        rotationEdits ~= Edit(stmt.span, replacement.data);
        return true;
    }

    bool captureAngleRotation(Statement stmt) {
        auto name = canonicalName(stmt.name);
        if (stmt.modifiers.length) return capturePoweredRotation(stmt);
        const euler = ["U", "u2", "u3", "cu", "cu3"].canFind(name) &&
            (!stmt.modifier.length || ["U", "u2", "u3"].canFind(name));
        const axial = ["p", "u1", "rx", "ry", "rz", "cp", "cu1", "crx", "cry", "crz",
                       "rxx", "ryy", "rzz", "gphase"].canFind(name) &&
            (!stmt.modifier.length || ["p", "u1", "rx", "ry", "rz", "rxx", "ryy", "rzz", "gphase"].canFind(name));
        if (!stmt.wires.length || !euler && !axial)
            return false;
        auto argument = stmt.arguments[0];
        const fixed = !euler && gateScalar(argument) == GateScalar.exactAngle ? fixedAngleWidth(argument) : 0;
        auto period = fixed ? 2 : rotationPeriod(name);
        auto integer = axial && !fixed ? integerAngle(argument, period, options.epsilon) : IntegerAngle.init;
        IntegerAngle[] angles;
        if (!fixed && !integer.width) {
            bool selectable;
            foreach (i, value; stmt.arguments) {
                auto scalar = gateScalar(value);
                if (scalar == GateScalar.invalid || scalar == GateScalar.complex_) return false;
                if (euler) angles ~= integerAngle(value, i == 0 && name != "u2" ? 4 : 2, options.epsilon / 4);
                selectable |= known(value) is null && (scalar == GateScalar.floating ||
                    euler && (fixedAngleWidth(value) || angles[i].width));
            }
            if (!selectable) return false;
        }
        if (!symbolicOperands(stmt)) return false;
        size_t[] temporary;
        scope(exit) foreach (offset; temporary) selections.remove(offset);
        auto operands = planGateOperands(stmt, true, temporary);
        auto replacement = appender!string;
        openRotationBlock(replacement, stmt);
        string selector;
        RotationParameter[] values;
        if (euler) values = captureEulerArguments(replacement, stmt, name, angles);
        else if (fixed) selector = writeFixedSelector(replacement, argument, fixed);
        else if (integer.width) selector = writeIntegerSelector(replacement, integer, period);
        else selector = program.source[argument.span.begin .. argument.span.end];
        replacement.put(operands.loop);
        foreach (lane; 0 .. operands.copies) {
            auto wires = operands.lane;
            if (!wires.length) foreach (operand; stmt.wires) wires ~= wireAt(operand, lane);
            if (euler) writeEulerRotation(replacement, stmt, name, wires, values);
            else {
                writeSelectedRotation(replacement, stmt.span, name, stmt.modifier, wires, period,
                                      options.epsilon, selector, fixed ? fixed : integer.width);
            }
        }
        if (operands.loop.length) replacement.put("}\n}\n");
        replacement.put("}");
        rotationEdits ~= Edit(stmt.span, replacement.data);
        return true;
    }

    static GateScalar gateScalar(Type type, size_t width) {
        switch (type) {
            case Type.int_, Type.uint_, Type.bool_, Type.bit: return GateScalar.integral;
            case Type.float_: return GateScalar.floating;
            case Type.angle: return width ? GateScalar.exactAngle : GateScalar.floating;
            case Type.complex_: return GateScalar.complex_;
            default: return GateScalar.invalid;
        }
    }

    GateScalar gateScalar(Expr expression) {
        auto value = known(expression);
        if (value !is null) {
            if (!value.finite || value.timing) return GateScalar.invalid;
            if (value.complexValue) return GateScalar.complex_;
            if (value.inPi) return GateScalar.exactAngle;
            return value.floatWidth ? GateScalar.floating : value.fractional ? GateScalar.rational : GateScalar.integral;
        }
        if (expression.kind == ExprKind.name) {
            auto binding = reads.get(expression, null);
            return binding is null || binding.dimensions.length ?
                GateScalar.invalid : gateScalar(binding.type, binding.valueWidth);
        }
        if (expression.kind == ExprKind.index) {
            auto source = arraySource(expression);
            if (source is null || !symbolicIndex(expression)) return GateScalar.invalid;
            auto indices = axes(expression.right);
            auto rank = source.dimensions.length;
            if (indices.length < rank || indices.length > rank + 1 || indices[0 .. rank].canFind!slice)
                return GateScalar.invalid;
            if (indices.length == rank) return gateScalar(source.type, source.valueWidth);
            return bitAddressable(source.type) && (source.array || source.valueWidth) ?
                GateScalar.integral : GateScalar.invalid;
        }
        if (expression.kind == ExprKind.cast_) {
            if (expression.castDimensions.length || gateScalar(expression.left) == GateScalar.invalid)
                return GateScalar.invalid;
            return gateScalar(expression.castType, castWidths.get(expression, 0));
        }
        if (expression.kind == ExprKind.call) {
            auto name = expression.text;
            if (name in externs || name == "sizeof") return GateScalar.invalid;
            auto first = gateScalar(expression.arguments[0]);
            if (first == GateScalar.invalid) return first;
            if (["real", "imag"].canFind(name)) return GateScalar.floating;
            if (["arccos", "arcsin", "arctan", "ceiling", "cos", "exp", "floor", "log", "sin", "sqrt", "tan"].canFind(name))
                return first == GateScalar.complex_ ? first : GateScalar.floating;
            if (name == "popcount") return first == GateScalar.integral ? first : GateScalar.invalid;
            auto second = gateScalar(expression.arguments[1]);
            if (second == GateScalar.invalid) return second;
            if (name == "pow") return gatePower(first, second, expression.arguments[1]);
            return max(first, second);
        }
        if (expression.kind == ExprKind.unary) {
            auto inner = gateScalar(expression.left);
            if (expression.text == "-") return inner;
            if (inner != GateScalar.invalid && expression.text == "!") return GateScalar.integral;
            if ((inner == GateScalar.integral || inner == GateScalar.exactAngle) && expression.text == "~") return inner;
            return GateScalar.invalid;
        }
        if (expression.kind != ExprKind.binary) return GateScalar.invalid;
        auto left = gateScalar(expression.left), right = gateScalar(expression.right);
        if (left == GateScalar.invalid || right == GateScalar.invalid) return GateScalar.invalid;
        if (expression.text == "**") return gatePower(left, right, expression.right);
        if (["+", "-", "*", "/", "%"].canFind(expression.text)) return max(left, right);
        if (["==", "!=", "<", "<=", ">", ">=", "&&", "||"].canFind(expression.text)) return GateScalar.integral;
        if (["<<", ">>"].canFind(expression.text) && right == GateScalar.integral &&
            (left == GateScalar.integral || left == GateScalar.exactAngle)) return left;
        if (["&", "|", "^"].canFind(expression.text) &&
            (left == GateScalar.integral || left == GateScalar.exactAngle) &&
            (right == GateScalar.integral || right == GateScalar.exactAngle)) return max(left, right);
        return GateScalar.invalid;
    }

    GateScalar gatePower(GateScalar base, GateScalar exponent, Expr power) {
        if (max(base, exponent) != GateScalar.integral) return max(base, exponent);
        auto value = known(power);
        return exactInteger(value) && value.value.numerator >= 0 ? GateScalar.integral : GateScalar.rational;
    }

    ParametricGate[] parametricRecipe(Statement stmt) {
        if (!options.hardware.flag.length || !stmt.arguments.length || stmt.modifiers.length) return [];
        string[] arguments;
        foreach (arg; stmt.arguments) {
            auto scalar = gateScalar(arg);
            if (scalar == GateScalar.invalid || scalar == GateScalar.complex_ ||
                scalar == GateScalar.exactAngle && known(arg) is null) return [];
            arguments ~= program.source[arg.span.begin .. arg.span.end];
        }
        auto name = canonicalName(stmt.name);
        if (stmt.wires.length == 2) return options.hardware.parametricPair(name, stmt.modifier, arguments);
        if (stmt.wires.length != 1) return [];
        if (!stmt.modifier.length) return options.hardware.parametricSingle(name, arguments);
        if (name != "gphase") return [];
        auto recipe = options.hardware.parametricSingle("p", arguments);
        if (stmt.modifier != "negctrl") return recipe;
        auto flip = ParametricGate("x", [], [], true);
        return flip ~ recipe ~ flip;
    }

    void visitParametric(ParametricGate[] recipe, Wire[] wires, Span span,
                         scope void delegate(string, string, Wire[], long) emit) {
        foreach (step; recipe) {
            Wire[] operands;
            if (!step.lanes.length) operands = wires;
            else foreach (i; step.lanes) operands ~= wires[i];
            if (!step.rebase) {
                emit(step.name, parametricLabel(step), operands, step.arguments.length ? -1 : 0);
                continue;
            }
            foreach (primitive; options.hardware.lower(step.name, "", [], operands, span)) {
                if (primitive.name == "gphase")
                    emit("gphase", format!"gphase(%s)"(unshadowedPhase(primitive.phase)), [], 0);
                else emit(primitive.name, primitiveLabel(primitive), primitive.wires, primitiveT(primitive));
            }
        }
    }

    Rational* phaseCoefficient(Expr expression, Binding variable) {
        Number* constant(Expr item, bool inPi) {
            auto value = known(item);
            return value !is null && !value.timing && !value.complexValue && !value.floatWidth &&
                !value.unsignedInt && (value.inPi == inPi || value.value.isZero()) ? value : null;
        }
        bool input(Expr item) { return item.kind == ExprKind.name && reads.get(item, null) is variable; }

        if (expression.kind == ExprKind.unary && expression.text == "-") {
            auto inner = phaseCoefficient(expression.left, variable);
            return inner is null ? null : (-*inner).boxed();
        }
        if (expression.kind != ExprKind.binary || !["+", "-", "*", "/"].canFind(expression.text)) return null;
        auto a = expression.left, b = expression.right;
        if (expression.text == "*") {
            if (input(a)) { if (auto factor = constant(b, true)) return factor.value.boxed(); }
            if (input(b)) { if (auto factor = constant(a, true)) return factor.value.boxed(); }
        }
        auto left = phaseCoefficient(a, variable), right = phaseCoefficient(b, variable);
        if (left is null && right is null) return null;
        switch (expression.text) {
            case "+", "-":
                if (left is null && constant(a, true) is null || right is null && constant(b, true) is null) return null;
                auto x = left is null ? Rational(0) : *left, y = right is null ? Rational(0) : *right;
                return (expression.text == "+" ? x + y : x - y).boxed();
            case "*":
                if (left !is null && right !is null) return null;
                auto factor = constant(left is null ? a : b, false);
                return factor is null ? null : ((left is null ? *right : *left) * factor.value).boxed();
            case "/":
                if (left is null || right !is null) return null;
                auto divisor = constant(b, false);
                return divisor is null || divisor.zero ? null : (*left / divisor.value).boxed();
            default: return null;
        }
    }

    GateDomain periodicGateDomain(Statement stmt, Binding binding) {
        if (binding.type != Type.int_ || binding.inferred.length || stmt.modifiers.length ||
            stmt.arguments.length != 1 || stmt.wires.canFind!(wire => wire.index !is null && !exactInteger(known(wire.index))))
            return GateDomain.init;
        auto period = rotationPeriod(stmt.name);
        if (!period) return GateDomain.init;
        auto coefficient = phaseCoefficient(stmt.arguments[0], binding);
        if (coefficient is null) return GateDomain.init;
        auto cycle = (*coefficient / Rational(period)).denominator;
        if (cycle > 1_000_000) return GateDomain.init;
        auto length = cycle.getDigit!ulong(0);
        auto width = binding.valueWidth ? binding.valueWidth : 64;
        if (width <= 21 && length - 1 >= (1UL << (width - 1))) return GateDomain.init;
        string selector;
        if (length == 1) selector = "0";
        else if ((length & (length - 1)) == 0) {
            size_t bits;
            for (auto remaining = length - 1; remaining; remaining >>= 1) ++bits;
            selector = format!"uint[%s](%s)"(bits, binding.name);
        } else {
            // Reduce before widening the residue so even a source integer
            // larger than 64 bits keeps its full value during the remainder.
            selector = format!"((int[64](%s %% %s)+%s) %% %s)"(binding.name, length, length, length);
        }
        return GateDomain(binding, length, selector, false, false, null, true);
    }

    static GateDomain gateDomain(Binding binding, Span span) {
        if (binding.runtimeAliasParts.length)
            throw new SynthesisError(span, "a runtime bit alias needs specialization of its expressions");
        auto selector = binding.name;
        if (binding.type == Type.bit && binding.array) selector = "uint(" ~ selector ~ ")";
        if (binding.type == Type.angle && binding.valueWidth) selector = format!"uint(bit[%s](%s))"(binding.valueWidth, selector);
        if (binding.iterator && (integerType(binding.type) || binding.type == Type.float_ || binding.type == Type.angle) &&
            binding.domain.known && binding.domain.complete)
            return GateDomain(binding, binding.domain.length, selector, true);
        if (!binding.array && (binding.type == Type.bit || binding.type == Type.bool_) && binding.inferred.length != 1)
            return GateDomain(binding, 2, binding.name, false, true);
        if (binding.inferred.length)
            return GateDomain(binding, binding.inferred.length, selector, false, false, binding.inferred);
        auto width = binding.type == Type.bit ? binding.size : binding.valueWidth;
        if (binding.dimensions.length || !width || width > 20 ||
            ![Type.int_, Type.uint_, Type.bit, Type.angle].canFind(binding.type))
            throw new SynthesisError(span, "gate needs a finite classical domain");
        return GateDomain(binding, 1UL << width, selector);
    }

    static Number* gateNumber(GateDomain domain, ulong index, Span span) {
        auto binding = domain.binding;
        if (domain.inferred.length) return domain.inferred[cast(size_t)index];
        if (domain.loopValues) return iteratorValue(binding, binding.domain.at(index), span);
        auto value = BigInt(index) - (binding.type == Type.int_ && !domain.residues ? domain.length / 2 : 0);
        if (binding.type == Type.angle) return fromAngleBits(value, binding.valueWidth);
        return stored(binding, new Number(Rational(value, BigInt(1))));
    }

    void validateBroadcast(Statement stmt, size_t copies) {
        foreach (operand; stmt.wires) {
            auto alias_ = operand.index is null && requireBinding(operand).wireView.length > 1;
            auto selection = selections.get(operand.span.begin, []).length > 1;
            if (!alias_ && !selection) continue;
            foreach (i; 0 .. copies) {
                size_t[] ids;
                foreach (item; stmt.wires) {
                    auto id = wireAt(item, i).id;
                    if (ids.canFind(id)) throw new Diagnostic(stmt.span, "overlapping gate operands");
                    ids ~= id;
                }
            }
            return;
        }
        Wire[] first;
        bool[] moves;
        foreach (operand; stmt.wires) {
            first ~= wireAt(operand, 0);
            moves ~= operand.index is null && requireBinding(operand).size > 1;
        }
        foreach (i, wire; first) {
            foreach (j, other; first[0 .. i]) {
                bool overlap = wire.id == other.id;
                if (moves[i] && !moves[j])
                    overlap = other.id >= wire.id && other.id - wire.id < copies;
                else if (!moves[i] && moves[j])
                    overlap = wire.id >= other.id && wire.id - other.id < copies;
                if (overlap) throw new Diagnostic(stmt.span, "overlapping gate operands");
            }
        }
    }

    Angle[] gateAngles(Statement stmt, Shot shot = null) {
        Angle[] angles;
        const customGate = stmt.name in poweredDefinitions;
        foreach (i, arg; stmt.arguments) {
            auto value = known(arg, shot);
            if (value !is null && value.timing) throw new SynthesisError(arg.span, "gate angle cannot be a duration");
            if (value !is null && value.complexValue) throw new SynthesisError(arg.span, "gate angle needs a real value");
            if (value !is null && !value.finite) throw new SynthesisError(arg.span, "gate angle needs a finite value");
            Angle angle;
            if (value !is null && (value.inPi || value.value.isZero())) angle = Angle(value.value);
            else {
                auto radians = value is null ? numericValue(arg, shot) : asDouble(value);
                if (!isFinite(radians))
                    throw new SynthesisError(arg.span, "expected a finite constant rotation angle");
                angle = angleFromRadians(radians);
            }
            // A user gate may divide or otherwise transform its arguments
            // before they reach an operation with a known period.
            angles ~= customGate is null ? angle.reduced(rotationPeriod(stmt.name, i)) : angle;
        }
        return angles;
    }

    GateArguments gateArguments(Statement stmt, Shot shot = null, ProofBudget matrixBudget = null) {
        auto angles = gateAngles(stmt, shot);
        if (!stmt.modifiers.length) return GateArguments(angles);
        Matrix base;
        if (auto custom = stmt.name in poweredDefinitions) {
            if (matrixBudget is null) matrixBudget = new ProofBudget(options.maxInlineStatements);
            try { base = gateMatrix(*custom, angles, matrixBudget); }
            catch (AnalysisUnavailable) {
                throw new SynthesisError(stmt.span, "powered gate needs finite iterations within --max-inline-statements");
            }
        } else if (poweredMatrixGate(stmt.name)) base = unitary(stmt.name);
        auto transform = phaseTransform(stmt.modifiers, shot);
        if (base.size > 2) {
            try {
                return GateArguments(angles, transformEigenphases(base, (phase) => transform(Angle(phase)).numeric()));
            } catch (EigenphaseError exc) {
                throw new SynthesisError(stmt.span, exc.msg);
            }
        }
        return GateArguments(poweredEuler(stmt, angles, base, transform));
    }

    static Angle angleFromRadians(double radians) {
        double step = cast(double)PI / 4;
        auto turns = round(radians / step);
        if (abs(turns) <= 1_000_000 && radians == turns * step)
            return Angle(Rational(cast(long)turns) / Rational(4));
        return Angle(radians);
    }

    Matrix gateMatrix(PoweredDefinition definition, Angle[] arguments, ProofBudget budget) {
        auto shot = new Shot();
        foreach (i, binding; definition.parameters) {
            auto angle = arguments[i];
            shot.values[binding] = angle.exact ? new Number(angle.turnsOfPi, true, true) : floatingNumber(angle.numeric());
        }
        auto matrix = Matrix.identity(1UL << definition.wires.length);
        void apply(Statement[] body) {
            foreach (item; body) {
                budget.spend(1);
                if (item.op == Op.block) {
                    apply(item.body);
                    continue;
                }
                if (item.op == Op.for_) {
                    auto iterations = domain(item, shot, budget.remaining);
                    if (!iterations.known || !iterations.complete || iterations.length > budget.remaining)
                        throw new AnalysisUnavailable();
                    auto iterator = destinations[item];
                    foreach (i; 0 .. iterations.length) {
                        budget.spend(1);
                        setIteration(shot, iterator, iterations, i, item.span);
                        apply(item.body);
                    }
                    continue;
                }
                if (item.op != Op.gate) continue;
                if (matrix.size > 4) {
                    auto entries = matrix.size * matrix.size;
                    if (entries > budget.remaining)
                        throw new SynthesisError(item.span, "powered gate body exceeds the matrix budget from --max-inline-statements");
                    budget.spend(entries);
                }
                auto arguments = gateArguments(item, shot, budget);
                double[] parameters;
                foreach (angle; arguments.angles) {
                    auto radians = angle.numeric();
                    if (!isFinite(radians)) throw new SynthesisError(item.span, "powered gate needs finite angles");
                    parameters ~= radians;
                }
                Matrix operation;
                if (arguments.matrix.size) {
                    operation = arguments.matrix;
                } else if (item.modifiers.length) {
                    operation = withPhase(unitary("u3", parameters[0 .. 3]), parameters[3]);
                } else if (item.name == "gphase") {
                    if (!item.modifier.length) {
                        matrix = withPhase(matrix, parameters[0]);
                        continue;
                    }
                    operation = Matrix.identity(2);
                    auto phase = cis(parameters[0]);
                    const index = item.modifier == "ctrl" ? 1 : 0;
                    operation.at(index, index) = phase;
                } else if (auto other = item.name in poweredDefinitions) {
                    operation = gateMatrix(*other, arguments.angles, budget);
                } else operation = unitary(item.name, parameters);
                if (item.modifier.length && item.name != "gphase")
                    operation = controlled(operation, item.modifier == "negctrl");
                size_t[] wires;
                foreach (operand; item.wires)
                    foreach (i, wire; definition.wires)
                        if (operand.name == wire) wires ~= i;
                matrix = operation.placed(definition.wires.length, wires) * matrix;
            }
        }
        apply(definition.body);
        return matrix;
    }

    Angle delegate(Angle) phaseTransform(GateModifier[] modifiers, Shot shot = null) {
        struct Exponent { double value; Rational* exact; }
        Exponent[] exponents;
        foreach_reverse (mod; modifiers) {
            if (mod.name == "inv") continue;
            auto value = known(mod.parameter, shot);
            if (value !is null && (value.timing || value.complexValue))
                throw new SynthesisError(mod.span, "gate power needs a real exponent");
            auto exponent = value is null ? numericValue(mod.parameter, shot) : asDouble(value);
            if (!isFinite(exponent)) throw new SynthesisError(mod.span, "gate power needs a finite exponent");
            auto exact = value !is null && !value.inPi ? &value.value : doubleRational(exponent).boxed();
            exponents ~= Exponent(exponent, exact);
        }

        Angle transform(Angle phase) {
            size_t i;
            foreach_reverse (mod; modifiers) {
                if (mod.name == "inv") {
                    phase = phase.negated();
                    continue;
                }
                auto exponent = exponents[i++];
                if (!exponent.value) {
                    phase = Angle(Rational(0));
                } else if (phase.exact) {
                    phase = Angle(principalAngle(phase).turnsOfPi * *exponent.exact);
                } else {
                    auto lifted = principalPhase(phase.numeric()) * exponent.value;
                    if (!isFinite(lifted)) throw new SynthesisError(mod.span, "gate power angle is out of range");
                    phase = Angle(lifted);
                }
            }
            return phase;
        }

        return &transform;
    }

    static double principalPhase(double phase) {
        enum pi = cast(double)PI;
        auto principal = Angle(phase).reduced(2).radians;
        return principal <= -pi ? pi : principal;
    }

    static Angle principalAngle(Angle angle) {
        if (!angle.exact) return Angle(principalPhase(angle.radians));
        auto reduced = angle.reduced(2);
        return reduced.turnsOfPi == Rational(-1) ? Angle(Rational(1)) : reduced;
    }

    Angle[] diagonalPhases(Statement stmt, Angle[] angles, Matrix base) {
        if ((eulerGate(stmt.name) || stmt.name == "cu") && stmt.name != "u2" && angles[0].exact &&
            angles[0].turnsOfPi.isInteger() &&
            angles[0].turnsOfPi.numerator % 2 == 0) {
            auto phase = stmt.name == "U" ? Angle(Rational(0)) : angles[0].half();
            if (stmt.name == "cu") phase = phase.add(angles[3]);
            return [phase, phase.add(angles[1]).add(angles[2])];
        }
        if (base.size && base.at(0, 1) == Complex64(0, 0) && base.at(1, 0) == Complex64(0, 0))
            return [angleFromRadians(arg(base.at(0, 0))), angleFromRadians(arg(base.at(1, 1)))];
        return [];
    }

    Angle[] poweredEuler(Statement stmt, Angle[] angles, Matrix base, scope Angle delegate(Angle) transform) {
        auto diagonal = diagonalPhases(stmt, angles, base);
        if (diagonal.length) {
            auto zero = Angle(Rational(0));
            auto a = transform(diagonal[0]).reduced(2), b = transform(diagonal[1]).reduced(2);
            return [zero, zero, b.add(a.negated()).reduced(2), a];
        }
        if (!base.size) {
            double[] original;
            foreach (angle; angles) original ~= angle.numeric();
            base = stmt.name == "cu" ? withPhase(unitary("u3", original[0 .. 3]), original[3]) :
                                      unitary(stmt.name, original);
        }
        auto result = euler(transformEigenphases(base, (phase) => transform(Angle(phase)).numeric()));
        Angle[] output;
        foreach (value; [result.theta, result.phi, result.lambda, result.phase])
            output ~= angleFromRadians(value);
        return output;
    }

    Primitive[] decompose(Statement stmt, GateArguments arguments, Wire[] wires, bool logical = false) {
        if (arguments.matrix.size) {
            Primitive[] operations;
            lowerMatrix(arguments.matrix, stmt.modifier, wires, options.maxInlineStatements, stmt.span,
                        (name, modifier, angles, operands) {
                operations ~= lowerGate(name, modifier, angles, operands, stmt.span, logical);
                if (operations.length > 1_000_000)
                    throw new SynthesisError(stmt.span, "compiled output exceeds one million operations");
            });
            return operations;
        }
        auto angles = arguments.angles;
        if (!stmt.modifiers.length) return lowerGate(canonicalName(stmt.name), stmt.modifier, angles, wires, stmt.span, logical);
        Primitive[] result;
        if (angles[0].numeric()) {
            result = lowerGate("u3", stmt.modifier, angles[0 .. 3], wires, stmt.span, logical);
        } else {
            auto phase = angles[1].add(angles[2]);
            if (phase.numeric()) result = lowerGate("p", stmt.modifier, [phase], wires, stmt.span, logical);
        }
        if (angles[3].numeric())
            result ~= lowerGate("gphase", stmt.modifier, angles[3 .. 4],
                                stmt.modifier.length ? wires[0 .. 1] : [], stmt.span, logical);
        return result;
    }

    Primitive[] lowerGate(string name, string modifier, Angle[] angles, Wire[] wires, Span span, bool logical) {
        if (options.hardware.flag.length && !logical)
            return options.hardware.lower(name, modifier, angles, wires, span);
        auto synthesis = Synthesis([], span, approximation);
        const fixedClifford = !modifier.length && cliffordNames.canFind(name);
        if (fixedClifford && options.basis !is null)
            return options.basis.translate(Primitive(name, wires));
        if (fixedClifford && nonstandardCliffords.canFind(name)) {
            if (canonical is null) canonical = new CliffordBasis(["h", "s", "sdg", "cx"]);
            return canonical.translate(Primitive(name, wires));
        }
        synthesis.lower(name, modifier, angles, wires);
        if (options.basis is null) return synthesis.operations;
        Primitive[] translated;
        foreach (primitive; synthesis.operations) translated ~= options.basis.translate(primitive);
        return translated;
    }

    void countRawGate(Statement stmt, Bound copies, ref Bound[string] counts) {
        addGate(counts, stmt.name, stmt.wires.length, copies);
        Wire[] wires;
        foreach (i; 0 .. stmt.wires.length) wires ~= Wire(i, "");
        try {
            foreach (primitive; decompose(stmt, gateArguments(stmt), wires))
                if (primitive.name == "t" || primitive.name == "tdg") add(counts, "t-count", copies);
        } catch (SynthesisError) {
            add(counts, "t-count", Bound(0, 0, true));
        }
    }

    string wireTemporary() {
        if (!rangeIndexPrefix.length) {
            rangeIndexPrefix = "__qasmviz_lane_";
            while (program.source.canFind(rangeIndexPrefix)) rangeIndexPrefix ~= "_";
        }
        return format!"%s%s"(rangeIndexPrefix, wireTemporaries++);
    }

    WireRange captureWireRange(Reference operand, string width, string stem) {
        auto parts = operand.index.arguments;
        auto first = stem ~ "_first", step = stem ~ "_step", last = stem ~ "_last";
        string text(Expr item) { return program.source[item.span.begin .. item.span.end]; }
        auto opening = appender!string();
        opening.put("int " ~ step ~ " = " ~ (parts[1] is null ? "1" : "int(" ~ text(parts[1]) ~ ")") ~ ";\n");
        void endpoint(string name, Expr expression, string forward, string backward) {
            if (expression is null) {
                opening.put(format!"int %s = %s;\nif (%s < 0) { %s = %s; }\n"(name, forward, step, name, backward));
            } else {
                opening.put(format!"int %s = int(%s);\nif (%s < 0) { %s += %s; }\n"(name, text(expression), name, name, width));
            }
        }
        endpoint(first, parts[0], "0", width ~ " - 1");
        endpoint(last, parts[2], width ~ " - 1", "0");
        return WireRange(opening.data, first, step, last);
    }

    string wireExtent(Binding binding) {
        if (!binding.runtimeAliasParts.length || binding.minimumAliasSize == binding.size)
            return format!"%s"(binding.size);
        if (binding.runtimeWireExtent.length) return binding.runtimeWireExtent;
        auto setup = appender!string;
        string[] lengths;
        foreach (part; binding.runtimeAliasParts) {
            if (part.index is null) lengths ~= wireExtent(operands[part.span.begin]);
            else if (!slice(part.index)) lengths ~= "1";
            else if (part.index.kind == ExprKind.set) lengths ~= format!"%s"(part.index.arguments.length);
            else if (auto fixed = part.span.begin in selections) lengths ~= format!"%s"(fixed.length);
            else {
                if (!symbolicIndex(part.index))
                    throw new SynthesisError(part.span, "runtime alias length requires side-effect-free endpoints");
                auto range = captureWireRange(part, wireExtent(operands[part.span.begin]), wireTemporary());
                setup.put(range.setup);
                lengths ~= range.length;
            }
        }
        auto extent = wireTemporary();
        setup.put(format!"int %s = %s;\n"(extent, lengths.join(" + ")));
        auto end = binding.aliasEnd;
        wireExtentEdits ~= Edit(Span(end, end), "\n" ~ setup.data);
        return binding.runtimeWireExtent = extent;
    }

    GateOperands planAliasBroadcast(Statement stmt) {
        GateOperands plan;
        auto setup = appender!string;
        auto laneSetup = appender!string;
        auto lane = wireTemporary(), copies = wireTemporary();
        setup.put(format!"{\nint %s = 1;\n"(copies));
        bool[string] used;
        foreach (i, operand; stmt.wires) {
            auto original = program.source[operand.span.begin .. operand.span.end];
            if (original in used) throw new Diagnostic(stmt.span, "overlapping gate operands");
            used[original] = true;
            auto binding = requireBinding(operand);
            auto width = operandWidth(operand, Type.qubit);
            plan.minimum = max(plan.minimum, cast(size_t)width.lower);
            plan.maximum = max(plan.maximum, cast(size_t)width.upper);
            if (width.upper == 1 && (operand.index is null ? !binding.array : !slice(operand.index))) {
                plan.lane ~= Wire(size_t.max - i, original);
                continue;
            }
            auto view = operand.name;
            string extent;
            if (operand.index is null) extent = wireExtent(binding);
            else {
                view = wireTemporary();
                if (width.lower == width.upper) extent = format!"%s"(width.upper);
                else {
                    auto range = captureWireRange(operand, wireExtent(binding), view);
                    setup.put(range.setup);
                    original = range.reference(operand.name);
                    extent = range.length;
                }
                setup.put(format!"let %s = %s;\n"(view, original));
            }
            string index;
            if (width.lower != width.upper) {
                index = wireTemporary();
                laneSetup.put(format!"int %s = %s;\nif (%s == 1) { %s = 0; }\n"(index, lane, extent, index));
            } else index = width.upper == 1 ? "0" : lane;
            if (width.upper > 1) setup.put(format!"if (%s > %s) { %s = %s; }\n"(extent, copies, copies, extent));
            plan.lane ~= Wire(size_t.max - i, view ~ "[" ~ index ~ "]");
        }
        setup.put(format!"for int %s in [0:%s - 1] {\n"(lane, copies));
        setup.put(laneSetup.data);
        plan.loop = setup.data;
        return plan;
    }

    GateOperands planGateOperands(Statement stmt, bool symbolic, ref size_t[] temporary) {
        if (symbolic && stmt.wires.canFind!(operand => runtimeAliasVector(operand))) return planAliasBroadcast(stmt);
        size_t[string] symbols;
        GateOperands plan;
        string lane;
        Wire symbolicWire(string name) {
            if (name !in symbols) symbols[name] = size_t.max - symbols.length;
            return Wire(symbols[name], name);
        }
        Wire[] symbolicSet(Reference operand, Binding binding) {
            Wire[] selected;
            bool[size_t] used;
            foreach (item; operand.index.arguments) {
                Wire wire;
                try { wire = boundWire(binding, arrayIndex(item, binding.size, null)); }
                catch (AnalysisUnavailable) {
                    auto index = program.source[item.span.begin .. item.span.end];
                    wire = symbolicWire(operand.name ~ "[" ~ index ~ "]");
                }
                if (wire.id in used) throw new Diagnostic(item.span, "duplicate index in bit or qubit selection");
                used[wire.id] = true;
                selected ~= wire;
            }
            return selected;
        }
        foreach (operand; stmt.wires) {
            auto offset = operand.span.begin;
            auto binding = requireBinding(operand);
            const runtimeView = binding.runtimeAliasParts.length != 0;
            if (runtimeView && (!symbolic || (operand.index is null ? binding.array : operand.index.kind == ExprKind.range)))
                throw new SynthesisError(operand.span, "gate on a runtime qubit alias needs scalar operands or a fixed index set");
            size_t width = operand.index is null ? binding.size : 1;
            if (slice(operand.index)) {
                if (offset !in selections) {
                    try {
                        selections[offset] = selectedWires(operand, binding, null);
                    } catch (AnalysisUnavailable) {
                        if (!symbolic)
                            throw new SynthesisError(operand.span, "gate selection needs finite classical indices");
                        if (operand.index.kind == ExprKind.set) selections[offset] = symbolicSet(operand, binding);
                        else {
                            if (!plan.loop.length) {
                                lane = wireTemporary();
                                auto range = captureWireRange(operand, format!"%s"(binding.size), lane);
                                plan.loop = "{\n" ~ range.setup ~
                                    format!"for int %s in [%s:%s:%s] {\n"(lane, range.first, range.step, range.last);
                                plan.maximum = binding.size;
                            }
                            selections[offset] = [symbolicWire(operand.name ~ "[" ~ lane ~ "]")];
                        }
                    }
                    temporary ~= offset;
                }
                width = selections[offset].length;
            } else if (runtimeView || symbolic && operand.index !is null && known(operand.index) is null) {
                selections[offset] = [symbolicWire(program.source[offset .. operand.span.end])];
                temporary ~= offset;
            }
            if (width != 1) {
                if (plan.copies != 1 && plan.copies != width)
                    throw new SelectionShapeError(stmt.span, "gate broadcast widths do not match");
                plan.copies = width;
            }
        }
        validateBroadcast(stmt, plan.copies);
        return plan;
    }

    string lower(Statement stmt, ref Bound[string] counts, bool symbolic = false, ParametricGate[] recipe = null) {
        size_t[] temporary;
        scope(exit) foreach (offset; temporary) selections.remove(offset);
        auto operands = planGateOperands(stmt, symbolic, temporary);
        if (!targeted) {
            countRawGate(stmt, Bound(operands.copies, operands.copies), counts);
            return "";
        }
        auto arguments = recipe.length ? GateArguments.init : gateArguments(stmt);
        auto replacement = appender!string;
        void emit(string name, string label, Wire[] operands, long weight) {
            if (++emitted > 1_000_000)
                throw new SynthesisError(stmt.span, "compiled output exceeds one million operations");
            if (name == "gphase") {
                replacement.put(label ~ ";\n");
                return;
            }
            string[] names;
            foreach (wire; operands) names ~= wire.text;
            replacement.put(format!"%s %s;\n"(label, names.join(", ")));
            if (weight < 0) {
                add(counts, "t-count", 0);
                counts["t-count"].unknownUpper = true;
            } else if (weight) add(counts, "t-count", cast(ulong) weight);
            if (options.sqrtT) {
                if (sqrtTGate(name)) add(counts, "st-count", 1);
                if (weight || sqrtTGate(name)) add(counts, "weighted-t-count",
                    sqrtTGate(name) ? sqrtTWeight : cast(ulong)weight);
            }
            addGate(counts, name, operands.length, 1);
            addedGates = true;
            if (nonstandardCliffords.canFind(name) || namedTargetGates.canFind(name)) definitionsNeeded[name] = true;
        }
        foreach (i; 0 .. operands.copies) {
            auto wires = operands.lane;
            if (!wires.length) foreach (operand; stmt.wires) wires ~= wireAt(operand, i);
            if (recipe.length) {
                visitParametric(recipe, wires, stmt.span, &emit);
                continue;
            }
            auto operations = decompose(stmt, arguments, wires);
            if (!operations.length) return "";
            foreach (primitive; operations) {
                if (primitive.name == "gphase") {
                    emit("gphase", format!"gphase(%s)"(unshadowedPhase(primitive.phase)), [], 0);
                } else emit(primitive.name, primitiveLabel(primitive), primitive.wires, primitiveT(primitive));
            }
        }
        if (!operands.loop.length) return replacement.data;
        foreach (ref bound; counts) {
            bound.lower = bound.lower > ulong.max / operands.minimum ? ulong.max : bound.lower * operands.minimum;
            if (bound.upper > ulong.max / operands.maximum) bound.unknownUpper = true;
            else bound.upper *= operands.maximum;
        }
        return operands.loop ~ replacement.data ~ "}\n}\n";
    }

    static JSONValue fraction(Quadratic value) {
        if (!value.root.isZero()) return JSONValue(null);
        JSONValue integer(BigInt number) {
            return number < long.min || number > long.max ? JSONValue(format!"%s"(number)) : JSONValue(number.toLong());
        }
        return JSONValue(["numerator": integer(value.rational.numerator),
                          "denominator": integer(value.rational.denominator)]);
    }

    void countBasedDepthBounds(bool serial) {
        auto total = Bound.init;
        foreach (name; ["gate-count", "measurements", "resets", "delays"]) {
            auto bound = result.counts.get(name, Bound.init);
            total.lower = saturatedAdd(total.lower, bound.lower);
            total.unknownUpper |= bound.unknownUpper || bound.upper > ulong.max - total.upper;
            total.upper = saturatedAdd(total.upper, bound.upper);
        }
        auto t = result.counts.get("t-count", Bound.init);
        auto two = result.counts.get("2q-count", Bound.init);
        if (options.sqrtT) foreach (prefix; ["st", "weighted-t"]) {
            auto bound = result.counts.get(prefix ~ "-count", Bound.init);
            if (!serial) bound.lower = 0;
            if (prefix ~ "-depth" !in result.depthBounds) result.depthBounds[prefix ~ "-depth"] = bound;
        }
        if (!serial) total.lower = t.lower = two.lower = 0;
        foreach (name, bound; ["depth": total, "t-depth": t, "2q-depth": two])
            if (name !in result.depthBounds) result.depthBounds[name] = bound;
    }

    const(string)[] depthNames() const {
        static immutable names = ["depth", "t-depth", "2q-depth", "st-depth", "weighted-t-depth"];
        return options.sqrtT ? names : names[0 .. 3];
    }

    size_t[] guardBits(Expr expression, Shot shot) {
        size_t[] result;
        if (expression is null) return result;
        if (expression.kind == ExprKind.call && expression.text == "sizeof") return [];
        if (expression.kind == ExprKind.name || expression.kind == ExprKind.index && expression.left.kind == ExprKind.name) {
            auto binding = reads.get(expression.kind == ExprKind.name ? expression : expression.left, null);
            if (binding is null) return [];
            if (expression.kind == ExprKind.index) result ~= guardBits(expression.right, shot);
            if (binding.immutableValue) return result;
            if (shot !is null && shot.exact is null && binding.iterator && binding.domain.known &&
                binding.domain.complete && shot.values.get(binding, null) !is null)
                return result; // A statically enumerated iterator has no readout dependency.
            if (shot !is null && expression.kind == ExprKind.name)
                if (auto projection = binding in shot.integerOutcomes) return projection.keys;
            if (binding.bitView.length || binding.type == Type.bit && binding.runtimeAliasParts.length) {
                auto operand = expression.kind == ExprKind.name ? Reference.init :
                    Reference(expression.span, expression.text, expression.right);
                auto offsets = readoutOffsets(operand, binding, shot);
                foreach (offset; offsets) {
                    auto address = bitAddress(binding, offset, shot);
                    if (!address.register_.immutableValue) result ~= address.key;
                }
                return result;
            }
            if (binding.dimensions.length) {
                if (expression.kind == ExprKind.index) {
                    auto offset = elementAddress(axes(expression.right), binding, shot);
                    return result ~ [binding.readySlot + offset];
                }
                if (binding.cells > 4096) throw new AnalysisUnavailable();
                foreach (i; 0 .. binding.cells) result ~= binding.readySlot + i;
                return result;
            }
            if (expression.kind == ExprKind.index && binding.type == Type.bit) {
                if (slice(expression.right)) {
                    foreach (offset; selectionOffsets(expression.right, binding.size, shot))
                        result ~= binding.readySlot + offset;
                    return result;
                }
                return result ~ [binding.readySlot + offsetOf(
                    Reference(expression.span, expression.text, expression.right), binding, shot)];
            }
            if (binding.size > 4096) throw new AnalysisUnavailable();
            foreach (i; 0 .. binding.size) result ~= binding.readySlot + i;
            return result;
        }
        result ~= guardBits(expression.left, shot);
        result ~= guardBits(expression.right, shot);
        foreach (arg; expression.arguments) result ~= guardBits(arg, shot);
        return result;
    }

    size_t[] affected(Statement stmt, bool budgeted = false) {
        if (auto prior = stmt in effectSets) {
            if (budgeted) spendSchedule((*prior).length);
            return *prior;
        }
        bool[size_t] set;
        auto statics = new Shot();
        void add(Statement item, bool inBox = false) {
            if (budgeted) spendSchedule();
            if (item.op == Op.alias_ || item.op == Op.nop && !inBox) return;
            inBox |= item.op == Op.box;
            if ((item.op == Op.barrier || item.op == Op.delay) && !item.wires.length) {
                if (budgeted) spendSchedule(result.width);
                foreach (wire; 0 .. result.width) set[wire] = true;
            }
            foreach (operand; item.wires) {
                auto binding = operands[operand.span.begin];
                if (budgeted) chargeWires(operand, binding);
                try {
                    foreach (wire; runtimeWires(operand, statics)) set[wire] = true;
                } catch (AnalysisUnavailable) {
                    if (binding.runtimeAliasParts.length) {
                        if (budgeted) spendSchedule(result.width);
                        foreach (wire; 0 .. result.width) set[wire] = true;
                    } else if (binding.wireView.length) {
                        if (budgeted) spendSchedule(binding.size);
                        foreach (wire; binding.wireView) set[wire.id] = true;
                    } else {
                        if (budgeted) spendSchedule(binding.size);
                        foreach (wire; binding.first .. binding.first + binding.size) set[wire] = true;
                    }
                }
            }
            foreach (child; item.body) add(child, inBox);
            foreach (child; item.alternative) add(child, inBox);
            foreach (arm; item.cases) foreach (child; arm.body) add(child, inBox);
        }
        add(stmt);
        return effectSets[stmt] = set.keys;
    }

    void syncGuard(Statement stmt, Shot shot) {
        if (shot.exact is null) return;
        auto wires = affected(stmt);
        if (stmt in terminationPoints) {
            // A guard that can end the program also controls later gates outside its scope.
            wires = new size_t[result.width];
            foreach (i, ref wire; wires) wire = i;
        }
        shot.clock.sync(wires, guardBits(stmt.value, shot));
    }

    Layer[] gateLayers(size_t[] actual, Primitive[] lowered, bool tUnknown = false) {
        Layer[] layers;
        if (!targeted || tUnknown) {
            // The raw gate contributes one logical layer. Use its known
            // decomposition only for the weighted T schedule.
            layers ~= Layer(actual, [1, 0, cast(ulong)(actual.length == 2)], tUnknown,
                            tUnknown || !lowered.length ? 0b111 : 0b101);
        }
        foreach (primitive; lowered) {
            if (primitive.name == "gphase") continue;
            size_t[] wires;
            foreach (wire; primitive.wires) wires ~= wire.id;
            auto cost = primitiveT(primitive);
            auto weight = cost < 0 ? 0UL : cast(ulong) cost;
            layers ~= targeted ? Layer.operation(wires, weight, cost < 0, sqrtTGate(primitive.name)) : Layer(wires, [0, weight, 0], false, 0b010);
        }
        return layers;
    }

    void spendSchedule(size_t amount = 1) {
        if (amount > scheduleWork) throw new AnalysisUnavailable();
        scheduleWork -= amount;
    }

    size_t[] timedWires(Statement stmt, Shot statics, bool budgeted = false) {
        if (!stmt.wires.length) return affected(stmt, budgeted);
        size_t[] wires;
        foreach (operand; stmt.wires) wires ~= runtimeWires(operand, statics, budgeted);
        return wires;
    }

    size_t[] scheduledWires(ScheduleNode[] first, ScheduleNode[] second = null, bool[size_t] touched = null) {
        void add(size_t[] wires) {
            spendSchedule(wires.length);
            foreach (wire; wires) touched[wire] = true;
        }
        foreach (branch; [first, second])
            foreach (node; branch) {
                add(node.wires);
                foreach (layer; node.layers) add(layer.wires);
            }
        return touched.keys;
    }

    struct BitRead {
        size_t key;
        bool positive = true;
        bool valid;
    }

    ScalarOutcomes scalarOutcomes(Expr expression, Shot statics, ref size_t remaining) {
        if (!remaining || expression is null) return ScalarOutcomes.init;
        --remaining;
        if (expression.kind == ExprKind.binary) {
            auto left = scalarOutcomes(expression.left, statics, remaining);
            if (!left.valid()) return ScalarOutcomes.init;
            return combineOutcomes(expression.span, expression.text, left,
                                   scalarOutcomes(expression.right, statics, remaining), expression);
        }
        const builtin = expression.kind == ExprKind.call && expression.text !in externs;
        if (builtin && expression.arguments.length == 2 && ["rotl", "rotr", "mod", "pow"].canFind(expression.text)) {
            auto left = scalarOutcomes(expression.arguments[0], statics, remaining);
            auto right = scalarOutcomes(expression.arguments[1], statics, remaining);
            auto operation = expression.text == "mod" ? "%" : expression.text == "pow" ? "**" : expression.text;
            return combineOutcomes(expression.span, operation, left, right);
        }
        const count = builtin && expression.text == "popcount" && expression.arguments.length == 1;
        if (count || expression.kind == ExprKind.unary || expression.kind == ExprKind.cast_) {
            auto operand = scalarOutcomes(count ? expression.arguments[0] : expression.left, statics, remaining);
            if (!operand.valid()) return operand;
            auto width = castWidths.get(expression, 0);
            operand.values = operand.values.dup;
            foreach (ref value; operand.values) {
                if (count) value = bitOperation(expression.text, value);
                else if (expression.kind == ExprKind.unary) value = unaryNumber(expression.text, value);
                else value = castNumber(value, expression.castType, width);
                if (value is null) return ScalarOutcomes.init;
            }
            return operand;
        }
        if (auto constant = known(expression, statics)) return ScalarOutcomes([], [constant]);
        auto binding = reads.get(expression.kind == ExprKind.index ? expression.left : expression, null);
        if (binding is null || binding.immutableValue) return ScalarOutcomes.init;
        if (integerType(binding.type) && expression.kind == ExprKind.name)
            return statics.integerOutcomes.get(binding, ScalarOutcomes.init);
        if (binding.type != Type.bit && binding.type != Type.bool_) return ScalarOutcomes.init;
        auto zero = new Number(Rational(0)), one = new Number(Rational(1));
        if (binding.dimensions.length) {
            auto position = axes(expression.right);
            if (binding.type != Type.bit || binding.valueWidth || position.length != binding.dimensions.length ||
                arraySlice(position, binding.dimensions.length)) return ScalarOutcomes.init;
            auto offset = elementAddress(position, binding, statics);
            auto key = binding.readySlot + offset;
            return priorBit(key, statics, zero, one);
        }
        if (binding.type == Type.bit && (expression.kind == ExprKind.index && slice(expression.right) ||
                                         expression.kind == ExprKind.name && binding.size > 1))
            return registerOutcomes(expression, binding, statics);
        size_t index;
        if (expression.kind == ExprKind.index) {
            if (slice(expression.right)) return ScalarOutcomes.init;
            index = offsetOf(Reference(expression.span, expression.text, expression.right), binding, statics);
        } else if (binding.size != 1) return ScalarOutcomes.init;
        if (expression.kind == ExprKind.name && binding.type == Type.bit && !binding.bitView.length) {
            zero = stored(binding, zero);
            one = stored(binding, one);
        }
        auto key = bitAddress(binding, index, statics).key;
        return priorBit(key, statics, zero, one);
    }

    ScalarOutcomes registerOutcomes(Expr expression, Binding binding, Shot statics) {
        if (expression.kind == ExprKind.name && binding.size > guardWidthLimit) return ScalarOutcomes.init;
        auto reference = Reference(expression.span, expression.text, expression.right);
        auto offsets = readoutOffsets(reference, binding, statics);
        if (offsets.length > guardWidthLimit) return ScalarOutcomes.init;
        ScalarOutcomes[] bits;
        foreach (offset; offsets) {
            auto address = bitAddress(binding, offset, statics);
            if (address.register_.immutableValue) {
                auto value = readBits(binding, [offset], false, statics);
                if (value is null) return ScalarOutcomes.init;
                bits ~= ScalarOutcomes([], [value]);
            } else bits ~= priorBit(address.key, statics);
        }
        size_t[] keys;
        if (!collectKeys(bits, keys)) return ScalarOutcomes.init;
        auto values = new Number*[1U << keys.length];
        foreach (assignment, ref value; values) {
            long packed;
            foreach (i, bit; bits)
                if (!bit.at(keys, assignment).zero) packed |= 1L << i;
            value = new Number(Rational(packed), false, false, true, bits.length, double.nan, true);
        }
        return ScalarOutcomes(keys, values);
    }

    static bool collectKeys(scope ScalarOutcomes[] inputs, out size_t[] keys) {
        foreach (input; inputs) {
            if (!input.valid()) return false;
            foreach (key; input.keys) if (!keys.canFind(key)) {
                if (keys.length == guardWidthLimit) return false;
                keys ~= key;
            }
        }
        return true;
    }

    ScalarOutcomes combineOutcomes(Span span, string operation, ScalarOutcomes lhs, ScalarOutcomes rhs,
                                   Expr expression = null) {
        size_t[] keys;
        if (!collectKeys([lhs, rhs], keys)) return ScalarOutcomes.init;
        Number* evaluate(Number* left, Number* right) {
            // The expression evaluator normally short-circuits these before
            // calling binary(), separately for each known left operand.
            if (operation == "&&") return new Number(Rational(!left.zero && !right.zero));
            if (operation == "||") return new Number(Rational(!left.zero || !right.zero));
            if (operation == "rotl" || operation == "rotr") return bitOperation(operation, left, right);
            if (operation == "++") return concatenateBits(expression, left, right);
            return binary(span, operation, left, right);
        }
        auto values = new Number*[1U << keys.length];
        try {
            foreach (assignment, ref value; values) {
                value = evaluate(lhs.at(keys, assignment), rhs.at(keys, assignment));
                if (value is null) return ScalarOutcomes.init;
            }
        } catch (Diagnostic) {
            return ScalarOutcomes.init;
        }
        return ScalarOutcomes(keys, values);
    }

    BitRead scalarBit(Expr expression, Shot statics) {
        size_t remaining = 64;
        auto values = scalarOutcomes(expression, statics, remaining);
        if (values.keys.length != 1 || values.values[0].zero == values.values[1].zero)
            return BitRead.init;
        return BitRead(values.keys[0], !values.values[1].zero, true);
    }

    void guardTable(Expr expression, Shot statics, ScheduleNode node) {
        size_t remaining = 64;
        auto values = scalarOutcomes(expression, statics, remaining);
        if (!values.valid()) return;
        size_t[guardWidthLimit] keys;
        size_t count;
        // The expression may refer to additional slots captured by an earlier assignment.
        foreach (key; node.keys ~ values.keys) {
            if (keys[0 .. count].canFind(key)) continue;
            if (count == keys.length) return;
            keys[count++] = key;
        }
        if (!count) return;
        auto table = new bool[1U << count];
        foreach (sample; 0 .. table.length) {
            auto value = values.at(keys[0 .. count], sample);
            if (value is null) return;
            table[sample] = !value.zero;
        }
        node.keys = keys[0 .. count].dup;
        node.guardOutcomes = table;
        node.complexGuard = false;
    }

    Number* takeConstant(ref Expr expression, Shot statics) {
        auto constant = known(expression.right, statics);
        if (constant !is null) expression = expression.left;
        else {
            constant = known(expression.left, statics);
            expression = expression.right;
        }
        if (constant is null || constant.inPi || constant.timing || constant.complexValue ||
            constant.floatWidth || constant.angleWidth || constant.fractional || !constant.value.isInteger())
            return null;
        return constant;
    }

    static bool truthCast(Expr e) {
        return e.kind == ExprKind.cast_ && e.castWidth is null &&
               (e.castType == Type.bool_ || e.castType == Type.bit);
    }

    // A comparison with a packed constant is one affine constraint per bit.
    // Preserve the register's selection order, including reversed slices.
    void registerMatch(Expr expression, Shot statics, ScheduleNode node) {
        bool positive;
        while (truthCast(expression) || expression.kind == ExprKind.unary && expression.text == "!") {
            if (!truthCast(expression)) positive = !positive;
            expression = expression.left;
        }
        BigInt pattern;
        if (expression.kind == ExprKind.binary && (expression.text == "==" || expression.text == "!=")) {
            positive ^= expression.text == "==";
            auto constant = takeConstant(expression, statics);
            if (constant is null) return;
            pattern = constant.value.numerator;
        }
        if (expression.kind == ExprKind.cast_ && expression.castWidth is null &&
            integerType(expression.castType)) expression = expression.left;
        Number* mask;
        if (expression.kind == ExprKind.binary && expression.text == "&") {
            mask = takeConstant(expression, statics);
            if (mask is null || mask.value.numerator < 0) return;
        }
        if (expression.kind != ExprKind.name && (expression.kind != ExprKind.index ||
            expression.left.kind != ExprKind.name || !slice(expression.right))) return;
        auto binding = reads.get(expression.kind == ExprKind.name ? expression : expression.left, null);
        if (binding is null || binding.type != Type.bit || binding.dimensions.length || binding.size > 4096) return;
        auto offsets = readoutOffsets(Reference(expression.span, expression.text, expression.right), binding, statics);
        if (offsets.length != node.keys.length || pattern < 0 || pattern >= (BigInt(1) << offsets.length)) return;
        auto bits = new bool[offsets.length];
        foreach (i, offset; offsets) {
            auto address = bitAddress(binding, offset, statics);
            if (address.key != node.keys[i] || address.key in statics.bitOutcomes) return;
            bits[i] = ((pattern >> i) & 1) != 0;
        }
        node.guardPattern = bits;
        if (mask !is null) {
            node.guardMask.length = bits.length;
            foreach (i, ref used; node.guardMask) used = ((mask.value.numerator >> i) & 1) != 0;
        }
        node.positiveGuard = positive;
        node.complexGuard = false;
    }

    void matchGuard(Expr expression, Shot statics, ScheduleNode node) {
        auto operation = expression.text;
        if (expression.kind != ExprKind.binary || (operation != "&&" && operation != "||")) return;
        const conjunction = operation == "&&";
        size_t[] keys;
        bool[] pattern;
        bool collect(Expr term) {
            spendSchedule();
            if (term.kind == ExprKind.binary && term.text == operation)
                return collect(term.left) && collect(term.right);
            auto bit = scalarBit(term, statics);
            if (!bit.valid || guardBits(term, statics).canFind!(key => key != bit.key)) return false;
            keys ~= bit.key;
            pattern ~= bit.positive == conjunction;
            return true;
        }
        if (!collect(expression)) return;
        node.keys = keys;
        node.guardPattern = pattern;
        node.positiveGuard = conjunction;
        node.complexGuard = false;
    }

    ScheduleNode integerCopy(Statement stmt, Binding binding, Shot statics, bool arm) {
        if (stmt.op == Op.declare && (arm || binding.dimensions.length)) return null;
        if (arm || binding.dimensions.length || stmt.target.index !is null) throw new AnalysisUnavailable();
        auto old = statics.values.get(binding, null);
        auto previous = old !is null ? ScalarOutcomes([], [old]) : statics.integerOutcomes.get(binding, ScalarOutcomes.init);
        size_t remaining = 64;
        auto next = scalarOutcomes(stmt.value, statics, remaining);
        auto dependencies = guardBits(stmt.value, statics);
        statics.values.remove(binding);
        statics.integerOutcomes.remove(binding);
        if (stmt.value is null) return null;
        if (stmt.op == Op.assign && stmt.name != "=") {
            if (!previous.valid()) throw new AnalysisUnavailable();
            next = combineOutcomes(stmt.span, stmt.name[0 .. $-1], previous, next);
        }
        if (!next.valid()) throw new AnalysisUnavailable();
        spendSchedule(next.values.length);
        next.values = next.values.dup;
        foreach (ref value; next.values) value = stored(binding, value);

        auto node = captureOutcomes(binding.readySlot, next, dependencies);
        if (!next.keys.length) statics.values[binding] = next.values[0];
        else statics.integerOutcomes[binding] = next;
        return node;
    }

    ScheduleNode captureOutcomes(size_t slot, ref ScalarOutcomes next, size_t[] dependencies) {
        auto node = new ScheduleNode(LayerKind.copy);
        node.keys = [slot];
        node.copyDependencies = dependencies;
        if (!next.keys.length) {
            node.constantKnown = true;
            node.constantBit = !next.values[0].zero;
            return node;
        }
        // Snapshot input versions before a write, including an in-place update.
        // The first slot also orders subsequent writes to the same destination.
        node.sources = next.keys;
        foreach (_; 1 .. next.keys.length) node.keys ~= projectionSlots++;
        next.keys = node.keys;
        return node;
    }

    size_t bitCopyDestination(Statement stmt, Binding binding, Shot statics) {
        if (binding.dimensions.length) {
            auto position = axes(stmt.target.index);
            if (stmt.op != Op.assign || binding.type != Type.bit || binding.valueWidth ||
                position.length != binding.dimensions.length || arraySlice(position, binding.dimensions.length))
                throw new AnalysisUnavailable();
            return binding.readySlot + elementAddress(position, binding, statics);
        }
        if (stmt.target.index !is null) return bitAddress(binding, offsetOf(stmt.target, binding, statics)).key;
        if (binding.size == 1) return bitAddress(binding, 0).key;
        throw new AnalysisUnavailable();
    }

    Expr parityRegister(Expr expression, Shot statics) {
        Expr count, modulus;
        if (expression.kind == ExprKind.binary && (expression.text == "%" || expression.text == "&")) {
            count = expression.left;
            modulus = expression.right;
        } else if (expression.kind == ExprKind.call && expression.text == "mod" &&
                   expression.text !in externs && expression.arguments.length == 2) {
            count = expression.arguments[0];
            modulus = expression.arguments[1];
        } else return null;
        if (count.kind != ExprKind.call || count.text != "popcount" || count.text in externs ||
            count.arguments.length != 1) return null;
        auto value = known(modulus, statics);
        if (value is null || value.inPi || value.timing || value.fractional || value.complexValue ||
            value.floatWidth || value.angleWidth || value.value != Rational(expression.text == "&" ? 1 : 2))
            return null;
        return count.arguments[0];
    }

    // These wrappers preserve or invert a parity, which always yields 0 or 1.
    Expr parityExpression(Expr expression, Shot statics, out bool inverted) {
        while (true) {
            if (truthCast(expression)) expression = expression.left;
            else if (expression.kind == ExprKind.unary && expression.text == "!") {
                inverted = !inverted;
                expression = expression.left;
            } else if (expression.kind == ExprKind.binary && (expression.text == "==" || expression.text == "!=")) {
                const equal = expression.text == "==";
                auto constant = takeConstant(expression, statics);
                if (constant is null || constant.value.numerator < 0 || constant.value.numerator > 1) return null;
                inverted ^= constant.zero == equal;
            } else break;
        }
        if (expression.kind == ExprKind.binary && expression.text == "^" ||
            parityRegister(expression, statics) !is null) return expression;
        return null;
    }

    // Flatten bitwise parity without building a truth table for the entire sum.
    bool parityInputs(Expr expression, Shot statics, ScheduleNode node) {
        spendSchedule();
        if (expression.kind == ExprKind.binary && expression.text == "^")
            return parityInputs(expression.left, statics, node) && parityInputs(expression.right, statics, node);
        if (auto operand = parityRegister(expression, statics)) {
            Number* mask;
            if (operand.kind == ExprKind.binary && operand.text == "&") {
                mask = takeConstant(operand, statics);
                if (mask is null || mask.value.numerator < 0) return false;
            }
            if (operand.kind != ExprKind.name && (operand.kind != ExprKind.index ||
                operand.left.kind != ExprKind.name)) return false;
            auto binding = reads.get(operand.kind == ExprKind.name ? operand : operand.left, null);
            if (binding is null || binding.type != Type.bit || binding.dimensions.length || binding.size > 4096)
                return false;
            auto offsets = readoutOffsets(Reference(operand.span, operand.text, operand.right), binding, statics);
            spendSchedule(offsets.length);
            if (mask !is null) node.xorExcluded.length = node.sources.length + offsets.length;
            foreach (i, offset; offsets) {
                auto address = bitAddress(binding, offset, statics);
                if (address.register_.immutableValue || address.key in statics.bitOutcomes) return false;
                if (mask !is null) node.xorExcluded[node.sources.length] = ((mask.value.numerator >> i) & 1) == 0;
                node.sources ~= address.key;
            }
            return true;
        }
        size_t remaining = 64;
        auto input = scalarOutcomes(expression, statics, remaining);
        if (!input.valid() || input.keys.length > 1) return false;
        foreach (value; input.values)
            if (value.inPi || value.timing || value.complexValue || value.floatWidth || value.angleWidth ||
                !value.value.isInteger() || (value.value.numerator != 0 && value.value.numerator != 1))
                return false;
        node.invertedCopy ^= !input.values[0].zero;
        if (input.keys.length && input.values[0].zero != input.values[1].zero) node.sources ~= input.keys[0];
        return true;
    }

    ScheduleNode registerCopy(Statement stmt, Binding target, Shot statics) {
        if (stmt.op == Op.assign && stmt.name != "=") throw new AnalysisUnavailable();
        auto rhs = stmt.value;
        auto to = readoutOffsets(stmt.target, target, statics);
        auto node = new ScheduleNode(LayerKind.copy);
        if (auto literal = known(rhs, statics)) {
            if (literal.inPi || literal.timing || literal.complexValue || !literal.finite ||
                !literal.value.isInteger() || literal.value.numerator < 0 ||
                literal.value.numerator >= (BigInt(1) << to.length) ||
                literal.bits && literal.integerWidth != to.length) throw new AnalysisUnavailable();
            spendSchedule(to.length);
            node.copyDependencies = guardBits(stmt.target.index, statics) ~ guardBits(rhs, statics);
            node.constantKnown = true;
            foreach (i, offset; to) {
                auto dst = bitAddress(target, offset, statics);
                if (dst.register_.immutableValue) throw new AnalysisUnavailable();
                node.keys ~= dst.key;
                node.constantBits ~= ((literal.value.numerator >> i) & 1) != 0;
            }
            return node;
        }
        if (rhs.kind != ExprKind.name && (rhs.kind != ExprKind.index || rhs.left.kind != ExprKind.name))
            throw new AnalysisUnavailable();
        auto source = reads.get(rhs.kind == ExprKind.name ? rhs : rhs.left, null);
        if (source is null || source.type != Type.bit || source.dimensions.length || source.size > 4096)
            throw new AnalysisUnavailable();
        auto from = readoutOffsets(Reference(rhs.span, rhs.text, rhs.right), source, statics);
        if (from.length != to.length) throw new AnalysisUnavailable();
        node.copyDependencies = guardBits(stmt.target.index, statics) ~ guardBits(rhs.right, statics);
        ScalarOutcomes[size_t] saved;
        foreach (i, offset; from) {
            auto src = bitAddress(source, offset, statics);
            auto dst = bitAddress(target, to[i], statics);
            if (src.register_.immutableValue || dst.register_.immutableValue) throw new AnalysisUnavailable();
            node.sources ~= src.key;
            node.keys ~= dst.key;
            if (auto input = src.key in statics.bitOutcomes) {
                auto copy = *input;
                copy.keys = [dst.key];
                foreach (key; input.keys[1 .. $]) {
                    node.sources ~= key;
                    node.keys ~= projectionSlots;
                    copy.keys ~= projectionSlots++;
                }
                saved[dst.key] = copy;
            }
        }
        // Overlapping selections read the old register in its entirety.
        spendSchedule(node.keys.length);
        foreach (key; node.keys) statics.bitOutcomes.remove(key);
        foreach (key, value; saved) statics.bitOutcomes[key] = value;
        return node;
    }

    ScheduleNode classicalCopy(Statement stmt, Shot statics, bool arm, bool allowProjection = false) {
        auto binding = destinations.get(stmt, null);
        if (binding !is null && integerType(binding.type)) return integerCopy(stmt, binding, statics, arm);
        if (binding !is null && !binding.dimensions.length &&
            (binding.type == Type.duration || binding.type == Type.stretch)) {
            if (arm || stmt.target.index !is null) throw new AnalysisUnavailable();
            store(stmt, statics);
            return null;
        }
        if (binding is null || arm || binding.size > 4096 ||
            (binding.type != Type.bit && binding.type != Type.bool_) ||
            (stmt.op == Op.assign && !["=", "^=", "&=", "|="].canFind(stmt.name))) throw new AnalysisUnavailable();
        auto node = new ScheduleNode(LayerKind.copy);
        if (!binding.dimensions.length && stmt.value is null) {
            foreach (i; 0 .. binding.size) node.keys ~= binding.readySlot + i;
            spendSchedule(node.keys.length);
            return node;
        }
        if (allowProjection && binding.type == Type.bit && !binding.dimensions.length &&
            (slice(stmt.target.index) || stmt.target.index is null && binding.size > 1))
            return registerCopy(stmt, binding, statics);
        node.keys = [bitCopyDestination(stmt, binding, statics)];
        auto slot = node.keys[0];
        bool compound = stmt.op == Op.assign && stmt.name != "=";
        bool inverted;
        auto parity = compound ? (stmt.name == "^=" && slot !in statics.bitOutcomes ? stmt.value : null)
                               : parityExpression(stmt.value, statics, inverted);
        if (parity !is null) {
            node.invertedCopy = inverted;
            if (stmt.name == "^=") node.sources = node.keys.dup;
            if (parityInputs(parity, statics, node) && node.sources.length) {
                node.xorCopy = node.sources.length > 1 || node.xorExcluded.length != 0;
                node.copyDependencies = guardBits(stmt.value, statics);
                return node;
            }
            node.invertedCopy = false;
            node.sources = null;
            node.xorExcluded = null;
        }
        if (compound) {
            size_t remaining = 64;
            auto right = scalarOutcomes(stmt.value, statics, remaining);
            auto next = combineOutcomes(stmt.span, stmt.name[0 .. $-1], priorBit(slot, statics), right);
            return projectBit(slot, binding, next, guardBits(stmt.value, statics), statics);
        }
        auto literal = known(stmt.value, statics);
        if (literal !is null && !literal.inPi && !literal.timing && literal.value.isInteger() &&
            (binding.type == Type.bool_ || literal.value.numerator == 0 || literal.value.numerator == 1)) {
            node.constantKnown = true;
            node.constantBit = !literal.value.isZero();
        } else {
            auto source = scalarBit(stmt.value, statics);
            if (!source.valid) {
                if (!allowProjection) throw new AnalysisUnavailable();
                size_t remaining = 64;
                auto next = scalarOutcomes(stmt.value, statics, remaining);
                return projectBit(slot, binding, next, guardBits(stmt.value, statics), statics);
            }
            node.sources = [source.key];
            node.invertedCopy = !source.positive;
        }
        return node;
    }

    ScalarOutcomes priorBit(size_t slot, Shot statics, Number* zero = null, Number* one = null) {
        if (zero is null) zero = new Number(Rational(0));
        if (one is null) one = new Number(Rational(1));
        if (auto prior = slot in statics.bitOutcomes) {
            // The read expression determines the width. In particular, an
            // indexed bit never inherits the width of its parent register.
            auto values = prior.values.dup;
            foreach (ref value; values) value = value.zero ? zero : one;
            return ScalarOutcomes(prior.keys, values);
        }
        return ScalarOutcomes([slot], [zero, one]);
    }

    ScheduleNode projectBit(size_t slot, Binding binding, ScalarOutcomes next, size_t[] dependencies, Shot statics) {
        if (!next.valid()) throw new AnalysisUnavailable();
        spendSchedule(next.values.length);
        next.values = next.values.dup;
        foreach (ref value; next.values) {
            if (binding.type == Type.bit && (value.inPi || !value.value.isInteger() ||
                (value.value.numerator != 0 && value.value.numerator != 1))) throw new AnalysisUnavailable();
            value = stored(binding, value);
        }
        auto node = captureOutcomes(slot, next, dependencies);
        if (next.keys.length > 1) statics.bitOutcomes[slot] = next;
        else if (next.keys.length == 1) {
            if (next.values[0].zero != next.values[1].zero) node.invertedCopy = !next.values[0].zero;
            else {
                node.copyDependencies ~= node.sources;
                node.sources = null;
                node.constantKnown = true;
                node.constantBit = !next.values[0].zero;
            }
        }
        return node;
    }

    bool conditionalBitAssignments(Statement stmt) {
        if (stmt.body.length > 1 || stmt.alternative.length > 1 ||
            !stmt.body.length && !stmt.alternative.length) return false;
        foreach (assignment; stmt.body ~ stmt.alternative) {
            auto binding = destinations.get(assignment, null);
            if (assignment.op != Op.assign || assignment.name != "=" || binding is null ||
                (binding.type != Type.bit && binding.type != Type.bool_)) return false;
        }
        return true;
    }

    ScheduleNode conditionalParityCopy(Statement stmt, Shot statics) {
        auto left = stmt.body[0], right = stmt.alternative[0];
        try {
            auto yes = classicalCopy(left, statics, false), no = classicalCopy(right, statics, false);
            if (yes.keys != no.keys || !yes.sources.length || yes.sources != no.sources ||
                yes.xorExcluded != no.xorExcluded) return null;
            auto guard = scalarBit(stmt.value, statics);
            if (!guard.valid) return null;
            no.copyDependencies = guardBits(stmt.value, statics) ~ guardBits(left.value, statics) ~
                                  guardBits(right.value, statics) ~ guardBits(left.target.index, statics) ~
                                  guardBits(right.target.index, statics);
            if (yes.invertedCopy != no.invertedCopy) {
                no.xorCopy = true;
                no.sources ~= guard.key;
                no.invertedCopy ^= !guard.positive;
            }
            return no;
        } catch (AnalysisUnavailable) {
            return null;
        }
    }

    ScheduleNode conditionalBitCopy(Statement stmt, Shot statics) {
        if (!conditionalBitAssignments(stmt)) return null;
        if (stmt.body.length && stmt.alternative.length) {
            auto parity = conditionalParityCopy(stmt, statics);
            if (parity !is null) return parity;
        }

        auto target = stmt.body.length ? stmt.body[0] : stmt.alternative[0];
        auto binding = destinations[target];
        auto slot = bitCopyDestination(target, binding, statics);
        auto dependencies = guardBits(stmt.value, statics);
        size_t remaining = 64;
        auto guard = scalarOutcomes(stmt.value, statics, remaining);
        ScalarOutcomes selectedValue(Statement[] arm) {
            if (!arm.length) return priorBit(slot, statics);
            auto write = arm[0];
            if (bitCopyDestination(write, destinations[write], statics) != slot) throw new AnalysisUnavailable();
            dependencies ~= guardBits(write.value, statics);
            dependencies ~= guardBits(write.target.index, statics);
            return scalarOutcomes(write.value, statics, remaining);
        }
        auto yes = selectedValue(stmt.body), no = selectedValue(stmt.alternative);
        size_t[] keys;
        if (!collectKeys([guard, yes, no], keys)) throw new AnalysisUnavailable();
        auto values = new Number*[1U << keys.length];
        foreach (assignment, ref value; values) {
            auto arm = guard.at(keys, assignment).zero ? no : yes;
            value = arm.at(keys, assignment);
        }
        return projectBit(slot, binding, ScalarOutcomes(keys, values), dependencies, statics);
    }

    static bool exactControlledPhase(Statement stmt, Angle[] angles) {
        if (stmt.modifier.length || stmt.modifiers.length) return false;
        auto name = canonicalName(stmt.name);
        if (name == "cz") return true;
        if (name != "cp" && name != "cu1" || angles.length != 1 || !angles[0].exact) return false;
        auto denominator = angles[0].turnsOfPi.denominator;
        // The compiled phase ladder uses half the controlled angle.
        return denominator == 1 || denominator == 2;
    }

    void completeChoice(ScheduleNode node) {
        node.wires = scheduledWires(node.yes, node.no);
        bool[size_t] touched, written;
        foreach (arm; [node.yes, node.no]) foreach (child; arm) {
            switch (child.kind) {
                case LayerKind.measure:
                    node.nestedFlow = true;
                    foreach (key; child.keys) touched[key] = written[key] = true;
                    break;
                case LayerKind.choice:
                    node.nestedFlow = true;
                    foreach (key; child.keys) touched[key] = true;
                    foreach (key; child.branchKeys) touched[key] = true;
                    foreach (key; child.writtenKeys) written[key] = true;
                    break;
                default: break;
            }
        }
        spendSchedule(touched.length + written.length);
        node.branchKeys = touched.keys;
        node.writtenKeys = written.keys;
    }

    void projectSwitch(Statement stmt, Shot statics, ScheduleNode root, ScheduleNode[][] bodies) {
        size_t remaining = 64;
        auto selector = scalarOutcomes(stmt.value, statics, remaining);
        if (!selector.valid() || !selector.keys.length) return;
        foreach (key; root.keys) if (!selector.keys.canFind(key)) return;
        auto selected = new size_t[selector.values.length];
        foreach (i, value; selector.values) {
            if (!value.value.isInteger() || value.inPi || value.timing) return;
            selected[i] = switchLabels[stmt].get(value.value.numerator, stmt.cases.length);
        }
        // Each arm sees the same immutable selector snapshot. The mutually
        // exclusive guards let the expectation pass reuse its joint distributions.
        ScheduleNode[] choices;
        foreach (i, body; bodies) {
            if (!body.length) continue;
            auto choice = new ScheduleNode(LayerKind.choice);
            choice.keys = selector.keys;
            choice.guardOutcomes = new bool[selected.length];
            foreach (j, index; selected) choice.guardOutcomes[j] = index == i;
            choice.yes = body;
            completeChoice(choice);
            if (choice.nestedFlow) return;
            choices ~= choice;
        }
        switchFeedback[root] = choices;
    }

    ScheduleNode[] schedule(Statement[] statements, Shot statics, bool arm = false, bool[size_t]* boxNops = null) {
        ScheduleNode[] output;
        foreach (stmt; statements) {
            if (statics.flow == Flow.end_) break;
            spendSchedule();
            if (stmt.quantumCall !is null || stmt in calibratedMeasurements) throw new AnalysisUnavailable();
            ScheduleNode node;
            switch (stmt.op) {
                case Op.include, Op.alias_, Op.extern_, Op.grammar, Op.defcal, Op.pragma_, Op.expression_, Op.gateDef: break;
                case Op.nop:
                    if (boxNops !is null)
                        foreach (operand; stmt.wires)
                            foreach (wire; runtimeWires(operand, statics, true)) (*boxNops)[wire] = true;
                    break;
                case Op.end_:
                    if (arm) throw new AnalysisUnavailable();
                    statics.flow = Flow.end_;
                    break;
                case Op.declare:
                    if (!stmt.wires.length) {
                        auto binding = destinations.get(stmt, null);
                        if (stmt.value is null && (arm || binding !is null && binding.dimensions.length)) break;
                        if (!stmt.constant && (stmt.type == Type.bit || stmt.type == Type.bool_ ||
                            stmt.type == Type.duration || stmt.type == Type.stretch || integerType(stmt.type))) {
                            try { node = classicalCopy(stmt, statics, arm, true); }
                            catch (AnalysisUnavailable exc) { if (!integerType(stmt.type)) throw exc; }
                        }
                        break;
                    }
                    goto case Op.measure;
                case Op.assign:
                    node = classicalCopy(stmt, statics, arm, true);
                    break;
                case Op.measure:
                    node = new ScheduleNode(LayerKind.measure);
                    node.wires = runtimeWires(stmt.wires[0], statics, true);
                    auto target = destinations.get(stmt, null);
                    if (target !is null) {
                        if (arm && target in statics.values) throw new AnalysisUnavailable();
                        if (target.type != Type.bit || target.dimensions.length && target.valueWidth)
                            throw new AnalysisUnavailable();
                        foreach (lane; measurementLanes(stmt, target, statics, node.wires.length))
                            node.keys ~= lane.cell == size_t.max ? bitAddress(target, lane.bit).key : target.readySlot + lane.cell;
                    }
                    break;
                case Op.switch_:
                    auto selector = known(stmt.value, statics);
                    if (selector !is null) {
                        output ~= schedule(selectArm(stmt, selector.value.numerator), statics, arm, boxNops);
                        break;
                    }
                    if (arm) throw new AnalysisUnavailable();
                    auto keys = guardBits(stmt.value, statics);
                    if (!keys.length) throw new AnalysisUnavailable();
                    Binding test;
                    try { test = switchRegister(stmt, statics); }
                    catch (Qasm2ExportError) {}
                    if (test !is null && test.size == 1) {
                        node = new ScheduleNode(LayerKind.choice);
                        node.keys = keys;
                        node.positiveGuard = true;
                        if (keys[0] in statics.bitOutcomes) {
                            guardTable(stmt.value, statics, node);
                            if (!node.guardOutcomes.length) throw new AnalysisUnavailable();
                        }
                        node.yes = schedule(selectArm(stmt, BigInt(1)), statics, true, boxNops);
                        node.no = schedule(selectArm(stmt, BigInt(0)), statics, true, boxNops);
                        completeChoice(node);
                    } else {
                        if (stmt.cases.length > 128) throw new AnalysisUnavailable();
                        auto fallback = schedule(stmt.alternative, statics, true, boxNops);
                        auto bodies = new ScheduleNode[][](stmt.cases.length + 1);
                        bodies[$-1] = fallback;
                        foreach_reverse (i, candidate; stmt.cases) {
                            node = new ScheduleNode(LayerKind.choice);
                            node.keys = keys;
                            node.complexGuard = true;
                            node.yes = schedule(candidate.body, statics, true, boxNops);
                            bodies[i] = node.yes;
                            node.no = fallback;
                            completeChoice(node);
                            fallback = [node];
                        }
                        if (node !is null) projectSwitch(stmt, statics, node, bodies);
                        else if (fallback.length) {
                            node = new ScheduleNode(LayerKind.choice);
                            node.keys = keys;
                            node.yes = node.no = fallback;
                            completeChoice(node);
                            projectSwitch(stmt, statics, node, bodies);
                        }
                    }
                    break;
                case Op.reset:
                    node = new ScheduleNode(LayerKind.reset);
                    node.wires = runtimeWires(stmt.wires[0], statics, true);
                    break;
                case Op.barrier:
                    node = new ScheduleNode(LayerKind.fence);
                    node.instruction = "barrier";
                    node.wires = timedWires(stmt, statics, true);
                    break;
                case Op.delay:
                    node = new ScheduleNode(LayerKind.gates);
                    node.instruction = "delay";
                    node.layers = [Layer(timedWires(stmt, statics, true), [1, 0, 0])];
                    node.counts["delays"] = 1;
                    break;
                case Op.box:
                    bool[size_t] idleWires;
                    auto contents = schedule(stmt.body, statics, arm, &idleWires);
                    auto boundary = new ScheduleNode(LayerKind.fence);
                    boundary.wires = scheduledWires(contents, null, idleWires);
                    output ~= boundary;
                    output ~= contents;
                    output ~= boundary;
                    break;
                case Op.gate:
                    if (!stmt.wires.length) break;
                    node = new ScheduleNode(LayerKind.gates);
                    visitGate(stmt, statics, (ids, operandList) {
                        if (auto recipe = stmt in parametricGates) {
                            visitParametric(*recipe, operandList, stmt.span, (name, label, wires, cost) {
                                spendSchedule(1);
                                if (name == "gphase") return;
                                size_t[] actual;
                                foreach (wire; wires) actual ~= wire.id;
                                node.layers ~= Layer.operation(actual, cost < 0 ? 0UL : cast(ulong)cost, cost < 0);
                                countNodeGate(node.counts, name, actual.length);
                                if (cost < 0) node.unknownT = true;
                                else node.counts["t-count"] += cast(ulong)cost;
                            });
                            node.events ~= Primitive(diagonal(stmt.name) ? "diagonal" : "unsupported", operandList);
                            return;
                        }
                        Primitive[] lowered;
                        GateArguments arguments;
                        bool unknown;
                        try {
                            arguments = gateArguments(stmt, statics);
                            lowered = decompose(stmt, arguments, operandList);
                        }
                        catch (SynthesisError) { unknown = true; }
                        if (unknown && targeted) throw new AnalysisUnavailable();
                        spendSchedule(1 + lowered.length);
                        node.layers ~= gateLayers(ids, lowered, unknown);
                        if (!result.dynamic) {
                            if (targeted) node.selected ~= lowered;
                            else {
                                double[] parameters;
                                bool euler = stmt.modifiers.length && !arguments.matrix.size && arguments.angles.length == 4;
                                auto selected = euler ? arguments.angles[0 .. 3] : arguments.angles;
                                foreach (angle; selected) parameters ~= angle.numeric();
                                auto name = euler ? "u3" : canonicalName(stmt.name);
                                node.selected ~= Primitive(name, operandList, "", parameters);
                            }
                        }
                        if (targeted) {
                            foreach (operation; lowered) {
                                if (operation.name == "gphase") continue;
                                countNodeGate(node.counts, operation.name, operation.wires.length);
                                auto cost = primitiveT(operation);
                                if (cost < 0) node.unknownT = true;
                                else node.counts["t-count"] += cast(ulong) cost;
                                if (options.sqrtT) {
                                    if (sqrtTGate(operation.name)) ++node.counts["st-count"];
                                    node.counts["weighted-t-count"] += sqrtTGate(operation.name) ?
                                        sqrtTWeight : cast(ulong)cost;
                                }
                            }
                            if (cliffordT) {
                                node.diagonalEffect = exactControlledPhase(stmt, arguments.angles);
                                if (!stmt.modifier.length && !stmt.modifiers.length && ["x", "y"].canFind(stmt.name))
                                    node.events ~= Primitive(stmt.name, operandList);
                                else node.events ~= lowered;
                            } else {
                                try { node.events ~= decompose(stmt, arguments, operandList, true); }
                                catch (SynthesisError) { node.events ~= Primitive("unsupported", operandList); }
                            }
                        } else {
                            countNodeGate(node.counts, stmt.name, operandList.length);
                            foreach (operation; lowered)
                                if (operation.name == "t" || operation.name == "tdg") ++node.counts["t-count"];
                            node.unknownT |= unknown;
                            if (!stmt.modifier.length && (cliffordNames.canFind(stmt.name) || stmt.name == "CX")) {
                                node.events ~= Primitive(stmt.name == "CX" ? "cx" : stmt.name, operandList);
                            } else if (unknown && diagonal(stmt.name) && !stmt.modifier.length) {
                                node.events ~= Primitive("diagonal", operandList);
                            } else if (!unknown && stmt.name == "cp" && !stmt.modifier.length) {
                                node.events ~= Primitive("diagonal", operandList);
                            } else if (unknown) {
                                node.events ~= Primitive("unsupported", operandList);
                            } else node.events ~= lowered;
                        }
                    }, true);
                    break;
                case Op.block:
                    output ~= schedule(stmt.body, statics, arm, boxNops);
                    break;
                case Op.if_:
                    auto guard = known(stmt.value, statics);
                    if (guard !is null) {
                        output ~= schedule(guard.zero ? stmt.alternative : stmt.body, statics, arm, boxNops);
                    } else {
                        node = arm ? null : conditionalBitCopy(stmt, statics);
                        if (node !is null) break;
                        node = new ScheduleNode(LayerKind.choice);
                        node.keys = guardBits(stmt.value, statics);
                        if (!node.keys.length) throw new AnalysisUnavailable();
                        auto bit = scalarBit(stmt.value, statics);
                        node.complexGuard = !bit.valid || node.keys.canFind!(key => key != bit.key);
                        if (!node.complexGuard) {
                            node.keys = [bit.key];
                            node.positiveGuard = bit.positive;
                        } else guardTable(stmt.value, statics, node);
                        if (node.complexGuard) matchGuard(stmt.value, statics, node);
                        if (node.complexGuard) registerMatch(stmt.value, statics, node);
                        if (!arm && node.complexGuard) {
                            auto parity = new ScheduleNode(LayerKind.copy);
                            auto input = parityExpression(stmt.value, statics, parity.invertedCopy);
                            if (input !is null && parityInputs(input, statics, parity) && parity.sources.length) {
                                parity.keys = [projectionSlots++];
                                parity.copyDependencies = node.keys;
                                parity.xorCopy = parity.sources.length > 1 || parity.xorExcluded.length != 0;
                                output ~= parity;
                                node.keys = parity.keys;
                                node.positiveGuard = true;
                                node.complexGuard = false;
                            }
                        }
                        node.yes = schedule(stmt.body, statics, true, boxNops);
                        node.no = schedule(stmt.alternative, statics, true, boxNops);
                        completeChoice(node);
                    }
                    break;
                case Op.for_:
                    if (!scheduleWork) throw new AnalysisUnavailable();
                    auto space = domain(stmt, statics, scheduleWork);
                    if (!space.known || !space.complete || space.length > scheduleWork || mayExit(stmt.body, false))
                        throw new AnalysisUnavailable();
                    spendSchedule(cast(size_t)space.length);
                    auto iterator = destinations.get(stmt, null);
                    if (iterator is null && space.length) throw new AnalysisUnavailable();
                    foreach (i; 0 .. space.length) {
                        setIteration(statics, iterator, space, i, stmt.span);
                        output ~= schedule(stmt.body, statics, arm, boxNops);
                        if (statics.flow == Flow.end_) break;
                    }
                    break;
                case Op.while_:
                    auto proof = stmt in inductions;
                    if (proof is null || proof.iterations.length > scheduleWork) throw new AnalysisUnavailable();
                    auto counter = proof.counter;
                    auto iterations = proof.iterations;
                    spendSchedule(cast(size_t)iterations.length);
                    foreach (i; 0 .. iterations.length) {
                        setIteration(statics, counter, iterations, i, stmt.span);
                        output ~= schedule(stmt.body[0 .. $-1], statics, arm, boxNops);
                    }
                    statics.values[counter] = new Number(Rational(iterations.first + iterations.length * iterations.step,
                                                                BigInt(1)));
                    break;
                default: throw new AnalysisUnavailable();
            }
            if (node !is null) {
                if (node.kind == LayerKind.measure || node.kind == LayerKind.copy &&
                    (node.keys.length == 1 || !node.sources.length)) {
                    foreach (key; node.keys) {
                        if (arm && key in statics.bitOutcomes) throw new AnalysisUnavailable();
                        statics.bitOutcomes.remove(key);
                    }
                }
                output ~= node;
            }
        }
        return output;
    }

    void analyzeDepth() {
        try {
            scheduleWork = sourceWork(4096, 16);
            projectionSlots = readySlots;
            auto nodes = schedule(program.statements, new Shot());
            // The traversal also validates statically known loop operands.
            if (options.skipCosts) return;
            Clock lower, upper;
            lower.visit(nodes, false);
            upper.visit(nodes, true);
            auto a = lower.peak(), b = upper.peak();
            foreach (i, name; depthNames)
                if (i != Metric.t || !upper.unknownT) result.depthBounds[name] = Bound(a[i], b[i]);
            if (!result.dynamic) {
                auto basis = options.hardware.pulses();
                auto report = staticCosts(nodes, basis, cliffordT, &primitiveT);
                result.staticDetails = report.fields;
                if (basis.virtualZ) result.depthBounds["depth"] = Bound(report.pulseDepth, report.pulseDepth);
            }
            if (result.dynamic && !opaquePulses && !mutableExternCalls) {
                auto budget = new ProofBudget(sourceWork(2048, 24));
                auto feedbackNodes = nodes;
                if (switchFeedback.length) {
                    feedbackNodes = null;
                    foreach (node; nodes) {
                        if (auto choices = node in switchFeedback) feedbackNodes ~= *choices;
                        else feedbackNodes ~= node;
                    }
                }
                auto trace = traceReadouts(feedbackNodes, budget);
                if (trace.activeUpper && trace.activeReadoutsKnown) {
                    result.counts["mcm-count"] = Bound(trace.activeLower, trace.activeUpper);
                    Clock before, after;
                    before.visit(nodes, false, true);
                    after.visit(nodes, true, true);
                    result.depthBounds["mcm-depth"] = Bound(before.peak()[0], after.peak()[0]);
                }
                auto streamed = analyzeFeedback(feedbackNodes, trace, budget);
                attachFeedbackCounts(streamed);
                foreach (i, name; depthNames) {
                    auto bound = name in result.depthBounds;
                    if (bound is null || !bound.unknownUpper && bound.lower == bound.upper) continue;
                    auto depth = expectedDepth(feedbackNodes, streamed, i, budget);
                    if (depth !is null) {
                        auto mean = fraction(Quadratic(1) * *depth);
                        if (!mean.isNull) result.expectedDepths[name] = mean;
                    }
                }
                if (result.expectedDepths.length) result.expectedDepths["initial-state"] = JSONValue("zero");
            }
        } catch (AnalysisUnavailable) {
        } catch (ArithmeticLimit) {
        } catch (SynthesisError) {
        }
    }

    size_t sourceWork(size_t base, size_t rate) const {
        return proportionalWork(program.source.length, base, rate);
    }

    static size_t proportionalWork(size_t bytes, size_t base, size_t rate) {
        return bytes > (size_t.max - base) / rate ? size_t.max : base + bytes * rate;
    }

    static void countNodeGate(ref ulong[string] counts, string name, size_t arity) {
        ++counts["gate-count"];
        ++counts["gate:" ~ name];
        if (arity == 2) ++counts["2q-count"];
        if (name == "cx" || name == "CX") ++counts["cx-count"];
    }

    void attachFeedbackCounts(FeedbackResult streamed) {
        auto report = ["initial-state": JSONValue("zero")];
        JSONValue[string] gates;
        foreach (metric; result.metrics) {
            Rational* cost = streamed.counts.get(metric, new Rational(0));
            report[metric] = cost is null ? JSONValue(null) : fraction(Quadratic(1) * *cost);
        }
        foreach (key; result.counts.keys) {
            if (key.length <= 5 || key[0 .. 5] != "gate:") continue;
            auto cost = streamed.counts.get(key, new Rational(0));
            gates[key[5 .. $]] = cost is null ? JSONValue(null) : fraction(Quadratic(1) * *cost);
        }
        report["gate-counts"] = JSONValue(gates);
        report["status"] = JSONValue(streamed.partial ? "partial" : "exact");
        if (streamed.partial) report["reason"] = JSONValue("some measurement probabilities or synthesis costs are unknown");
        result.expectations = report;
    }

    bool needsExpectationProof() {
        auto status = "status" in result.expectations;
        if (status is null || status.str != "exact") return true;
        foreach (name; depthNames) {
            auto interval = name in result.depthBounds;
            if (name !in result.expectedDepths &&
                (interval is null || interval.unknownUpper || interval.lower != interval.upper)) return true;
        }
        return false;
    }

    size_t quantumFootprint() {
        auto statics = new Shot();
        bool[size_t] used;
        bool inspect(Statement[] statements) {
            foreach (stmt; statements) {
                if (stmt.op == Op.gateDef || stmt.op == Op.defcal || stmt.op == Op.alias_ || stmt.op == Op.nop) continue;
                if (stmt.op == Op.end_ || !stmt.wires.length && (stmt.op == Op.barrier || stmt.op == Op.delay))
                    return false;
                foreach (operand; stmt.wires) {
                    auto binding = operands.get(operand.span.begin, null);
                    if (binding is null) return false;
                    if (auto selection = operand.span.begin in selections) {
                        if (selection.length > ExactVector.maxQubits) return false;
                    } else if (slice(operand.index) || operand.index is null && binding.size > ExactVector.maxQubits)
                        return false;
                    foreach (wire; runtimeWires(operand, statics)) {
                        used[wire] = true;
                        if (used.length > ExactVector.maxQubits) return false;
                    }
                }
                if (!inspect(stmt.body) || !inspect(stmt.alternative)) return false;
                foreach (arm; stmt.cases) if (!inspect(arm.body)) return false;
            }
            return true;
        }
        try { return inspect(program.statements) ? used.length : size_t.max; }
        catch (AnalysisUnavailable) { return size_t.max; }
        catch (ArithmeticLimit) { return size_t.max; }
        catch (Diagnostic) { return size_t.max; }
    }

    void analyzeExpectations(size_t footprint) {
        auto initial = new Shot();
        executionBudget = new ProofBudget(sourceWork(2048, 24));
        initial.exact = new ExactVector(executionBudget);
        Shot[] paths;
        try {
            paths = execute(program.statements, [initial]);
            const retried = paths.canFind!(path => path.retryCosts.length != 0);
            if (retried && result.width > 1 && footprint == size_t.max) footprint = quantumFootprint();
            const serial = result.width == 1 || retried && footprint == 1;
            const depthUnavailable = !serial && (retried || dynamicAliases);
            Rational sumWeight = Rational(0), sumRoot = Rational(0);
            Quadratic[string] sums;
            foreach (shot; paths) {
                auto probability = shot.exact.probability() * shot.weight;
                sumWeight = sumWeight + probability.rational;
                sumRoot = sumRoot + probability.root;
                if (!serial && !depthUnavailable) {
                    auto peaks = shot.clock.peak();
                    foreach (i, depth; peaks[0 .. depthNames.length]) {
                        auto key = "depth:" ~ depthNames[i];
                        sums[key] = sums.get(key, Quadratic(0)) + probability * Rational(cast(long) depth);
                    }
                }
                foreach (name, amount; shot.retryCosts)
                    sums[name] = sums.get(name, Quadratic(0)) + probability * amount;
                foreach (name, amount; shot.counts) {
                    auto previous = sums.get(name, Quadratic(0));
                    if (amount > long.max) throw new AnalysisUnavailable();
                    sums[name] = previous + probability * Rational(cast(long) amount);
                }
            }
            if (sumWeight != Rational(1) || !sumRoot.isZero()) throw new AnalysisUnavailable();

            auto expected = ["initial-state": JSONValue("zero")];
            bool exact = true;
            JSONValue[string] gates;
            foreach (metric; result.metrics) {
                auto value = fraction(sums.get(metric, Quadratic(0)));
                if (value.isNull) value = result.expectations.get(metric, value);
                exact &= !value.isNull;
                expected[metric] = value;
            }
            auto earlierGates = "gate-counts" in result.expectations;
            foreach (key; result.counts.keys) {
                if (key.length <= 5 || key[0 .. 5] != "gate:") continue;
                auto value = fraction(sums.get(key, Quadratic(0)));
                if (value.isNull && earlierGates !is null)
                    if (auto prior = key[5 .. $] in *earlierGates) value = *prior;
                exact &= !value.isNull;
                gates[key[5 .. $]] = value;
            }
            expected["gate-counts"] = JSONValue(gates);
            expected["status"] = JSONValue(exact ? "exact" : "partial");
            if (!exact) expected["reason"] = JSONValue("irrational or out-of-range expectations");
            result.expectations = expected;

            if (depthUnavailable) return;
            if (serial) {
                countBasedDepthBounds(true);
                sums["depth:depth"] = sums.get("gate-count", Quadratic(0)) +
                                      sums.get("measurements", Quadratic(0)) +
                                      sums.get("resets", Quadratic(0)) + sums.get("delays", Quadratic(0));
                sums["depth:t-depth"] = sums.get("t-count", Quadratic(0));
                sums["depth:2q-depth"] = Quadratic(0);
                if (options.sqrtT) {
                    sums["depth:st-depth"] = sums.get("st-count", Quadratic(0));
                    sums["depth:weighted-t-depth"] = sums.get("weighted-t-count", Quadratic(0));
                }
            }
            foreach (i, name; depthNames) {
                auto interval = name in result.depthBounds;
                if (interval !is null && !interval.unknownUpper && interval.lower == interval.upper) continue;
                auto depth = fraction(sums.get("depth:" ~ name, Quadratic(0)));
                if (!depth.isNull) result.expectedDepths[name] = depth;
            }
            if (result.expectedDepths.length) {
                if (!serial) countBasedDepthBounds(false);
                result.expectedDepths["initial-state"] = JSONValue("zero");
            }
        } catch (AnalysisUnavailable) {
        } catch (ArithmeticLimit) {
        } catch (SynthesisError) {
        } catch (Diagnostic) {
        }
    }

    Shot[] execute(Statement[] statements, Shot[] paths) {
        foreach (stmt; statements) {
            Shot[] next;
            foreach (shot; paths) {
                if (shot.flow != Flow.normal) {
                    next ~= shot;
                    continue;
                }
                executionBudget.spend(1);
                if (stmt.quantumCall !is null || stmt in calibratedMeasurements) {
                    simulatePulseReadout(stmt, shot);
                    next ~= shot;
                    continue;
                }
                final switch (stmt.op) {
                    case Op.include, Op.nop, Op.extern_, Op.grammar, Op.defcal, Op.pragma_, Op.gateDef: break;
                    case Op.alias_: captureRuntimeAlias(stmt, shot); break;
                    case Op.barrier:
                        if (shot.exact !is null) shot.clock.apply(Layer(affected(stmt)));
                        break;
                    case Op.delay:
                        if (stmt in pulseGates &&
                            (simulatePulseOperation(stmt, "delay", [stmt.size], shot, false) ||
                             simulatePulseOperation(stmt, "delay", [], shot, false))) break;
                        if (shot.exact !is null) {
                            shot.clock.apply(Layer(timedWires(stmt, shot), [1, 0, 0]));
                            ++shot.counts["delays"];
                        }
                        break;
                    case Op.box:
                        auto wires = affected(stmt);
                        if (shot.exact !is null) shot.clock.apply(Layer(wires));
                        auto boxed = execute(stmt.body, [shot]);
                        foreach (path; boxed) if (path.exact !is null) path.clock.apply(Layer(wires));
                        next ~= boxed;
                        continue;
                    case Op.declare:
                        if (stmt.type == Type.qubit || stmt.constant) break;
                        if (stmt.wires.length) {
                            next ~= readout(stmt, shot);
                            continue;
                        }
                        auto binding = destinations[stmt];
                        shot.values.remove(binding);
                        shot.arrays.remove(binding);
                        shot.knownBits.remove(binding);
                        if (stmt.value !is null) store(stmt, shot);
                        else if (shot.simulation !is null && stmt.type == Type.bit) {
                            shot.values[binding] = new Number(Rational(0), false, false, true, binding.size,
                                                              double.nan, binding.array);
                            shot.knownBits[binding] = (BigInt(1) << binding.size) - 1;
                        }
                        break;
                    case Op.measure:
                        next ~= readout(stmt, shot);
                        continue;
                    case Op.reset:
                        if (stmt in pulseGates && simulatePulseOperation(stmt, "reset", [], shot, false)) break;
                        auto wires = runtimeWires(stmt.wires[0], shot);
                        if (shot.simulation !is null) {
                            foreach (wire; wires) shot.simulation.reset(wire);
                            break;
                        }
                        shot.clock.sync(wires, guardBits(stmt.wires[0].index, shot));
                        next ~= measureAll(wires, null, [], shot, true);
                        continue;
                    case Op.assign:
                        store(stmt, shot);
                        break;
                    case Op.gate:
                        simulateGate(stmt, shot);
                        break;
                    case Op.if_:
                        auto test = known(stmt.value, shot);
                        syncGuard(stmt, shot);
                        if (test is null) throw new AnalysisUnavailable();
                        auto branch = test.zero ? stmt.alternative : stmt.body;
                        if (shot.exact !is null && conditionalBitAssignments(stmt)) {
                            // The selected classical write also waits for the guard.
                            auto assignment = branch.length ? branch[0] :
                                (stmt.body.length ? stmt.body[0] : stmt.alternative[0]);
                            try {
                                auto key = bitCopyDestination(assignment, destinations[assignment], shot);
                                shot.clock.copyBits(guardBits(stmt.value, shot), [key]);
                            } catch (AnalysisUnavailable) {}
                        }
                        next ~= execute(branch, [shot]);
                        continue;
                    case Op.switch_:
                        auto selector = known(stmt.value, shot);
                        if (selector is null) throw new AnalysisUnavailable();
                        syncGuard(stmt, shot);
                        next ~= execute(selectArm(stmt, selector.value.numerator), [shot]);
                        continue;
                    case Op.for_, Op.while_:
                        next ~= executeLoop(stmt, shot);
                        continue;
                    case Op.expression_:
                        if (stmt.value.castDimensions.length) castContents(stmt.value, shot);
                        else known(stmt.value, shot);
                        break;
                    case Op.cal:
                        simulatePulseBlock(stmt, shot);
                        break;
                    case Op.subroutine, Op.return_:
                        throw new AnalysisUnavailable();
                    case Op.break_:
                        shot.flow = Flow.break_;
                        break;
                    case Op.continue_:
                        shot.flow = Flow.continue_;
                        break;
                    case Op.end_:
                        shot.flow = Flow.end_;
                        break;
                    case Op.block:
                        next ~= execute(stmt.body, [shot]);
                        continue;
                }
                next ~= shot;
            }
            paths = next;
        }
        return paths;
    }

    Shot[] singleWireRetry(Statement stmt, Shot shot) {
        if (stmt.body.length < 2 || stmt.body[0].op != Op.reset) return null;
        auto readout = stmt.body[$-1];
        if (readout.op != Op.measure || readout.target.index !is null) return null;
        auto target = destinations.get(readout, null);
        if (target is null || target.type != Type.bit || target.size != 1) return null;
        auto wires = runtimeWires(stmt.body[0].wires[0], shot);
        if (wires.length != 1 || runtimeWires(readout.wires[0], shot) != wires) return null;
        foreach (operation; stmt.body[1 .. $-1]) {
            if (operation.op == Op.barrier) continue;
            if (operation.op != Op.gate) return null;
            foreach (operand; operation.wires)
                if (runtimeWires(operand, shot) != wires) return null;
        }

        bool readsOnlyGuard(Expr expression) {
            if (expression is null) return true;
            if (expression.kind == ExprKind.name) return reads.get(expression, null) is target;
            if (expression.kind == ExprKind.call || expression.kind == ExprKind.index) return false;
            return readsOnlyGuard(expression.left) && readsOnlyGuard(expression.right);
        }
        if (!readsOnlyGuard(stmt.value)) return null;
        auto entry = known(stmt.value, shot);
        if (entry is null) return null;
        syncGuard(stmt, shot);
        if (entry.zero) return [shot];

        auto attempt = new Shot();
        attempt.exact = shot.exact.independent();
        attempt.values = shot.values.dup;
        attempt.arrays = shot.arrays.dup;
        attempt.aliases = shot.aliases.dup;
        attempt.knownBits = shot.knownBits.dup;
        Shot successTrial;
        foreach (trial; execute(stmt.body, [attempt])) {
            auto keepGoing = known(stmt.value, trial);
            if (keepGoing is null) throw new AnalysisUnavailable();
            if (keepGoing.zero) { successTrial = trial; break; }
        }
        if (successTrial is null) throw new AnalysisUnavailable();
        auto success = successTrial.exact.probability();
        if (!success.root.isZero() || success.rational.isZero()) throw new AnalysisUnavailable();
        auto multiplier = Rational(1) / success.rational;
        auto extraAttempts = multiplier - Rational(1);

        // The first reset can collapse entangled spectators. Evaluate a
        // real attempt and condition it on success, retaining those branches.
        Shot[] paths;
        foreach (trial; execute(stmt.body, [shot])) {
            auto keepGoing = known(stmt.value, trial);
            if (keepGoing is null) throw new AnalysisUnavailable();
            if (!keepGoing.zero) continue;
            syncGuard(stmt, trial);
            trial.weight = trial.weight * multiplier;
            if (!extraAttempts.isZero()) foreach (metric, amount; successTrial.counts) {
                auto earlier = trial.retryCosts.get(metric, Rational(0));
                trial.retryCosts[metric] = earlier + extraAttempts * Rational(cast(long)amount);
            }
            paths ~= trial;
        }
        if (!paths.length) throw new AnalysisUnavailable();
        return paths;
    }

    Shot[] executeLoop(Statement stmt, Shot initial) {
        if (stmt.op == Op.while_ && initial.exact !is null) {
            if (auto paths = singleWireRetry(stmt, initial)) return paths;
        }
        Domain space;
        if (stmt.op == Op.for_) {
            auto limit = executionBudget.remaining;
            if (!limit) throw new AnalysisUnavailable();
            space = domain(stmt, initial, limit);
            if (!space.known || !space.complete && !space.values.length && space.length ||
                space.length > limit && !mayExit(stmt.body)) throw new AnalysisUnavailable();
        }
        Shot[] current = [initial], done;
        foreach (i; 0 .. (stmt.op == Op.for_ ? space.length : ulong.max)) {
            Shot[] enter;
            foreach (shot; current) {
                executionBudget.spend(1);
                if (stmt.op == Op.for_) {
                    auto iterator = destinations[stmt];
                    setIteration(shot, iterator, space, i, stmt.span);
                } else {
                    auto guard = known(stmt.value, shot);
                    syncGuard(stmt, shot);
                    if (guard is null) throw new AnalysisUnavailable();
                    if (guard.zero) {
                        done ~= shot;
                        continue;
                    }
                }
                enter ~= shot;
            }
            current = [];
            foreach (shot; execute(stmt.body, enter)) {
                if (shot.flow == Flow.end_) done ~= shot;
                else {
                    if (shot.flow == Flow.break_) done ~= shot;
                    else current ~= shot;
                    shot.flow = Flow.normal;
                }
            }
            if (!current.length) break;
        }
        if (stmt.op == Op.while_ && current.length) throw new AnalysisUnavailable();
        return done ~ current;
    }

    static Number* stored(Binding destination, Number* value) {
        if (value is null || value.timing || value.initializedBits !is null) throw new AnalysisUnavailable();
        if (destination.type == Type.bool_) return new Number(Rational(!value.zero));
        if (value.inPi || value.complexValue || !value.finite || !value.value.isInteger())
            throw new AnalysisUnavailable();
        auto raw = value.value.numerator;
        switch (destination.type) {
            case Type.bit:
                auto packed = destination.dimensions.length ? destination.valueWidth != 0 : destination.array;
                auto width = destination.dimensions.length ? max(1, destination.valueWidth) : destination.size;
                if (width > 4096) break;
                if (raw >= 0 && raw < (BigInt(1) << width))
                    return new Number(value.value, false, false, true, width, double.nan, packed);
                break;
            case Type.int_, Type.uint_:
                if (value.fractional) break;
                auto width = destination.valueWidth ? destination.valueWidth : 64;
                if (width > 4096) break;
                const signed = destination.type == Type.int_;
                auto upper = BigInt(1) << (width - signed);
                if (raw >= (signed ? -upper : BigInt(0)) && raw < upper)
                    return new Number(value.value, false, false, !signed, width);
                break;
            default: break;
        }
        throw new AnalysisUnavailable();
    }

    void store(Statement stmt, Shot shot, Number* supplied = null) {
        auto target = destinations[stmt];
        if (target.dimensions.length) {
            storeArray(stmt, target, shot, supplied);
            return;
        }
        auto value = supplied is null ? known(stmt.value, shot) : supplied;
        if (target.bitView.length || target.type == Type.bit && target.runtimeAliasParts.length) {
            storeBitView(stmt, target, value, shot);
            return;
        }
        if (slice(stmt.target.index)) {
            storeBitSlice(stmt, target, value, shot);
            return;
        }
        if (stmt.target.index !is null && bitAddressable(target.type) && target.valueWidth) {
            if (stmt.name != "=") throw new AnalysisUnavailable();
            auto index = arrayIndex(stmt.target.index, target.valueWidth, shot);
            shot.values[target] = elementWithBit(target, shot.values.get(target, null), index, value);
            if (shot.exact !is null)
                shot.clock.copyBits(guardBits(stmt.value, shot) ~ guardBits(stmt.target.index, shot), [target.readySlot]);
            return;
        }
        if (target.type == Type.duration || target.type == Type.stretch) {
            if (stmt.op == Op.assign && stmt.name != "=") {
                auto left = shot.values.get(target, null);
                harmonizeDurations(left, value);
                value = left is null || value is null ? null : binary(stmt.span, stmt.name[0 .. $-1], left, value);
            }
            if (value !is null && !value.timing)
                throw new Diagnostic(stmt.span, "duration assignment requires a timing expression");
            shot.values[target] = value;
            return;
        }
        if (target.type == Type.float_ || target.type == Type.angle || target.type == Type.complex_) {
            if (stmt.target.index !is null) throw new AnalysisUnavailable();
            if (stmt.op == Op.assign && stmt.name != "=") {
                auto prior = shot.values.get(target, null);
                value = prior is null || value is null ? null : binary(stmt.span, stmt.name[0 .. $-1], prior, value);
            }
            auto converted = target.type == Type.angle ? asAngle(value, target.valueWidth) :
                             target.type == Type.complex_ ? asComplex(value, target.valueWidth) : asFloat(value, target.valueWidth);
            if (converted is null) throw new AnalysisUnavailable();
            shot.values[target] = converted;
            if (shot.exact !is null)
                shot.clock.copyBits(guardBits(stmt.value, shot), [target.readySlot]);
            return;
        }
        if (stmt.op == Op.assign && stmt.name != "=") {
            auto left = shot.values.get(target, null);
            if (left is null || value is null || stmt.target.index !is null) throw new AnalysisUnavailable();
            value = binary(stmt.span, stmt.name[0 .. $-1], left, value);
        }
        if (shot.exact !is null) {
            size_t[] destinations;
            if (stmt.target.index !is null) destinations = [target.readySlot + (target.type == Type.bit ? offsetOf(stmt.target, target, shot) : 0)];
            else foreach (i; 0 .. target.size) destinations ~= target.readySlot + i;
            shot.clock.copyBits(guardBits(stmt.value, shot), destinations);
        }
        if (stmt.target.index !is null) {
            if (target.type != Type.bit || value is null || !value.finite || value.value.numerator < 0 ||
                    value.value.numerator > 1 || value.inPi || !value.value.isInteger())
                throw new AnalysisUnavailable();
            writeBit(target, offsetOf(stmt.target, target, shot), value.value.numerator == 1, shot);
        } else {
            shot.values[target] = stored(target, value);
            if (target.type == Type.bit) shot.knownBits[target] = (BigInt(1) << target.size) - 1;
        }
    }

    void storeBitView(Statement stmt, Binding target, Number* value, Shot shot) {
        auto offsets = readoutOffsets(stmt.target, target, shot);
        if (stmt.name != "=") {
            auto previous = readBits(target, offsets, target.array, shot);
            value = previous is null || value is null ? null :
                binary(stmt.span, stmt.name[0 .. $-1], previous, value);
        }
        if (offsets.length > 4096 || value is null || value.inPi || value.timing || !value.finite ||
            !value.value.isInteger() || value.value.numerator < 0 ||
            value.value.numerator >= (BigInt(1) << offsets.length) ||
            value.bits && value.integerWidth != offsets.length) throw new AnalysisUnavailable();
        foreach (offset; offsets)
            if (bitAddress(target, offset, shot).register_.immutableValue)
                throw new Diagnostic(stmt.target.span, "cannot write a constant bit through an alias");
        if (shot.exact !is null) {
            size_t[] keys;
            foreach (offset; offsets) keys ~= bitAddress(target, offset, shot).key;
            shot.clock.copyBits(guardBits(stmt.value, shot) ~ guardBits(stmt.target.index, shot), keys);
        }
        foreach (i, offset; offsets) writeBit(target, offset, ((value.value.numerator >> i) & 1) != 0, shot);
    }

    void storeBitSlice(Statement stmt, Binding target, Number* value, Shot shot) {
        auto width = target.type == Type.bit ? (target.array ? target.size : 0) :
                     bitAddressable(target.type) ? target.valueWidth : 0;
        if (!width || width > 4096) throw new AnalysisUnavailable();
        auto offsets = selectionOffsets(stmt.target.index, width, shot);
        auto old = shot.values.get(target, null);
        if (stmt.name != "=") {
            auto previous = target.type == Type.bit ? readBits(target, offsets, true, shot) : selectedBits(old, offsets);
            value = previous is null || value is null ? null : binary(stmt.span, stmt.name[0 .. $-1], previous, value);
        }
        auto raw = old is null ? BigInt(0) : old.angleWidth ? angleBits(old) : old.value.numerator;
        auto mask = BigInt(0);
        raw = writeSelectedBits(raw, value, offsets, &mask);
        if (target.type == Type.bit)
            shot.knownBits[target] = shot.knownBits.get(target, BigInt(0)) | mask;
        shot.values[target] = target.type == Type.bit ? typedBitPattern(target, raw) : updatedBits(target, old, raw, mask);
        if (shot.exact !is null) {
            size_t[] keys;
            if (target.type == Type.bit) foreach (offset; offsets) keys ~= target.readySlot + offset;
            else keys = [target.readySlot];
            shot.clock.copyBits(guardBits(stmt.value, shot) ~ guardBits(stmt.target.index, shot), keys);
        }
    }

    static BigInt writeSelectedBits(BigInt raw, Number* value, size_t[] offsets, BigInt* mask = null) {
        if (offsets.length > 4096 || value is null || value.inPi || value.timing || value.complexValue || !value.finite ||
            !value.value.isInteger() || value.value.numerator < 0 ||
            value.value.numerator >= (BigInt(1) << offsets.length) || value.bits && value.integerWidth != offsets.length)
            throw new AnalysisUnavailable();
        foreach (i, offset; offsets) {
            auto bit = BigInt(1) << offset;
            if (mask !is null) *mask |= bit;
            if (((value.value.numerator >> i) & 1) == 0) raw &= ~bit;
            else raw |= bit;
        }
        return raw;
    }

    static Number* typedBitPattern(Binding target, BigInt raw) {
        if (target.type == Type.angle) return fromAngleBits(raw, target.valueWidth);
        if (target.type == Type.int_) raw = signedPattern(raw, target.valueWidth);
        return stored(target, new Number(Rational(raw, BigInt(1))));
    }

    void storeArray(Statement stmt, Binding array, Shot shot, Number* supplied = null) {
        if (stmt.target.index is null) {
            shot.arrays[array] = copyArray(stmt.value, array, shot);
            return;
        }
        auto subscripts = axes(stmt.target.index);
        if (arraySlice(subscripts, array.dimensions.length)) {
            auto region = arraySection(stmt.target.index, array, shot);
            auto content = gatherArray(stmt.value, array, region.shape, region.cells, shot);
            auto current = writableArray(array, shot);
            auto keys = shot.exact is null ? null : new size_t[region.cells];
            auto selectionKeys = shot.exact is null ? null : guardBits(stmt.target.index, shot);
            foreach (i, element; content.elements) {
                auto offset = region.offset(i);
                current.elements[offset] = element;
                if (shot.exact !is null) {
                    keys[i] = array.readySlot + offset;
                    content.dependencies[i] ~= selectionKeys;
                }
            }
            if (shot.exact !is null) shot.clock.copyCells(content.dependencies, keys);
            return;
        }
        auto offset = elementAddress(subscripts, array, shot);
        auto current = arrayData(array, shot);
        auto old = current is null ? null : current.elements[offset];
        Number* next;
        if (subscripts.length > array.dimensions.length) {
            auto index = subscripts[$-1];
            if (slice(index)) {
                if (old is null && array.type != Type.bit || array.valueWidth > 4096) throw new AnalysisUnavailable();
                auto offsets = selectionOffsets(index, array.valueWidth, shot);
                auto bits = known(stmt.value, shot);
                if (stmt.name != "=") {
                    auto previous = selectedBits(old, offsets);
                    if (bits is null || previous is null) throw new AnalysisUnavailable();
                    bits = binary(stmt.span, stmt.name[0 .. $-1], previous, bits);
                }
                auto raw = old is null ? BigInt(0) : old.angleWidth ? angleBits(old) : old.value.numerator;
                BigInt written;
                auto updated = writeSelectedBits(raw, bits, offsets, &written);
                next = updatedBits(array, old, updated, written);
            } else {
                if (stmt.name != "=") throw new AnalysisUnavailable();
                next = elementWithBit(array, old, arrayIndex(index, array.valueWidth, shot), known(stmt.value, shot));
            }
        } else {
            next = supplied is null ? arrayElement(stmt.value, array, shot) : scalarValue(supplied, array);
            if (stmt.op == Op.assign && stmt.name != "=") {
                if (old is null) throw new AnalysisUnavailable();
                next = binary(stmt.span, stmt.name[0 .. $-1], old, next);
                if (array.type == Type.angle) next = asAngle(next, array.valueWidth);
                else if (array.type == Type.float_) next = asFloat(next, array.valueWidth);
                else if (array.type == Type.complex_) next = asComplex(next, array.valueWidth);
                else if (array.type != Type.duration) next = stored(array, next);
                if (next is null) throw new AnalysisUnavailable();
            }
        }

        writableArray(array, shot).elements[offset] = next;
        if (shot.exact !is null) {
            auto dependencies = guardBits(stmt.value, shot) ~ guardBits(stmt.target.index, shot);
            shot.clock.copyBits(dependencies, [array.readySlot + offset]);
        }
    }

    ArrayValue writableArray(Binding array, Shot shot) {
        if (shot.exact !is null && array.cells > 4096) throw new AnalysisUnavailable();
        auto current = arrayData(array, shot);
        if (current is null) current = new ArrayValue(new Number*[](array.cells));
        else if (current.needsCopy) current = new ArrayValue(current.elements.dup);
        return shot.arrays[array] = current;
    }

    static Number* elementWithBit(Binding binding, Number* old, size_t index, Number* bit) {
        if (bit is null || bit.inPi || bit.timing || !bit.finite || !bit.value.isInteger() ||
            (bit.value.numerator != 0 && bit.value.numerator != 1))
            throw new AnalysisUnavailable();
        auto original = old is null ? BigInt(0) : old.angleWidth ? angleBits(old) : old.value.numerator;
        auto mask = BigInt(1) << index;
        auto raw = bit.value.isZero() ? original & ~mask : original | mask;
        return updatedBits(binding, old, raw, mask);
    }

    static Number* updatedBits(Binding binding, Number* old, BigInt raw, BigInt written) {
        auto result = typedBitPattern(binding, raw);
        if (old !is null && old.initializedBits is null) return result;
        auto initialized = old is null ? written : written | *old.initializedBits;
        auto width = max(1, binding.valueWidth);
        if (initialized != (BigInt(1) << width) - 1) result.initializedBits = new BigInt(initialized);
        return result;
    }

    size_t offsetOf(Reference operand, Binding binding, Shot shot) {
        auto value = known(operand.index, shot);
        if (value is null || value.inPi || value.fractional || !value.value.isInteger())
            throw new AnalysisUnavailable();
        auto offset = value.value.numerator;
        if (offset < 0) offset += binding.size;
        if (offset < 0 || offset >= binding.size)
            throw new Diagnostic(operand.span, "runtime index is out of range");
        return cast(size_t) offset.toLong();
    }

    void writeBit(Binding target, size_t offset, bool value, Shot shot) {
        auto address = bitAddress(target, offset, shot);
        target = address.register_;
        offset = address.offset;
        if (target.immutableValue) throw new Exception("cannot write a constant bit through an alias");
        if (target.size > 4096) throw new AnalysisUnavailable();
        auto mask = BigInt(1) << offset;
        auto existing = shot.values.get(target, null);
        auto raw = existing is null ? BigInt(0) : existing.value.numerator;
        raw = value ? raw | mask : raw & ~mask;
        shot.values[target] = new Number(Rational(raw, BigInt(1)), false, false, true,
                                         target.size, double.nan, target.array);
        shot.knownBits[target] = shot.knownBits.get(target, BigInt(0)) | mask;
    }

    void chargeWires(Reference operand, Binding binding) {
        if (auto view = operand.span.begin in selections) spendSchedule((*view).length);
        else if (!slice(operand.index)) spendSchedule(operand.index is null ? binding.size : 1);
    }

    void captureRuntimeAlias(Statement stmt, Shot shot) {
        auto binding = destinations.get(stmt, null);
        if (binding is null) return;
        AliasView view;
        bool[size_t] used;
        foreach (operand; binding.runtimeAliasParts) {
            if (binding.type == Type.qubit) {
                auto wires = runtimeWires(operand, shot);
                executionBudget.spend(wires.length);
                foreach (wire; wires) {
                    if (wire in used) throw new Diagnostic(operand.span, "overlapping quantum alias parts");
                    used[wire] = true;
                    view.wires ~= wire;
                }
            } else {
                auto source = operands[operand.span.begin];
                auto offsets = readoutOffsets(operand, source, shot);
                executionBudget.spend(offsets.length);
                foreach (offset; offsets) {
                    auto bit = bitAddress(source, offset, shot);
                    if (bit.key in used) throw new Diagnostic(operand.span, "overlapping classical bit alias parts");
                    used[bit.key] = true;
                    view.bits ~= bit;
                }
            }
        }
        shot.aliases[binding] = view;
    }

    size_t[] runtimeWires(Reference operand, Shot shot, bool budgeted = false) {
        auto address = operands.get(operand.span.begin, null);
        if (address is null) throw new AnalysisUnavailable();
        if (address.runtimeAliasParts.length) {
            if (shot is null) throw new AnalysisUnavailable();
            auto captured = shot.aliases.get(address, AliasView.init).wires;
            if (!captured.length) throw new AnalysisUnavailable();
            if (operand.index is null) {
                if (budgeted) spendSchedule(captured.length);
                return captured;
            }
            if (!slice(operand.index)) {
                if (budgeted) spendSchedule();
                return [captured[arrayIndex(operand.index, captured.length, shot)]];
            }
            size_t[] selected;
            foreach (index; selectionOffsets(operand.index, captured.length, shot, budgeted)) selected ~= captured[index];
            return selected;
        }
        if (budgeted) chargeWires(operand, address);
        size_t[] result;
        if (auto view = operand.span.begin in selections) {
            foreach (wire; *view) result ~= wire.id;
            return result;
        }
        if (slice(operand.index)) {
            foreach (wire; selectedWires(operand, address, shot, budgeted)) result ~= wire.id;
            return result;
        }
        if (operand.index !is null) return [boundWire(address, offsetOf(operand, address, shot)).id];
        if (address.wireView.length) {
            foreach (wire; address.wireView) result ~= wire.id;
            return result;
        }
        foreach (wire; address.first .. address.first + address.size) result ~= wire;
        return result;
    }

    void visitGate(Statement stmt, Shot shot, scope void delegate(size_t[], Wire[]) visitor, bool budgeted = false) {
        size_t copies = 1;
        size_t[][] operands;
        foreach (operand; stmt.wires) {
            auto actual = runtimeWires(operand, shot, budgeted);
            if (actual.length != 1) {
                if (copies != 1 && copies != actual.length)
                    throw new Diagnostic(stmt.span, "gate broadcast widths do not match");
                copies = actual.length;
            }
            operands ~= actual;
        }
        foreach (i; 0 .. copies) {
            size_t[] indices;
            Wire[] wires;
            foreach (actual; operands) {
                auto index = actual.length == 1 ? actual[0] : actual[i];
                if (indices.canFind(index)) throw new Diagnostic(stmt.span, "overlapping runtime gate operands");
                indices ~= index;
                wires ~= Wire(index, "");
            }
            visitor(indices, wires);
        }
    }

    JSONValue pulseArguments(Expr[] arguments, CalibrationSignature* calibration, Shot shot) {
        JSONValue[] values;
        foreach (i, argument; arguments) {
            auto parameter = calibration.parameters[i];
            if (parameter.access == ArrayAccess.mutable_)
                throw new Diagnostic(argument.span, "pulse simulation requires a readonly array parameter");
            if (parameter.access == ArrayAccess.readonly_) {
                if (shot is null) throw new AnalysisUnavailable();
                values ~= externArrayInput(argument, externArray(argument, parameter, shot), shot);
                continue;
            }
            auto value = known(argument, shot);
            if (value is null || value.initializedBits !is null)
                throw new Diagnostic(argument.span, "pulse argument must have a runtime value");
            if (parameter.type !is null) {
                values ~= externScalar(parameter.type, scalarValue(value, parameter.type));
                continue;
            }
            if (value.angleWidth) values ~= JSONValue(bitString(angleBits(value), value.angleWidth));
            else {
                auto type = value.complexValue ? Type.complex_ : value.bits ? Type.bit :
                    value.inPi || value.fractional || value.floatWidth ? Type.float_ : Type.int_;
                values ~= scalarOutput(type, value);
            }
        }
        return JSONValue(values);
    }

    bool hasPulseModel() const { return options.host !is null && options.host.supportsPulses(); }

    void selectPulseFallback(Statement stmt, string name, Expr[] arguments, ref Bound[string] counts) {
        if (targeted || !options.simulate || !hasPulseModel() || !stmt.wires.length) return;
        if (!matchingCalibrations(name, arguments, stmt.wires, false).length &&
            (!arguments.length || !matchingCalibrations(name, [], stmt.wires, false).length)) return;
        pulseGates[stmt] = false;
        opaquePulses = true;
        add(counts, "t-count", Bound(0, 0, true));
    }

    JSONValue pulseGrammar() {
        return calibrationLanguage.length ? JSONValue(calibrationLanguage[1 .. $-1]) : JSONValue(null);
    }

    Matrix pulseUnitary(JSONValue reply, size_t wires, Span span, ProofBudget budget = null) {
        auto data = reply["unitary"];
        if (data.isNull) return Matrix.init;
        if (!fitsUnitary(wires, options.maxInlineStatements))
            throw new Diagnostic(span, "pulse model matrix exceeds the matrix budget");
        auto size = cast(size_t)1 << wires;
        auto rows = data.array;
        if (rows.length != size) throw new Diagnostic(span, "pulse model matrix has the wrong dimensions");
        if (budget is null) budget = executionBudget;
        budget.spend(size * size * size);
        auto matrix = Matrix(size);
        foreach (row, value; rows) {
            if (value.array.length != size) throw new Diagnostic(span, "pulse model matrix has the wrong dimensions");
            foreach (column, entry; value.array) {
                auto re = externReal(entry["re"]), im = externReal(entry["im"]);
                if (!isFinite(re) || !isFinite(im))
                    throw new Diagnostic(span, "pulse model matrix must contain finite entries");
                matrix.at(row, column) = Complex64(re, im);
            }
        }
        auto gram = matrix.conjugateTranspose() * matrix;
        foreach (row; 0 .. size)
            foreach (column; 0 .. size) {
                auto value = gram.at(row, column);
                if (!isFinite(value.re) || !isFinite(value.im) ||
                    abs(value.re - (row == column ? 1 : 0)) > 1e-8 || abs(value.im) > 1e-8)
                    throw new Diagnostic(span, "pulse model matrix is not unitary");
            }
        return matrix;
    }

    CalibrationSignature* runtimeCalibration(string name, Expr[] arguments, Statement stmt, Shot shot, bool readout,
                                               bool required = true) {
        if (auto chosen = stmt in calibratedMeasurements)
            foreach (ref candidate; calibrated[name])
                if (candidate.definition is *chosen) return &candidate;
        auto matches = matchingCalibrations(name, arguments, stmt.wires, readout, true, shot);
        if (!matches.length) {
            if (!required) return null;
            throw new Diagnostic(stmt.span, "no runtime calibration matches " ~ name);
        }
        if (matches.length != 1) throw new Diagnostic(stmt.span, "ambiguous runtime calibration for " ~ name);
        return matches[0];
    }

    JSONValue requestPulse(string name, CalibrationSignature* calibration, JSONValue arguments,
                           size_t[] indices, Number* requestedDuration, string kind = "") {
        auto span = calibration.definition.span;
        if (!kind.length) kind = calibration.result is null ? "gate" : "readout";
        return options.host.callPulse(name, JSONValue([
            "kind": JSONValue(kind),
            "grammar": pulseGrammar(),
            "definition": JSONValue(program.source[span.begin .. span.end]),
            "arguments": arguments,
            "qubits": JSONValue(indices),
            "duration": scalarOutput(Type.duration, requestedDuration),
        ]));
    }

    Number* pulseDuration(string name, CalibrationSignature* calibration, Expr[] arguments,
                          size_t[] indices, Span span) {
        Number* value;
        try {
            auto data = pulseArguments(arguments, calibration, null);
            auto reply = requestPulse(name, calibration, data, indices, null, "duration");
            value = externResult(scalarType(Type.duration, null, span), reply["duration"], span);
        } catch (Exception) { throw new AnalysisUnavailable(); }
        if (value.value < Rational(0)) throw new Diagnostic(span, "pulse model duration must be nonnegative");
        return value;
    }

    void beginPulseLowering() {
        if (pulseLoweringBudget is null) pulseLoweringBudget = new ProofBudget(sourceWork(65_536, 16));
    }

    void appendPulseUnitary(ref typeof(appender!string()) source, JSONValue reply, Wire[] wires, Span span) {
        auto matrix = pulseUnitary(reply, wires.length, span, pulseLoweringBudget);
        if (!matrix.size) return;
        lowerMatrix(matrix, "", wires, options.maxInlineStatements, span, (name, modifier, angles, selected) {
            pulseLoweringBudget.spend(1);
            if (modifier.length) source.put(modifier ~ " @ ");
            source.put(name);
            if (angles.length) {
                string[] values;
                foreach (angle; angles)
                    values ~= angle.exact ? unshadowedPhase(angle.turnsOfPi.piText()) :
                              format!"%.17g"(angle.radians);
                source.put("(" ~ values.join(", ") ~ ")");
            }
            if (selected.length) {
                string[] operands_;
                foreach (wire; selected) operands_ ~= wire.text;
                source.put(" " ~ operands_.join(", "));
            }
            source.put(";\n");
        });
    }

    string compilePulseUnitary(Statement stmt) {
        auto requested = known(stmt.size);
        if (stmt.size !is null && requested is null)
            throw new Diagnostic(stmt.span, "pulse unitary lowering requires a static duration");
        auto calibration = runtimeCalibration(stmt.name, stmt.arguments, stmt, null, false);
        beginPulseLowering();
        auto replacement = appender!string;
        openRotationBlock(replacement, stmt);
        size_t[] temporary;
        scope(exit) foreach (offset; temporary) selections.remove(offset);
        try {
            auto arguments = pulseArguments(stmt.arguments, calibration, null);
            auto operands = planGateOperands(stmt, false, temporary);
            foreach (lane; 0 .. operands.copies) {
                pulseLoweringBudget.spend(1 + stmt.wires.length);
                Wire[] wires;
                size_t[] ids;
                foreach (operand; stmt.wires) {
                    auto wire = wireAt(operand, lane);
                    wires ~= wire;
                    ids ~= wire.id;
                }
                auto reply = requestPulse(stmt.name, calibration, arguments, ids, requested, "unitary");
                appendPulseUnitary(replacement, reply, wires, stmt.span);
            }
        } catch (AnalysisUnavailable) {
            throw new Diagnostic(stmt.span, "pulse unitary lowering exceeded its work budget or needs static values");
        } catch (Diagnostic error) {
            throw error;
        } catch (Exception error) {
            throw new Diagnostic(stmt.span, "pulse model " ~ stmt.name ~ ": " ~ error.msg);
        }
        replacement.put("}");
        return replacement.data;
    }

    string pulseLiteral(Binding type, Number* value, Span span) {
        string realLiteral(double number) {
            if (isNaN(number)) return "(0.0/0.0)";
            if (!isFinite(number)) return number < 0 ? "(-1.0/0.0)" : "(1.0/0.0)";
            return format!"%.17e"(number);
        }
        final switch (type.type) {
            case Type.bool_: return value.zero ? "false" : "true";
            case Type.bit:
                return type.array ? "\"" ~ bitString(value.value.numerator, type.size) ~ "\"" :
                       value.zero ? "0" : "1";
            case Type.int_, Type.uint_: return value.value.numerator.to!string;
            case Type.float_: return realLiteral(asDouble(value));
            case Type.angle:
                return type.valueWidth ? "\"" ~ bitString(angleBits(value), type.valueWidth) ~ "\"" :
                       realLiteral(asDouble(value));
            case Type.complex_:
                if (!value.finite) throw new Diagnostic(span, "a lowered complex pulse result must be finite");
                return format!"(%.17e + (%.17eim))"(value.floating, value.imaginary);
            case Type.duration, Type.stretch:
                auto unit = value.timing == TimingUnit.ns ? "ns" : "dt";
                return format!"(%s%s / %s)"(value.value.numerator, unit, value.value.denominator);
            case Type.qubit: assert(0);
        }
    }

    string compilePulseReadout(Statement stmt, Binding[] runtime) {
        const declaring = stmt.op == Op.declare;
        auto target = declaring ? scalarType(stmt.type, stmt.size, stmt.span) : destinations[stmt];
        auto name = rotationTemporary() ~ "readout";
        auto replacement = appender!string;
        const wrap = declaring ? stmt.needsBraces : runtime.length && (stmt.needsBraces || stmt.annotations.length);
        if (wrap) replacement.put("{\n");
        string declaration;
        if (declaring) {
            auto width = stmt.size is null ? "" : program.source[stmt.size.span.begin .. stmt.size.span.end];
            declaration = sizedTypeName(stmt.type, width);
            replacement.put(declaration ~ " " ~ name ~ ";\n");
        }
        auto destination = name;
        auto assignment = "=";
        if (!declaring) {
            destination = program.source[stmt.target.span.begin .. stmt.target.span.end];
            assignment = stmt.name;
        }
        string lowerVariant() {
            return lowerPulseReadout(stmt, target, destination, assignment);
        }
        Bound[string] ignored;
        replacement.put(runtime.length ? specialize(stmt, runtime, runtime, ignored, &lowerVariant) : lowerVariant());
        if (declaring) {
            foreach (annotation; stmt.annotations)
                replacement.put(program.source[annotation.begin .. annotation.end] ~ "\n");
            if (stmt.direction == Direction.output) replacement.put("output ");
            replacement.put(declaration ~ " " ~ stmt.name ~ " = " ~ name ~ ";");
        }
        if (wrap) replacement.put("\n}");
        return replacement.data;
    }

    string lowerPulseReadout(Statement stmt, Binding target, string destination, string assignment) {
        auto call = stmt.quantumCall;
        auto calibration = runtimeCalibration(call.text, call.arguments, stmt, null, true);
        auto type = calibration.result;
        auto bits = type.type == Type.bit ? type.size : 0;
        auto name = rotationTemporary() ~ "result";
        auto replacement = appender!string;
        replacement.put("{\n");
        size_t[] temporary;
        scope(exit) foreach (offset; temporary) selections.remove(offset);
        beginPulseLowering();
        try {
            auto arguments = pulseArguments(call.arguments, calibration, null);
            auto operands = planGateOperands(stmt, false, temporary);
            const copies = operands.copies;
            pulseLoweringBudget.spend(copies);
            if (!bits && copies != 1)
                throw new Diagnostic(stmt.span, "non-bit calibration results require one set of operands");
            const packed = bits && (type.array || copies > 1);
            const width = copies * bits;
            if (bits) {
                auto writable = stmt.op == Op.declare ? Bound(target.size, target.size) :
                                measurementTargetWidth(stmt.target, target);
                if (width < writable.lower || width > writable.upper)
                    throw new Diagnostic(stmt.span, "calibration readout needs a writable bit target of the same width");
            }
            auto extent = packed ? width.to!string : type.valueWidth ? type.valueWidth.to!string : "";
            replacement.put(sizedTypeName(type.type, extent) ~ " " ~ name ~ ";\n");
            foreach (lane; 0 .. copies) {
                pulseLoweringBudget.spend(stmt.wires.length + bits);
                Wire[] wires;
                size_t[] ids;
                foreach (operand; stmt.wires) {
                    auto wire = wireAt(operand, lane);
                    wires ~= wire;
                    ids ~= wire.id;
                }
                auto reply = requestPulse(call.text, calibration, arguments, ids, null, "readout-lowering");
                appendPulseUnitary(replacement, reply, wires, stmt.span);
                auto field = name;
                if (bits && copies > 1)
                    field ~= bits == 1 ? format!"[%s]"(lane) : format!"[%s:%s]"(lane * bits, (lane + 1) * bits - 1);
                string literal(JSONValue raw) {
                    return pulseLiteral(type, externResult(type, raw, stmt.span), stmt.span);
                }
                if (auto readout = "measurement" in reply.object) {
                    auto index = externInteger((*readout)["operand"]);
                    if (index < 0 || index >= wires.length)
                        throw new Diagnostic(stmt.span, "pulse measurement operand is out of range");
                    auto wire = wires[cast(size_t)index.toLong()];
                    if (anyMeasureCalibration !is null ||
                        wire.text.isPhysical && (wire.id in physicalMeasureCalibrations) !is null)
                        throw new Diagnostic(stmt.span, "lowered pulse readout needs an uncalibrated measure instruction");
                    auto outcome = rotationTemporary() ~ "outcome";
                    replacement.put(format!"bit %s = measure %s;\nif (%s) { %s = %s; } else { %s = %s; }\n"(
                        outcome, wire.text, outcome, field, literal((*readout)["one"]),
                        field, literal((*readout)["zero"])));
                } else replacement.put(format!"%s = %s;\n"(field, literal(reply["result"])));
            }
        } catch (AnalysisUnavailable) {
            throw new Diagnostic(stmt.span, "pulse readout lowering exceeded its work budget or needs static values");
        } catch (Diagnostic error) {
            throw error;
        } catch (Exception error) {
            throw new Diagnostic(stmt.span, "pulse model " ~ call.text ~ ": " ~ error.msg);
        }
        replacement.put(destination ~ " " ~ assignment ~ " " ~ name ~ ";\n}\n");
        return replacement.data;
    }

    void simulatePulseBlock(Statement stmt, Shot shot) {
        if (shot.simulation is null || !hasPulseModel()) throw new AnalysisUnavailable();
        try {
            auto visible = pulseCaptures.get(stmt, null);
            executionBudget.spend(visible.length);
            JSONValue[string] captures;
            foreach (name, binding; visible) captures[name] = externScalar(binding, bindingValue(binding, shot));
            auto reply = options.host.callPulse("cal", JSONValue([
                "kind": JSONValue("inline"),
                "grammar": pulseGrammar(),
                "definition": JSONValue(program.source[stmt.span.begin .. stmt.span.end]),
                "captures": JSONValue(captures),
            ]));
            size_t[] indices;
            if (auto wires = "qubits" in reply.object) foreach (value; (*wires).array) {
                auto index = externInteger(value);
                if (index < 0 || index >= logicalWidth) throw new Diagnostic(stmt.span, "pulse model qubit is out of range");
                auto wire = cast(size_t)index.toLong();
                if (indices.canFind(wire)) throw new Diagnostic(stmt.span, "pulse model repeats a qubit");
                indices ~= wire;
            }
            auto matrix = pulseUnitary(reply, indices.length, stmt.span);
            Number*[Binding] updates;
            if (auto written = "updates" in reply.object) foreach (name, value; (*written).object) {
                auto binding = visible.get(name, null);
                if (binding is null || binding.immutableValue)
                    throw new Diagnostic(stmt.span, "pulse model cannot write capture " ~ name);
                updates[binding] = externResult(binding, value, stmt.span);
            }
            if (matrix.size) shot.simulation.gate(matrix, indices, "");
            foreach (binding, value; updates) {
                shot.values[binding] = value;
                if (binding.type == Type.bit) shot.knownBits[binding] = (BigInt(1) << binding.size) - 1;
            }
        } catch (Diagnostic error) { throw error; }
        catch (Exception error) { throw new Diagnostic(stmt.span, "pulse model cal: " ~ error.msg); }
    }

    bool simulatePulseOperation(Statement stmt, string name, Expr[] expressions, Shot shot, bool required) {
        if (shot.simulation is null) throw new AnalysisUnavailable();
        auto calibration = runtimeCalibration(name, expressions, stmt, shot, false, required);
        if (calibration is null) return false;
        try {
            auto arguments = pulseArguments(expressions, calibration, shot);
            auto requested = known(stmt.size, shot);
            visitGate(stmt, shot, (indices, wires) {
                auto reply = requestPulse(name, calibration, arguments, indices, requested);
                auto matrix = pulseUnitary(reply, indices.length, stmt.span);
                if (name == "reset") {
                    auto reset = "reset" in reply.object;
                    if (reset !is null && reset.type != JSONType.true_ && reset.type != JSONType.false_)
                        throw new Diagnostic(stmt.span, "pulse reset option must be boolean");
                    if (reset is null || reset.type == JSONType.true_) shot.simulation.reset(indices[0]);
                }
                if (matrix.size) shot.simulation.gate(matrix, indices, "");
            });
        } catch (Diagnostic error) { throw error; }
        catch (Exception error) { throw new Diagnostic(stmt.span, "pulse model " ~ name ~ ": " ~ error.msg); }
        return true;
    }

    void simulatePulseReadout(Statement stmt, Shot shot) {
        if (shot.simulation is null) throw new AnalysisUnavailable();
        auto call = stmt.quantumCall;
        auto name = call is null ? "measure" : call.text;
        auto expressions = call is null ? [] : call.arguments;
        auto calibration = runtimeCalibration(name, expressions, stmt, shot, true);
        auto target = destinations.get(stmt, null);
        try {
            auto arguments = pulseArguments(expressions, calibration, shot);
            size_t[][] lanes;
            visitGate(stmt, shot, (indices, wires) { lanes ~= indices; });
            auto type = calibration.result;
            auto bits = type.type == Type.bit ? type.size : 0;
            if (!bits && lanes.length != 1)
                throw new Diagnostic(stmt.span, "non-bit calibration results require one set of operands");
            auto fields = bits && target !is null ? measurementLanes(stmt, target, shot, lanes.length * bits) : [];
            if (stmt.op == Op.declare && target !is null) {
                shot.values.remove(target);
                shot.knownBits.remove(target);
            }
            const compoundBits = bits && stmt.op == Op.assign && stmt.name != "=";
            auto packed = BigInt(0);
            foreach (lane, indices; lanes) {
                auto reply = requestPulse(name, calibration, arguments, indices, null);
                auto matrix = pulseUnitary(reply, indices.length, stmt.span);
                Number* value;
                if (auto readout = "measurement" in reply.object) {
                    auto index = externInteger((*readout)["operand"]);
                    if (index < 0 || index >= indices.length)
                        throw new Diagnostic(stmt.span, "pulse measurement operand is out of range");
                    auto zero = externResult(type, (*readout)["zero"], stmt.span);
                    auto one = externResult(type, (*readout)["one"], stmt.span);
                    if (matrix.size) shot.simulation.gate(matrix, indices, "");
                    value = shot.simulation.measure(indices[cast(size_t)index.toLong()]) ? one : zero;
                } else {
                    if (call is null) throw new Diagnostic(stmt.span, "a measure calibration needs a pulse measurement model");
                    value = externResult(type, reply["result"], stmt.span);
                    if (matrix.size) shot.simulation.gate(matrix, indices, "");
                }
                if (target is null) continue;
                if (compoundBits) packed |= value.value.numerator << (lane * bits);
                else if (bits) {
                    foreach (i; 0 .. bits) {
                        auto bit = ((value.value.numerator >> i) & 1) != 0;
                        writeMeasurementBit(target, fields[lane * bits + i], bit, shot);
                    }
                } else store(stmt, shot, value);
            }
            if (compoundBits)
                store(stmt, shot, new Number(Rational(packed, BigInt(1)), false, false, true, lanes.length * bits,
                                              double.nan, lanes.length * bits > 1));
        } catch (Diagnostic error) { throw error; }
        catch (Exception error) { throw new Diagnostic(stmt.span, "pulse model " ~ name ~ ": " ~ error.msg); }
    }

    void simulateGate(Statement stmt, Shot shot) {
        if (auto required = stmt in pulseGates)
            if (simulatePulseOperation(stmt, stmt.name, stmt.arguments, shot, *required)) return;
        if (!stmt.wires.length && shot.exact !is null) return;
        auto arguments = gateArguments(stmt, shot);
        size_t[] dependencies;
        if (shot.exact !is null) {
            foreach (arg; stmt.arguments) dependencies ~= guardBits(arg, shot);
            foreach (mod; stmt.modifiers) dependencies ~= guardBits(mod.parameter, shot);
            foreach (wire; stmt.wires) dependencies ~= guardBits(wire.index, shot);
        }
        visitGate(stmt, shot, (indices, wires) {
            if (shot.exact is null) {
                // Routing restores the initial layout after each gate. Simulate
                // the equivalent logical operation without storing idle wires.
                if (!targeted || !wires.length || options.hardware.isFez) {
                    if (arguments.matrix.size) {
                        shot.simulation.gate(arguments.matrix, indices, stmt.modifier);
                        return;
                    }
                    double[] params;
                    foreach (angle; arguments.angles) params ~= angle.numeric();
                    if (stmt.modifiers.length) {
                        shot.simulation.gate("u3", indices, params[0 .. 3], stmt.modifier);
                        if (params[3]) shot.simulation.gate("gphase", stmt.modifier.length ? indices[0 .. 1] : [],
                                                            params[3 .. 4], stmt.modifier);
                    } else shot.simulation.gate(stmt.name, indices, params, stmt.modifier);
                } else {
                    foreach (gate; decompose(stmt, arguments, wires)) {
                        size_t[] actual;
                        foreach (wire; gate.wires) actual ~= wire.id;
                        shot.simulation.gate(gate.name, actual, gate.parameters);
                    }
                }
            } else if (wires.length) {
                auto lowered = decompose(stmt, arguments, wires);
                shot.clock.sync(indices, dependencies);
                shot.clock.gate(gateLayers(indices, lowered));
                foreach (primitive; lowered) {
                    if (primitive.name == "gphase") continue;
                    size_t[] actual;
                    foreach (wire; primitive.wires) actual ~= wire.id;
                    shot.exact.gate(primitive.name, actual);
                    if (cliffordT) {
                        countGate(shot, primitive.name, actual.length);
                        if (options.sqrtT) {
                            if (sqrtTGate(primitive.name)) ++shot.counts["st-count"];
                            shot.counts["weighted-t-count"] += sqrtTGate(primitive.name) ?
                                sqrtTWeight : cast(ulong)primitiveT(primitive);
                        }
                    }
                    else if (primitive.name == "t" || primitive.name == "tdg") ++shot.counts["t-count"];
                }
                if (!cliffordT) countGate(shot, stmt.name, wires.length, false);
            }
        });
    }

    static void countGate(Shot shot, string name, size_t arity, bool includeT = true) {
        ++shot.counts["gate-count"];
        ++shot.counts["gate:" ~ name];
        if (arity == 2) ++shot.counts["2q-count"];
        if (name == "cx" || name == "CX") ++shot.counts["cx-count"];
        if (includeT && (name == "t" || name == "tdg")) ++shot.counts["t-count"];
    }

    Shot executeShot(Statevector state) {
        auto shot = new Shot();
        shot.simulation = state;
        executionBudget = new ProofBudget(sourceWork(65_536, 16));
        try {
            execute(program.statements, [shot]);
        } catch (AnalysisUnavailable) {
            throw new Exception("--run reached an unsupported classical expression or exceeded its execution budget");
        }
        return shot;
    }

    string shotBits(Shot shot) {
        auto bits = appender!string();
        // Compiler readout is a resource, not part of the user's result.
        // Circuit readout follows declaration order, low bit first.
        // Typed bit outputs retain their numeric, high-bit-first notation.
        foreach (binding; bitRegisters) {
            if (binding.name == options.mbuBit) continue;
            foreach_reverse (c; bitText(binding, shot)) bits.put(c);
        }
        return bits.data;
    }

    JSONValue shotOutputs(Shot shot) {
        JSONValue[string] outputs;
        foreach (binding; outputRegisters) outputs[binding.name] = outputValue(binding, shot);
        return JSONValue(outputs);
    }

    JSONValue simulate() {
        auto state = newStatevector(logicalWidth, options.seed.isNull ? unpredictableSeed : options.seed.get,
            options.simulator, !options.shots, options.maxInlineStatements, options.qblazeThreads);
        scope(exit) state.close();
        if (options.shots) return sample(state);
        auto shot = executeShot(state);
        auto bits = shotBits(shot);
        auto report = JSONValue(["clbits": bits.length ? JSONValue(bits) : JSONValue(null),
                                 "statevector": state.json(result.width)]);
        if (outputRegisters.length) report["outputs"] = shotOutputs(shot);
        return report;
    }

    JSONValue sample(Statevector state) {
        struct Outcome { JSONValue data; size_t count; }
        Outcome[string] outcomes;
        size_t[string] counts;
        size_t outputBytes;
        void account(size_t size) {
            enum limit = 100_000_000;
            if (size > limit - outputBytes) throw new Exception("sampled outcomes exceed the output size limit");
            outputBytes += size;
        }
        foreach (i; 0 .. options.shots) {
            if (i) state.restart();
            auto shot = executeShot(state);
            auto bits = shotBits(shot);
            if (bits !in counts) account(bits.length + 1);
            ++counts[bits];
            if (outputRegisters.length) {
                auto data = JSONValue(["clbits": bits.length ? JSONValue(bits) : JSONValue(null),
                                       "outputs": shotOutputs(shot)]);
                auto key = data.toString();
                if (auto group = key in outcomes) ++group.count;
                else {
                    account(key.length);
                    outcomes[key] = Outcome(data, 1);
                }
            }
        }
        auto report = JSONValue(["shots": JSONValue(options.shots), "counts": JSONValue(counts)]);
        if (outputRegisters.length) {
            JSONValue[] groups;
            auto keys = outcomes.keys;
            keys.sort();
            foreach (key; keys) {
                auto group = outcomes[key];
                group.data["count"] = JSONValue(group.count);
                groups ~= group.data;
            }
            report["outcomes"] = JSONValue(groups);
        }
        return report;
    }

    static string bitText(Binding binding, Shot shot) {
        auto value = shot.values.get(binding, null);
        auto raw = value is null ? BigInt(0) : value.value.numerator;
        return bitString(raw, binding.size);
    }

    static string bitString(BigInt raw, size_t width) {
        auto text = new char[width];
        foreach (i; 0 .. width)
            text[width - i - 1] = ((raw >> i) & 1) == 1 ? '1' : '0';
        return text.idup;
    }

    static JSONValue outputValue(Binding binding, Shot shot) {
        if (binding.dimensions.length) {
            auto data = shot.arrays.get(binding, null);
            size_t index;
            JSONValue nested(size_t dimension) {
                if (dimension == binding.dimensions.length) {
                    auto value = data is null ? null : data.elements[index++];
                    return scalarOutput(binding, value);
                }
                auto result = new JSONValue[binding.dimensions[dimension]];
                foreach (ref item; result) item = nested(dimension + 1);
                return JSONValue(result);
            }
            return nested(0);
        }
        auto value = shot.values.get(binding, null);
        if (value !is null && binding.type == Type.bit && binding.array) return JSONValue(bitText(binding, shot));
        return scalarOutput(binding, value);
    }

    static JSONValue scalarOutput(Binding binding, Number* value) {
        return scalarOutput(binding.type, value);
    }

    static JSONValue scalarOutput(Type type, Number* value) {
        if (value is null || value.initializedBits !is null) return JSONValue(null);
        if (value.timing)
            return JSONValue(["unit": JSONValue(value.timing == TimingUnit.ns ? "ns" : "dt"),
                              "value": fraction(Quadratic(1) * value.value)]);
        if (type == Type.bool_) return JSONValue(!value.zero);
        if (type == Type.float_ || type == Type.angle) return realOutput(asDouble(value));
        if (type == Type.complex_)
            return JSONValue(["re": realOutput(value.floating), "im": realOutput(value.imaginary)]);
        auto raw = value.value.numerator;
        if (type == Type.bit && value.bits) return JSONValue(bitString(raw, value.integerWidth));
        enum maxJsonInteger = 9007199254740991L;
        return raw < -maxJsonInteger || raw > maxJsonInteger ? JSONValue(format!"%s"(raw))
                                                            : JSONValue(raw.toLong());
    }

    static JSONValue realOutput(double value) {
        if (isFinite(value)) return JSONValue(value);
        if (isNaN(value)) return JSONValue("NaN");
        return JSONValue(value < 0 ? "-Infinity" : "Infinity");
    }

    string draw() {
        auto addressed = physicalWidth && options.hardware.isFez ? result.width : physicalWidth;
        Drawing compact;
        TextDrawing diagram;
        size_t[Binding] classicalWires;
        if (options.compact) compact = new Drawing(result.width, options.folding, addressed);
        else {
            if (result.width > 4096 || bitRegisters.length > 4096 - result.width)
                throw new DrawingUnavailable("diagram exceeds 4096 wires");
            string[] names;
            foreach (wire; 0 .. result.width)
                names ~= wire < addressed ? format!"$%s: "(wire) : format!"%s: "(wire);
            if (options.hardware.layout is null)
                foreach (stmt; program.statements) {
                    auto binding = destinations.get(stmt, null);
                    if (binding is null || binding.type != Type.qubit || !binding.array) continue;
                    foreach (index; 0 .. binding.size)
                        names[binding.first + index] = binding.size == 1 ? binding.name ~ ": " :
                                                                            format!"%s_%s: "(binding.name, index);
                }
            foreach (binding; bitRegisters) {
                classicalWires[binding] = names.length;
                names ~= binding.array ? format!"%s: %s/"(binding.name, binding.size) :
                                         format!"%s: "(binding.first);
            }
            diagram = new TextDrawing(names, result.width, options.folding, options.hardware.flag.length != 0);
        }
        size_t labels, nesting;
        auto statics = new Shot();

        string text(Span span) {
            import std.string : strip;
            return program.source[span.begin .. span.end].replace("\n", " ").strip();
        }

        void gate(string name, size_t[] wires, string modifier = "", double[] parameters = null) {
            if (compact !is null) compact.gate(name, wires, modifier);
            else diagram.gate(name, wires, modifier, parameters);
        }

        void note(string caption, size_t[] wires = []) {
            if (compact !is null) compact.note(caption, wires);
            else diagram.note(caption, wires);
        }

        string labelId() {
            return to!string(compact !is null ? labels++ : nesting);
        }

        void startFlow(string caption, Statement stmt, size_t[] wires, bool conditional = false) {
            if (compact !is null) {
                note(conditional ? caption ~ " " ~ text(stmt.value.span) : caption, wires);
                return;
            }
            size_t[] keys;
            size_t row = size_t.max;
            string indicator;
            bool positive = true;
            if (conditional) {
                try {
                    keys = guardBits(stmt.value, statics);
                    auto test = scalarBit(stmt.value, statics);
                    if (test.valid) {
                        foreach (binding, line; classicalWires) {
                            if (test.key < binding.readySlot || test.key - binding.readySlot >= binding.size) continue;
                            row = line;
                            positive = test.positive;
                            if (binding.array)
                                indicator = format!"%s_%s=0x%s"(binding.name, test.key - binding.readySlot, cast(int) positive);
                            break;
                        }
                    } else {
                        auto condition = qasm2Condition(stmt.value, statics);
                        row = classicalWires.get(condition.binding, size_t.max);
                        if (row != size_t.max)
                            indicator = format!"%s0x%x"(condition.inverted ? "!" : "", condition.value);
                    }
                } catch (Qasm2ExportError) {
                } catch (AnalysisUnavailable) {
                }
                if (row == size_t.max) caption ~= " " ~ text(stmt.value.span);
            }
            ++nesting;
            diagram.begin(caption, wires, keys, row, indicator, positive);
        }

        void nextArm(string caption, size_t[] wires) {
            if (compact !is null) note(caption, wires);
            else diagram.nextArm(caption);
        }

        void endFlow(string caption, size_t[] wires) {
            if (compact !is null) note(caption, wires);
            else {
                diagram.end(caption);
                --nesting;
            }
        }

        void block(Statement[] statements) {
            foreach (stmt; statements) {
                if (stmt.quantumCall !is null || stmt in calibratedMeasurements) {
                    note(text(stmt.span), affected(stmt));
                    continue;
                }
                switch (stmt.op) {
                    case Op.if_:
                        auto label = labelId();
                        auto wires = affected(stmt);
                        startFlow("If-" ~ label, stmt, wires, true);
                        block(stmt.body);
                        if (stmt.alternative.length) {
                            nextArm("Else-" ~ label, wires);
                            block(stmt.alternative);
                        }
                        endFlow("End-" ~ label, wires);
                        break;
                    case Op.switch_:
                        auto label = compact is null ? labelId() : "";
                        auto wires = affected(stmt);
                        startFlow((label.length ? "Switch-" ~ label : "Switch") ~ " " ~ text(stmt.value.span), stmt, wires);
                        foreach (arm; stmt.cases) {
                            string[] values;
                            foreach (value; arm.labels) values ~= text(value.span);
                            nextArm(label.length ? "Case-" ~ label ~ " (" ~ values.join(", ") ~ ")" :
                                                   "Case " ~ values.join(", "), wires);
                            block(arm.body);
                        }
                        if (stmt.hasDefault) {
                            nextArm(label.length ? "Case-" ~ label ~ " default" : "Default", wires);
                            block(stmt.alternative);
                        }
                        endFlow(label.length ? "End-" ~ label : "End switch", wires);
                        break;
                    case Op.for_, Op.while_:
                        auto id = labelId();
                        auto wires = affected(stmt);
                        auto caption = stmt.op == Op.while_ ? "While-" ~ id : "For-" ~ id ~ " " ~ stmt.name;
                        if (stmt.op == Op.for_ && compact is null) {
                            auto values = domain(stmt, statics, 4);
                            if (values.known && values.complete) {
                                if (stmt.last !is null) {
                                    auto stop = known(stmt.last, statics).value.numerator + (values.step < 0 ? -1 : 1);
                                    caption = values.step == 1 ? format!"For-%s range(%s, %s)"(id, values.first, stop) :
                                              format!"For-%s range(%s, %s, %s)"(id, values.first, stop, values.step);
                                } else {
                                    string[] indexes;
                                    foreach (value; values.values[0 .. min(4, values.values.length)])
                                        indexes ~= format!"%s"(value.value.numerator);
                                    if (values.values.length > 4) indexes ~= "...";
                                    caption = "For-" ~ id ~ " (" ~ indexes.join(", ") ~ (indexes.length == 1 ? ",)" : ")");
                                }
                            }
                        }
                        startFlow(caption, stmt, wires, stmt.op == Op.while_);
                        auto binding = destinations.get(stmt, null);
                        auto iteration = stmt.op == Op.for_ ? domain(stmt, statics, 1) : Domain.init;
                        if (binding !is null && iteration.known && iteration.complete && iteration.length == 1)
                            setIteration(statics, binding, iteration, 0, stmt.span);
                        block(stmt.body);
                        endFlow("End-" ~ id, wires);
                        break;
                    case Op.block:
                        block(stmt.body);
                        break;
                    case Op.declare:
                        if (!stmt.wires.length) break;
                        goto case Op.measure;
                    case Op.measure:
                        try {
                            auto target = destinations.get(stmt, null);
                            auto wires = runtimeWires(stmt.wires[0], statics);
                            auto selection = measurementLanes(stmt, target, statics, wires.length);
                            foreach (i, wire; wires) {
                                if (diagram !is null && target !is null && !target.dimensions.length) {
                                    auto bit = bitAddress(target, selection[i].bit, statics);
                                    if (auto row = bit.register_ in classicalWires) {
                                        diagram.measure(wire, *row, bit.key, bit.register_.array ? to!string(bit.offset) : "");
                                        continue;
                                    }
                                }
                                auto label = target is null ? "M" : target.dimensions.length ?
                                             "M→" ~ (stmt.target.name.length ? text(stmt.target.span) : target.name) :
                                             target.size == 1 ? "M→" ~ target.name :
                                             format!"M→%s[%s]"(target.name, selection[i].bit);
                                gate(label, [wire]);
                            }
                        } catch (AnalysisUnavailable) {
                            note(text(stmt.span), affected(stmt));
                        }
                        break;
                    case Op.gate:
                        if (!stmt.wires.length) {
                            if (diagram !is null && stmt.name == "gphase")
                                try { diagram.addPhase(gateAngles(stmt, statics)[0].numeric()); }
                                catch (SynthesisError) {}
                                catch (AnalysisUnavailable) {}
                            break;
                        }
                        try {
                            visitGate(stmt, statics, (ids, wireList) {
                                if (!targeted) {
                                    string[] angles;
                                    foreach (arg; stmt.arguments) angles ~= text(arg.span);
                                    auto label = stmt.name ~ (angles.length ? "(" ~ angles.join(", ") ~ ")" : "");
                                    foreach_reverse (mod; stmt.modifiers)
                                        label = (mod.parameter is null ? mod.name : "pow(" ~ text(mod.parameter.span) ~ ")") ~ " @ " ~ label;
                                    double[] parameters;
                                    if (diagram !is null && !stmt.modifiers.length)
                                        foreach (arg; stmt.arguments) {
                                            auto value = known(arg, statics);
                                            if (value is null || !value.finite || value.timing || value.complexValue) {
                                                parameters = null;
                                                break;
                                            }
                                            parameters ~= asDouble(value);
                                        }
                                    gate(label, ids, stmt.modifier, parameters);
                                } else if (auto recipe = stmt in parametricGates) {
                                    visitParametric(*recipe, wireList, stmt.span, (name, label, wires, cost) {
                                        if (name == "gphase") return;
                                        size_t[] actual;
                                        foreach (wire; wires) actual ~= wire.id;
                                        gate(label, actual);
                                    });
                                } else foreach (operation; decompose(stmt, gateArguments(stmt, statics), wireList)) {
                                    if (operation.name == "gphase") {
                                        if (diagram !is null && operation.parameters.length)
                                            diagram.addPhase(operation.parameters[0]);
                                        continue;
                                    }
                                    size_t[] wires;
                                    foreach (wire; operation.wires) wires ~= wire.id;
                                    gate(primitiveLabel(operation), wires, "", operation.parameters);
                                }
                            });
                        } catch (AnalysisUnavailable) {
                            note(text(stmt.span), affected(stmt));
                        } catch (SynthesisError) {
                            note(text(stmt.span), affected(stmt));
                        }
                        break;
                    case Op.reset:
                        try {
                            foreach (wire; runtimeWires(stmt.wires[0], statics)) gate("|0⟩", [wire]);
                        } catch (AnalysisUnavailable) { note(text(stmt.span), affected(stmt)); }
                        break;
                    case Op.barrier:
                        gate("barrier", affected(stmt));
                        break;
                    case Op.delay:
                        gate("Delay(" ~ text(stmt.size.span) ~ ")", affected(stmt));
                        break;
                    case Op.box:
                        auto wires = affected(stmt);
                        note(stmt.size is null ? "Box" : "Box " ~ text(stmt.size.span), wires);
                        block(stmt.body);
                        note("End box", wires);
                        break;
                    case Op.assign, Op.break_, Op.continue_, Op.end_:
                        note(text(stmt.span));
                        break;
                    default: break;
                }
            }
        }
        block(program.statements);
        return compact !is null ? compact.finish() : diagram.finish();
    }

    string exportQasm2() {
        size_t[] widths;
        foreach (register; bitRegisters) widths ~= register.size;
        auto out_ = new Qasm2Writer(result.width, widths);
        try {
            exportBlock(program.statements, new Shot(), out_);
        } catch (AnalysisUnavailable) {
            throw new Qasm2ExportError("runtime operand or condition");
        } catch (SynthesisError exc) {
            throw new Qasm2ExportError(exc.msg);
        }
        return out_.finish();
    }

    private struct Condition {
        Binding binding;
        BigInt value;
        bool inverted;
    }

    Condition qasm2Condition(Expr guard, Shot statics) {
        if (guard.kind == ExprKind.unary && guard.text == "!") {
            auto test = qasm2Condition(guard.left, statics);
            test.inverted = !test.inverted;
            return test;
        }
        if (guard.kind == ExprKind.cast_ && guard.castType == Type.bool_)
            return qasm2Condition(guard.left, statics);

        Expr variable = guard;
        BigInt expected = BigInt(1);
        bool inverted;
        if (guard.kind == ExprKind.binary && (guard.text == "==" || guard.text == "!=")) {
            variable = guard.left;
            auto literal = known(guard.right, statics);
            if (literal is null) {
                variable = guard.right;
                literal = known(guard.left, statics);
            }
            if (literal is null || literal.fractional || literal.inPi || !literal.value.isInteger())
                throw new Qasm2ExportError("a condition must test a bit register against an integer literal");
            expected = literal.value.numerator;
            inverted = guard.text == "!=";
        }
        auto binding = reads.get(variable.kind == ExprKind.index ? variable.left : variable, null);
        if (binding !is null && binding.bitView.length) {
            auto root = binding.bitView[0].register_;
            if (root.size != binding.size)
                throw new Qasm2ExportError("a condition on an alias must refer to a whole bit register");
            foreach (i, address; binding.bitView)
                if (address.register_ !is root || address.offset != i)
                    throw new Qasm2ExportError("reordered aliases cannot be used for a QASM 2 condition");
            binding = root;
        }
        if (binding is null || binding.type != Type.bit || binding.size > 4096 ||
            (binding.size > 1 && (variable.kind != ExprKind.name || guard is variable)))
            throw new Qasm2ExportError("a condition must test a whole bit register");
        if (variable.kind == ExprKind.index &&
            offsetOf(Reference(variable.span, variable.text, variable.right), binding, statics) != 0)
            throw new Qasm2ExportError("invalid scalar condition index");
        if (expected < 0 || expected >= (BigInt(1) << binding.size))
            throw new Qasm2ExportError("comparison value is outside the tested register");
        return Condition(binding, expected, inverted);
    }

    bool writesRegister(Statement[] statements, Binding binding) {
        foreach (stmt; statements) {
            auto target = destinations.get(stmt, null);
            if (target is binding ||
                writesRegister(stmt.body, binding) || writesRegister(stmt.alternative, binding)) return true;
            if (target !is null)
                foreach (address; target.bitView) if (address.register_ is binding) return true;
            foreach (arm; stmt.cases) if (writesRegister(arm.body, binding)) return true;
        }
        return false;
    }

    Binding switchRegister(Statement stmt, Shot statics) {
        auto cast_ = stmt.value;
        if (cast_.kind != ExprKind.cast_ || cast_.castWidth !is null || !integerType(cast_.castType))
            throw new Qasm2ExportError("a switch must select an integer cast of a bit register");
        auto zero = new Expr(ExprKind.integer, cast_.span, "0");
        auto test = new Expr(ExprKind.binary, cast_.span, "==", cast_.left, zero);
        auto register = qasm2Condition(test, statics).binding;
        if (register.size >= 64 && cast_.castType == Type.int_)
            throw new Qasm2ExportError("a switch must preserve the unsigned register values");
        return register;
    }

    void exportSwitch(Statement stmt, Shot statics, Qasm2Writer writer, string guard) {
        auto selector = known(stmt.value, statics);
        if (selector !is null) {
            exportBlock(selectArm(stmt, selector.value.numerator), statics, writer, guard);
            return;
        }
        if (guard.length) throw new Qasm2ExportError("nested conditions require conjunctions");
        auto register = switchRegister(stmt, statics);
        if (writesRegister(stmt.alternative, register))
            throw new Qasm2ExportError("a switch arm changes its tested register");
        foreach (arm; stmt.cases)
            if (writesRegister(arm.body, register)) throw new Qasm2ExportError("a switch arm changes its tested register");
        auto extent = BigInt(1) << register.size;
        if (stmt.alternative.length) {
            if (extent > 64) throw new Qasm2ExportError("a switch default needs more than 64 register-value guards");
            foreach (i; 0 .. extent.toLong()) {
                auto key = BigInt(i);
                exportBlock(selectArm(stmt, key), statics, writer, writer.condition(register.exportIndex, format!"%s"(key)));
            }
        } else {
            auto keys = switchLabels[stmt].keys;
            keys.sort();
            foreach (key; keys) {
                if (key < 0 || key >= extent) continue;
                exportBlock(selectArm(stmt, key), statics, writer, writer.condition(register.exportIndex, format!"%s"(key)));
            }
        }
    }

    void exportBlock(Statement[] statements, Shot statics, Qasm2Writer writer, string guard = "") {
        foreach (stmt; statements) {
            if (statics.flow == Flow.end_) return;
            if (stmt.annotations.length) throw new Qasm2ExportError("OpenQASM 2 cannot represent annotations");
            if (stmt.quantumCall !is null) throw new Qasm2ExportError("OpenQASM 2 cannot represent calibrations");
            writer.step();
            final switch (stmt.op) {
                case Op.include, Op.alias_, Op.nop, Op.gateDef:
                    break;
                case Op.pragma_:
                    throw new Qasm2ExportError("OpenQASM 2 cannot represent pragmas");
                case Op.end_:
                    if (guard.length) throw new Qasm2ExportError("OpenQASM 2 cannot express conditional program termination");
                    statics.flow = Flow.end_;
                    return;
                case Op.extern_:
                    throw new Qasm2ExportError("OpenQASM 2 cannot represent extern declarations or calls");
                case Op.expression_:
                    if (known(stmt.value, statics) is null)
                        throw new Qasm2ExportError("OpenQASM 2 cannot express runtime classical expressions");
                    break;
                case Op.grammar, Op.cal, Op.defcal:
                    throw new Qasm2ExportError("OpenQASM 2 cannot represent calibrations");
                case Op.delay, Op.box:
                    throw new Qasm2ExportError("OpenQASM 2 cannot represent timing constraints");
                case Op.switch_:
                    exportSwitch(stmt, statics, writer, guard);
                    break;
                case Op.declare:
                    if (stmt.type == Type.qubit || stmt.constant) break;
                    if (stmt.direction == Direction.input)
                        throw new Qasm2ExportError("OpenQASM 2 cannot represent an unbound input");
                    if (stmt.type != Type.bit)
                        throw new Qasm2ExportError("OpenQASM 2 cannot represent classical scalar storage");
                    if (!stmt.wires.length) {
                        auto initializer = known(stmt.value, statics);
                        if (stmt.value !is null && (initializer is null || !initializer.value.isZero()))
                            throw new Qasm2ExportError("a bit initializer must be zero or a measurement");
                        break;
                    }
                    goto case Op.measure;
                case Op.measure:
                    auto binding = destinations.get(stmt, null);
                    if (binding is null) throw new Qasm2ExportError("discarded measurements require a destination");
                    if (binding.dimensions.length) throw new Qasm2ExportError("OpenQASM 2 cannot measure into arrays");
                    auto wires = runtimeWires(stmt.wires[0], statics);
                    auto lanes = measurementLanes(stmt, binding, statics, wires.length);
                    foreach (i, q; wires) {
                        auto address = bitAddress(binding, lanes[i].bit);
                        auto register = Qasm2Writer.classical(address.register_.exportIndex);
                        writer.operation(format!"measure q[%s] -> %s[%s]"(q, register, address.offset), guard);
                    }
                    break;
                case Op.gate:
                    if (stmt.size !is null) throw new Qasm2ExportError("OpenQASM 2 cannot represent timing constraints");
                    auto arguments = gateArguments(stmt, statics);
                    visitGate(stmt, statics, (actual, wires) {
                        if (!targeted || !wires.length) {
                            if (arguments.matrix.size) {
                                lowerMatrix(arguments.matrix, stmt.modifier, wires, options.maxInlineStatements, stmt.span,
                                            (name, modifier, angles, operands) {
                                    size_t[] indices;
                                    double[] values;
                                    foreach (wire; operands) indices ~= wire.id;
                                    foreach (angle; angles) values ~= angle.numeric();
                                    writer.gate(name, indices, values, guard, modifier);
                                });
                                return;
                            }
                            double[] parameters;
                            foreach (angle; arguments.angles) parameters ~= angle.numeric();
                            if (stmt.modifiers.length) {
                                writer.gate("u3", actual, parameters[0 .. 3], guard, stmt.modifier);
                                if (parameters[3]) writer.gate("gphase", stmt.modifier.length ? actual[0 .. 1] : [],
                                                               parameters[3 .. 4], guard, stmt.modifier);
                            } else writer.gate(stmt.name, actual, parameters, guard, stmt.modifier);
                        } else foreach (gate; decompose(stmt, arguments, wires)) {
                            size_t[] indices;
                            foreach (wire; gate.wires) indices ~= wire.id;
                            writer.gate(gate.name, indices, gate.parameters, guard);
                        }
                    });
                    break;
                case Op.reset:
                    foreach (q; runtimeWires(stmt.wires[0], statics))
                        writer.operation(format!"reset q[%s]"(q), guard);
                    break;
                case Op.barrier:
                    if (guard.length) throw new Qasm2ExportError("OpenQASM 2 cannot guard a barrier");
                    string[] operands;
                    foreach (ref operand; stmt.wires)
                        foreach (wire; runtimeWires(operand, statics)) operands ~= writer.qubit(wire);
                    if (operands.length || result.width)
                        writer.operation("barrier " ~ (operands.length ? operands.join(",") : "q"));
                    break;
                case Op.block:
                    exportBlock(stmt.body, statics, writer, guard);
                    break;
                case Op.for_:
                    auto space = domain(stmt, statics, 65_536);
                    if (!space.known || !space.complete || space.length > 65_536 || mayExit(stmt.body, false))
                        throw new Qasm2ExportError("a for loop must have a bounded domain and no break or continue");
                    auto iterator = destinations.get(stmt, null);
                    foreach (i; 0 .. space.length) {
                        writer.step();
                        if (iterator is null || !iterator.iterator)
                            throw new Qasm2ExportError("OpenQASM 2 needs a read-only for loop iterator");
                        setIteration(statics, iterator, space, i, stmt.span);
                        exportBlock(stmt.body, statics, writer, guard);
                        if (statics.flow == Flow.end_) break;
                    }
                    break;
                case Op.if_:
                    auto constant = known(stmt.value, statics);
                    if (constant !is null) {
                        exportBlock(constant.zero ? stmt.alternative : stmt.body, statics, writer, guard);
                        break;
                    }
                    if (guard.length) throw new Qasm2ExportError("OpenQASM 2 cannot express nested runtime conditions");
                    auto test = qasm2Condition(stmt.value, statics);
                    auto yes = test.inverted ? stmt.alternative : stmt.body;
                    auto no = test.inverted ? stmt.body : stmt.alternative;
                    if (writesRegister(yes, test.binding) || writesRegister(no, test.binding))
                        throw new Qasm2ExportError("a conditional arm writes the register being tested");
                    exportBlock(yes, statics, writer,
                                Qasm2Writer.condition(test.binding.exportIndex, format!"%s"(test.value)));
                    if (no.length) {
                        if (test.binding.size != 1)
                            throw new Qasm2ExportError("a register comparison with an else arm needs one bit");
                        exportBlock(no, statics, writer,
                                    Qasm2Writer.condition(test.binding.exportIndex, format!"%s"(1 - test.value)));
                    }
                    break;
                case Op.while_, Op.break_, Op.continue_:
                    throw new Qasm2ExportError("OpenQASM 2 cannot express dynamic loops or loop exits");
                case Op.assign:
                    throw new Qasm2ExportError("OpenQASM 2 cannot express classical assignments");
                case Op.subroutine, Op.return_:
                    throw new Qasm2ExportError("unresolved source definition");
            }
        }
    }

    Shot[] measureAll(size_t[] wires, Binding target, ReadoutLane[] lanes, Shot first, bool reset) {
        Shot[] paths = [first];
        foreach (i, wire; wires) {
            Shot[] next;
            foreach (shot; paths) {
                if (reset) {
                    ++shot.counts["resets"];
                    shot.clock.apply(Layer.operation([wire], 0));
                } else {
                    ++shot.counts["measurements"];
                    auto keys = target is null || target.type != Type.bit || lanes[i].cell != size_t.max ?
                        [] : [bitAddress(target, lanes[i].bit, shot).key];
                    shot.clock.measure(wire, keys);
                }
                auto measured = shot.exact.measure(wire);
                auto alternate = measured[0] !is null && measured[1] !is null ? shot.fork() : shot;
                foreach (bit, state; measured) {
                    if (state is null) continue;
                    auto path = bit == 1 ? alternate : shot;
                    path.exact = state;
                    if (target !is null) writeMeasurementBit(target, lanes[i], bit == 1, path);
                    if (reset && bit == 1) state.gate("x", [wire]);
                    next ~= path;
                }
            }
            paths = next;
        }
        return paths;
    }

    Shot[] readout(Statement stmt, Shot shot) {
        auto target = destinations.get(stmt, null);
        auto wires = runtimeWires(stmt.wires[0], shot);
        auto lanes = measurementLanes(stmt, target, shot, wires.length);
        if (shot.simulation !is null) {
            foreach (i, wire; wires) {
                auto measured = shot.simulation.measure(wire);
                if (target !is null) writeMeasurementBit(target, lanes[i], measured, shot);
            }
            return [shot];
        }
        auto dependencies = guardBits(stmt.wires[0].index, shot) ~ guardBits(stmt.target.index, shot);
        shot.clock.sync(wires, dependencies);
        size_t[][size_t] cellWires;
        if (target !is null && (target.dimensions.length || target.type != Type.bit)) {
            foreach (i, lane; lanes) cellWires[lane.cell == size_t.max ? 0 : lane.cell] ~= wires[i];
            foreach (cell, selected; cellWires) shot.clock.sync(selected, [target.readySlot + cell]);
        }
        auto paths = measureAll(wires, target, lanes, shot, false);
        foreach (path; paths)
            foreach (cell, selected; cellWires) path.clock.capture(selected, target.readySlot + cell);
        return paths;
    }

    void writeMeasurementBit(Binding target, ReadoutLane lane, bool measured, Shot shot) {
        if (lane.cell == size_t.max) {
            if (target.type == Type.bit) writeBit(target, lane.bit, measured, shot);
            else {
                auto earlier = shot.values.get(target, null);
                shot.values[target] = elementWithBit(target, earlier, lane.bit, new Number(Rational(measured)));
            }
            return;
        }
        auto data = writableArray(target, shot);
        auto earlier = data.elements[lane.cell];
        data.elements[lane.cell] = elementWithBit(target, earlier, lane.bit, new Number(Rational(measured)));
    }

    ReadoutLane[] measurementLanes(Statement stmt, Binding target, Shot shot, size_t width) {
        if (target is null) return [];
        ReadoutLane[] lanes;
        if (target.dimensions.length) {
            if (target.valueWidth > 4096) throw new AnalysisUnavailable();
            auto bits = max(1, target.valueWidth);
            auto position = axes(stmt.target.index);
            if (arraySlice(position, target.dimensions.length)) {
                auto region = arraySection(stmt.target.index, target, shot);
                if (region.cells != width || region.shape.length != 1)
                    throw new Diagnostic(stmt.span, "measurement needs a writable bit target of the same width");
                lanes.length = width;
                foreach (i, ref lane; lanes) lane = ReadoutLane(0, region.offset(i));
            } else {
                auto cell = elementAddress(position, target, shot);
                size_t[] offsets;
                if (position.length > target.dimensions.length) {
                    auto index = position[$-1];
                    offsets = slice(index) ? selectionOffsets(index, bits, shot) : [arrayIndex(index, bits, shot)];
                } else {
                    offsets.length = bits;
                    foreach (i, ref offset; offsets) offset = i;
                }
                foreach (bit; offsets) lanes ~= ReadoutLane(bit, cell);
            }
        } else if (target.type == Type.bit) {
            if (stmt.target.index is null && bitExtent(target, shot) != width)
                throw new Diagnostic(stmt.span, "measurement needs a writable bit target of the same width");
            foreach (bit; readoutOffsets(stmt.target, target, shot)) lanes ~= ReadoutLane(bit);
        } else {
            if (target.valueWidth > 4096) throw new AnalysisUnavailable();
            auto index = axes(stmt.target.index)[0];
            auto offsets = slice(index) ? selectionOffsets(index, target.valueWidth, shot) :
                                          [arrayIndex(index, target.valueWidth, shot)];
            foreach (bit; offsets) lanes ~= ReadoutLane(bit);
        }
        if (lanes.length != width)
            throw new Diagnostic(stmt.span, "measurement needs a writable bit target of the same width");
        return lanes;
    }

}

private void add(ref Bound[string] counts, string name, ulong value) {
    add(counts, name, Bound(value, value));
}

private void add(ref Bound[string] counts, string name, Bound value) {
    auto old = counts.get(name, Bound.init);
    counts[name] = Bound(saturatedAdd(old.lower, value.lower), saturatedAdd(old.upper, value.upper),
                         old.unknownUpper || value.unknownUpper || value.upper > ulong.max - old.upper);
}

private void addGate(ref Bound[string] counts, string name, size_t arity, ulong copies) {
    addGate(counts, name, arity, Bound(copies, copies));
}

private void addGate(ref Bound[string] counts, string name, size_t arity, Bound copies) {
    add(counts, "gate-count", copies);
    add(counts, "gate:" ~ name, copies);
    if (arity == 2) add(counts, "2q-count", copies);
    if (name == "cx" || name == "CX") add(counts, "cx-count", copies);
}

private void append(ref Bound[string] dest, Bound[string] source) {
    foreach (name, addition; source) add(dest, name, addition);
}

private Bound[string] join(Bound[string] yes, Bound[string] no) {
    Bound[string] result;
    foreach (name, a; yes) {
        auto b = no.get(name, Bound.init);
        result[name] = Bound(min(a.lower, b.lower), max(a.upper, b.upper), a.unknownUpper || b.unknownUpper);
    }
    foreach (name, b; no)
        if (name !in yes) result[name] = Bound(0, b.upper, b.unknownUpper);
    return result;
}

private ulong saturatedAdd(ulong left, ulong right) {
    return right > ulong.max - left ? ulong.max : left + right;
}

private void multiplyCounts(ref Bound[string] counts, ulong multiplier, bool unknown, bool earlyExit) {
    foreach (ref bound; counts) {
        if (earlyExit || unknown) bound.lower = 0;
        else if (bound.lower && multiplier > ulong.max / bound.lower) bound.lower = ulong.max;
        else bound.lower *= multiplier;
        if (bound.upper && (unknown || multiplier > ulong.max / bound.upper)) bound.unknownUpper = true;
        else bound.upper *= multiplier;
    }
}
