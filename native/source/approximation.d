module approximation;

version (GridSynth) {
    enum hasGridSynth = true;
    private extern(C) ptrdiff_t qasmviz_gridsynth(double angle, double epsilon, char* output, size_t capacity);
} else enum hasGridSynth = false;

version (CycloSynth) {
    enum hasCycloSynth = true;
    private extern(C) ptrdiff_t qasmviz_cyclosynth(const(Input)* inputs, size_t count, double epsilon,
                                                   bool sqrtT, char* output, size_t capacity);
} else enum hasCycloSynth = false;

// Keep rational multiples of pi intact across the Rust boundary. A zero
// denominator identifies an ordinary floating-point angle in radians.
struct Input {
    double radians;
    long numerator, denominator;

    static Input fromAngle(A)(A angle) {
        auto reduced = angle.reduced(4);
        Input input = Input(reduced.numeric());
        if (reduced.exact) {
            auto r = reduced.turnsOfPi;
            if (r.numerator >= long.min && r.numerator <= long.max && r.denominator <= long.max) {
                input.numerator = r.numerator.toLong();
                input.denominator = r.denominator.toLong();
            }
        }
        return input;
    }
}

final class Approximation {
    double epsilon;
    const bool sqrtT, useCycloSynth, optimizeControls;
    private string[const(Input)[]] cache;

    this(double epsilon, bool sqrtT, bool useCycloSynth, bool optimizeControls) {
        this.optimizeControls = optimizeControls;
        this.epsilon = epsilon;
        this.sqrtT = sqrtT;
        this.useCycloSynth = sqrtT || useCycloSynth;
    }

    bool jointAvailable() const {
        return hasCycloSynth && useCycloSynth && epsilon >= (sqrtT ? 1e-8 : 1e-10);
    }

    bool synthesize(const(Input)[] inputs, out string word) {
        if (auto prior = inputs in cache) {
            word = *prior;
            return true;
        }
        char[4096] buffer;
        ptrdiff_t size;
        if (useCycloSynth) {
            version (CycloSynth)
                size = qasmviz_cyclosynth(inputs.ptr, inputs.length, epsilon, sqrtT, buffer.ptr, buffer.length);
            else
                throw new Exception("rotation requires approximate synthesis (build with CYCLOSYNTH=1)");
        } else {
            assert(inputs.length == 1);
            version (GridSynth)
                size = qasmviz_gridsynth(inputs[0].radians, epsilon, buffer.ptr, buffer.length);
            else
                throw new Exception("rotation requires approximate synthesis (build with GRIDSYNTH=1" ~
                                    (hasCycloSynth ? " or pass --use-cyclosynth)" : ")"));
        }
        if (size < 0 || size > buffer.length) return false;
        word = buffer[0 .. cast(size_t) size].idup;
        if (cache.length < 4096) cache[inputs.idup] = word;
        return true;
    }
}
