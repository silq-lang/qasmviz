module approximation;

version (GridSynth) {
    enum hasGridSynth = true;
    private extern(C) ptrdiff_t qasmviz_gridsynth(double angle, double epsilon, char* output, size_t capacity);
} else {
    enum hasGridSynth = false;
}

final class Approximation {
    double epsilon;
    private string[double] cache;

    this(double epsilon) { this.epsilon = epsilon; }

    string rz(double radians) {
        version (GridSynth) {
            if (auto prior = radians in cache) return *prior;
            char[4096] buffer;
            auto size = qasmviz_gridsynth(radians, epsilon, buffer.ptr, buffer.length);
            if (size < 0 || size > buffer.length)
                throw new Exception("could not synthesize a rotation to the requested --eps");
            auto word = buffer[0 .. cast(size_t) size].idup;
            if (cache.length < 4096) cache[radians] = word;
            return word;
        } else {
            throw new Exception("rotation requires approximate synthesis (build with GRIDSYNTH=1)");
        }
    }
}
