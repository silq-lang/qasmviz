module unitary;

import std.complex : Complex, abs, arg;
import std.math : SQRT2, atan2, cos, hypot, sin;
import gates : canonicalName;

alias Complex64 = Complex!double;
enum piLiteral = "3.141592653589793";
private enum imaginary = Complex64(0, 1);

Complex64 cis(double angle) {
    return Complex64(cos(angle), sin(angle));
}

bool fitsUnitary(size_t wires, size_t entryBudget) {
    return wires < size_t.sizeof * 4 && (cast(size_t)1 << (2 * wires)) <= entryBudget;
}

/// A local unitary, with the first circuit operand as the low bit.
struct Matrix {
    size_t size;
    Complex64[16] data;
    private Complex64[] large;

    this(size_t size) {
        this.size = size;
        if (size * size > data.length) {
            large = new Complex64[size * size];
            large[] = Complex64(0, 0);
        } else data[] = Complex64(0, 0);
    }

    ref Complex64 at(size_t row, size_t col) {
        return large.length ? large[row * size + col] : data[row * size + col];
    }

    Complex64 at(size_t row, size_t col) const {
        return large.length ? large[row * size + col] : data[row * size + col];
    }

    Matrix copy() const {
        auto result = Matrix(size);
        if (large.length) result.large[] = large[];
        else result.data[] = data[];
        return result;
    }

    static Matrix identity(size_t size) {
        auto result = Matrix(size);
        foreach (i; 0 .. size) result.at(i, i) = Complex64(1, 0);
        return result;
    }

    Matrix opBinary(string op : "*")(Matrix other) const {
        assert(size == other.size);
        auto result = Matrix(size);
        foreach (row; 0 .. size)
            foreach (col; 0 .. size)
                foreach (k; 0 .. size)
                    result.at(row, col) += at(row, k) * other.at(k, col);
        return result;
    }

    Matrix placed(size_t width, size_t[] wires) const {
        bool ordered = width == wires.length;
        size_t mask;
        foreach (i, wire; wires) {
            ordered &= i == wire;
            mask |= 1UL << wire;
        }
        if (ordered) return copy();
        auto result = Matrix(1UL << width);
        size_t local(size_t word) {
            size_t value;
            foreach (i, wire; wires) value |= ((word >> wire) & 1) << i;
            return value;
        }
        foreach (row; 0 .. result.size)
            foreach (col; 0 .. result.size)
                if ((row & ~mask) == (col & ~mask)) result.at(row, col) = at(local(row), local(col));
        return result;
    }

    Matrix conjugateTranspose() const {
        auto result = Matrix(size);
        foreach (i; 0 .. size)
            foreach (j; 0 .. size) {
                auto z = at(j, i);
                result.at(i, j) = Complex64(z.re, -z.im);
            }
        return result;
    }
}

Matrix unitary(string name, const(double)[] args = null) {
    import std.math : PI;
    auto m = Matrix.identity(2);
    name = canonicalName(name);
    switch (name) {
        case "id": return m;
        case "x": m.data[0 .. 4] = [Complex64(0, 0), Complex64(1, 0), Complex64(1, 0), Complex64(0, 0)]; return m;
        case "y": m.data[0 .. 4] = [Complex64(0, 0), -imaginary, imaginary, Complex64(0, 0)]; return m;
        case "z": m.at(1, 1) = Complex64(-1, 0); return m;
        case "h":
            auto h = Complex64(1 / SQRT2, 0);
            m.data[0 .. 4] = [h, h, h, -h];
            return m;
        case "s": m.at(1, 1) = imaginary; return m;
        case "sdg": m.at(1, 1) = -imaginary; return m;
        case "t": m.at(1, 1) = cis(PI / 4); return m;
        case "tdg": m.at(1, 1) = cis(-PI / 4); return m;
        case "st": m.at(1, 1) = cis(PI / 8); return m;
        case "stdg": m.at(1, 1) = cis(-PI / 8); return m;
        case "sx", "sxdg":
            auto d = Complex64(0.5, name == "sx" ? 0.5 : -0.5);
            auto o = Complex64(d.re, -d.im);
            m.data[0 .. 4] = [d, o, o, d];
            return m;
        case "p", "u1": m.at(1, 1) = cis(args[0]); return m;
        case "rx", "ry", "rz":
            auto half = args[0] / 2;
            auto c = Complex64(cos(half), 0);
            auto s = Complex64(sin(half), 0);
            if (name == "rx") m.data[0 .. 4] = [c, -imaginary * s, -imaginary * s, c];
            else if (name == "ry") m.data[0 .. 4] = [c, -s, s, c];
            else m.data[0 .. 4] = [cis(-half), Complex64(0, 0), Complex64(0, 0), cis(half)];
            return m;
        case "U", "u3", "u2":
            double theta = name == "u2" ? PI / 2 : args[0];
            auto phi = args[$-2], lambda = args[$-1];
            auto c = Complex64(cos(theta / 2), 0), s = Complex64(sin(theta / 2), 0);
            m.data[0 .. 4] = [c, -cis(lambda) * s, cis(phi) * s, cis(phi + lambda) * c];
            if (name == "U") {
                auto phase = cis(theta / 2);
                foreach (ref value; m.data[0 .. 4]) value *= phase;
            }
            return m;
        case "phasedx", "prx", "r":
            return unitary("rz", [args[1] * PI]) * unitary("rx", [args[0] * PI]) *
                   unitary("rz", [-args[1] * PI]);
        case "phxz":
            return unitary("rz", [(args[0] + args[2]) * PI]) * unitary("rx", [args[1] * PI]) *
                   unitary("rz", [-args[0] * PI]);
        case "gpi", "gpi2":
            auto phase = 2 * PI * args[0];
            auto pulse = name == "gpi" ? unitary("x") : unitary("rx", [PI/2]);
            return unitary("rz", [phase]) * pulse * unitary("rz", [-phase]);
        case "cx", "CX": return controlled(unitary("x"));
        case "ccx": return controlled(controlled(unitary("x")));
        case "cswap": return controlled(unitary("swap"));
        case "cy": return controlled(unitary("y"));
        case "cz": return controlled(unitary("z"));
        case "cp", "cu1": return controlled(unitary("p", args));
        case "ch": return controlled(unitary("h"));
        case "crx", "cry", "crz": return controlled(unitary(name[1 .. $], args));
        case "cu", "cu3":
            auto base = unitary("u3", args[0 .. 3]);
            if (name == "cu") {
                auto phase = cis(args[3]);
                foreach (ref value; base.data[0 .. 4]) value *= phase;
            }
            return controlled(base);
        case "xxphase": return unitary("rxx", [args[0] * PI]);
        case "zzphase": return unitary("rzz", [args[0] * PI]);
        case "zz": return unitary("rzz", [args[0] * 2 * PI]);
        case "tk2":
            return unitary("rzz", args[2 .. 3]) * unitary("ryy", args[1 .. 2]) * unitary("rxx", args[0 .. 1]);
        case "ms":
            auto first = unitary("rz", [2 * PI * args[0]]).placed(2, [0]);
            auto second = unitary("rz", [2 * PI * args[1]]).placed(2, [1]);
            auto both = first * second;
            return both * unitary("rxx", [PI / 2]) * both.conjugateTranspose();
        case "rzz", "rxx", "ryy":
            auto word = Matrix.identity(4);
            foreach (i; 0 .. 4) {
                if (name == "rzz") word.at(i, i) = cis((i == 0 || i == 3 ? -1 : 1) * args[0] / 2);
                else {
                    word.at(i, i) = Complex64(cos(args[0] / 2), 0);
                    auto sign = name == "ryy" && (i == 0 || i == 3) ? 1 : -1;
                    word.at(i, i ^ 3) = Complex64(0, sign * sin(args[0] / 2));
                }
            }
            return word;
        case "sqrt_iswap", "sqrt_iswap_inv", "syc":
            auto entangler = Matrix.identity(4);
            bool sqrtSwap = name != "syc";
            auto diagonal = sqrtSwap ? 1 / SQRT2 : 0;
            auto offDiagonal = (name == "sqrt_iswap" ? 1 : -1) * (sqrtSwap ? 1 / SQRT2 : 1);
            entangler.at(1, 1) = entangler.at(2, 2) = Complex64(diagonal, 0);
            entangler.at(1, 2) = entangler.at(2, 1) = Complex64(0, offDiagonal);
            if (!sqrtSwap) entangler.at(3, 3) = cis(-PI / 6);
            return entangler;
        case "swap", "iswap":
            auto swap = Matrix.identity(4);
            swap.at(1, 1) = swap.at(2, 2) = Complex64(0, 0);
            swap.at(1, 2) = swap.at(2, 1) = name == "swap" ? Complex64(1, 0) : imaginary;
            return swap;
        case "dcx":
            auto controlledX = unitary("cx");
            return controlledX.placed(2, [1, 0]) * controlledX;
        case "ecr":
            auto ecr = Matrix(4);
            auto h = Complex64(1 / SQRT2, 0);
            auto i = imaginary * h;
            ecr.at(0, 1) = ecr.at(1, 0) = ecr.at(2, 3) = ecr.at(3, 2) = h;
            ecr.at(0, 3) = ecr.at(2, 1) = i;
            ecr.at(1, 2) = ecr.at(3, 0) = -i;
            return ecr;
        default:
            throw new Exception("no unitary for " ~ name);
    }
}

Matrix controlled(Matrix base, bool open = false) {
    auto m = Matrix.identity(2 * base.size);
    auto bit = cast(size_t) !open;
    foreach (row; 0 .. base.size)
        foreach (col; 0 .. base.size)
            m.at(2 * row + bit, 2 * col + bit) = base.at(row, col);
    return m;
}

Matrix withPhase(Matrix matrix, double phase) {
    auto scalar = cis(phase);
    auto result = matrix.copy();
    foreach (row; 0 .. matrix.size)
        foreach (col; 0 .. matrix.size)
            result.at(row, col) *= scalar;
    return result;
}

bool eulerGate(string name) { return name == "U" || name == "u2" || name == "u3"; }

bool poweredMatrixGate(string name) { return name == "dcx"; }

/// Euler angles in the u3 convention, with an explicit scalar phase.
struct Euler { double theta, phi, lambda, phase; }

Euler euler(Matrix matrix) {
    auto cosine = abs(matrix.at(0, 0)), sine = abs(matrix.at(1, 0));
    auto theta = 2 * atan2(sine, cosine);
    if (cosine < 1e-15) return Euler(theta, arg(matrix.at(1, 0)), arg(-matrix.at(0, 1)), 0);
    auto phase = arg(matrix.at(0, 0));
    if (sine < 1e-15) return Euler(theta, 0, arg(matrix.at(1, 1)) - phase, phase);
    return Euler(theta, arg(matrix.at(1, 0)) - phase, arg(-matrix.at(0, 1)) - phase, phase);
}

private struct QubitEigenphases {
    double first, second;
    double x, y, z, axisLength;
}

private QubitEigenphases qubitEigenphases(Matrix matrix) {
    assert(matrix.size == 2);
    auto phase = arg(matrix.at(0, 0) * matrix.at(1, 1) - matrix.at(0, 1) * matrix.at(1, 0)) / 2;
    auto scale = cis(-phase);
    auto a = matrix.at(0, 0) * scale, b = matrix.at(0, 1) * scale;
    auto c = matrix.at(1, 0) * scale, d = matrix.at(1, 1) * scale;
    auto x = -(b.im + c.im) / 2, y = (c.re - b.re) / 2, z = (d.im - a.im) / 2;
    auto axisLength = hypot(hypot(x, y), z);
    // The norm of the skew part resolves small eigenphase separations
    // more accurately than taking acos of the real trace alone.
    auto angle = cast(double)atan2(axisLength, (a.re + d.re) / 2);
    return QubitEigenphases(phase - angle, phase + angle, x, y, z, axisLength);
}

/// Columns of the returned unitary diagonalize the input matrix in phase order.
Matrix qubitEigenbasis(Matrix matrix, out double[2] phases) {
    auto spectrum = qubitEigenphases(matrix);
    phases[0] = spectrum.first;
    phases[1] = spectrum.axisLength == 0 ? spectrum.first : spectrum.second;
    if (spectrum.axisLength == 0) return Matrix.identity(2);
    auto x = spectrum.x / spectrum.axisLength, y = spectrum.y / spectrum.axisLength;
    auto z = spectrum.z / spectrum.axisLength;
    // Normalize the larger column of the first eigenphase's projector.
    Complex64 first, second;
    if (z >= 0) {
        first = Complex64(1 + z, 0);
        second = Complex64(x, y);
    } else {
        first = Complex64(x, -y);
        second = Complex64(1 - z, 0);
    }
    auto norm = hypot(abs(first), abs(second));
    first /= norm;
    second /= norm;
    auto basis = Matrix(2);
    basis.data[0 .. 4] = [first, Complex64(-second.re, second.im), second, Complex64(first.re, -first.im)];
    return basis;
}

/// Transform the eigenphases of a unitary matrix and retain its eigenvectors.
Matrix transformEigenphases(Matrix matrix, scope double delegate(double) transform) {
    if (matrix.size > 2) return transformDenseEigenphases(matrix, transform);
    auto spectrum = qubitEigenphases(matrix);
    auto minus = cis(transform(spectrum.first)), plus = cis(transform(spectrum.second));
    auto result = Matrix(2);
    if (spectrum.axisLength == 0) {
        result.at(0, 0) = result.at(1, 1) = minus;
        return result;
    }
    auto center = (minus + plus) / 2;
    auto difference = (minus - plus) / 2;
    result.at(0, 0) = center + difference * (spectrum.z / spectrum.axisLength);
    result.at(1, 1) = center - difference * (spectrum.z / spectrum.axisLength);
    result.at(0, 1) = difference * Complex64(spectrum.x / spectrum.axisLength, -spectrum.y / spectrum.axisLength);
    result.at(1, 0) = difference * Complex64(spectrum.x / spectrum.axisLength, spectrum.y / spectrum.axisLength);
    return result;
}

private Matrix hermitianEigenvectors(ref Matrix h) {
    auto vectors = Matrix.identity(h.size);
    foreach (sweep; 0 .. 24) {
        bool changed;
        foreach (p; 0 .. h.size)
            foreach (q; p + 1 .. h.size) {
                auto magnitude = abs(h.at(p, q));
                if (magnitude <= 2 * double.epsilon) continue;
                changed = true;
                auto tau = (h.at(q, q).re - h.at(p, p).re) / (2 * magnitude);
                auto tangent = (tau < 0 ? -1 : 1) / ((tau < 0 ? -tau : tau) + hypot(1.0, tau));
                auto cosine = 1 / hypot(1.0, tangent);
                auto sine = h.at(p, q) * cast(double)(cosine * tangent / magnitude);
                auto conjugate = Complex64(sine.re, -sine.im);
                void rotateColumns(ref Matrix m) {
                    foreach (i; 0 .. m.size) {
                        auto a = m.at(i, p), b = m.at(i, q);
                        m.at(i, p) = a * cosine - b * conjugate;
                        m.at(i, q) = a * sine + b * cosine;
                    }
                }
                rotateColumns(h);
                rotateColumns(vectors);
                foreach (i; 0 .. h.size) {
                    auto a = h.at(p, i), b = h.at(q, i);
                    h.at(p, i) = a * cosine - b * sine;
                    h.at(q, i) = a * conjugate + b * cosine;
                }
                h.at(p, q) = h.at(q, p) = Complex64(0, 0);
            }
        if (!changed) break;
    }
    return vectors;
}

Matrix denseEigenbasis(Matrix matrix, out double[] phases) {
    import std.algorithm : max;
    import std.math : PI;

    auto adjoint = matrix.conjugateTranspose();
    Matrix bestBasis, diagonal;
    double residual = double.infinity;
    // An eigenphase pair can have equal real projections for one shift
    // modulo pi. Retry with a different projection if this occurs.
    immutable shifts = [0.0, 1.2, 2.4, 0.6, 1.8, 3.0, 0.3, 0.9, 1.5, 2.1, 2.7];
    foreach (shift; shifts) {
        auto projection = Matrix(matrix.size);
        auto rotation = cis(shift);
        auto inverse = Complex64(rotation.re, -rotation.im);
        foreach (row; 0 .. matrix.size)
            foreach (col; 0 .. matrix.size)
                projection.at(row, col) = (rotation * matrix.at(row, col) + inverse * adjoint.at(row, col)) / 2;
        auto basis = hermitianEigenvectors(projection);
        auto projected = basis.conjugateTranspose() * matrix * basis;
        double error = 0;
        foreach (row; 0 .. matrix.size)
            foreach (col; 0 .. matrix.size)
                if (row != col) error = max(error, abs(projected.at(row, col)));
        if (error < residual) {
            residual = error;
            bestBasis = basis;
            diagonal = projected;
        }
        if (residual <= matrix.size * double.epsilon) break;
    }
    if (residual > 1e-12) throw new EigenphaseError();
    phases.length = matrix.size;
    foreach (i; 0 .. matrix.size) {
        auto phase = arg(diagonal.at(i, i));
        if (phase < -cast(double)PI + 8 * double.epsilon) phase = cast(double)PI;
        phases[i] = phase;
    }
    return bestBasis;
}

private Matrix transformDenseEigenphases(Matrix matrix, scope double delegate(double) transform) {
    double[] phases;
    auto basis = denseEigenbasis(matrix, phases);
    auto powered = Matrix(matrix.size);
    foreach (i, phase; phases) powered.at(i, i) = cis(transform(phase));
    return basis * powered * basis.conjugateTranspose();
}

class EigenphaseError : Exception {
    this() { super("could not resolve eigenphases of the powered unitary"); }
}
