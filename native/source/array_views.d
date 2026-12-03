module array_views;

import std.algorithm : min, max;
import std.math : abs;

/// An inclusive integer range whose endpoints have already been normalized.
struct IndexSpan {
    long first;
    long step = 1;
    size_t length;

    static IndexSpan inclusive(long first, long step, long last) {
        auto count = (step > 0 ? first > last : first < last) ? 0 : cast(size_t)((last - first) / step + 1);
        return IndexSpan(first, count > 1 ? step : 1, count);
    }

    size_t at(size_t index) const { return cast(size_t)(first + step * cast(long)index); }

    IndexSpan within(IndexSpan selection) const {
        if (!selection.length) return IndexSpan.init;
        auto start = cast(long)at(cast(size_t)selection.first);
        return IndexSpan(start, selection.length > 1 ? step * selection.step : 1, selection.length);
    }

    bool overlaps(IndexSpan other) const {
        if (!length || !other.length) return false;
        auto last = cast(long)at(length - 1), otherLast = cast(long)other.at(other.length - 1);
        auto start = min(first, last), otherStart = min(other.first, otherLast);
        auto lo = max(start, otherStart), hi = min(max(first, last), max(other.first, otherLast));
        if (lo > hi) return false;

        // Solve start + a*x = otherStart (mod b) and check the first solution in the overlap.
        auto a = abs(step), b = abs(other.step);
        long gcd = a, remainder = b, coefficient = 1, next = 0;
        while (remainder) {
            auto quotient = gcd / remainder;
            auto residual = gcd % remainder;
            auto shifted = coefficient - quotient * next;
            gcd = remainder;
            remainder = residual;
            coefficient = next;
            next = shifted;
        }
        auto difference = otherStart - start;
        if (difference % gcd) return false;
        auto cycle = b / gcd;
        auto solution = (difference / gcd * coefficient) % cycle;
        auto representative = start + a * solution;
        auto period = a * cycle;
        auto distance = lo - representative;
        auto periods = distance <= 0 ? distance / period : (distance + period - 1) / period;
        return representative + periods * period <= hi;
    }
}

struct ArrayAxis {
    size_t extent;
    IndexSpan indices;
    bool retained;
}

/// Map a rectangular array selection into row-major storage.
struct ArraySection {
    ArrayAxis[] axes;
    size_t[] shape;
    size_t cells = 1;

    void append(ArrayAxis axis) {
        axes ~= axis;
        if (axis.retained) {
            shape ~= axis.indices.length;
            cells *= axis.indices.length;
        }
    }

    size_t offset(size_t flatIndex) const {
        size_t result, stride = 1;
        foreach_reverse (axis; axes) {
            size_t index;
            if (axis.retained) {
                index = flatIndex % axis.indices.length;
                flatIndex /= axis.indices.length;
            }
            result += axis.indices.at(index) * stride;
            stride *= axis.extent;
        }
        return result;
    }
}
