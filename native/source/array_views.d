module array_views;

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
