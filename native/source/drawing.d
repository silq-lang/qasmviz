module drawing;

import std.algorithm : max, min;
import std.array : appender;
import std.format : format;
import std.range : repeat;
import std.utf : count;

final class DrawingUnavailable : Exception {
    this(string reason) { super("--show unavailable: " ~ reason); }
}

final class Drawing {
    private size_t width;
    private size_t physicalWidth;
    private long folding;
    private string[][] rows;
    private size_t segmentLength, emitted;
    private typeof(appender!string()) text;

    this(size_t width, long folding, size_t physicalWidth = 0) {
        if (width > 4096) throw new DrawingUnavailable("diagram exceeds 4096 wires");
        this.width = width;
        this.physicalWidth = physicalWidth;
        this.folding = folding;
        rows.length = max(1, width);
        text = appender!string();
    }

    void gate(string name, size_t[] wires, string modifier = "") {
        if (!wires.length) return;
        string[size_t] labels;
        foreach (wire; wires) labels[wire] = "[" ~ name ~ "]";
        if (name == "swap") foreach (wire; wires) labels[wire] = "×";
        if (name == "cx" || name == "ccx" || name == "cy" || name == "cz") {
            foreach (wire; wires[0 .. $-1]) labels[wire] = "●";
            labels[wires[$-1]] = "[" ~ name[$-1 .. $] ~ "]";
        } else if (modifier == "ctrl" || modifier == "negctrl") {
            labels[wires[0]] = modifier == "ctrl" ? "●" : "○";
        }
        column(labels, wires);
    }

    void note(string caption, size_t[] wires = []) {
        auto first = wires.length ? wires[0] : 0;
        column([first: "┤ " ~ caption ~ " ├"], []);
    }

    private void column(string[size_t] labels, size_t[] connected) {
        size_t cells = 1;
        foreach (label; labels.byValue) cells = max(cells, label.count);
        cells += 2;
        size_t first = size_t.max, last;
        if (connected.length > 1) {
            foreach (wire; connected) {
                first = min(first, wire);
                last = max(last, wire);
            }
        }
        if (folding > 0 && segmentLength && segmentLength + cells + 10 > folding) flush();
        emitted += cells * rows.length;
        if (emitted > 4_000_000) throw new DrawingUnavailable("diagram exceeds four million display cells");
        foreach (i, ref row; rows) {
            auto label = labels.get(i, first < i && i < last ? "┼" : "");
            auto unused = cells - label.count;
            auto line = appender!string();
            line.put(repeat('─', unused / 2));
            line.put(label);
            line.put(repeat('─', unused - unused / 2));
            row ~= line.data;
        }
        segmentLength += cells;
    }

    private void flush() {
        if (text.data.length) text.put("\n");
        foreach (i, ref row; rows) {
            if (width) text.put(i < physicalWidth ? format!"$%s: "(i) : format!"q_%s: "(i));
            foreach (part; row) text.put(part);
            text.put("\n");
            row.length = 0;
        }
        segmentLength = 0;
    }

    string finish() {
        if (segmentLength || !text.data.length && width) flush();
        return text.data;
    }
}
