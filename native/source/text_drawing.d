module text_drawing;

import drawing : DrawingUnavailable;
import std.algorithm : canFind, max, min, sort;
import std.array : appender, join, replace;
import std.ascii : toUpper;
import std.conv : to;
import std.format : format;
import std.math : PI, abs, isFinite, round;
import std.string : indexOf;
import std.uni : isAlphaNum;

private enum displayLimit = 4_000_000;

private dstring fill(dchar glyph, size_t length) {
    auto result = new dchar[length];
    result[] = glyph;
    return cast(dstring) result;
}

private dstring center(dstring text, size_t width, dchar background = ' ') {
    auto margin = width - text.length;
    auto left = margin / 2 + (margin & width & 1);
    return fill(background, left) ~ text ~ fill(background, margin - left);
}

private struct Cell {
    dstring top, mid, bottom;

    size_t width() const { return max(top.length, mid.length, bottom.length); }

    Cell padded(size_t left, size_t right, dchar wire) const {
        return Cell(fill(' ', left) ~ top ~ fill(' ', right),
                    fill(wire, left) ~ mid ~ fill(wire, right),
                    fill(' ', left) ~ bottom ~ fill(' ', right));
    }
}

private struct Column {
    Cell[size_t] cells;
    size_t width = 1;

    void put(size_t row, Cell cell) {
        width = max(width, cell.width());
        cells[row] = cell;
    }
}

private struct Operation {
    Column[] columns;
    size_t[] keys;
    size_t first, last, level, order;
}

private struct Flow {
    Operation[] outer;
    Column[] columns;
    size_t[] keys;
    size_t first, last;
}

private Cell box(dstring label, dchar up = '─', dchar down = '─', bool classical = false) {
    auto border = label.length + 2;
    return Cell("┌"d ~ center(fill(up, 1), border, '─') ~ "┐"d,
                (classical ? "╡ "d : "┤ "d) ~ label ~ (classical ? " ╞"d : " ├"d),
                "└"d ~ center(fill(down, 1), border, '─') ~ "┘"d);
}

private Cell onWire(dstring label, dchar up = ' ', dchar down = ' ') {
    return Cell(center(fill(up, 1), label.length + 2), "─"d ~ label ~ "─"d,
                center(fill(down, 1), label.length + 2));
}

private string angleText(double angle) {
    enum epsilon = 1e-9;
    enum pi = cast(double) PI;
    if (!isFinite(angle)) return format!"%.5g"(angle);
    auto magnitude = abs(angle);
    if (magnitude < epsilon) return "0";
    auto sign = angle < 0 ? "-" : "";
    auto turns = magnitude / pi;
    auto whole = round(turns);
    if (whole >= 1 && abs(turns - whole) < epsilon)
        return sign ~ (whole == 1 ? "" : format!"%.0f"(whole)) ~ "π";
    double power = pi;
    foreach (exponent; 2 .. 5) {
        power *= pi;
        if (abs(magnitude - power) < epsilon) return format!"%sπ**%s"(sign, exponent);
    }
    if (turns < 16) {
        auto reciprocal = cast(long) round(1 / turns);
        if (reciprocal > 1 && reciprocal <= 99 && abs(magnitude - pi / reciprocal) < epsilon)
            return format!"%sπ/%s"(sign, reciprocal);
        foreach (long denominator; 1 .. 17) {
            auto numerator = cast(long) round(turns * denominator);
            if (numerator < 1 || numerator > 16 || abs(magnitude - pi * numerator / denominator) >= epsilon) continue;
            return sign ~ (numerator == 1 ? "" : to!string(numerator)) ~ "π" ~ format!"/%s"(denominator);
        }
        foreach (long denominator; 1 .. 17) {
            auto numerator = cast(long) round(magnitude * pi * denominator);
            if (numerator < 1 || numerator > 16 || abs(magnitude - numerator / (denominator * pi)) >= epsilon) continue;
            return sign ~ to!string(numerator) ~ "/" ~ (denominator == 1 ? "" : to!string(denominator)) ~ "π";
        }
    }
    return format!"%.5g"(angle);
}

private string displayName(string name, bool nativeNames) {
    if (nativeNames && ["phxz", "syc", "sqrt_iswap", "gpi2", "gpi", "ms", "zz", "phasedx",
                        "zzphase", "zzmax", "xxphase", "prx", "rxx", "r", "tk2", "u3"].canFind(name))
        return name;
    switch (name) {
        case "sx": return "√X";
        case "sxdg": return "√Xdg";
        case "id": return "I";
        default: return name.length ? cast(char) toUpper(name[0]) ~ name[1 .. $] : name;
    }
}

// Merge the shared boundary between two neighboring rows. A connection
// continues through an empty row and crosses quantum or classical wires.
private dchar joinCell(dchar upper, dchar lower, bool boundary) {
    if (upper == lower || upper == ' ') return lower;
    if (lower == '─' || lower == '═') {
        if (upper == '│' || upper == '┬') return lower == '─' ? '┼' : '╪';
        if (upper == '║' || upper == '╥') return lower == '─' ? '╫' : '╬';
        if (boundary && (upper == '└' || upper == '┘')) return '┴';
    }
    if (lower == ' ') {
        if (upper == '┼' || upper == '╪') return '│';
        if (upper == '╫' || upper == '╬') return '║';
        if (boundary || upper == '│' || upper == '║') return upper;
        if (upper == '┬') return '│';
        if (upper == '╥') return '║';
    }
    if (boundary) {
        if ((lower == '│' || lower == '║') && (upper == '┬' || upper == '╥')) return upper;
        if (upper == '└' && lower == '┌') return '├';
        if (upper == '┘' && lower == '┐') return '┤';
        if (lower == '┌' || lower == '┐') return '┬';
    }
    return lower;
}

private dstring joinRows(dstring upper, dstring lower, bool boundary = false) {
    auto result = new dchar[lower.length];
    foreach (i, ref glyph; result) glyph = joinCell(upper[i], lower[i], boundary);
    return cast(dstring) result;
}

private bool canShareRow(dstring upper, dstring lower) {
    foreach (i, below; lower) {
        auto above = upper[i];
        if ((above == '┬' || above == '╥') && (below == '┴' || below == '╨')) return false;
        if ((isAlphaNum(above) && below != ' ') || (isAlphaNum(below) && above != ' ')) return false;
    }
    return true;
}

/// Display a circuit in left-justified columns. The logical dependencies
/// constrain ordering, and spans keep connectors clear of unrelated boxes.
final class TextDrawing {
    private string[] labels;
    private size_t qubits, prefixWidth, work;
    private long folding;
    private bool nativeNames;
    private Operation[] operations;
    private Flow[] flows;
    private double phase = 0;

    this(string[] labels, size_t qubits, long folding, bool nativeNames = false) {
        if (labels.length > 4096) throw new DrawingUnavailable("diagram exceeds 4096 wires");
        this.labels = labels;
        this.qubits = qubits;
        this.folding = folding;
        this.nativeNames = nativeNames;
        foreach (label; labels) prefixWidth = max(prefixWidth, to!dstring(label).length);
    }

    void addPhase(double radians) {
        if (!flows.length) phase += radians;
    }

    private void spend(size_t amount) {
        if (amount > displayLimit - work) throw new DrawingUnavailable("diagram exceeds four million display cells");
        work += amount;
    }

    private void add(Column column, size_t[] wires, size_t[] keys = null, bool measurement = false) {
        size_t first = wires[0], last = first;
        foreach (wire; wires[1 .. $]) {
            first = min(first, wire);
            last = max(last, wire);
        }
        operations ~= Operation([column], wires ~ keys, first, measurement ? labels.length - 1 : last);
    }

    private static void link(ref Column column, size_t first, size_t last, dchar connector) {
        foreach (row; first + 1 .. last)
            if (row !in column.cells) column.put(row, Cell(fill(connector, 1), "", fill(connector, 1)));
    }

    void gate(string name, size_t[] wires, string modifier = "", double[] parameters = null) {
        if (!wires.length) return;
        const split = name.indexOf('(');
        auto base = split < 0 ? name : name[0 .. split];
        auto arguments = split < 0 ? "" : name[split .. $].replace(", ", ",");
        if (parameters.length) {
            string[] angles;
            foreach (angle; parameters) angles ~= angleText(angle);
            arguments = "(" ~ angles.join(",") ~ ")";
        }
        if (base == "CX") base = "cx";
        if (base == "phase") base = "p";
        if (base == "cphase") base = "cp";
        Column column;
        if (base == "barrier") {
            foreach (wire; wires) column.put(wire, onWire("░"d, '░', '░'));
        } else if (base == "|0⟩") {
            column.put(wires[0], onWire("|0⟩"d));
        } else if (base == "M" && wires.length == 1) {
            column.put(wires[0], Cell("┌─┐"d, "┤M├"d, "└─┘"d));
        } else if (wires.length == 1) {
            auto label = base == "id" ? "U(0,0,0)" : displayName(base, nativeNames) ~ arguments;
            column.put(wires[0], box(to!dstring(label)));
        } else {
            size_t first = wires[0], last = first;
            foreach (wire; wires[1 .. $]) {
                first = min(first, wire);
                last = max(last, wire);
            }
            auto control = modifier == "ctrl" || modifier == "negctrl";
            auto controlled = ["cx", "cy", "cz", "ch", "ccx", "crx", "cry", "crz", "cp", "cu1",
                               "cu", "cu3", "cswap"].canFind(base);
            auto target = base;
            if (!control && controlled) target = base[(base == "ccx" ? 2 : 1) .. $];
            auto side = !control && base == "rzz" ? "ZZ" ~ arguments :
                        (control && base == "p" || base == "cp" || base == "cu1") ?
                        (base == "cu1" ? "U1" : "P") ~ arguments : "";
            auto dots = side.length || (controlled || control) && target == "z";
            auto swap = base == "swap" || base == "cswap";
            if (control || controlled || swap || dots) {
                foreach (i, wire; wires) {
                    auto top = wire > first, bottom = wire < last;
                    auto isControl = control ? i == 0 : controlled && i < wires.length - (swap ? 2 : 1);
                    if (isControl || dots || swap) {
                        auto symbol = isControl && modifier == "negctrl" ? "o"d : isControl || dots ? "■"d : "X"d;
                        column.put(wire, onWire(symbol, top ? '│' : ' ', bottom ? '│' : ' '));
                    } else column.put(wire, box(to!dstring(displayName(target, nativeNames) ~ arguments),
                                                 top ? '┴' : '─', bottom ? '┬' : '─'));
                }
                link(column, first, last, '│');
                if (side.length) {
                    auto label = to!dstring(side);
                    foreach (row; first .. last + 1) {
                        auto cell = column.cells[row];
                        column.cells[row] = Cell(center(cell.top, 3), center(cell.mid, 3, '─'), center(cell.bottom, 3))
                                            .padded(0, label.length, '─');
                    }
                    column.cells[last].top = " │"d ~ label ~ " "d;
                    column.width = 3 + label.length;
                }
            } else {
                auto label = to!dstring(displayName(base, nativeNames) ~ arguments);
                auto edge = fill('─', label.length + 3);
                auto level = last - first + 1;
                foreach (row; first .. last + 1) {
                    auto empty = fill(' ', label.length + 3);
                    dchar[] contents = empty.dup;
                    foreach (i, wire; wires) if (wire == row) contents[0] = cast(dchar) ('0' + i);
                    if (2 * (row - first) + 1 == level) contents[2 .. 2 + label.length] = label;
                    auto top = row == first ? "┌"d ~ edge ~ "┐"d :
                               "│"d ~ (2 * (row - first) == level ? "  "d ~ label ~ " "d : empty) ~ "│"d;
                    auto bottom = row == last ? "└"d ~ edge ~ "┘"d : "│"d ~ empty ~ "│"d;
                    column.put(row, Cell(top, "┤"d ~ cast(dstring) contents ~ "├"d, bottom));
                }
            }
        }
        add(column, wires);
    }

    void measure(size_t wire, size_t row, size_t key, string index) {
        Column column;
        column.put(wire, Cell("┌─┐"d, "┤M├"d, "└╥┘"d));
        auto label = to!dstring(index);
        column.put(row, Cell(" ║ "d, "═╩═"d, center(label, max(3, label.length))));
        link(column, wire, row, '║');
        add(column, [wire], [qubits + key], true);
    }

    void note(string caption, size_t[] wires) {
        if (!labels.length) return;
        if (!wires.length) wires = [0];
        Column column;
        column.put(wires[0], box(to!dstring(caption)));
        add(column, wires);
    }

    private Column flowEdge(string caption, size_t first, size_t last, bool closing,
                            size_t condition = size_t.max, string label = "", bool positive = true) {
        auto title = to!dstring(caption);
        auto middle = fill(' ', title.length + 2);
        auto rule = fill('─', title.length + 2);
        auto joinAt = (title.length + 3) / 2;
        const connected = condition != size_t.max;
        auto indicator = label.length ? box(to!dstring(label), '╨', '─', true) :
                         Cell("║"d, positive ? "■"d : "o"d, " "d);
        auto pad = connected ? max(joinAt, (indicator.width() - 1) / 2) - joinAt : 0;
        auto connector = joinAt + pad;
        auto indicatorPad = connected ? connector - (indicator.width() - 1) / 2 : 0;
        auto width = max(title.length + 4 + pad, connected ? indicator.width() + indicatorPad : 0);
        Column column;
        foreach (row; first .. last + 1) {
            auto payload = 2 * (row - first) + 1 == last - first + 1 ? " "d ~ title ~ " "d : middle;
            auto upper = 2 * (row - first) == last - first + 1 ? " "d ~ title ~ " "d : middle;
            auto top = row == first ? rule : upper;
            auto bottom = row == last ? rule : middle;
            if (connected && row == last) {
                auto marked = bottom.dup;
                marked[joinAt - 1] = '╥';
                bottom = cast(dstring) marked;
            }
            Cell cell;
            if (closing) cell = Cell(" "d ~ top ~ (row == first ? "┐"d : "│"d),
                                     " "d ~ payload ~ "├"d, " "d ~ bottom ~ (row == last ? "┘"d : "│"d));
            else cell = Cell((row == first ? "┌"d : "│"d) ~ top ~ " "d,
                             "┤"d ~ payload ~ " "d, (row == last ? "└"d : "│"d) ~ bottom ~ " "d);
            column.put(row, cell.padded(pad, width - cell.width() - pad, '─'));
        }
        if (connected) {
            foreach (row; last + 1 .. condition) {
                auto connectorCell = Cell("║"d, "", "║"d);
                column.put(row, connectorCell.padded(connector, width - connector - 1, row < qubits ? '─' : '═'));
            }
            column.put(condition, indicator.padded(indicatorPad, width - indicator.width() - indicatorPad, '═'));
        }
        return column;
    }

    void begin(string caption, size_t[] wires, size_t[] keys = null, size_t condition = size_t.max,
               string label = "", bool positive = true) {
        if (!labels.length) return;
        if (!wires.length) wires = [0];
        size_t first = wires[0], last = first;
        foreach (wire; wires[1 .. $]) {
            first = min(first, wire);
            last = max(last, wire);
        }
        size_t[] resources = wires.dup;
        foreach (key; keys) resources ~= qubits + key;
        flows ~= Flow(operations, [flowEdge(caption, first, last, false, condition, label, positive)],
                      resources, first, last);
        operations = null;
    }

    private void finishArm() {
        foreach (operation; operations) flows[$-1].keys ~= operation.keys;
        flows[$-1].columns ~= arrange(operations);
        operations = null;
    }

    void nextArm(string caption) {
        if (!labels.length) return;
        finishArm();
        auto first = flows[$-1].first, last = flows[$-1].last;
        flows[$-1].columns ~= flowEdge(caption, first, last, false);
    }

    void end(string caption) {
        if (!labels.length) return;
        finishArm();
        auto flow = flows[$-1];
        flows.length--;
        flow.columns ~= flowEdge(caption, flow.first, flow.last, true);
        flow.columns ~= Column.init;
        operations = flow.outer;
        operations ~= Operation(flow.columns, flow.keys, 0, labels.length - 1);
    }

    private Column[] arrange(Operation[] section) {
        if (!section.length) return [];
        size_t[size_t] depths;
        foreach (i, ref operation; section) {
            foreach (key; operation.keys) operation.level = max(operation.level, depths.get(key, 0));
            foreach (key; operation.keys) depths[key] = operation.level + 1;
            operation.order = i;
        }
        section.sort!((a, b) => a.level < b.level || (a.level == b.level && a.order < b.order));

        struct Layer {
            Column[] columns;
            bool[size_t] occupied;
        }
        Layer[] layers;
        size_t[size_t] placed;
        foreach (operation; section) {
            size_t slot;
            foreach (key; operation.keys) slot = max(slot, placed.get(key, 0));
            bool fits(size_t candidate) {
                foreach (row; operation.first .. operation.last + 1) {
                    spend(1);
                    if (row in layers[candidate].occupied) return false;
                }
                return true;
            }
            // Keep the first dependency layer in source order as columns
            // open up to avoid moving an independent gate ahead of its peers.
            if (!operation.level && layers.length && fits(layers.length - 1)) slot = layers.length - 1;
            else while (slot < layers.length && !fits(slot)) ++slot;
            if (slot == layers.length) {
                spend(labels.length);
                layers ~= Layer.init;
            }
            foreach (row; operation.first .. operation.last + 1) layers[slot].occupied[row] = true;
            if (!layers[slot].columns.length) layers[slot].columns = operation.columns;
            else {
                // Control flow spans every wire, so only single columns can share a layer.
                foreach (row, cell; operation.columns[0].cells) layers[slot].columns[0].put(row, cell);
            }
            foreach (key; operation.keys) placed[key] = slot + 1;
        }
        Column[] columns;
        foreach (layer; layers) columns ~= layer.columns;
        return columns;
    }

    string finish() {
        auto output = appender!string();
        auto period = 2 * cast(double) PI;
        phase %= period;
        if (phase < 0) phase += period;
        if (abs(phase) > 1e-14 && abs(period - phase) > 1e-14)
            output.put("global phase: " ~ angleText(phase));
        if (!labels.length) return output.data;

        void line(dstring row) {
            if (output.data.length) output.put("\n");
            output.put(to!string(row));
        }

        void page(Column[] columns, bool continued, bool more) {
            size_t width = prefixWidth + continued + more;
            foreach (column; columns) width += column.width;
            spend(width * labels.length);
            dstring previous;
            foreach (row, label; labels) {
                auto prefix = to!dstring(label);
                auto left = fill(' ', prefixWidth - prefix.length);
                auto blank = fill(' ', prefixWidth);
                Cell strip = Cell(blank, left ~ prefix, blank);
                if (continued) strip = Cell("«"d ~ strip.top, "«"d ~ strip.mid, "«"d ~ strip.bottom);
                foreach (column; columns) {
                    auto cell = column.cells.get(row, Cell.init);
                    auto background = row < qubits ? '─' : '═';
                    strip.top ~= center(cell.top, column.width);
                    strip.mid ~= center(cell.mid, column.width, background);
                    strip.bottom ~= center(cell.bottom, column.width);
                }
                if (more) strip = Cell(strip.top ~ "»"d, strip.mid ~ "»"d, strip.bottom ~ "»"d);
                bool compressed = row && canShareRow(previous, strip.top);
                if (row && !compressed) line(previous);
                auto top = row ? joinRows(previous, strip.top, compressed) : strip.top;
                line(top);
                auto mid = joinRows(top, strip.mid);
                line(mid);
                previous = joinRows(mid, strip.bottom);
            }
            line(previous);
        }

        auto columns = arrange(operations);
        size_t from, used = prefixWidth;
        foreach (i, column; columns) {
            if (folding > 0 && i > from && used + column.width >= folding) {
                page(columns[from .. i], from != 0, true);
                from = i;
                used = prefixWidth + 1;
            }
            used += column.width;
        }
        page(columns[from .. $], from != 0, false);
        return output.data;
    }
}
