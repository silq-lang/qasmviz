module reference_parser;

import std.array : appender;
import std.stdio : stdin, stderr;
import std.typecons : Yes;
import syntax : Diagnostic, parse;

int main() {
    auto source = appender!string;
    foreach (line; stdin.byLine(Yes.keepTerminator)) source.put(line);
    try { parse(source.data); }
    catch (Diagnostic diagnostic) {
        stderr.writeln(diagnostic.msg);
        return 2;
    }
    return 0;
}
