module includes;

import optimize : Edit, applyEdits;
import syntax : Diagnostic, Op, Program, parse;
import std.file : exists, getcwd, readText;
import std.path : absolutePath, buildNormalizedPath, dirName, isAbsolute;
import std.algorithm : canFind;

/// Load the include tree once, then return a self-contained source program.
Program resolveIncludes(Program root, string filename, string[] directories = null) {
    IncludeLoader loader;
    loader.qasm2 = root.qasm2;
    foreach (path; directories) loader.directories ~= buildNormalizedPath(path.absolutePath());
    auto directory = filename == "-" ? getcwd() : filename.absolutePath().dirName();
    if (filename != "-") loader.active ~= buildNormalizedPath(filename.absolutePath());
    auto source = loader.expand(root, directory);
    return source == root.source ? root : parse(source, true);
}

private struct IncludeLoader {
    bool qasm2;
    bool hasStandard;
    string[] directories;
    string[] active;
    size_t bytesRead;

    string expand(Program current, string directory, bool included = false) {
        Edit[] edits;
        size_t headerBytes = included ? current.headerEnd : 0;
        if (headerBytes) {
            if (current.qasm2 != qasm2) throw new Exception("included OpenQASM version differs from the root program");
            import syntax : Span;
            edits ~= Edit(Span(0, headerBytes), "");
        }
        foreach (stmt; current.statements) {
            if (stmt.op != Op.include) continue;
            auto name = stmt.name[1 .. $-1];
            if (name == "stdgates.inc" || name == "qelib1.inc") {
                if ((name == "qelib1.inc") != qasm2)
                    throw new Diagnostic(stmt.span, "standard include does not match the OpenQASM version");
                if (hasStandard) edits ~= Edit(stmt.span, stmt.annotations.length ? "{}" : "");
                hasStandard = true;
                continue;
            }
            if (stmt.annotations.length)
                throw new Diagnostic(stmt.span, "expanding a relative include cannot preserve its annotation");
            auto path = locate(name, directory);
            if (active.canFind(path)) throw new Diagnostic(stmt.span, "recursive include of " ~ path);
            if (active.length >= 64) throw new Diagnostic(stmt.span, "includes exceed 64 levels");
            active ~= path;
            scope(exit) active.length -= 1;
            string replacement;
            try {
                auto source = readText(path);
                bytesRead += source.length;
                if (bytesRead > 64 * 1024 * 1024)
                    throw new Exception("included source exceeds 64 MiB");
                replacement = expand(parse(source, true), path.dirName(), true);
            } catch (Exception error) {
                throw new Diagnostic(stmt.span, "include " ~ path ~ ": " ~ error.msg);
            }
            edits ~= Edit(stmt.span, "\n" ~ replacement ~ "\n");
        }
        return edits.length ? applyEdits(current.source, edits) : current.source;
    }

    string locate(string name, string relativeTo) {
        auto local = buildNormalizedPath(name.absolutePath(relativeTo));
        if (name.isAbsolute || !directories.length || local.exists) return local;
        foreach (directory; directories) {
            auto candidate = buildNormalizedPath(name.absolutePath(directory));
            if (candidate.exists) return candidate;
        }
        return local;
    }
}
