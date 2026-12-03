module host;

import std.conv : to;
import std.json : JSONValue, parseJSON;
import std.path : absolutePath;
import std.string : toStringz;

version (Posix) import core.sys.posix.dlfcn : RTLD_LOCAL, RTLD_NOW, dlclose, dlopen, dlsym;

final class HostLibrary {
    private alias Invoke = extern(C) int function(const(char)*, const(char)*, const(char)**, size_t*);
    private void* handle;
    private Invoke invoke;

    this(string path) {
        version (Posix) {
            handle = dlopen(absolutePath(path).toStringz(), RTLD_NOW | RTLD_LOCAL);
            if (handle is null) throw new Exception("cannot load host library " ~ path);
            invoke = cast(Invoke) dlsym(handle, "qasmviz_host_call_v1");
            if (invoke is null) {
                close();
                throw new Exception("host library must export qasmviz_host_call_v1");
            }
        } else throw new Exception("--host-library is unavailable on this platform");
    }

    void close() {
        version (Posix) if (handle !is null) {
            dlclose(handle);
            handle = null;
            invoke = null;
        }
    }

    JSONValue call(string name, JSONValue[] arguments) {
        const(char)* reply;
        size_t size;
        if (invoke is null) throw new Exception("host library is closed");
        auto status = invoke(name.toStringz(), JSONValue(arguments).toString().toStringz(), &reply, &size);
        if (status) throw new Exception("host library rejected " ~ name ~ " (" ~ status.to!string ~ ")");
        if (reply is null || !size || size > 16 * 1024 * 1024)
            throw new Exception("host library returned an empty or oversized reply");
        return parseJSON(reply[0 .. size].idup);
    }
}
