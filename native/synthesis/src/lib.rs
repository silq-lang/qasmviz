// Build both C entry points into one static library so that the D
// executable links only one Rust runtime. The standalone manifests let
// either backend build without checking out the other submodule.
#[path = "../../cyclosynth/src/lib.rs"]
mod cyclo;
#[path = "../../gridsynth/src/lib.rs"]
mod grid;
