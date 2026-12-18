module conjunction;

/// One reversible step. The target is known to be zero (or one, when
/// inverted) on the branch where the result will be used.
struct AndStep {
    string a, b, target;
    bool inverted;
}

struct ControlPair {
    AndStep[] steps;
    string left, right;
}

/// Reduce k controls to two with k-2 compute steps. Neither the controlling
/// action nor any other operation may change the workspace before reversal.
ControlPair reduceControls(string[] controls, string[] scratch) {
    assert(controls.length >= 2 && scratch.length >= 1);
    AndStep[] steps;
    if (scratch.length >= controls.length - 2) {
        // Pair disjoint subtrees within each layer to minimize dependencies.
        auto active = controls;
        while (active.length > 2) {
            string[] next;
            size_t i;
            for (; i + 1 < active.length; i += 2) {
                auto target = scratch[steps.length];
                steps ~= AndStep(active[i], active[i+1], target);
                next ~= target;
            }
            if (i < active.length) next ~= active[i];
            active = next;
        }
        return ControlPair(steps, active[0], active[1]);
    }

    // One-clean construction (Khattar and Gidney, arXiv:2407.17966).
    // Conditioned on the flag, both original controls are known ones.
    // Each further pair contributes two such wires when its flag is set.
    // Keep one for the next pair and save the other for the return ladder.
    auto flag = scratch[0];
    steps ~= AndStep(controls[0], controls[1], flag);
    string[] flags;
    size_t i = 2;
    for (; i + 1 < controls.length; i += 2) {
        steps ~= AndStep(controls[i], controls[i+1], controls[i-1], true);
        flags ~= controls[i-1];
    }
    if (i < controls.length) flags ~= controls[i];
    auto result = flags[$-1];
    foreach_reverse (j; 0 .. flags.length - 1) {
        auto target = controls[2*j];
        steps ~= AndStep(flags[j], result, target, true);
        result = target;
    }
    return ControlPair(steps, flag, result);
}
