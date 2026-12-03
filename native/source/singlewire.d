module singlewire;

enum State { zero, one, plus, minus, plusI, minusI }

class AnalysisUnavailable : Exception {
    this() { super("single-wire expectation proof unavailable"); }
}

State apply(State state, string gate) {
    switch (gate) {
        case "id": return state;
        case "x": return apply(apply(apply(apply(state, "h"), "s"), "s"), "h");
        case "z": return apply(apply(state, "s"), "s");
        case "y": return apply(apply(apply(state, "sdg"), "x"), "s");
        case "sx": return apply(apply(apply(state, "h"), "s"), "h");
        case "sxdg": return apply(apply(apply(state, "h"), "sdg"), "h");
        default: break;
    }
    final switch (state) {
        case State.zero:
            if (gate == "h") return State.plus;
            return state;
        case State.one:
            if (gate == "h") return State.minus;
            return state;
        case State.plus:
        case State.minus:
        case State.plusI:
        case State.minusI:
            break;
    }
    switch (gate) {
        case "h":
            static immutable states = [State.zero, State.one, State.zero, State.one, State.minusI, State.plusI];
            return states[state];
        case "s":
            static immutable states = [State.zero, State.one, State.plusI, State.minusI, State.minus, State.plus];
            return states[state];
        case "sdg":
            static immutable states = [State.zero, State.one, State.minusI, State.plusI, State.plus, State.minus];
            return states[state];
        default:
            // A T phase on an X/Y eigenstate leaves this six-state model.
            throw new AnalysisUnavailable();
    }
}

ubyte[] outcomes(State state) {
    if (state == State.zero) return [0];
    if (state == State.one) return [1];
    return [0, 1];
}
