module syntax;

import std.ascii : isAlpha, isDigit, isWhite;
import std.format : format;

struct Span {
    size_t begin, end, line, column;
}

class Diagnostic : Exception {
    this(Span span, string message) {
        super(format!"%s:%s: %s"(span.line, span.column, message));
    }
}

private enum Kind { eof, word, integer, decimal, quoted, symbol, physical }
private struct Token {
    Kind kind;
    string text;
    Span span;
}

private struct Lexer {
    string source;
    size_t cursor, line = 1, column = 1;

    char peek(size_t offset = 0) const {
        return offset < source.length - cursor ? source[cursor + offset] : '\0';
    }

    void advance() {
        if (source[cursor++] == '\n') {
            ++line;
            column = 1;
        } else {
            ++column;
        }
    }

    Span location() const { return Span(cursor, cursor, line, column); }

    size_t directiveEnd() {
        while (cursor < source.length && peek != '\n') advance();
        return cursor;
    }

    void annotationName(Span span) {
        do {
            if (!(peek.isAlpha || peek == '_' || peek >= 0x80))
                throw new Diagnostic(span, "expected an annotation name after '@'");
            do advance();
            while (peek.isAlpha || peek.isDigit || peek == '_' || peek >= 0x80);
            if (peek != '.') return;
            advance();
        } while (true);
    }

    size_t calibrationEnd(Span start) {
        auto saved = this;
        if (auto end = scanCalibration(true)) return end;
        // An opaque calibration grammar need not give quotes or comment
        // markers their OpenPulse meaning.
        this = saved;
        if (auto end = scanCalibration(false)) return end;
        throw new Diagnostic(start, "unterminated calibration block");
    }

    private size_t scanCalibration(bool quotedTokens) {
        size_t depth = 1;
        while (cursor < source.length) {
            auto c = peek;
            advance();
            if (quotedTokens && (c == '"' || c == '\'')) {
                while (cursor < source.length) {
                    auto quoted = peek;
                    advance();
                    if (quoted == c) break;
                    if (quoted == '\\' && cursor < source.length) advance();
                }
            } else if (quotedTokens && c == '/' && peek == '/') {
                while (cursor < source.length && peek != '\n') advance();
            } else if (quotedTokens && c == '/' && peek == '*') {
                advance();
                while (cursor < source.length && !(peek == '*' && peek(1) == '/')) advance();
                if (cursor == source.length) break;
                advance();
                advance();
            } else if (c == '{') ++depth;
            else if (c == '}' && --depth == 0) return cursor;
        }
        return 0;
    }

    private void digitRun(uint radix, Span span) {
        bool needsDigit = true;
        while (peek.isDigit || peek == '_' || radix != 10 && peek.isAlpha) {
            auto c = peek;
            if (c == '_') {
                if (needsDigit) throw new Diagnostic(span, "numeric separators must be between digits");
                needsDigit = true;
            } else {
                auto digit = c.isDigit ? c - '0' : (c | 32) - 'a' + 10;
                if (digit >= radix) throw new Diagnostic(span, format!"invalid digit in base %s"(radix));
                needsDigit = false;
            }
            advance();
        }
        if (needsDigit) throw new Diagnostic(span, "expected a digit in numeric literal");
    }

    Token next() {
        while (cursor < source.length) {
            if (peek.isWhite) {
                advance();
            } else if (peek == '/' && peek(1) == '/') {
                while (cursor < source.length && peek != '\n') advance();
            } else if (peek == '/' && peek(1) == '*') {
                auto start = location;
                advance();
                advance();
                while (cursor < source.length && !(peek == '*' && peek(1) == '/')) advance();
                if (cursor == source.length) throw new Diagnostic(start, "unterminated block comment");
                advance();
                advance();
            } else {
                break;
            }
        }

        auto span = location;
        if (cursor == source.length) return Token(Kind.eof, "", span);
        auto c = peek;
        Kind kind;
        if (c == '$') {
            kind = Kind.physical;
            advance();
            if (!peek.isDigit) throw new Diagnostic(span, "expected a physical qubit number");
            while (peek.isDigit) advance();
        } else if (c.isAlpha || c == '_' || c >= 0x80) {
            kind = Kind.word;
            do advance();
            while (peek.isAlpha || peek.isDigit || peek == '_' || peek >= 0x80);
        } else if (c == '0' && (peek(1) == 'b' || peek(1) == 'B' || peek(1) == 'o' ||
                               peek(1) == 'x' || peek(1) == 'X')) {
            kind = Kind.integer;
            auto prefix = peek(1) | 32;
            advance();
            advance();
            digitRun(prefix == 'b' ? 2 : prefix == 'o' ? 8 : 16, span);
        } else if (c.isDigit || (c == '.' && peek(1).isDigit)) {
            kind = Kind.integer;
            if (c != '.') digitRun(10, span);
            if (peek == '.') {
                kind = Kind.decimal;
                advance();
                if (peek.isDigit || peek == '_') digitRun(10, span);
            }
            if (peek == 'e' || peek == 'E') {
                kind = Kind.decimal;
                advance();
                if (peek == '+' || peek == '-') advance();
                digitRun(10, span);
            }
        } else if (c == '"' || c == '\'') {
            kind = Kind.quoted;
            advance();
            while (cursor < source.length && peek != c && peek != '\n') advance();
            if (peek != c) throw new Diagnostic(span, "unterminated string");
            advance();
        } else {
            kind = Kind.symbol;
            switch (c) {
                case '(', ')', '[', ']', '{', '}', ',', ';', '@', '~', '+', '-', '*',
                     '/', '%', '=', '!', '<', '>', '&', '|', '^', ':', '#':
                    advance();
                    if (((c == '=' || c == '!' || c == '<' || c == '>' || c == '+' ||
                          c == '-' || c == '*' || c == '/' || c == '%' || c == '&' ||
                          c == '|' || c == '^') && peek == '=') ||
                        ((c == '&' || c == '|' || c == '<' || c == '>' || c == '*' || c == '+') && peek == c) ||
                        (c == '-' && peek == '>')) {
                        auto doubled = peek == c && (c == '<' || c == '>' || c == '*');
                        advance();
                        if (doubled && peek == '=') advance();
                    }
                    break;
                default:
                    throw new Diagnostic(span, format!"unexpected character %s"(c));
            }
        }
        span.end = cursor;
        return Token(kind, source[span.begin .. span.end], span);
    }
}

enum Type { bit, bool_, int_, uint_, float_, complex_, angle, qubit, duration, stretch }
enum Direction { local, input, output }
enum ExprKind { name, integer, decimal, imaginary, boolean, unary, binary, cast_, index, call, bits, range, set, timing, durationOf, aggregate, subscripts }
class Expr {
    ExprKind kind;
    Span span;
    string text;
    Expr left, right;
    Type castType;
    Expr castWidth;
    Expr[] castDimensions;
    Expr[] arguments;
    Statement[] timingBody;
    uint height;

    this(ExprKind kind, Span span, string text, Expr left = null, Expr right = null) {
        this.kind = kind;
        this.span = span;
        this.text = text;
        this.left = left;
        this.right = right;
        const leftHeight = left is null ? 0 : left.height;
        const rightHeight = right is null ? 0 : right.height;
        height = 1 + (leftHeight > rightHeight ? leftHeight : rightHeight);
        if (height > 256) throw new Diagnostic(span, "expression exceeds 256 levels");
    }
}

struct Reference {
    Span span;
    string name;
    Expr index;
}

bool isPhysical(string name) { return name.length && name[0] == '$'; }

Expr[] axes(Expr subscript) {
    if (subscript is null) return [];
    return subscript.kind == ExprKind.subscripts ? subscript.arguments : [subscript];
}

enum ArrayAccess { none, readonly_, mutable_ }
struct Formal {
    Type type;
    Expr width;
    string name;
    ArrayAccess access;
    Expr[] dimensions;
    Expr rank;
}

struct CalibrationParameter {
    Expr pattern;
    Formal formal;
}

enum Op { include, declare, assign, measure, reset, barrier, gate, if_, block, for_, while_, break_, continue_, end_, gateDef, subroutine, expression_, return_, alias_, switch_, delay, box, nop, extern_, cal, defcal, grammar, pragma_ }
struct SwitchArm {
    Expr[] labels;
    Statement[] body;
}

struct GateModifier {
    Span span;
    string name;
    Expr parameter;
}

class Statement {
    Op op;
    Span span;
    Span[] annotations;
    string name;
    Type type;
    Direction direction;
    Expr size, value, first, step, last, collection;
    Expr quantumCall;
    Expr[] loopValues;
    Expr[] dimensions;
    bool constant, needsBraces;
    Reference target;
    Reference[] wires;
    Expr[] arguments;
    string modifier;
    GateModifier[] modifiers;
    Formal[] formals;
    CalibrationParameter[] calibrationParameters;
    bool returnsValue;
    Statement[] body, alternative;
    SwitchArm[] cases;
    bool hasDefault;

    this(Op op, Span span) {
        this.op = op;
        this.span = span;
    }
}

struct Program {
    string source;
    Statement[] statements;
    bool hasAnnotations;
    size_t headerEnd;
    bool qasm2;
    uint minorVersion;

    string versionHeader() const { return format!"OPENQASM 3.%s;\n"(minorVersion); }
}

Program parse(string source, bool allowEmpty = false) {
    Parser parser;
    parser.lexer.source = source;
    parser.next = parser.lexer.next();
    return parser.program(allowEmpty);
}

private struct Parser {
    Lexer lexer;
    Token next, previous;
    uint nesting;
    uint inferredMinorVersion;
    bool sawAnnotation, legacyVersion;

    Token take() {
        previous = next;
        next = lexer.next();
        return previous;
    }

    bool accept(string text) {
        if (next.text != text) return false;
        take();
        return true;
    }

    Token require(string text) {
        if (next.text != text) throw new Diagnostic(next.span, format!"expected '%s'"(text));
        return take();
    }

    static bool gateKeyword(string name) {
        return name == "gphase" || name == "inv" || name == "pow" || name == "ctrl" || name == "negctrl";
    }

    static bool reserved(string name) {
        Type type;
        if (readType(name, type) || gateKeyword(name)) return true;
        switch (name) {
            case "OPENQASM", "include", "defcalgrammar", "def", "extern", "gate", "cal", "defcal",
                 "let", "break", "continue", "if", "else", "end", "return", "for", "while", "in",
                 "switch", "case", "default", "box", "nop", "pragma", "input", "output", "const",
                 "readonly", "mutable", "creg", "qreg", "array", "void", "durationof", "delay",
                 "reset", "measure", "barrier", "true", "false", "im":
                return true;
            default: return false;
        }
    }

    Token word() {
        if (next.kind != Kind.word) throw new Diagnostic(next.span, "expected a word");
        return take();
    }

    Token identifier(bool gateHead = false) {
        if (next.kind != Kind.word || (reserved(next.text) && !(gateHead && gateKeyword(next.text))))
            throw new Diagnostic(next.span, "expected an identifier");
        return take();
    }

    void enter() {
        if (++nesting > 256) throw new Diagnostic(next.span, "syntax nesting exceeds 256 levels");
    }

    Program program(bool allowEmpty) {
        Program result;
        result.source = lexer.source;
        if (accept("OPENQASM")) {
            auto version_ = take();
            if (version_.text != "3.0" && version_.text != "3.1" && version_.text != "3.2" &&
                version_.text != "3" && version_.text != "2.0")
                throw new Diagnostic(version_.span, "expected OPENQASM 2.0, 3.0, 3.1 or 3.2");
            result.qasm2 = version_.text == "2.0";
            legacyVersion = result.qasm2;
            result.minorVersion = version_.text == "3.2" ? 2 : version_.text == "3.1" ? 1 : 0;
            result.headerEnd = require(";").span.end;
        }
        while (next.kind != Kind.eof) result.statements ~= statement();
        result.hasAnnotations = sawAnnotation;
        if (!result.statements.length && !allowEmpty && !result.headerEnd)
            throw new Diagnostic(next.span, "expected an OpenQASM statement");
        if (!result.headerEnd) result.minorVersion = inferredMinorVersion;
        return result;
    }

    static bool readType(string name, out Type type) {
        switch (name) {
            case "bit": type = Type.bit; return true;
            case "bool": type = Type.bool_; return true;
            case "int": type = Type.int_; return true;
            case "uint": type = Type.uint_; return true;
            case "float": type = Type.float_; return true;
            case "complex": type = Type.complex_; return true;
            case "angle": type = Type.angle; return true;
            case "qubit": type = Type.qubit; return true;
            case "duration": type = Type.duration; return true;
            case "stretch": type = Type.stretch; return true;
            default: return false;
        }
    }

    Expr width(Type type = Type.bit) {
        if (!accept("[")) return null;
        if (type == Type.bool_) throw new Diagnostic(previous.span, "bool does not have a width");
        if (type == Type.duration || type == Type.stretch)
            throw new Diagnostic(previous.span, "timing types do not have a width");
        Expr size;
        if (type == Type.complex_) {
            require("float");
            size = width();
        } else size = expression();
        require("]");
        return size;
    }

    Expr[] dimensions() {
        require(",");
        Expr[] result;
        do result ~= expression();
        while (accept(",") && next.text != "]");
        require("]");
        return result;
    }

    Formal formalType(bool external) {
        Formal formal;
        if (accept("readonly") || accept("mutable")) {
            formal.access = previous.text == "readonly" ? ArrayAccess.readonly_ : ArrayAccess.mutable_;
            require("array");
            require("[");
        }
        auto keyword = word();
        auto valid = readType(keyword.text, formal.type);
        const legacyRegister = formal.access == ArrayAccess.none && (keyword.text == "creg" || keyword.text == "qreg");
        if (legacyRegister) {
            formal.type = keyword.text == "creg" ? Type.bit : Type.qubit;
            valid = true;
        }
        if (!valid || (external || formal.access != ArrayAccess.none) && formal.type == Type.qubit)
            throw new Diagnostic(keyword.span, "invalid parameter type");
        formal.width = width(formal.type);
        if (formal.access != ArrayAccess.none) {
            require(",");
            if (accept("#")) {
                require("dim");
                require("=");
                formal.rank = expression();
            } else {
                do formal.dimensions ~= expression();
                while (accept(",") && next.text != "]");
            }
            require("]");
        }
        if (!external) {
            formal.name = identifier().text;
            if (legacyRegister && formal.width is null) formal.width = width();
        }
        return formal;
    }

    CalibrationParameter calibrationParameter() {
        Type type;
        if (readType(next.text, type)) {
            auto original = this;
            take();
            auto size = width(type);
            if (next.text != "(") return CalibrationParameter(null, Formal(type, size, identifier().text));
            this = original;
        } else if (next.text == "readonly" || next.text == "mutable" ||
                   next.text == "qreg" || next.text == "creg") {
            return CalibrationParameter(null, formalType(false));
        }
        return CalibrationParameter(expression());
    }

    Expr selection() {
        if (!accept("[")) return null;
        auto span = next.span;
        Expr result;
        if (accept("{")) {
            result = new Expr(ExprKind.set, span, "");
            if (next.text != "}") {
                do result.arguments ~= expression();
                while (accept(",") && next.text != "}");
            }
            require("}");
        } else {
            result = subscript();
            if (accept(",")) {
                auto first = result;
                result = new Expr(ExprKind.subscripts, span, "");
                result.arguments = [first];
                while (next.text != "]") {
                    result.arguments ~= subscript();
                    if (!accept(",")) break;
                }
            }
        }
        require("]");
        result.span.end = previous.span.end - 1;
        return result;
    }

    Expr subscript() {
        auto span = next.span;
        auto first = next.text == ":" ? null : expression();
        if (!accept(":")) return first;
        auto second = next.text == ":" || next.text == "]" || next.text == "," ? null : expression();
        auto result = new Expr(ExprKind.range, span, "");
        if (accept(":"))
            result.arguments = [first, second, next.text == "]" || next.text == "," ? null : expression()];
        else result.arguments = [first, null, second];
        result.span.end = previous.span.end;
        return result;
    }

    Expr subscripts() {
        auto first = selection();
        if (first is null || next.text != "[") return first;
        auto result = new Expr(ExprKind.subscripts, first.span, "");
        result.arguments = first.kind == ExprKind.subscripts ? first.arguments : [first];
        while (next.text == "[") {
            auto next_ = selection();
            result.arguments ~= next_.kind == ExprKind.subscripts ? next_.arguments : [next_];
        }
        result.span.end = previous.span.end;
        return result;
    }

    Reference reference(bool gateHead = false) {
        auto name = next.kind == Kind.physical ? take() : identifier(gateHead);
        auto index = subscripts();
        if (index !is null && name.kind == Kind.physical)
            throw new Diagnostic(name.span, "a physical qubit cannot be indexed");
        auto span = name.span;
        span.end = previous.span.end;
        return Reference(span, name.text, index);
    }

    Reference[] operands() {
        Reference[] result = [reference()];
        while (accept(",") && next.text != ";" && next.text != "->") result ~= reference();
        return result;
    }

    void valueOrQuantumCall(Statement stmt) {
        auto value = expression();
        if (next.kind != Kind.word && next.kind != Kind.physical) {
            stmt.value = value;
            return;
        }
        if ((value.kind != ExprKind.name && value.kind != ExprKind.call) || isPhysical(value.text))
            throw new Diagnostic(value.span, "expected a calibration call with quantum operands");
        stmt.quantumCall = value;
        stmt.wires = operands();
    }

    Statement expressionStatement(Span span, Expr value) {
        auto stmt = new Statement(Op.expression_, span);
        stmt.value = value;
        stmt.span.end = require(";").span.end;
        return stmt;
    }

    Statement[] block() {
        require("{");
        Statement[] result;
        while (!accept("}")) {
            if (next.kind == Kind.eof) throw new Diagnostic(next.span, "expected '}'");
            result ~= statement();
        }
        return result;
    }

    Statement[] branch() {
        if (next.text == "{") return block();
        auto single = statement();
        single.needsBraces = true;
        return [single];
    }

    Statement statement() {
        enter();
        scope(exit) --nesting;
        Span[] annotations;
        while (next.text == "@") {
            sawAnnotation = true;
            auto annotation = next.span;
            lexer.annotationName(annotation);
            finishDirective(annotation);
            annotations ~= annotation;
        }
        auto stmt = statementNode();
        stmt.annotations = annotations;
        return stmt;
    }

    void finishDirective(ref Span span) {
        span.end = lexer.directiveEnd();
        previous = Token(Kind.symbol, "", span);
        next = lexer.next();
    }

    Statement statementNode() {
        auto span = next.span;
        Statement result;
        Type type;
        if (next.text == "pragma" || next.text == "#") {
            if (next.text == "#") take();
            if (next.text != "pragma") throw new Diagnostic(next.span, "expected 'pragma'");
            finishDirective(span);
            return new Statement(Op.pragma_, span);
        } else if (accept("include")) {
            result = new Statement(Op.include, span);
            if (next.kind != Kind.quoted) throw new Diagnostic(next.span, "expected an include path");
            result.name = take().text;
        } else if (accept("defcalgrammar")) {
            result = new Statement(Op.grammar, span);
            if (next.kind != Kind.quoted) throw new Diagnostic(next.span, "expected a calibration language name");
            result.name = take().text;
        } else if (accept("cal") || accept("defcal")) {
            const definition = previous.text == "defcal";
            result = new Statement(definition ? Op.defcal : Op.cal, span);
            if (definition) {
                result.name = next.text == "measure" || next.text == "reset" || next.text == "delay" ?
                    take().text : identifier().text;
                if (accept("(")) {
                    if (next.text != ")") {
                        do result.calibrationParameters ~= calibrationParameter();
                        while (accept(",") && next.text != ")");
                    }
                    require(")");
                }
                do {
                    auto wire = next.kind == Kind.physical ? take() : identifier();
                    result.wires ~= Reference(wire.span, wire.text);
                } while (accept(",") && next.text != "->" && next.text != "{");
                if (accept("->")) {
                    auto type_ = word();
                    if (!readType(type_.text, result.type) || result.type == Type.qubit)
                        throw new Diagnostic(type_.span, "expected a classical calibration return type");
                    result.size = width(result.type);
                    result.returnsValue = true;
                }
            }
            if (next.text != "{") throw new Diagnostic(next.span, "expected a calibration block");
            result.span.end = lexer.calibrationEnd(next.span);
            previous = Token(Kind.symbol, "}", Span(result.span.end - 1, result.span.end, lexer.line, lexer.column - 1));
            next = lexer.next();
            return result;
        } else if (accept("extern")) {
            result = new Statement(Op.extern_, span);
            result.name = identifier().text;
            if (accept("(")) {
                if (next.text != ")") {
                    do result.formals ~= formalType(true);
                    while (accept(",") && next.text != ")");
                }
                require(")");
            }
            if (accept("->")) {
                auto keyword = word();
                if (!readType(keyword.text, result.type) || result.type == Type.qubit)
                    throw new Diagnostic(keyword.span, "expected a classical extern return type");
                result.size = width(result.type);
                result.returnsValue = true;
            }
        } else if (accept("def") || accept("gate")) {
            const gate = previous.text == "gate";
            result = new Statement(gate ? Op.gateDef : Op.subroutine, span);
            result.name = identifier().text;
            if (accept("(")) {
                if (next.text != ")") {
                    do {
                        Formal formal;
                        if (gate) formal = Formal(Type.angle, null, identifier().text);
                        else formal = formalType(false);
                        result.formals ~= formal;
                    } while (accept(",") && next.text != ")");
                }
                require(")");
            } else if (!gate) throw new Diagnostic(next.span, "expected subroutine parameters");
            if (gate) {
                do result.formals ~= Formal(Type.qubit, null, identifier().text);
                while (accept(",") && next.text != "{");
            } else if (accept("->")) {
                auto keyword = word();
                if (!readType(keyword.text, result.type) || result.type == Type.qubit)
                    throw new Diagnostic(keyword.span, "unsupported subroutine return type");
                result.size = width(result.type);
                result.returnsValue = true;
            }
            result.body = block();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("return")) {
            result = new Statement(Op.return_, span);
            if (accept("measure")) result.wires = [reference()];
            else if (next.text != ";") valueOrQuantumCall(result);
        } else if (accept("let")) {
            result = new Statement(Op.alias_, span);
            result.name = identifier().text;
            require("=");
            do result.wires ~= reference();
            while (accept("++"));
        } else if (accept("if")) {
            result = new Statement(Op.if_, span);
            require("(");
            result.value = expression();
            require(")");
            result.body = branch();
            if (accept("else")) result.alternative = branch();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("switch")) {
            if (!inferredMinorVersion) inferredMinorVersion = 1;
            result = new Statement(Op.switch_, span);
            require("(");
            result.value = expression();
            require(")");
            require("{");
            while (next.text != "}") {
                if (accept("default")) {
                    if (result.hasDefault) throw new Diagnostic(previous.span, "duplicate switch default");
                    result.hasDefault = true;
                    result.alternative = block();
                } else {
                    require("case");
                    SwitchArm arm;
                    do arm.labels ~= expression();
                    while (accept(",") && next.text != "{");
                    arm.body = block();
                    result.cases ~= arm;
                }
            }
            result.span.end = require("}").span.end;
            return result;
        } else if (accept("for")) {
            result = new Statement(Op.for_, span);
            auto keyword = word();
            if (!readType(keyword.text, result.type) || result.type == Type.qubit || result.type == Type.stretch)
                throw new Diagnostic(keyword.span, "expected a scalar loop variable type");
            result.size = width(result.type);
            result.name = identifier().text;
            require("in");
            if (accept("[")) {
                result.first = expression();
                require(":");
                auto value = expression();
                if (accept(":")) {
                    result.step = value;
                    value = expression();
                }
                result.last = value;
                require("]");
            } else if (accept("{")) {
                do result.loopValues ~= expression();
                while (accept(",") && next.text != "}");
                require("}");
            } else result.collection = expression();
            result.body = branch();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("while")) {
            result = new Statement(Op.while_, span);
            require("(");
            result.value = expression();
            require(")");
            result.body = branch();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("break")) {
            result = new Statement(Op.break_, span);
        } else if (accept("continue")) {
            result = new Statement(Op.continue_, span);
        } else if (accept("end")) {
            result = new Statement(Op.end_, span);
        } else if (next.text == "{") {
            result = new Statement(Op.block, span);
            result.body = block();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("qreg") || accept("creg")) {
            result = new Statement(Op.declare, span);
            result.type = previous.text == "qreg" ? Type.qubit : Type.bit;
            result.name = identifier().text;
            result.size = width();
            if (result.size is null && legacyVersion) throw new Diagnostic(span, "register declaration requires a width");
        } else if (next.text == "const" || next.text == "input" || next.text == "output" || next.text == "array" ||
                   readType(next.text, type)) {
            result = new Statement(Op.declare, span);
            result.constant = accept("const");
            if (!result.constant) {
                if (accept("input")) result.direction = Direction.input;
                else if (accept("output")) result.direction = Direction.output;
            }
            auto array = accept("array");
            if (array) require("[");
            auto keyword = word();
            if (!readType(keyword.text, result.type))
                throw new Diagnostic(keyword.span, "expected a scalar or register type");
            result.size = width(result.type);
            if (array) result.dimensions = dimensions();
            if (!result.constant && result.direction == Direction.local && next.text == "(") {
                auto cast_ = castExpression(keyword, result.type, result.size);
                cast_.castDimensions = result.dimensions;
                cast_.span.begin = span.begin;
                return expressionStatement(span, expressionTail(cast_, 1));
            }
            if (array && result.type == Type.qubit) {
                if (result.size !is null || result.dimensions.length != 1)
                    throw new Diagnostic(keyword.span, "a qubit array requires one register dimension");
                result.size = result.dimensions[0];
                result.dimensions = null;
            }
            auto name = identifier();
            result.name = name.text;
            if (accept("=")) {
                if (result.direction != Direction.local)
                    throw new Diagnostic(span, "input and output declarations cannot have an initializer");
                if (accept("measure")) result.wires = [reference()];
                else valueOrQuantumCall(result);
            }
            if (result.constant && result.value is null)
                throw new Diagnostic(span, "const declaration requires an initializer");
        } else if (accept("reset")) {
            result = new Statement(Op.reset, span);
            result.wires = [reference()];
        } else if (accept("delay")) {
            result = new Statement(Op.delay, span);
            require("[");
            result.size = expression();
            require("]");
            if (next.text != ";") result.wires = operands();
        } else if (accept("box")) {
            result = new Statement(Op.box, span);
            result.size = width();
            result.body = block();
            result.span.end = previous.span.end;
            return result;
        } else if (accept("nop")) {
            inferredMinorVersion = 2;
            result = new Statement(Op.nop, span);
            if (next.text != ";") result.wires = operands();
        } else if (accept("barrier")) {
            result = new Statement(Op.barrier, span);
            if (next.text != ";") result.wires = operands();
        } else if (accept("measure")) {
            result = new Statement(Op.measure, span);
            result.wires = [reference()];
            if (accept("->")) result.target = reference();
        } else {
            if ((next.kind != Kind.word && next.kind != Kind.physical) ||
                next.text == "true" || next.text == "false" || next.text == "durationof")
                return expressionStatement(span, expression());
            auto head = reference(true);
            if (next.text == "=" || next.text == "+=" || next.text == "-=" ||
                next.text == "*=" || next.text == "/=" || next.text == "%=" ||
                next.text == "&=" || next.text == "|=" || next.text == "^=" ||
                next.text == "<<=" || next.text == ">>=" || next.text == "**=") {
                if (reserved(head.name)) throw new Diagnostic(head.span, "expected an assignment target");
                auto op = take();
                if (op.text == "=" && accept("measure")) {
                    result = new Statement(Op.measure, span);
                    result.wires = [reference()];
                } else {
                    result = new Statement(Op.assign, span);
                    result.name = op.text;
                    valueOrQuantumCall(result);
                }
                result.target = head;
            } else {
                result = new Statement(Op.gate, span);
                while (head.name == "inv" || head.name == "pow" || head.name == "ctrl" || head.name == "negctrl") {
                    if (head.index !is null) throw new Diagnostic(head.span, "gate modifiers do not take a duration");
                    Expr parameter;
                    if (head.name == "pow" && next.text == "(") {
                        auto args = arguments();
                        if (next.text != "@" && !result.modifiers.length) {
                            auto span_ = head.span;
                            span_.end = previous.span.end;
                            auto call = new Expr(ExprKind.call, span_, head.name);
                            call.arguments = args;
                            return expressionStatement(span, expressionTail(call, 1));
                        }
                        if (args.length != 1) throw new Diagnostic(head.span, "pow modifier requires one exponent");
                        parameter = args[0];
                    } else if (head.name != "inv" && accept("(")) {
                        parameter = expression();
                        require(")");
                    } else if (head.name == "pow") {
                        throw new Diagnostic(head.span, "pow requires an exponent");
                    }
                    require("@");
                    result.modifiers ~= GateModifier(head.span, head.name, parameter);
                    head = reference(true);
                }
                if (result.modifiers.length == 1) {
                    auto first = result.modifiers[0];
                    if ((first.name == "ctrl" || first.name == "negctrl") && first.parameter is null) {
                        result.modifier = first.name;
                        result.modifiers.length = 0;
                    }
                }
                result.name = head.name;
                const hasArguments = next.text == "(";
                result.size = head.index;
                auto callSpan = head.span;
                if (hasArguments) {
                    if (result.size !is null) throw new Diagnostic(result.size.span, "gate duration follows its arguments");
                    result.arguments = arguments();
                    callSpan.end = previous.span.end;
                    result.size = subscripts();
                }
                if (!result.modifier.length && !result.modifiers.length && result.name != "gphase" &&
                    next.kind != Kind.word && next.kind != Kind.physical) {
                    auto left = new Expr(hasArguments ? ExprKind.call : ExprKind.name, callSpan, result.name);
                    left.arguments = result.arguments;
                    if (result.size !is null) {
                        auto index = callSpan;
                        index.end = previous.span.end;
                        left = new Expr(ExprKind.index, index, hasArguments ? "" : result.name, left, result.size);
                    }
                    return expressionStatement(span, expressionTail(left, 1));
                }
                if (result.size !is null && (result.size.kind == ExprKind.subscripts ||
                    result.size.kind == ExprKind.range || result.size.kind == ExprKind.set))
                    throw new Diagnostic(result.size.span, "gate duration must be a single expression");
                if (next.text != ";") result.wires = operands();
                if (accept("->")) {
                    if (result.size !is null || result.modifier.length ||
                        result.modifiers.length || !result.wires.length || result.name == "gphase")
                        throw new Diagnostic(span, "expected a calibration call before '->'");
                    result.quantumCall = new Expr(hasArguments ? ExprKind.call : ExprKind.name, head.span, result.name);
                    result.quantumCall.arguments = result.arguments;
                    result.op = Op.assign;
                    result.name = "=";
                    result.target = reference();
                }
            }
        }
        result.span.end = require(";").span.end;
        return result;
    }

    Expr[] arguments() {
        require("(");
        Expr[] result;
        if (next.text != ")") {
            do result ~= expression();
            while (accept(",") && next.text != ")");
        }
        require(")");
        return result;
    }

    Expr castExpression(Token token, Type type, Expr size) {
        require("(");
        auto cast_ = new Expr(ExprKind.cast_, token.span, token.text, expression());
        cast_.castType = type;
        cast_.castWidth = size;
        if (size !is null && size.height >= cast_.height) cast_.height = size.height + 1;
        if (cast_.height > 256) throw new Diagnostic(token.span, "expression exceeds 256 levels");
        cast_.span.end = require(")").span.end;
        return cast_;
    }

    Expr expression(int minimum = 1) {
        enter();
        scope(exit) --nesting;
        auto token = take();
        Expr left;
        Type type;
        if (token.text == "(") {
            left = expression();
            require(")");
        } else if (token.text == "{") {
            left = new Expr(ExprKind.aggregate, token.span, "");
            if (next.text != "}") {
                do left.arguments ~= expression();
                while (accept(",") && next.text != "}");
            }
            require("}");
        } else if (token.text == "!" || token.text == "-" || token.text == "~") {
            left = new Expr(ExprKind.unary, token.span, token.text, expression(11));
        } else if (token.kind == Kind.quoted) {
            if (token.text[0] != '"') throw new Diagnostic(token.span, "bitstrings require double quotes");
            auto bits = token.text[1 .. $-1];
            bool previousBit;
            foreach (digit; bits) {
                if (digit == '0' || digit == '1') previousBit = true;
                else if (digit == '_' && previousBit) previousBit = false;
                else throw new Diagnostic(token.span, "invalid bitstring literal");
            }
            if (!previousBit) throw new Diagnostic(token.span, "invalid bitstring literal");
            left = new Expr(ExprKind.bits, token.span, bits);
        } else if (token.kind == Kind.integer || token.kind == Kind.decimal) {
            left = new Expr(token.kind == Kind.integer ? ExprKind.integer : ExprKind.decimal,
                            token.span, token.text);
            if (next.text == "dt" || next.text == "ns" || next.text == "us" || next.text == "µs" ||
                next.text == "μs" || next.text == "ms" || next.text == "s")
                left = new Expr(ExprKind.timing, token.span, take().text, left);
            else if (accept("im")) left = new Expr(ExprKind.imaginary, token.span, token.text, left);
        } else if (token.text == "true" || token.text == "false") {
            left = new Expr(ExprKind.boolean, token.span, token.text);
        } else if (token.text == "array") {
            require("[");
            auto element = word();
            if (!readType(element.text, type)) throw new Diagnostic(element.span, "expected an array element type");
            auto size = width(type);
            auto shape = dimensions();
            left = castExpression(element, type, size);
            left.castDimensions = shape;
        } else if (token.kind == Kind.word && readType(token.text, type)) {
            left = castExpression(token, type, width(type));
        } else if (token.text == "durationof") {
            left = new Expr(ExprKind.durationOf, token.span, token.text);
            require("(");
            left.timingBody = block();
            require(")");
        } else if (token.kind == Kind.word || token.kind == Kind.physical) {
            if (reserved(token.text) && token.text != "pow")
                throw new Diagnostic(token.span, "expected a classical expression");
            if (next.text == "(") {
                left = new Expr(ExprKind.call, token.span, token.text);
                left.arguments = arguments();
            } else {
                left = new Expr(ExprKind.name, token.span, token.text);
                auto index = subscripts();
                if (index !is null) left = new Expr(ExprKind.index, token.span, token.text, left, index);
            }
        } else {
            throw new Diagnostic(token.span, "expected a classical expression");
        }
        left.span = token.span;
        left.span.end = previous.span.end;
        return expressionTail(left, minimum);
    }

    Expr expressionTail(Expr left, int minimum) {
        if (next.text == "[") {
            auto index = subscripts();
            auto span = left.span;
            span.end = previous.span.end;
            left = new Expr(ExprKind.index, span, left.kind == ExprKind.name ? left.text : "", left, index);
        }
        while (true) {
            auto power = precedence(next.text);
            if (power < minimum) return left;
            auto op = take();
            auto span = left.span;
            auto right = expression(op.text == "**" ? power : power + 1);
            if (left.kind == ExprKind.aggregate || right.kind == ExprKind.aggregate)
                throw new Diagnostic(op.span, "an array initializer cannot be used as an operator operand");
            span.end = previous.span.end;
            left = new Expr(ExprKind.binary, span, op.text, left, right);
        }
    }

    static int precedence(string op) {
        switch (op) {
            case "||": return 1;
            case "&&": return 2;
            case "|": return 3;
            case "^": return 4;
            case "&": return 5;
            case "==", "!=": return 6;
            case "<", "<=", ">", ">=": return 7;
            case "<<", ">>": return 8;
            case "+", "-", "++": return 9;
            case "*", "/", "%": return 10;
            case "**": return 11;
            default: return 0;
        }
    }
}
