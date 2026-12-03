module classical;

import core.bitop : popcnt;
import exact : ArithmeticLimit;
import std.bigint : BigInt;
import syntax : Diagnostic, Span;

BigInt digits(string text, uint base, Span where) {
    BigInt result = BigInt(0);
    size_t count;
    bool underscore;
    foreach (c; text) {
        if (c == '_') {
            if (!count || underscore) throw new Diagnostic(where, "misplaced underscore in literal");
            underscore = true;
            continue;
        }
        uint digit = c >= '0' && c <= '9' ? c - '0' :
            c >= 'a' && c <= 'f' ? c - 'a' + 10 :
            c >= 'A' && c <= 'F' ? c - 'A' + 10 : uint.max;
        if (digit >= base) throw new Diagnostic(where, "invalid digit in base " ~
            (base == 16 ? "16" : base == 10 ? "10" : base == 8 ? "8" : "2") ~ " literal");
        if (++count > 4096) throw new ArithmeticLimit();
        if (base == 2) result = (result << 1) + digit;
        else result = result * base + digit;
        underscore = false;
    }
    if (!count || underscore) throw new Diagnostic(where, "incomplete numeric literal");
    return result;
}

BigInt integerLiteral(string text, Span where) {
    if (text.length >= 2 && text[0] == '0') {
        switch (text[1]) {
            case 'B', 'b': return digits(text[2 .. $], 2, where);
            case 'o': return digits(text[2 .. $], 8, where);
            case 'X', 'x': return digits(text[2 .. $], 16, where);
            default: break;
        }
    }
    return digits(text, 10, where);
}

BigInt bitPattern(BigInt input, size_t width) {
    return input & ((BigInt(1) << width) - 1);
}

BigInt signedPattern(BigInt input, size_t width) {
    auto bits = bitPattern(input, width);
    auto sign = BigInt(1) << (width - 1);
    return bits >= sign ? bits - (sign << 1) : bits;
}

ulong popcount(BigInt input) {
    ulong result;
    foreach (i; 0 .. input.uintLength) result += popcnt(input.getDigit!uint(i));
    return result;
}

BigInt integerPower(BigInt base, BigInt exponent, size_t wrapWidth = 0) {
    if (exponent < 0 || exponent > 4096) throw new ArithmeticLimit();
    auto power = exponent.toLong();
    BigInt result = BigInt(1);
    while (power) {
        if (power & 1) {
            result *= base;
            if (wrapWidth) result = bitPattern(result, wrapWidth);
            else if (result.uintLength > 128) throw new ArithmeticLimit();
        }
        power >>= 1;
        if (power) {
            base *= base;
            if (wrapWidth) base = bitPattern(base, wrapWidth);
            else if (base.uintLength > 128) throw new ArithmeticLimit();
        }
    }
    return result;
}
