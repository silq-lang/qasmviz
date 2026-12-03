module classical;

import core.bitop : popcnt;
import exact : ArithmeticLimit, Rational;
import std.bigint : BigInt;
import std.array : replace;
import std.conv : to;
import std.string : indexOf;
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

Rational decimalLiteral(string text, Span where) {
    text = text.replace("_", "").replace("E", "e");
    auto exponentAt = text.indexOf('e');
    long exponent;
    if (exponentAt >= 0) {
        try { exponent = to!int(text[exponentAt+1 .. $]); }
        catch (Exception) { throw new Diagnostic(where, "invalid decimal exponent"); }
        text = text[0 .. exponentAt];
    }
    auto radix = text.indexOf('.');
    if (radix >= 0) exponent -= text.length - radix - 1;
    auto n = digits(text.replace(".", ""), 10, where);
    auto scale = integerPower(BigInt(10), BigInt(exponent < 0 ? -exponent : exponent));
    return exponent < 0 ? Rational(n, scale) : Rational(n * scale, BigInt(1));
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

/// Convert a finite IEEE double to its exact dyadic value. Keeping the
/// rational alongside the machine value lets zero tests and integer casts use
/// the existing evaluator without losing fractional comparisons.
Rational doubleRational(double value) {
    if (value == 0) return Rational(0);
    union Encoding { double number; ulong bits; }
    Encoding encoding;
    encoding.number = value;
    auto exponent = cast(int)((encoding.bits >> 52) & 0x7ff);
    ulong mantissa = encoding.bits & ((1UL << 52) - 1);
    if (exponent) mantissa |= 1UL << 52;
    auto power = (exponent ? exponent : 1) - 1075;
    auto numerator = BigInt(mantissa);
    if (encoding.bits >> 63) numerator = -numerator;
    return power < 0 ? Rational(numerator, BigInt(1) << -power) :
                       Rational(numerator << power, BigInt(1));
}
