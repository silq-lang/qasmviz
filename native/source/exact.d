module exact;

import std.bigint : BigInt;
import std.format : format;

class ArithmeticLimit : Exception {
    this() { super("constant arithmetic exceeds 4096 bits"); }
}

BigInt fixedPi(size_t fractionalBits) {
    // Machin's identity. Guard bits bound the integer truncation in the
    // two alternating series before rounding to the requested scale.
    enum guard = 32;
    auto scale = BigInt(1) << (fractionalBits + guard);
    BigInt arctangent(uint base) {
        auto reciprocal = scale / base;
        auto sum = BigInt(0);
        bool add = true;
        for (uint denominator = 1; reciprocal != 0; denominator += 2) {
            auto term = reciprocal / denominator;
            if (term == 0) break;
            sum = add ? sum + term : sum - term;
            add = !add;
            reciprocal /= base * base;
        }
        return sum;
    }
    return (16 * arctangent(5) - 4 * arctangent(239)) >> guard;
}

struct Rational {
    BigInt numerator;
    BigInt denominator;

    this(long value) {
        numerator = BigInt(value);
        denominator = BigInt(1);
    }

    this(BigInt n, BigInt d) {
        assert(d != 0);
        if (n.uintLength > 128 || d.uintLength > 128) throw new ArithmeticLimit();
        auto a = n < 0 ? -n : n;
        auto b = d < 0 ? -d : d;
        while (b != 0) {
            auto remainder = a % b;
            a = b;
            b = remainder;
        }
        if (d < 0) a = -a;
        numerator = n / a;
        denominator = d / a;
    }

    Rational opUnary(string op : "-")() const {
        return Rational(-numerator, denominator);
    }

    Rational opBinary(string op)(Rational rhs) const
            if (op == "+" || op == "-" || op == "*" || op == "/") {
        static if (op == "+" || op == "-")
            return Rational(mixin("numerator * rhs.denominator " ~ op ~
                                 " rhs.numerator * denominator"), denominator * rhs.denominator);
        static if (op == "*")
            return Rational(numerator * rhs.numerator, denominator * rhs.denominator);
        static if (op == "/")
            return Rational(numerator * rhs.denominator, denominator * rhs.numerator);
    }

    int opCmp(Rational rhs) const {
        auto diff = numerator * rhs.denominator - denominator * rhs.numerator;
        return diff < 0 ? -1 : diff > 0 ? 1 : 0;
    }

    bool opEquals(Rational rhs) const {
        return numerator == rhs.numerator && denominator == rhs.denominator;
    }

    Rational* boxed() {
        auto copy = new Rational;
        *copy = this;
        return copy;
    }

    bool isInteger() const { return denominator == 1; }
    bool isZero() const { return numerator == 0; }

    string piText() const {
        auto sign = numerator < 0 ? "-" : "";
        auto magnitude = numerator < 0 ? -numerator : numerator;
        auto coefficient = magnitude == 1 ? "" : format!"%s * "(magnitude);
        auto divisor = denominator == 1 ? "" : format!" / %s"(denominator);
        return sign ~ coefficient ~ "pi" ~ divisor;
    }
}
