#pragma once

#include "execution.hpp"
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_convert.h>
#include <lmmc/decimal_digits.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_quantum.h>
#include <lmmc/decimal_roots.h>
#include <lmmc/decimal_transcend.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace lmmc::numeric::certified {
struct Interval { Decimal lo; Decimal hi; };
struct complex_enclosure { Interval real; Interval imaginary; };
using Binary = int (*)(lmmc_decimal_t *, const lmmc_decimal_t *,
    const lmmc_decimal_t *, const lmmc_decimal_context_t *, std::uint32_t *);
using Unary = int (*)(lmmc_decimal_t *, const lmmc_decimal_t *,
    const lmmc_decimal_context_t *, std::uint32_t *);

[[noreturn]] inline void resource() {
    throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
}

inline std::size_t product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a) resource();
    return a * b;
}

inline void checked(int ok, std::uint32_t status) {
    // Intermediate rounding conditions are not conditions of the public task.
    status &= ~(LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED |
                LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_CLAMPED);
    decimal_checked(ok, status);
    if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
}

// Arithmetic is outward rounded. Only publish() returns public status.
class Work {
public:
    Work(std::int64_t precision, Execution &execution, bool finite_range = false)
        : execution_(execution), finite_range_(finite_range) {
        if (precision <= 0 || precision > LMMC_DECIMAL_MAX_PRECISION) resource();
        if (static_cast<std::uint64_t>(precision) > std::numeric_limits<std::size_t>::max()) resource();
        execution.digits(static_cast<std::size_t>(precision));
        lmmc_decimal_context_init(&context_, precision);
    }

    std::int64_t precision() const noexcept { return context_.precision; }
    const lmmc_decimal_allocator_t &allocator() const noexcept { return execution_.context().allocator; }
    std::int64_t target_etiny() const noexcept {
        const auto &target = execution_.context().decimal;
        return target.emin - target.precision + 1;
    }

    Decimal make() { return execution_.make(); }

    Decimal small(std::uint64_t n, std::int64_t exponent = 0) {
        auto result = make();
        lmmc_decimal_triple_t triple{LMMC_DECIMAL_FINITE, 0, 0, n, exponent};
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_from_triple_q(result.get(), &triple, &status);
        checked(ok, status);
        execution_.coefficient(result.get());
        return result;
    }

    Decimal copy(const lmmc_decimal_t *a) {
        auto result = make();
        execution_.step(lmmc_decimal_digits(a));
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_copy_q(result.get(), a, &status);
        checked(ok, status);
        return result;
    }

    Decimal negate(const lmmc_decimal_t *a) {
        auto result = make();
        execution_.step(lmmc_decimal_digits(a));
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_copy_negate_q(result.get(), a, &status);
        checked(ok, status);
        return result;
    }

    int compare(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
        execution_.step(std::max(lmmc_decimal_digits(a), lmmc_decimal_digits(b)));
        int order = 0;
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_order_q(&order, a, b, &status);
        checked(ok, status);
        return order;
    }

    Decimal binary(Binary op, const lmmc_decimal_t *a, const lmmc_decimal_t *b, int round) {
        const auto da = lmmc_decimal_digits(a), db = lmmc_decimal_digits(b);
        const auto work = op == lmmc_decimal_add_q || op == lmmc_decimal_subtract_q ?
            std::max(da, db) : product(1 + da / 19, 1 + db / 19);
        execution_.step(work);
        auto result = make();
        auto context = context_;
        context.round = round;
        std::uint32_t status = 0;
        const int ok = op(result.get(), a, b, &context, &status);
        if (finite_range_ && (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))) {
            decimal_checked(ok, status);
            throw Failure{LMMC_NUMERIC_RANGE, status};
        }
        checked(ok, status);
        execution_.coefficient(result.get());
        return result;
    }

    Interval point(const lmmc_decimal_t *a) { return {copy(a), copy(a)}; }
    Interval integer(std::uint64_t n) { return {small(n), small(n)}; }

    Interval ratio(const lmmc_decimal_t *n, const lmmc_decimal_t *d) {
        if (!d) return point(n);
        return {binary(lmmc_decimal_divide_q, n, d, LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_divide_q, n, d, LMMC_DECIMAL_ROUND_CEILING)};
    }

    Interval add(const Interval &a, const Interval &b) {
        return {binary(lmmc_decimal_add_q, a.lo.get(), b.lo.get(), LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_add_q, a.hi.get(), b.hi.get(), LMMC_DECIMAL_ROUND_CEILING)};
    }

    Interval subtract(const Interval &a, const Interval &b) {
        return {binary(lmmc_decimal_subtract_q, a.lo.get(), b.hi.get(), LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_subtract_q, a.hi.get(), b.lo.get(), LMMC_DECIMAL_ROUND_CEILING)};
    }

    Interval multiply(const Interval &a, const Interval &b) {
        const lmmc_decimal_t *al = a.lo.get(), *ah = a.hi.get();
        const lmmc_decimal_t *bl = b.lo.get(), *bh = b.hi.get();
        // Sign-known intervals need only the two extremal products.
        if (!lmmc_decimal_sign(al)) {
            if (!lmmc_decimal_sign(bl)) return products(al, bl, ah, bh);
            if (lmmc_decimal_sign(bh)) return products(ah, bl, al, bh);
            return products(ah, bl, ah, bh);
        }
        if (lmmc_decimal_sign(ah)) {
            if (!lmmc_decimal_sign(bl)) return products(al, bh, ah, bl);
            if (lmmc_decimal_sign(bh)) return products(ah, bh, al, bl);
            return products(al, bh, al, bl);
        }
        if (!lmmc_decimal_sign(bl)) return products(al, bh, ah, bh);
        if (lmmc_decimal_sign(bh)) return products(ah, bl, al, bl);
        auto result = products(al, bh, al, bl);
        auto lo = binary(lmmc_decimal_multiply_q, ah, bl, LMMC_DECIMAL_ROUND_FLOOR);
        auto hi = binary(lmmc_decimal_multiply_q, ah, bh, LMMC_DECIMAL_ROUND_CEILING);
        if (compare(lo.get(), result.lo.get()) < 0) result.lo = std::move(lo);
        if (compare(hi.get(), result.hi.get()) > 0) result.hi = std::move(hi);
        return result;
    }

    // Every divisor in the series and reduction is strictly positive.
    Interval divide(const Interval &a, const Interval &b) {
        return {binary(lmmc_decimal_divide_q, a.lo.get(),
                    lmmc_decimal_sign(a.lo.get()) ? b.lo.get() : b.hi.get(), LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_divide_q, a.hi.get(),
                    lmmc_decimal_sign(a.hi.get()) ? b.hi.get() : b.lo.get(), LMMC_DECIMAL_ROUND_CEILING)};
    }

    Interval negative(const Interval &a) { return {negate(a.hi.get()), negate(a.lo.get())}; }

    Decimal absolute_bound(const Interval &a) {
        auto left = lmmc_decimal_sign(a.lo.get()) ? negate(a.lo.get()) : copy(a.lo.get());
        auto right = lmmc_decimal_sign(a.hi.get()) ? negate(a.hi.get()) : copy(a.hi.get());
        return compare(left.get(), right.get()) > 0 ? std::move(left) : std::move(right);
    }

    Interval widen(const Interval &a, const lmmc_decimal_t *radius) {
        return {binary(lmmc_decimal_subtract_q, a.lo.get(), radius, LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_add_q, a.hi.get(), radius, LMMC_DECIMAL_ROUND_CEILING)};
    }

    Decimal integral(const lmmc_decimal_t *a) {
        auto result = make();
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_round_to_int_q(result.get(), a, &context_, &status);
        checked(ok, status);
        execution_.coefficient(result.get());
        return result;
    }

    Interval monotone(Unary op, const Interval &a) {
        std::uint32_t ls = 0, hs = 0;
        auto lo = function_value(op, a.lo.get(), ls);
        Decimal hi;
        if (compare(a.lo.get(), a.hi.get()) == 0) {
            hi = copy(lo.get());
            hs = ls;
        } else hi = function_value(op, a.hi.get(), hs);
        if ((ls & LMMC_DECIMAL_INEXACT) &&
            (op != lmmc_decimal_sqrt_q || square_order(lo.get(), a.lo.get(), LMMC_DECIMAL_ROUND_CEILING) > 0))
            neighbour(lo.get(), false);
        if ((hs & LMMC_DECIMAL_INEXACT) &&
            (op != lmmc_decimal_sqrt_q || square_order(hi.get(), a.hi.get(), LMMC_DECIMAL_ROUND_FLOOR) < 0))
            neighbour(hi.get(), true);
        return {std::move(lo), std::move(hi)};
    }

    Interval power(const lmmc_decimal_t *base, const lmmc_decimal_t *exponent) {
        const auto digits = std::max({lmmc_decimal_digits(base), lmmc_decimal_digits(exponent),
                                      static_cast<std::size_t>(precision())});
        execution_.step(product(digits, product(1 + digits / 19, 1 + digits / 19)));
        auto value = make();
        auto context = context_;
        context.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_pow_q(value.get(), base, exponent, &context, &status);
        decimal_checked(ok, status);
        if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW) ||
            lmmc_decimal_kind(value.get()) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_RANGE, status};
        execution_.coefficient(value.get());
        // Decimal guarantees exact finite integer powers when INEXACT is
        // absent. Nonintegral powers always set it, even for exact values.
        if (!(status & LMMC_DECIMAL_INEXACT)) return point(value.get());
        // The nearest error is <.51 ULP, not correct rounding. The exact
        // value can be in the next decade above the returned value; use that
        // decade's ULP as the outward radius, also respecting etiny.
        const auto adjusted = lmmc_decimal_exponent(value.get()) +
            static_cast<std::int64_t>(lmmc_decimal_digits(value.get())) - 1;
        const auto quantum = std::max(adjusted - precision() + 2,
                                      context_.emin - precision() + 1);
        auto radius = small(1, quantum);
        auto result = widen(point(value.get()), radius.get());
        if (lmmc_decimal_sign(result.lo.get())) result.lo = small(0);
        return result;
    }

    Decimal modular_power(const lmmc_decimal_t *base, const lmmc_decimal_t *exponent,
                          const lmmc_decimal_t *modulus) {
        execution_.step(product(static_cast<std::size_t>(precision()),
                               product(1 + lmmc_decimal_digits(modulus), 64)));
        auto result = make();
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_powmod_q(result.get(), base, exponent, modulus, &context_, &status);
        checked(ok, status);
        execution_.coefficient(result.get());
        return result;
    }

    Decimal reduced(const lmmc_decimal_t *value) {
        execution_.step(lmmc_decimal_digits(value));
        auto result = make();
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_reduce_q(result.get(), value, &context_, &status);
        checked(ok, status);
        execution_.coefficient(result.get());
        return result;
    }

    Decimal rounded(const lmmc_decimal_t *value, std::int64_t precision) {
        execution_.step(lmmc_decimal_digits(value));
        auto result = make();
        auto context = context_;
        context.precision = precision;
        context.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_finalize_q(result.get(), value, &context, &status);
        decimal_checked(ok, status);
        if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW)) return {};
        execution_.coefficient(result.get());
        return result;
    }

    // Both endpoints must select the same caller-policy value and conditions.
    lmmc_numeric_result_t publish(const Interval &a, const lmmc_decimal_context_t &target) {
        const bool exact = compare(a.lo.get(), a.hi.get()) == 0;
        auto lo = make();
        std::uint32_t ls = 0;
        const int lok = lmmc_decimal_finalize_q(lo.get(), a.lo.get(), &target, &ls);
        decimal_checked(lok, ls);
        if (!exact) {
            auto hi = make();
            std::uint32_t hs = 0;
            const int hok = lmmc_decimal_finalize_q(hi.get(), a.hi.get(), &target, &hs);
            decimal_checked(hok, hs);
            if (compare(lo.get(), hi.get()) != 0 ||
                lmmc_decimal_sign(lo.get()) != lmmc_decimal_sign(hi.get()))
                return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
            ls |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
            hs |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
            if (ls & LMMC_DECIMAL_SUBNORMAL) ls |= LMMC_DECIMAL_UNDERFLOW;
            if (hs & LMMC_DECIMAL_SUBNORMAL) hs |= LMMC_DECIMAL_UNDERFLOW;
            if (ls != hs) return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
        }
        if (ls & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW) ||
            lmmc_decimal_kind(lo.get()) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_RANGE, ls};
        execution_.coefficient(lo.get());
        return {LMMC_NUMERIC_OK, ls, lo.release()};
    }

    lmmc_numeric_result_t publish_open(const Interval &a, const lmmc_decimal_context_t &target) {
        // Callers establish strict endpoints (by transcendence or algebraic
        // certificates). Evaluate the one-sided rounding limits rather than
        // the endpoint's tie convention.
        const auto digits = std::max({lmmc_decimal_digits(a.lo.get()), lmmc_decimal_digits(a.hi.get()),
                                     static_cast<std::size_t>(target.precision)});
        if (digits > static_cast<std::uint64_t>(LMMC_DECIMAL_MAX_PRECISION) - 2) resource();
        execution_.digits(digits + 2);
        auto context = context_;
        context.precision = static_cast<std::int64_t>(digits + 2);
        Interval inside{copy(a.lo.get()), copy(a.hi.get())};
        std::uint32_t status = 0;
        execution_.step(digits + 2);
        int ok = lmmc_decimal_next_plus_q(inside.lo.get(), inside.lo.get(), &context, &status);
        checked(ok, status);
        execution_.coefficient(inside.lo.get());
        execution_.step(digits + 2);
        ok = lmmc_decimal_next_minus_q(inside.hi.get(), inside.hi.get(), &context, &status);
        checked(ok, status);
        execution_.coefficient(inside.hi.get());
        // Two extra decimal places put these probes before every target
        // rounding boundary (including half ties and subnormal boundaries).
        if (compare(inside.lo.get(), inside.hi.get()) > 0)
            return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
        auto result = publish(inside, target);
        Decimal owned(result.value);
        if (result.code != LMMC_NUMERIC_OK) return result;
        result.status |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
        if (result.status & LMMC_DECIMAL_SUBNORMAL)
            throw Failure{LMMC_NUMERIC_RANGE, result.status | LMMC_DECIMAL_UNDERFLOW};
        result.value = owned.release();
        return result;
    }

    void term(std::uint64_t n) {
        if (n > std::numeric_limits<std::size_t>::max()) resource();
        execution_.step();
    }

private:
    Interval products(const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                      const lmmc_decimal_t *c, const lmmc_decimal_t *d) {
        return {binary(lmmc_decimal_multiply_q, a, b, LMMC_DECIMAL_ROUND_FLOOR),
                binary(lmmc_decimal_multiply_q, c, d, LMMC_DECIMAL_ROUND_CEILING)};
    }

    int square_order(const lmmc_decimal_t *candidate, const lmmc_decimal_t *argument, int round) {
        const auto square = binary(lmmc_decimal_multiply_q, candidate, candidate, round);
        return compare(square.get(), argument);
    }

    Decimal function_value(Unary op, const lmmc_decimal_t *a, std::uint32_t &status) {
        const auto digits = std::max(lmmc_decimal_digits(a), static_cast<std::size_t>(precision()));
        execution_.step(product(digits, product(1 + digits / 19, 1 + digits / 19)));
        auto result = make();
        const int ok = op(result.get(), a, &context_, &status);
        decimal_checked(ok, status);
        if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
            throw Failure{LMMC_NUMERIC_RANGE, status};
        execution_.coefficient(result.get());
        if (lmmc_decimal_kind(result.get()) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_RANGE};
        return result;
    }

    void neighbour(lmmc_decimal_t *result, bool upper) {
        // Correct HALF_EVEN results lie between their neighbours, including
        // at decade boundaries and in the subnormal range.
        std::uint32_t status = 0;
        const int ok = upper ? lmmc_decimal_next_plus_q(result, result, &context_, &status) :
            lmmc_decimal_next_minus_q(result, result, &context_, &status);
        checked(ok, status);
        execution_.coefficient(result);
    }

    Execution &execution_;
    lmmc_decimal_context_t context_{};
    bool finite_range_;
};

inline std::int64_t ratio_scale(lmmc_numeric_real_view_t input) {
    const auto numerator = lmmc_decimal_exponent(input.numerator) +
        static_cast<std::int64_t>(lmmc_decimal_digits(input.numerator)) - 1;
    const auto denominator = input.denominator ? lmmc_decimal_exponent(input.denominator) +
        static_cast<std::int64_t>(lmmc_decimal_digits(input.denominator)) - 1 : 0;
    return numerator - denominator;
}

inline Interval log_magnitude_ratio(Work &work, lmmc_numeric_real_view_t input) {
    Decimal magnitude;
    const auto *numerator = input.numerator;
    if (lmmc_decimal_sign(numerator)) {
        magnitude = work.negate(numerator);
        numerator = magnitude.get();
    }
    auto result = work.monotone(lmmc_decimal_ln_q, work.point(numerator));
    return input.denominator ? work.subtract(result,
        work.monotone(lmmc_decimal_ln_q, work.point(input.denominator))) : std::move(result);
}

inline std::int64_t increased(std::int64_t precision) {
    if (precision > LMMC_DECIMAL_MAX_PRECISION / 2) resource();
    return precision * 2;
}

// The alternating atan series has a first-omitted-term bound. For atanh,
// the positive tail is bounded by that term divided by 1-x^2.
inline Interval inverse_series(Work &work, const Interval &x, bool hyperbolic = false) {
    auto square = work.multiply(x, x);
    auto tail = hyperbolic ? work.subtract(work.integer(1), square) : Interval{};
    auto power = Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    auto sum = work.integer(0);
    const auto scale = lmmc_decimal_exponent(x.hi.get()) +
        static_cast<std::int64_t>(lmmc_decimal_digits(x.hi.get())) - 1;
    if (scale < LMMC_DECIMAL_MIN_ETINY + work.precision()) resource();
    auto epsilon = work.small(1, scale - work.precision());
    for (std::uint64_t n = 0;; ++n) {
        work.term(n + 1);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 3) / 2) resource();
        auto denominator = work.integer(2 * n + 1);
        auto term = work.divide(power, denominator);
        sum = !hyperbolic && n % 2 ? work.subtract(sum, term) : work.add(sum, term);
        power = work.multiply(power, square);
        auto next_denominator = work.integer(2 * n + 3);
        auto next = work.divide(power, next_denominator);
        if (hyperbolic) next = work.divide(next, tail);
        if (work.compare(next.hi.get(), epsilon.get()) <= 0) {
            if (hyperbolic || n % 2)
                sum.hi = work.binary(lmmc_decimal_add_q, sum.hi.get(), next.hi.get(), LMMC_DECIMAL_ROUND_CEILING);
            else sum.lo = work.binary(lmmc_decimal_subtract_q, sum.lo.get(), next.hi.get(), LMMC_DECIMAL_ROUND_FLOOR);
            return sum;
        }
    }
}

inline Interval arctangent(Work &work, std::uint64_t q) {
    return inverse_series(work, work.divide(work.integer(1), work.integer(q)));
}

inline Interval pi_interval(Work &work) {
    // Machin's identity: pi = 16 atan(1/5) - 4 atan(1/239).
    auto a = arctangent(work, 5), b = arctangent(work, 239);
    auto sixteen = work.integer(16), four = work.integer(4);
    auto first = work.multiply(a, sixteen), second = work.multiply(b, four);
    return work.subtract(first, second);
}

struct Refine {};
struct FinalUnderflow { bool negative = false; };

struct exponent_parts {
    Decimal remainder;
    Decimal divisor;
    bool odd = false;
    bool half = false;
    unsigned fraction = 0;
    std::uint64_t numerator = 0;
    std::uint64_t denominator = 0;
};

exponent_parts power_exponent(lmmc_numeric_real_view_t input, Execution &execution, bool roots = true);
Interval trig_interval(Work &work, const Interval &x, bool cosine);
Interval angle_interval(Work &work, const Interval &x, const Interval &y,
                        bool negative_x, bool negative_y);

Interval error_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input);
Interval gamma_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input);
Interval reflected_gamma(Work &work, lmmc_numeric_real_view_t input, const exponent_parts &phase, bool psi);
// Positive-real Stirling remainder for inputs at least work.precision()+8.
Interval gamma_stirling_correction(Work &work, const Interval &input);
Interval beta_function(Work &work, lmmc_numeric_real_view_t left, lmmc_numeric_real_view_t right);
Interval lambert_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input);
Interval sine_integral(Work &work, lmmc_numeric_real_view_t input);
Interval zeta_function(Work &work, lmmc_numeric_real_view_t input);
Interval elliptic_integral(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input);
Interval exponential_integral(Work &work, lmmc_numeric_function_t function,
                              lmmc_numeric_real_view_t input);
complex_enclosure special_complex(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary);
lmmc_numeric_result_t special_real(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t input, const lmmc_numeric_context_t *context);

} // namespace lmmc::numeric::certified
