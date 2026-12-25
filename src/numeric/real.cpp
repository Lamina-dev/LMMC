#include "complex_exact.hpp"
#include "certified_real.hpp"
#include "decimal_arithmetic.hpp"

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
#include <optional>

namespace lmmc::numeric {
namespace {
using namespace certified;


Interval taylor(Work &work, const Interval &x, bool cosine, bool integrate_sinc = false) {
    auto bound = work.absolute_bound(x);
    auto square = work.multiply(x, x);
    if (lmmc_decimal_sign(square.lo.get())) square.lo = work.small(0);
    auto term = cosine ? work.integer(1) : Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    auto sum = Interval{work.copy(term.lo.get()), work.copy(term.hi.get())};
    const auto scale = cosine || lmmc_decimal_is_zero(bound.get()) ? 0 :
        lmmc_decimal_exponent(bound.get()) + static_cast<std::int64_t>(lmmc_decimal_digits(bound.get())) - 1;
    if (scale < LMMC_DECIMAL_MIN_ETINY + work.precision()) resource();
    auto epsilon = work.small(1, scale - work.precision());
    for (std::uint64_t n = 1;; ++n) {
        work.term(n);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 1) / 2) resource();
        auto a = work.integer(2 * n - (cosine ? 1 : 0));
        auto b = work.integer(2 * n + (cosine ? 0 : 1));
        auto next = work.multiply(term, square);
        next = work.divide(next, a);
        next = work.divide(next, b);
        auto integrated = integrate_sinc ? work.divide(next, b) : Interval{};
        const auto &contribution = integrate_sinc ? integrated : next;
        auto radius = work.absolute_bound(contribution);
        // Taylor's theorem on the real axis bounds the remainder by the next
        // nonzero term. Integrating sin(t)/t divides that bound by 2n+1.
        if (work.compare(radius.get(), epsilon.get()) <= 0) return work.widen(sum, radius.get());
        sum = n % 2 ? work.subtract(sum, contribution) : work.add(sum, contribution);
        term = std::move(next);
    }
}

lmmc_numeric_result_t trigonometric(Work &work, const Interval &x, bool cosine,
                                    const lmmc_decimal_context_t &target) {
    auto four = work.small(4);
    auto bound = work.absolute_bound(x);
    if (work.compare(bound.get(), four.get()) <= 0)
        return work.publish(taylor(work, x, cosine), target);
    auto pi = pi_interval(work), two = work.integer(2);
    auto period = work.multiply(pi, two);
    auto quotient = work.divide(x, period);
    auto lo = work.integral(quotient.lo.get()), hi = work.integral(quotient.hi.get());
    if (work.compare(lo.get(), hi.get()) != 0) return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
    auto turns = work.point(lo.get());
    auto offset = work.multiply(turns, period);
    auto reduced = work.subtract(x, offset);
    bound = work.absolute_bound(reduced);
    if (work.compare(bound.get(), four.get()) > 0) return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
    return work.publish(taylor(work, reduced, cosine), target);
}


Decimal scaled(Work &work, const lmmc_decimal_t *value, std::int64_t shift,
               int round = LMMC_DECIMAL_ROUND_HALF_EVEN) {
    auto count = work.small(static_cast<std::uint64_t>(shift < 0 ? -shift : shift));
    if (shift < 0) count = work.negate(count.get());
    return work.binary(lmmc_decimal_scaleb_q, value, count.get(), round);
}

Interval logarithm_ratio(Work &work, Unary operation, const lmmc_decimal_t *numerator,
                         const lmmc_decimal_t *denominator) {
    const auto ns = ratio_scale({numerator, nullptr}), ds = ratio_scale({denominator, nullptr});
    Interval n{scaled(work, numerator, -ns, LMMC_DECIMAL_ROUND_FLOOR),
               scaled(work, numerator, -ns, LMMC_DECIMAL_ROUND_CEILING)};
    Interval d{scaled(work, denominator, -ds, LMMC_DECIMAL_ROUND_FLOOR),
               scaled(work, denominator, -ds, LMMC_DECIMAL_ROUND_CEILING)};
    auto value = work.monotone(operation, work.divide(n, d));
    const auto shift = ns - ds;
    auto offset = work.integer(static_cast<std::uint64_t>(shift < 0 ? -shift : shift));
    if (shift < 0) offset = work.negative(offset);
    if (operation == lmmc_decimal_ln_q)
        offset = work.multiply(offset, work.monotone(operation, work.integer(10)));
    return work.add(value, offset);
}

bool native_integer(const lmmc_decimal_t *value, std::uint64_t &result) {
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_get_u64_q(&result, value, &status);
    if (status & LMMC_DECIMAL_MALLOC_ERROR)
        throw Failure{LMMC_NUMERIC_ALLOCATION_FAILURE, status};
    return ok != 0;
}

} // namespace

certified::exponent_parts certified::power_exponent(
    lmmc_numeric_real_view_t input, Execution &execution, bool roots) {
    const auto nd = lmmc_decimal_digits(input.numerator);
    const auto dd = input.denominator ? lmmc_decimal_digits(input.denominator) : 1;
    const auto digits = product(std::max(nd, dd), 2);
    if (digits > static_cast<std::uint64_t>(LMMC_DECIMAL_MAX_PRECISION) - 4) resource();
    Work work(static_cast<std::int64_t>(digits + 4), execution);
    auto n = scaled(work, input.numerator, -lmmc_decimal_exponent(input.numerator));
    if (lmmc_decimal_sign(n.get())) n = work.negate(n.get());
    auto d = input.denominator ?
        scaled(work, input.denominator, -lmmc_decimal_exponent(input.denominator)) : work.small(1);
    const auto strip_zeros = [&](Decimal &value) {
        execution.step(lmmc_decimal_digits(value.get()));
        std::size_t zeros = 0;
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_trailing_zeros_q(&zeros, value.get(), &status);
        checked(ok, status);
        if (zeros) {
            auto scale = work.small(1, static_cast<std::int64_t>(zeros));
            value = work.binary(lmmc_decimal_divint_q, value.get(), scale.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
        }
        return static_cast<std::int64_t>(zeros);
    };
    const auto ns = strip_zeros(n), ds = strip_zeros(d);
    const auto shift = lmmc_decimal_exponent(input.numerator) -
        (input.denominator ? lmmc_decimal_exponent(input.denominator) : 0) + ns - ds;
    exponent_parts result;
    // The native ratio is only an optional exact-root certificate. Phase
    // classification below never depends on fitting this representation.
    if (roots && shift >= -19 && shift <= 19) {
        auto p = shift > 0 ? scaled(work, n.get(), shift) : work.copy(n.get());
        auto q = shift < 0 ? scaled(work, d.get(), -shift) : work.copy(d.get());
        bool native = native_integer(p.get(), result.numerator) && native_integer(q.get(), result.denominator);
        if (!native) {
            auto x = positive_gcd(n.get(), d.get(), execution);
            n = work.binary(lmmc_decimal_divint_q, n.get(), x.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
            d = work.binary(lmmc_decimal_divint_q, d.get(), x.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
            p = shift > 0 ? scaled(work, n.get(), shift) : work.copy(n.get());
            q = shift < 0 ? scaled(work, d.get(), -shift) : work.copy(d.get());
            native = native_integer(p.get(), result.numerator) && native_integer(q.get(), result.denominator);
        }
        if (native) {
            const auto common = lmmc_decimal_gcd_u64(result.numerator, result.denominator);
            result.numerator /= common;
            result.denominator /= common;
        } else result.denominator = 0;
    }
    // A very small ratio is already reduced near zero. Keep its compact
    // scale instead of constructing an enormous integral denominator.
    if (static_cast<std::int64_t>(lmmc_decimal_digits(n.get())) + shift <
        static_cast<std::int64_t>(lmmc_decimal_digits(d.get())) - 1) {
        result.remainder = work.copy(input.numerator);
        result.divisor = input.denominator ? work.copy(input.denominator) : work.small(1);
        return result;
    }
    auto two = work.small(2);
    if (shift < 0) d = scaled(work, d.get(), -shift);
    auto modulus = work.binary(lmmc_decimal_multiply_q, d.get(), two.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    if (shift > 0) {
        // n*10^shift modulo 2d: logarithmic in the compact exponent, not
        // linear in its expanded digit count. Modulus coefficients stay small.
        auto ten = work.small(10), count = work.small(static_cast<std::uint64_t>(shift));
        auto factor = work.modular_power(ten.get(), count.get(), modulus.get());
        auto one = work.small(1);
        n = work.modular_power(n.get(), one.get(), modulus.get());
        n = work.binary(lmmc_decimal_multiply_q, n.get(), factor.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    }
    n = work.binary(lmmc_decimal_remainder_q, n.get(), modulus.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    auto twice = work.binary(lmmc_decimal_multiply_q, n.get(), two.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    auto three = work.small(3);
    auto threshold = work.binary(lmmc_decimal_multiply_q, d.get(), three.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    if (work.compare(twice.get(), threshold.get()) > 0) {
        n = work.binary(lmmc_decimal_subtract_q, n.get(), modulus.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    } else if (work.compare(twice.get(), d.get()) > 0) {
        n = work.binary(lmmc_decimal_subtract_q, n.get(), d.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
        result.odd = true;
    }
    if (lmmc_decimal_sign(input.numerator)) n = work.negate(n.get());
    auto magnitude = lmmc_decimal_sign(n.get()) ? work.negate(n.get()) : work.copy(n.get());
    twice = work.binary(lmmc_decimal_multiply_q, magnitude.get(), two.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    result.half = work.compare(twice.get(), d.get()) == 0;
    result.remainder = std::move(n);
    result.divisor = std::move(d);
    if (!roots) return result;
    for (unsigned divisor : {3u, 4u, 6u}) {
        auto factor = work.small(divisor);
        auto multiple = work.binary(lmmc_decimal_multiply_q, magnitude.get(), factor.get(),
                                    LMMC_DECIMAL_ROUND_HALF_EVEN);
        if (work.compare(multiple.get(), result.divisor.get()) == 0) result.fraction = divisor;
    }
    return result;
}

namespace {

Interval integer_power(Work &work, Interval base, std::uint64_t exponent) {
    auto result = work.integer(1);
    while (exponent) {
        work.term(exponent);
        if (exponent & 1) result = work.multiply(result, base);
        exponent >>= 1;
        if (exponent) base = work.multiply(base, base);
    }
    return result;
}

std::int64_t adjusted(const lmmc_decimal_t *value) {
    return lmmc_decimal_exponent(value) + static_cast<std::int64_t>(lmmc_decimal_digits(value)) - 1;
}

Interval scale_interval(Work &work, const Interval &value, std::int64_t shift) {
    return {scaled(work, value.lo.get(), shift, LMMC_DECIMAL_ROUND_FLOOR),
            scaled(work, value.hi.get(), shift, LMMC_DECIMAL_ROUND_CEILING)};
}

bool small_inverse(Work &work, const Interval &x) {
    // x^2 < 10^-precision, without forming a possibly underflowing square.
    return adjusted(x.hi.get()) <= -work.precision() / 2 - 2;
}

Interval small_inverse_bound(Work &work, const Interval &x, bool above) {
    auto one = work.integer(1);
    auto epsilon = work.small(1, -work.precision());
    auto delta = work.point(epsilon.get());
    auto bound = work.multiply(x, above ? work.add(one, delta) : work.subtract(one, delta));
    // For 0<x<1/2: x-x^3 < atan(x) < x < asin(x),atanh(x) < x+x^3.
    return above ? Interval{work.copy(x.lo.get()), std::move(bound.hi)} :
                   Interval{std::move(bound.lo), work.copy(x.hi.get())};
}

Interval atan_positive(Work &work, const Interval &x) {
    if (small_inverse(work, x)) return small_inverse_bound(work, x, false);
    // The caller supplies 0<x<=1. A half-angle reduction gives t<=sqrt(2)-1.
    auto root = work.monotone(lmmc_decimal_sqrt_q,
                             work.add(work.integer(1), work.multiply(x, x)));
    auto t = work.divide(x, work.add(work.integer(1), root));
    return work.multiply(work.integer(2), inverse_series(work, t));
}

Interval asin_positive(Work &work, const Interval &x) {
    if (small_inverse(work, x)) return small_inverse_bound(work, x, true);
    auto one = work.integer(1);
    auto root = work.monotone(lmmc_decimal_sqrt_q,
        work.multiply(work.subtract(one, x), work.add(one, x)));
    return atan_positive(work, work.divide(x, root));
}

Interval endpoint_ratio(Work &work, lmmc_numeric_real_view_t magnitude, bool outside) {
    // Subtract before rounding either operand, retaining rational neighbours
    // of one. Common scaling keeps the subsequent sum finite.
    auto one = work.small(1);
    const auto *d = magnitude.denominator ? magnitude.denominator : one.get();
    const auto scale = adjusted(d);
    auto ni = work.point(magnitude.numerator), di = work.point(d);
    auto gap = outside ? work.subtract(ni, di) : work.subtract(di, ni);
    gap = scale_interval(work, gap, -scale);
    ni = scale_interval(work, ni, -scale);
    di = scale_interval(work, di, -scale);
    return work.divide(gap, work.add(di, ni));
}

Interval inverse_interval(Work &work, lmmc_numeric_function_t function,
                          lmmc_numeric_real_view_t magnitude, bool negative, int order) {
    const bool zero = lmmc_decimal_is_zero(magnitude.numerator) != 0;
    if (zero && function != LMMC_NUMERIC_ACOS) {
        auto value = work.integer(0);
        return negative ? work.negative(value) : std::move(value);
    }
    auto two = work.integer(2);
    if (function == LMMC_NUMERIC_ATAN) {
        Interval angle;
        if (order > 0) {
            auto one = work.small(1);
            auto reciprocal = work.ratio(magnitude.denominator ? magnitude.denominator : one.get(),
                                         magnitude.numerator);
            angle = work.subtract(work.divide(pi_interval(work), two), atan_positive(work, reciprocal));
        } else angle = atan_positive(work, work.ratio(magnitude.numerator, magnitude.denominator));
        return negative ? work.negative(angle) : std::move(angle);
    }
    if (order == 0) {
        if (function == LMMC_NUMERIC_ACOS)
            return negative ? pi_interval(work) : work.integer(0);
        auto angle = work.divide(pi_interval(work), two);
        return negative ? work.negative(angle) : std::move(angle);
    }
    if (zero) return work.divide(pi_interval(work), two);
    auto x = work.ratio(magnitude.numerator, magnitude.denominator);
    auto half = work.small(5, -1);
    if (work.compare(x.hi.get(), half.get()) <= 0) {
        auto angle = asin_positive(work, x);
        if (negative) angle = work.negative(angle);
        return function == LMMC_NUMERIC_ASIN ? std::move(angle) :
            work.subtract(work.divide(pi_interval(work), two), angle);
    }
    auto root = work.monotone(lmmc_decimal_sqrt_q, endpoint_ratio(work, magnitude, false));
    auto angle = work.multiply(two, atan_positive(work, root));
    if (function == LMMC_NUMERIC_ACOS)
        return negative ? work.subtract(pi_interval(work), angle) : std::move(angle);
    angle = work.subtract(work.divide(pi_interval(work), two), angle);
    return negative ? work.negative(angle) : std::move(angle);
}

Interval acosh_positive(Work &work, lmmc_numeric_real_view_t magnitude) {
    auto x = work.ratio(magnitude.numerator, magnitude.denominator);
    auto two = work.integer(2);
    if (work.compare(x.lo.get(), two.lo.get()) < 0) {
        // acosh(x)=2 atanh(sqrt((x-1)/(x+1))) avoids log(1+tiny).
        auto t = work.monotone(lmmc_decimal_sqrt_q, endpoint_ratio(work, magnitude, true));
        auto angle = small_inverse(work, t) ? small_inverse_bound(work, t, true) :
                                             inverse_series(work, t, true);
        return work.multiply(two, angle);
    }
    auto one = work.integer(1);
    auto reciprocal = work.divide(one, x);
    Interval root;
    if (small_inverse(work, reciprocal)) {
        auto epsilon = work.small(1, -work.precision());
        root = {work.binary(lmmc_decimal_subtract_q, one.lo.get(), epsilon.get(), LMMC_DECIMAL_ROUND_FLOOR),
                work.small(1)};
    } else {
        root = work.monotone(lmmc_decimal_sqrt_q,
                            work.subtract(one, work.multiply(reciprocal, reciprocal)));
    }
    return work.add(work.monotone(lmmc_decimal_ln_q, x),
                    work.monotone(lmmc_decimal_ln_q, work.add(one, root)));
}

bool infinite_atan(const lmmc_numeric_function_t &function, lmmc_numeric_real_view_t input) {
    return enum_value(function) == LMMC_NUMERIC_ATAN && input.numerator &&
        lmmc_decimal_kind(input.numerator) == LMMC_DECIMAL_INFINITY;
}

Interval signed_integer(Work &work, std::int64_t value) {
    auto result = work.integer(static_cast<std::uint64_t>(value < 0 ? -value : value));
    return value < 0 ? work.negative(result) : std::move(result);
}

// Keep the decimal scale as a small integer interval, not as a Decimal
// exponent. Certificate products can have scales larger than emax or int64
// even when their equality and the requested result are both small.
struct scaled_interval {
    Interval coefficient;
    Interval scale;
};

scaled_interval split_scale(Work &work, const lmmc_decimal_t *value) {
    const auto exponent = adjusted(value);
    return {scale_interval(work, work.point(value), -exponent), signed_integer(work, exponent)};
}

scaled_interval multiply_scaled(Work &work, const scaled_interval &a, const scaled_interval &b) {
    auto coefficient = work.multiply(a.coefficient, b.coefficient);
    auto scale = work.add(a.scale, b.scale);
    const auto exponent = adjusted(coefficient.hi.get());
    if (exponent) {
        coefficient = scale_interval(work, coefficient, -exponent);
        scale = work.add(scale, signed_integer(work, exponent));
    }
    return {std::move(coefficient), std::move(scale)};
}

scaled_interval power_scaled(Work &work, const lmmc_decimal_t *value, std::uint64_t exponent) {
    auto base = split_scale(work, value);
    scaled_interval result{work.integer(1), work.integer(0)};
    while (exponent) {
        work.term(exponent);
        if (exponent & 1) result = multiply_scaled(work, result, base);
        exponent >>= 1;
        if (exponent) base = multiply_scaled(work, base, base);
    }
    return result;
}

bool exact_power(Work &work, const lmmc_decimal_t *candidate,
                 lmmc_numeric_real_view_t base, const exponent_parts &exponent, bool reciprocal,
                 const lmmc_decimal_t *factor = nullptr) {
    if (!exponent.denominator || lmmc_decimal_is_zero(candidate)) return false;
    const auto bounded = [&](const lmmc_decimal_t *value, std::uint64_t power) {
        if (power > 4 * static_cast<std::uint64_t>(work.precision())) {
            // A nonunit coefficient raised this far cannot fit exactly;
            // compact powers of ten still can, regardless of their scale.
            auto unit = work.small(1, adjusted(value));
            return work.compare(value, unit.get()) == 0;
        }
        return true;
    };
    if (!bounded(candidate, exponent.denominator) || !bounded(base.numerator, exponent.numerator) ||
        (base.denominator && !bounded(base.denominator, exponent.numerator)) ||
        (factor && !bounded(factor, exponent.denominator))) return false;
    auto left = power_scaled(work, candidate, exponent.denominator);
    auto n = power_scaled(work, base.numerator, exponent.numerator);
    auto d = base.denominator ? power_scaled(work, base.denominator, exponent.numerator) :
                               scaled_interval{work.integer(1), work.integer(0)};
    if (reciprocal) std::swap(n, d);
    left = multiply_scaled(work, left, d);
    if (factor) {
        // c = base^(p/q)*sqrt(f): (c^q*d^p)^2 = (n^p)^2*f^q.
        // Squaring only the coefficients avoids overflowing the radial scale.
        left = multiply_scaled(work, left, left);
        n = multiply_scaled(work, n, n);
        auto f = power_scaled(work, factor, exponent.denominator);
        n = multiply_scaled(work, n, f);
    }
    return work.compare(left.coefficient.lo.get(), left.coefficient.hi.get()) == 0 &&
           work.compare(n.coefficient.lo.get(), n.coefficient.hi.get()) == 0 &&
           work.compare(left.scale.lo.get(), left.scale.hi.get()) == 0 &&
           work.compare(n.scale.lo.get(), n.scale.hi.get()) == 0 &&
           work.compare(left.scale.lo.get(), n.scale.lo.get()) == 0 &&
           work.compare(left.coefficient.lo.get(), n.coefficient.lo.get()) == 0;
}

Decimal midpoint(Work &work, const Interval &value) {
    const auto exponent = adjusted(value.hi.get());
    auto coefficient = scale_interval(work, value, -exponent);
    auto sum = work.binary(lmmc_decimal_add_q, coefficient.lo.get(), coefficient.hi.get(),
                           LMMC_DECIMAL_ROUND_HALF_EVEN);
    auto two = work.small(2);
    auto middle = work.binary(lmmc_decimal_divide_q, sum.get(), two.get(), LMMC_DECIMAL_ROUND_HALF_EVEN);
    return scaled(work, middle.get(), exponent);
}

Decimal certified_power(Work &work, const Interval &value, lmmc_numeric_real_view_t base,
                        const exponent_parts &phase, bool reciprocal,
                        const lmmc_decimal_t *factor = nullptr) {
    auto candidate = midpoint(work, value);
    if (exact_power(work, candidate.get(), base, phase, reciprocal, factor))
        return work.reduced(candidate.get());
    // A large compact base scale amplifies a rational exponent's interval
    // error. Its midpoint need not equal an exact root at any precision.
    // A coarser candidate is only accepted after the same exact certificate.
    auto coarse = work.rounded(candidate.get(), std::max<std::int64_t>(1, work.precision() / 2));
    if (coarse && work.compare(candidate.get(), coarse.get()) != 0 &&
        exact_power(work, coarse.get(), base, phase, reciprocal, factor))
        return work.reduced(coarse.get());
    return {};
}

Interval power_magnitude(Work &work, lmmc_numeric_real_view_t base,
                         lmmc_numeric_real_view_t exponent, const exponent_parts &phase) {
    auto a = work.ratio(base.numerator, base.denominator);
    auto one = work.small(1);
    if (work.compare(a.lo.get(), one.get()) == 0 && work.compare(a.hi.get(), one.get()) == 0)
        return work.integer(1);
    auto b = work.ratio(exponent.numerator, exponent.denominator);
    // Rational half powers use correctly rounded sqrt rather than pow's
    // deliberately inexact noninteger path, preserving exact roots and ties.
    Interval result;
    if (phase.denominator == 2) {
        auto root = work.monotone(lmmc_decimal_sqrt_q, a);
        result = integer_power(work, std::move(root), phase.numerator);
        if (lmmc_decimal_sign(exponent.numerator)) result = work.divide(work.integer(1), result);
    } else {
        // exp(b*ln(a)) is monotone in b on either side of a=1 and in a on
        // either side of b=0, so extrema on this rectangle are at corners.
        result = work.power(a.lo.get(), b.lo.get());
        const bool same_a = work.compare(a.lo.get(), a.hi.get()) == 0;
        const bool same_b = work.compare(b.lo.get(), b.hi.get()) == 0;
        const lmmc_decimal_t *av[2] = {a.lo.get(), a.hi.get()};
        const lmmc_decimal_t *bv[2] = {b.lo.get(), b.hi.get()};
        for (unsigned i = 0; i != (same_a ? 1u : 2u); ++i) {
            for (unsigned j = 0; j != (same_b ? 1u : 2u); ++j) {
                if (!i && !j) continue;
                auto corner = work.power(av[i], bv[j]);
                if (work.compare(corner.lo.get(), result.lo.get()) < 0) result.lo = std::move(corner.lo);
                if (work.compare(corner.hi.get(), result.hi.get()) > 0) result.hi = std::move(corner.hi);
            }
        }
    }
    if (work.compare(result.lo.get(), result.hi.get()) != 0 && phase.denominator) {
        auto candidate = certified_power(work, result, base, phase, lmmc_decimal_sign(exponent.numerator) != 0);
        if (candidate) return work.point(candidate.get());
    }
    return result;
}

lmmc_numeric_complex_result_t publish_pair(Work &work, const Interval &real, const Interval &imaginary,
                                           const lmmc_decimal_context_t &target,
                                           bool real_open = false, bool imaginary_open = false) {
    const auto re = real_open ? work.publish_open(real, target) : work.publish(real, target);
    Decimal owned_real(re.value);
    if (re.code != LMMC_NUMERIC_OK) return {re.code, 0, nullptr, nullptr};
    const auto im = imaginary_open ? work.publish_open(imaginary, target) : work.publish(imaginary, target);
    Decimal owned_imaginary(im.value);
    if (im.code != LMMC_NUMERIC_OK) return {im.code, 0, nullptr, nullptr};
    return {LMMC_NUMERIC_OK, re.status | im.status, owned_real.release(), owned_imaginary.release()};
}


Interval zero_with_sign(Work &work, bool negative) {
    auto result = work.integer(0);
    return negative ? work.negative(result) : std::move(result);
}

Interval bounded_scale(Work &work, const Interval &value, std::int64_t shift) {
    if (lmmc_decimal_is_zero(value.hi.get())) return work.integer(0);
    // A remote component contributes a strict positive tail, not zero.
    if (adjusted(value.hi.get()) + shift < -work.precision() - 4)
        return {work.small(0), work.small(1, -work.precision() - 4)};
    return scale_interval(work, value, shift);
}

Interval hypot_interval(Work &work, const Interval &x, const Interval &y) {
    if (lmmc_decimal_is_zero(x.hi.get())) return {work.copy(y.lo.get()), work.copy(y.hi.get())};
    if (lmmc_decimal_is_zero(y.hi.get())) return {work.copy(x.lo.get()), work.copy(x.hi.get())};
    const auto scale = std::max(adjusted(x.hi.get()), adjusted(y.hi.get()));
    auto a = bounded_scale(work, x, -scale), b = bounded_scale(work, y, -scale);
    auto root = work.monotone(lmmc_decimal_sqrt_q,
                              work.add(work.multiply(a, a), work.multiply(b, b)));
    return scale_interval(work, root, scale);
}

void certify_component(Work &work, Interval &value, lmmc_numeric_function_t function,
                       lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y,
                       bool imaginary, Execution &execution, std::int64_t scale = 0) {
    const auto exact = [&](const lmmc_decimal_t *candidate) {
        return exact_complex_component(function, x, y, candidate, imaginary, execution, scale);
    };
    Decimal candidate;
    if (work.compare(value.lo.get(), value.hi.get()) == 0 || exact(value.lo.get())) {
        candidate = work.reduced(value.lo.get());
    } else if (exact(value.hi.get())) {
        candidate = work.reduced(value.hi.get());
    } else {
        candidate = midpoint(work, value);
        if (!exact(candidate.get())) {
            auto target = work.rounded(candidate.get(), execution.context().decimal.precision);
            if (target && exact(target.get())) candidate = std::move(target);
            else {
                candidate = work.rounded(candidate.get(), std::max<std::int64_t>(1, work.precision() / 2));
                if (!candidate || !exact(candidate.get())) return;
            }
        }
        candidate = work.reduced(candidate.get());
    }
    value = work.point(candidate.get());
}

Interval atan_interval(Work &work, const Interval &x) {
    auto one = work.small(1);
    auto lower = inverse_interval(work, LMMC_NUMERIC_ATAN, {x.lo.get(), nullptr}, false,
                                  work.compare(x.lo.get(), one.get()));
    if (work.compare(x.lo.get(), x.hi.get()) == 0) return lower;
    auto upper = inverse_interval(work, LMMC_NUMERIC_ATAN, {x.hi.get(), nullptr}, false,
                                  work.compare(x.hi.get(), one.get()));
    return {std::move(lower.lo), std::move(upper.hi)};
}

} // namespace

certified::Interval certified::angle_interval(Work &work, const Interval &x, const Interval &y,
                                              bool negative_x, bool negative_y) {
    Interval result;
    if (lmmc_decimal_is_zero(y.hi.get())) {
        result = negative_x ? pi_interval(work) : work.integer(0);
    } else if (lmmc_decimal_is_zero(x.hi.get())) {
        result = work.divide(pi_interval(work), work.integer(2));
    } else {
        // Divide the smaller magnitude by the larger to retain tiny angles.
        if (work.compare(y.hi.get(), x.lo.get()) <= 0) {
            result = atan_interval(work, work.divide(y, x));
        } else {
            result = work.subtract(work.divide(pi_interval(work), work.integer(2)),
                                   atan_interval(work, work.divide(x, y)));
        }
        if (negative_x) result = work.subtract(pi_interval(work), result);
    }
    return negative_y ? work.negative(result) : std::move(result);
}

namespace {

Interval relative_bound(Work &work, const Interval &value, bool above) {
    auto epsilon = work.point(work.small(1, -work.precision()).get());
    auto bound = work.multiply(value, above ? work.add(work.integer(1), epsilon) :
                                              work.subtract(work.integer(1), epsilon));
    return above ? Interval{work.copy(value.lo.get()), std::move(bound.hi)} :
                   Interval{std::move(bound.lo), work.copy(value.hi.get())};
}

} // namespace

certified::Interval certified::trig_interval(Work &work, const Interval &x, bool cosine) {
    if (lmmc_decimal_is_zero(x.lo.get()) && lmmc_decimal_is_zero(x.hi.get()))
        return cosine ? work.integer(1) : work.point(x.lo.get());
    auto four = work.small(4);
    auto bound = work.absolute_bound(x);
    if (adjusted(bound.get()) < -work.precision() - 2) {
        if (cosine) return relative_bound(work, work.integer(1), false);
        const bool negative = lmmc_decimal_sign(x.hi.get()) != 0;
        auto magnitude = negative ? work.negative(x) : Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
        auto result = relative_bound(work, magnitude, false);
        return negative ? work.negative(result) : std::move(result);
    }
    if (work.compare(bound.get(), four.get()) <= 0) return taylor(work, x, cosine);
    auto period = work.multiply(pi_interval(work), work.integer(2));
    auto quotient = work.divide(x, period);
    auto lo = work.integral(quotient.lo.get()), hi = work.integral(quotient.hi.get());
    if (work.compare(lo.get(), hi.get()) != 0) throw Refine{};
    auto reduced = work.subtract(x, work.multiply(work.point(lo.get()), period));
    bound = work.absolute_bound(reduced);
    if (work.compare(bound.get(), four.get()) > 0) throw Refine{};
    return taylor(work, reduced, cosine);
}

certified::Interval certified::sine_integral(Work &work, lmmc_numeric_real_view_t input) {
    if (lmmc_decimal_is_zero(input.numerator)) return work.point(input.numerator);
    const bool negative = lmmc_decimal_sign(input.numerator);
    const auto scale = ratio_scale(input);
    if (scale <= work.target_etiny() - 2) throw FinalUnderflow{negative};
    auto epsilon = work.small(1, -work.precision());
    auto two = work.integer(2);
    // Integration by parts gives |Si(x) - pi/2| < 2/x for x > 0.
    if (scale >= work.precision() + 2) {
        auto result = work.widen(work.divide(pi_interval(work), two), epsilon.get());
        return negative ? work.negative(result) : std::move(result);
    }
    auto x = work.ratio(input.numerator, input.denominator);
    if (negative) x = work.negative(x);
    if (work.compare(x.hi.get(), epsilon.get()) <= 0) {
        // x - x^3/18 < Si(x) < x, without squaring a tiny input.
        auto result = relative_bound(work, x, false);
        return negative ? work.negative(result) : std::move(result);
    }
    auto cutoff = work.small(static_cast<std::uint64_t>(work.precision()));
    if (work.compare(x.lo.get(), cutoff.get()) < 0) {
        auto result = taylor(work, x, false, true);
        return negative ? work.negative(result) : std::move(result);
    }

    auto cosine = trig_interval(work, x, true), sine = trig_interval(work, x, false);
    auto sum = work.divide(pi_interval(work), two);
    auto term = work.divide(work.integer(1), x);
    // pi/2-Si(x) = integral exp(-xt)(cos x + t sin x)/(1+t^2) dt on [0,infinity).
    // Expanding 1/(1+t^2) bounds the remainder by the next two moments.
    for (std::uint64_t n = 0;; ++n) {
        work.term(n + 1);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 2) / 2) resource();
        auto odd = work.divide(work.multiply(term, work.integer(2 * n + 1)), x);
        auto radius = work.add(term, odd);
        if (work.compare(radius.hi.get(), epsilon.get()) <= 0 ||
            work.compare(odd.hi.get(), term.hi.get()) >= 0) {
            auto result = work.widen(sum, radius.hi.get());
            return negative ? work.negative(result) : std::move(result);
        }
        auto pair = work.add(work.multiply(term, cosine), work.multiply(odd, sine));
        sum = n % 2 ? work.add(sum, pair) : work.subtract(sum, pair);
        term = work.divide(work.multiply(odd, work.integer(2 * n + 2)), x);
    }
}

namespace {

Interval sinh_interval(Work &work, const Interval &x) {
    if (lmmc_decimal_is_zero(x.hi.get())) return work.integer(0);
    auto half = work.small(5, -1);
    if (work.compare(x.hi.get(), half.get()) > 0) {
        auto exponential = work.monotone(lmmc_decimal_exp_q, x);
        return work.divide(work.subtract(exponential, work.divide(work.integer(1), exponential)),
                           work.integer(2));
    }
    if (small_inverse(work, x)) return small_inverse_bound(work, x, true);
    auto square = work.multiply(x, x);
    auto term = Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    auto sum = Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    auto epsilon = work.small(1, adjusted(x.hi.get()) - work.precision());
    for (std::uint64_t n = 1;; ++n) {
        work.term(n);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 1) / 2) resource();
        term = work.divide(work.multiply(term, square),
                           work.multiply(work.integer(2 * n), work.integer(2 * n + 1)));
        // Successive positive terms have ratio <=x^2<1/4.
        auto tail = work.divide(term, work.subtract(work.integer(1), square));
        if (work.compare(tail.hi.get(), epsilon.get()) <= 0)
            return {std::move(sum.lo),
                work.binary(lmmc_decimal_add_q, sum.hi.get(), tail.hi.get(), LMMC_DECIMAL_ROUND_CEILING)};
        sum = work.add(sum, term);
    }
}

std::pair<Interval, Interval> hyperbolic_intervals(Work &work, const Interval &x) {
    auto one = work.small(1);
    if (work.compare(x.lo.get(), one.get()) > 0) {
        auto half = work.monotone(lmmc_decimal_exp_q,
            work.subtract(x, work.monotone(lmmc_decimal_ln_q, work.integer(2))));
        if (adjusted(half.lo.get()) > work.precision() / 2 + 2)
            return {relative_bound(work, half, false), relative_bound(work, half, true)};
        auto tail = work.divide(work.divide(work.integer(1), half), work.integer(4));
        return {work.subtract(half, tail), work.add(half, tail)};
    }
    auto sine = sinh_interval(work, x);
    auto exponential = work.monotone(lmmc_decimal_exp_q, x);
    auto cosine = work.add(work.divide(exponential, work.integer(2)),
        work.divide(work.divide(work.integer(1), exponential), work.integer(2)));
    return {std::move(sine), std::move(cosine)};
}

Interval asinh_interval(Work &work, const Interval &x) {
    if (lmmc_decimal_is_zero(x.hi.get())) return work.integer(0);
    if (small_inverse(work, x)) return small_inverse_bound(work, x, false);
    auto one = work.integer(1);
    if (work.compare(x.hi.get(), one.lo.get()) < 0) {
        auto root = hypot_interval(work, one, x);
        auto t = work.divide(x, work.add(one, root));
        return work.multiply(work.integer(2), inverse_series(work, t, true));
    }
    // asinh(x)=ln(x)+ln(1+hypot(1,1/x)), without x^2 or 2*x.
    return work.add(work.monotone(lmmc_decimal_ln_q, x),
        work.monotone(lmmc_decimal_ln_q,
            work.add(one, hypot_interval(work, one, work.divide(one, x)))));
}

Interval log1p_interval(Work &work, const Interval &x) {
    if (lmmc_decimal_is_zero(x.hi.get())) return work.integer(0);
    if (adjusted(x.hi.get()) < -work.precision() - 2)
        return relative_bound(work, x, false);
    auto one = work.integer(1);
    if (work.compare(x.hi.get(), one.lo.get()) <= 0) {
        auto t = work.divide(x, work.add(work.integer(2), x));
        auto series = small_inverse(work, t) ? small_inverse_bound(work, t, true) :
                                              inverse_series(work, t, true);
        return work.multiply(work.integer(2), series);
    }
    return work.monotone(lmmc_decimal_ln_q, work.add(one, x));
}

Interval gap_from_one(Work &work, lmmc_numeric_real_view_t magnitude, bool outside) {
    auto one = work.small(1);
    auto n = work.point(magnitude.numerator);
    auto d = work.point(magnitude.denominator ? magnitude.denominator : one.get());
    return work.divide(outside ? work.subtract(n, d) : work.subtract(d, n), d);
}

std::optional<complex_enclosure> small_complex_inverse(Work &work, lmmc_numeric_function_t function,
    const Interval &u, const Interval &v, bool negative_x, bool negative_y) {
    if (lmmc_decimal_is_zero(u.hi.get()) || lmmc_decimal_is_zero(v.hi.get())) return {};
    const auto scale = std::max(adjusted(u.hi.get()), adjusted(v.hi.get()));
    if (scale >= -work.precision() - 8) return {};
    auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
    auto aa = work.multiply(a, a), bb = work.multiply(b, b);
    auto qr = work.subtract(aa, work.multiply(work.integer(3), bb));
    auto qi = work.subtract(work.multiply(work.integer(3), aa), bb);
    auto threshold = work.small(1, -work.precision() / 2);
    const auto direction = [&](const Interval &q) {
        if (work.compare(q.lo.get(), threshold.get()) > 0) return 1;
        auto negative_threshold = work.negate(threshold.get());
        if (work.compare(q.hi.get(), negative_threshold.get()) < 0) return -1;
        return 0;
    };
    const int dr = direction(qr), di = direction(qi);
    if (!dr || !di) return {};
    // After factoring x or y, the remaining tail is bounded by
    // sum(n>=2,(2n+1)*|z|^(2n)). It is smaller than the cubic
    // correction under these tests, even for widely separated components.
    const auto component = [&](const Interval &value, int sign, bool negative) {
        const bool above = (sign > 0) == (function == LMMC_NUMERIC_ASIN || function == LMMC_NUMERIC_ACOS);
        auto result = relative_bound(work, value, above);
        return negative ? work.negative(result) : std::move(result);
    };
    auto real = component(u, dr, negative_x);
    auto imaginary = component(v, di, negative_y);
    if (function == LMMC_NUMERIC_ACOS) {
        real = work.subtract(work.divide(pi_interval(work), work.integer(2)), real);
        imaginary = work.negative(imaginary);
    }
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

std::optional<complex_enclosure> small_complex_entire(Work &work, lmmc_numeric_function_t function,
    const Interval &u, const Interval &v, bool negative_x, bool negative_y) {
    const bool xzero = lmmc_decimal_is_zero(u.hi.get()) != 0;
    const bool yzero = lmmc_decimal_is_zero(v.hi.get()) != 0;
    if (xzero && yzero) return {};
    const auto scale = std::max(xzero ? adjusted(v.hi.get()) : adjusted(u.hi.get()),
                               yzero ? adjusted(u.hi.get()) : adjusted(v.hi.get()));
    if (scale >= -work.precision() - 8) return {};
    auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
    auto threshold = work.small(1, -work.precision() / 2);
    if (function == LMMC_NUMERIC_EXP) {
        const auto sx = xzero ? 2 * adjusted(v.hi.get()) : adjusted(u.hi.get());
        const auto sy = yzero ? sx : adjusted(v.hi.get());
        const auto correction_scale = std::max(sx, yzero ? sx : 2 * sy);
        auto linear = bounded_scale(work, u, -correction_scale);
        if (negative_x) linear = work.negative(linear);
        auto yc = yzero ? work.integer(0) : scale_interval(work, v, -sy);
        auto square = bounded_scale(work, work.multiply(yc, yc), 2 * sy - correction_scale);
        auto qr = work.subtract(linear, work.divide(square, work.integer(2)));
        auto qi = work.subtract(linear, work.divide(square, work.integer(6)));
        const auto direction = [&](const Interval &q) {
            if (lmmc_decimal_is_zero(q.lo.get()) && lmmc_decimal_is_zero(q.hi.get())) return -1;
            if (work.compare(q.lo.get(), threshold.get()) > 0) return 1;
            auto limit = work.negate(threshold.get());
            return work.compare(q.hi.get(), limit.get()) < 0 ? -1 : 0;
        };
        // exp(x)cos(y)-1 and exp(x)sin(y)/y-1 start with
        // x-y^2/2 and x-y^2/6. On either exact cancellation the
        // next coefficient is negative (-y^4/12 and -y^4/180).
        const int dr = direction(qr), di = direction(qi);
        if (!dr || (!yzero && !di)) return {};
        auto real = relative_bound(work, work.integer(1), dr > 0);
        auto imaginary = yzero ? work.integer(0) : relative_bound(work, v, di > 0);
        if (negative_y) imaginary = work.negative(imaginary);
        return complex_enclosure{std::move(real), std::move(imaginary)};
    }
    auto difference = work.subtract(work.multiply(a, a), work.multiply(b, b));
    const bool equal = lmmc_decimal_is_zero(difference.lo.get()) && lmmc_decimal_is_zero(difference.hi.get());
    auto negative_threshold = work.negate(threshold.get());
    const bool above = work.compare(difference.hi.get(), negative_threshold.get()) < 0;
    if (!equal && !above && work.compare(difference.lo.get(), threshold.get()) <= 0) return {};
    // Re cos(z)=1-(x^2-y^2)/2+...; at |x|=|y| its first
    // correction is -x^4/6. sin(x)sinh(y)/(xy) is then below one too.
    auto real = relative_bound(work, work.integer(1), above);
    auto imaginary = xzero || yzero ? work.integer(0) :
        relative_bound(work, work.multiply(u, v), above);
    if (negative_x == negative_y) imaginary = work.negative(imaginary);
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

Interval atanh_ratio(Work &work, lmmc_numeric_real_view_t input) {
    auto x = work.ratio(input.numerator, input.denominator);
    if (small_inverse(work, x)) return small_inverse_bound(work, x, true);
    auto half = work.small(5, -1);
    if (work.compare(x.hi.get(), half.get()) <= 0) return inverse_series(work, x, true);
    auto one = work.small(1);
    auto n = work.point(input.numerator);
    auto d = work.point(input.denominator ? input.denominator : one.get());
    const auto scale = adjusted(d.hi.get());
    auto gap = scale_interval(work, work.subtract(d, n), -scale);
    auto sum = work.add(scale_interval(work, d, -scale), scale_interval(work, n, -scale));
    return work.divide(work.subtract(work.monotone(lmmc_decimal_ln_q, sum),
                                     work.monotone(lmmc_decimal_ln_q, gap)), work.integer(2));
}

complex_enclosure inverse_complex(Work &work, lmmc_numeric_function_t function,
    const Interval &u, const Interval &v, lmmc_numeric_real_view_t magnitude,
    bool negative_x, bool negative_y, lmmc_numeric_real_view_t imaginary_input,
    Execution &execution) {
    auto one = work.integer(1), two = work.integer(2);
    const int order = work.compare(magnitude.numerator,
                                  magnitude.denominator ? magnitude.denominator : one.lo.get());
    if (function == LMMC_NUMERIC_ATAN) {
        if (lmmc_decimal_is_zero(v.hi.get())) {
            auto angle = inverse_interval(work, function, magnitude, negative_x, order);
            return {std::move(angle), zero_with_sign(work, negative_y)};
        }
        if (lmmc_decimal_is_zero(u.hi.get())) {
            auto yn = lmmc_decimal_sign(imaginary_input.numerator) ?
                work.negate(imaginary_input.numerator) : work.copy(imaginary_input.numerator);
            const auto *yd = imaginary_input.denominator ? imaginary_input.denominator : one.lo.get();
            const bool outside = work.compare(yn.get(), yd) > 0;
            auto imaginary = atanh_ratio(work, outside ?
                lmmc_numeric_real_view_t{yd, yn.get()} :
                lmmc_numeric_real_view_t{yn.get(), imaginary_input.denominator});
            auto real = outside ? work.divide(pi_interval(work), two) : work.integer(0);
            if (negative_x) real = work.negative(real);
            if (negative_y) imaginary = work.negative(imaginary);
            return {std::move(real), std::move(imaginary)};
        }
        // atan(z): Re=(Arg(1-y+ix)+Arg(1+y+ix))/2.
        // For |z|>1 use pi/2-atan(2x/(|z|^2-1))/2 instead;
        // both forms keep a small real component out of a subtraction.
        const auto scale = std::max<std::int64_t>(0,
            std::max(adjusted(u.hi.get()), adjusted(v.hi.get())));
        auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
        auto unit = bounded_scale(work, one, -scale);
        Interval denominator;
        if (exact_complex_component(LMMC_NUMERIC_ABS, magnitude, imaginary_input,
                                    one.lo.get(), false, execution)) {
            denominator = work.integer(0);
        } else {
            denominator = work.subtract(work.multiply(unit, unit),
                work.add(work.multiply(a, a), work.multiply(b, b)));
        }
        auto numerator = work.multiply(two, work.multiply(a, unit));
        auto zero = work.small(0);
        Interval real;
        if (work.compare(denominator.lo.get(), zero.get()) >= 0) {
            real = angle_interval(work, denominator, numerator, false, false);
        } else if (work.compare(denominator.hi.get(), zero.get()) <= 0) {
            real = angle_interval(work, work.negative(denominator), numerator, true, false);
        } else throw Refine{};
        real = work.divide(real, two);
        // Im=log1p(4y/(x^2+(y-1)^2))/4. Rationalization avoids
        // subtracting two nearly equal logarithms, even far along a cut.
        auto yn = lmmc_decimal_sign(imaginary_input.numerator) ?
            work.negate(imaginary_input.numerator) : work.copy(imaginary_input.numerator);
        const auto *yd = imaginary_input.denominator ? imaginary_input.denominator : one.lo.get();
        auto gap = gap_from_one(work, {yn.get(), imaginary_input.denominator}, work.compare(yn.get(), yd) > 0);
        auto distance = hypot_interval(work, u, gap);
        if (lmmc_decimal_is_zero(distance.lo.get())) throw Refine{};
        Interval imaginary;
        if (adjusted(distance.hi.get()) < -work.precision()) {
            auto upper_distance = hypot_interval(work, u, work.add(v, one));
            imaginary = work.divide(work.subtract(work.monotone(lmmc_decimal_ln_q, upper_distance),
                                                  work.monotone(lmmc_decimal_ln_q, distance)), two);
        } else {
            auto ratio = work.divide(work.divide(v, distance), distance);
            imaginary = work.divide(log1p_interval(work, work.multiply(work.integer(4), ratio)),
                                    work.integer(4));
        }
        if (negative_x) real = work.negative(real);
        if (negative_y) imaginary = work.negative(imaginary);
        return {std::move(real), std::move(imaginary)};
    }
    if (lmmc_decimal_is_zero(v.hi.get())) {
        Interval real, imaginary;
        if (order <= 0) {
            real = inverse_interval(work, function, magnitude, negative_x, order);
            imaginary = zero_with_sign(work, negative_y != (function == LMMC_NUMERIC_ACOS));
        } else {
            imaginary = acosh_positive(work, magnitude);
            real = function == LMMC_NUMERIC_ASIN ? work.divide(pi_interval(work), two) :
                (negative_x ? pi_interval(work) : work.integer(0));
            if (function == LMMC_NUMERIC_ASIN && negative_x) real = work.negative(real);
            if (negative_y != (function == LMMC_NUMERIC_ACOS)) imaginary = work.negative(imaginary);
        }
        return {std::move(real), std::move(imaginary)};
    }
    if (lmmc_decimal_is_zero(u.hi.get())) {
        auto imaginary = asinh_interval(work, v);
        auto real = function == LMMC_NUMERIC_ASIN ? zero_with_sign(work, negative_x) :
            work.divide(pi_interval(work), two);
        if (negative_y != (function == LMMC_NUMERIC_ACOS)) imaginary = work.negative(imaginary);
        return {std::move(real), std::move(imaginary)};
    }
    auto gap = gap_from_one(work, magnitude, order > 0);
    auto plus = work.add(u, one);
    auto r = hypot_interval(work, plus, v), s = hypot_interval(work, gap, v);
    // r-(u+1)=v*(v/(r+u+1)); likewise for s-|u-1|.
    auto rgap = work.multiply(v, work.divide(work.divide(v, two),
        work.add(work.divide(r, two), work.divide(plus, two))));
    auto sgap = work.multiply(v, work.divide(work.divide(v, two),
        work.add(work.divide(s, two), work.divide(gap, two))));
    auto correction = work.divide(work.add(rgap, sgap), two);
    auto a_minus_u = order >= 0 ? Interval{work.copy(correction.lo.get()), work.copy(correction.hi.get())} :
        work.add(gap, correction);
    auto a_minus_one = order >= 0 ? work.add(gap, correction) :
        Interval{work.copy(correction.lo.get()), work.copy(correction.hi.get())};
    auto a = work.add(u, a_minus_u);
    auto root = work.multiply(work.monotone(lmmc_decimal_sqrt_q, a_minus_u),
                             work.monotone(lmmc_decimal_sqrt_q, work.add(a, u)));
    auto real = function == LMMC_NUMERIC_ASIN ?
        angle_interval(work, root, u, false, false) :
        angle_interval(work, u, root, negative_x, false);
    if (function == LMMC_NUMERIC_ASIN && negative_x) real = work.negative(real);
    // acosh(1+g)=asinh(sqrt(g)*sqrt(g+2)); no log(1+tiny).
    auto height = work.multiply(work.monotone(lmmc_decimal_sqrt_q, a_minus_one),
        work.monotone(lmmc_decimal_sqrt_q, work.add(a_minus_one, two)));
    auto imaginary = asinh_interval(work, height);
    if (negative_y != (function == LMMC_NUMERIC_ACOS)) imaginary = work.negative(imaginary);
    return {std::move(real), std::move(imaginary)};
}

struct scaled_magnitude {
    Interval coefficient;
    std::int64_t exponent;
};

scaled_magnitude magnitude_ratio(Work &work, lmmc_numeric_real_view_t input) {
    if (lmmc_decimal_is_zero(input.numerator)) return {work.integer(0), 0};
    const auto ns = adjusted(input.numerator);
    auto n = scale_interval(work, work.point(input.numerator), -ns);
    if (!input.denominator) return {std::move(n), ns};
    const auto ds = adjusted(input.denominator);
    auto d = scale_interval(work, work.point(input.denominator), -ds);
    return {work.divide(n, d), ns - ds};
}

Interval output_scale(Work &work, const Interval &value, std::int64_t shift) {
    if (lmmc_decimal_is_zero(value.hi.get())) return work.point(value.hi.get());
    const auto high = adjusted(value.hi.get()) + shift;
    const auto low = lmmc_decimal_is_zero(value.lo.get()) ? high : adjusted(value.lo.get()) + shift;
    if (!lmmc_decimal_is_zero(value.lo.get()) && low > LMMC_DECIMAL_MAX_EMAX)
        throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
    if (high > LMMC_DECIMAL_MAX_EMAX) throw Refine{};
    const auto etiny = LMMC_DECIMAL_MIN_EMIN - work.precision() + 1;
    if (high < etiny)
        throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_SUBNORMAL |
                                          LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
    if (low < etiny) throw Refine{};
    return scale_interval(work, value, shift);
}

Interval scaled_angle(Work &work, const scaled_magnitude &x, const scaled_magnitude &y,
                      bool negative_x, bool negative_y) {
    if (lmmc_decimal_is_zero(x.coefficient.hi.get()) || lmmc_decimal_is_zero(y.coefficient.hi.get()))
        return angle_interval(work, x.coefficient, y.coefficient, negative_x, negative_y);
    const bool y_smaller = y.exponent < x.exponent ||
        (y.exponent == x.exponent && work.compare(y.coefficient.hi.get(), x.coefficient.hi.get()) <= 0);
    auto ratio = y_smaller ? work.divide(y.coefficient, x.coefficient) :
                             work.divide(x.coefficient, y.coefficient);
    ratio = output_scale(work, ratio, y_smaller ? y.exponent - x.exponent : x.exponent - y.exponent);
    auto angle = atan_interval(work, ratio);
    if (!y_smaller) angle = work.subtract(work.divide(pi_interval(work), work.integer(2)), angle);
    if (negative_x) angle = work.subtract(pi_interval(work), angle);
    return negative_y ? work.negative(angle) : std::move(angle);
}

Interval signed_log1p(Work &work, const Interval &x) {
    auto zero = work.small(0);
    if (work.compare(x.lo.get(), zero.get()) >= 0) return log1p_interval(work, x);
    if (work.compare(x.hi.get(), zero.get()) > 0) throw Refine{};
    auto magnitude = work.negative(x);
    auto one = work.small(1);
    if (work.compare(magnitude.hi.get(), one.get()) >= 0) throw Refine{};
    if (adjusted(magnitude.hi.get()) < -work.precision() - 2)
        return work.negative(relative_bound(work, magnitude, true));
    auto t = work.divide(magnitude, work.subtract(work.integer(2), magnitude));
    auto half = work.small(5, -1);
    if (work.compare(t.hi.get(), half.get()) <= 0) {
        auto series = small_inverse(work, t) ? small_inverse_bound(work, t, true) :
                                              inverse_series(work, t, true);
        return work.negative(work.multiply(work.integer(2), series));
    }
    return work.monotone(lmmc_decimal_ln_q, work.add(work.integer(1), x));
}

complex_enclosure algebraic_complex(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y,
    lmmc_numeric_real_view_t ax, lmmc_numeric_real_view_t ay, Execution &execution) {
    const bool negative_x = lmmc_decimal_sign(x.numerator) != 0;
    const bool negative_y = lmmc_decimal_sign(y.numerator) != 0;
    auto u = magnitude_ratio(work, ax), v = magnitude_ratio(work, ay);
    const bool xzero = lmmc_decimal_is_zero(x.numerator) != 0;
    const bool yzero = lmmc_decimal_is_zero(y.numerator) != 0;
    if (xzero && yzero)
        return {work.integer(0), zero_with_sign(work, function == LMMC_NUMERIC_SQRT && negative_y)};
    auto scale = std::max(xzero ? v.exponent : u.exponent, yzero ? u.exponent : v.exponent);
    if (function == LMMC_NUMERIC_SQRT && scale % 2) --scale;
    auto a = bounded_scale(work, u.coefficient, u.exponent - scale);
    auto b = bounded_scale(work, v.coefficient, v.exponent - scale);
    if (function == LMMC_NUMERIC_ABS) {
        auto radius = hypot_interval(work, a, b);
        certify_component(work, radius, function, x, y, false, execution, scale);
        return {output_scale(work, radius, scale), work.integer(0)};
    }
    if (function == LMMC_NUMERIC_SQRT) {
        auto radius = hypot_interval(work, a, b);
        auto large = work.monotone(lmmc_decimal_sqrt_q,
            work.add(work.divide(radius, work.integer(2)), work.divide(a, work.integer(2))));
        auto small = yzero ? work.integer(0) :
            work.divide(work.divide(v.coefficient, work.integer(2)), large);
        const auto small_scale = v.exponent - scale / 2;
        certify_component(work, large, function, x, y, negative_x, execution, scale / 2);
        certify_component(work, small, function, x, y, !negative_x, execution, small_scale);
        large = output_scale(work, large, scale / 2);
        small = output_scale(work, small, small_scale);
        complex_enclosure result = negative_x ? complex_enclosure{std::move(small), std::move(large)} :
                                             complex_enclosure{std::move(large), std::move(small)};
        if (negative_y) result.imaginary = work.negative(result.imaginary);
        return result;
    }
    auto one = work.small(1);
    Interval real;
    if (exact_complex_component(LMMC_NUMERIC_ABS, x, y, one.get(), false, execution)) {
        real = work.integer(0);
    } else {
        auto square = work.add(work.multiply(a, a), work.multiply(b, b));
        certify_component(work, square, LMMC_NUMERIC_LOG10, x, y, false, execution, 2 * scale);
        if (scale >= -1 && scale <= 0 && (function == LMMC_NUMERIC_LN ||
            work.compare(square.lo.get(), square.hi.get()) != 0)) {
            auto actual_u = scale_interval(work, u.coefficient, u.exponent);
            auto actual_v = scale_interval(work, v.coefficient, v.exponent);
            const bool use_y = work.compare(actual_v.hi.get(), actual_u.hi.get()) > 0;
            const auto base = use_y ? ay : ax;
            const auto &big = use_y ? actual_v : actual_u;
            const auto &small = use_y ? actual_u : actual_v;
            const bool outside = work.compare(base.numerator, base.denominator ? base.denominator : one.get()) >= 0;
            auto gap = work.multiply(gap_from_one(work, base, outside), work.add(big, work.integer(1)));
            auto other_square = work.multiply(small, small);
            gap = outside ? work.add(gap, other_square) : work.subtract(other_square, gap);
            real = work.divide(signed_log1p(work, gap), work.integer(2));
            if (function == LMMC_NUMERIC_LOG10)
                real = work.divide(real, work.monotone(lmmc_decimal_ln_q, work.integer(10)));
        } else {
            auto logarithm = function == LMMC_NUMERIC_LN ? lmmc_decimal_ln_q : lmmc_decimal_log10_q;
            real = work.divide(work.monotone(logarithm, square), work.integer(2));
            auto offset = signed_integer(work, scale);
            if (function == LMMC_NUMERIC_LN)
                offset = work.multiply(offset, work.monotone(lmmc_decimal_ln_q, work.integer(10)));
            real = work.add(real, offset);
        }
    }
    auto imaginary = scaled_angle(work, u, v, negative_x, negative_y);
    if (function == LMMC_NUMERIC_LOG10)
        imaginary = work.divide(imaginary, work.monotone(lmmc_decimal_ln_q, work.integer(10)));
    return {std::move(real), std::move(imaginary)};
}

std::optional<complex_enclosure> inverse_branch_point(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t ax, lmmc_numeric_real_view_t ay,
    bool negative_x, bool negative_y, Execution &execution) {
    if (function == LMMC_NUMERIC_ATAN || lmmc_decimal_is_zero(ay.numerator)) return {};
    auto one = work.small(1);
    if (work.compare(ax.numerator, ax.denominator ? ax.denominator : one.get()) != 0) return {};
    auto magnitude = magnitude_ratio(work, ay);
    if (magnitude.exponent >= -work.precision() - 8) return {};
    if (magnitude.exponent % 2) {
        magnitude.coefficient = scale_interval(work, magnitude.coefficient, 1);
        --magnitude.exponent;
    }
    auto root = work.monotone(lmmc_decimal_sqrt_q, magnitude.coefficient);
    auto zero = work.small(0);
    certify_component(work, root, LMMC_NUMERIC_SQRT, ay, {zero.get(), nullptr}, false,
                      execution, magnitude.exponent / 2);
    root = output_scale(work, root, magnitude.exponent / 2);
    // Write acos(1+iy)=beta-i*alpha. Then
    // y=sec(beta)-cos(beta)=cosh(alpha)-sech(alpha).
    // For 0<y<1/16, sqrt(y)*(1-y)<beta<sqrt(y) and
    // sqrt(y)<alpha<sqrt(y)*(1+y). Here y<10^-precision.
    auto angle = relative_bound(work, root, false);
    auto imaginary = relative_bound(work, root, true);
    Interval real;
    if (function == LMMC_NUMERIC_ASIN) {
        real = work.subtract(work.divide(pi_interval(work), work.integer(2)), angle);
        if (negative_x) real = work.negative(real);
    } else real = negative_x ? work.subtract(pi_interval(work), angle) : std::move(angle);
    if (negative_y != (function == LMMC_NUMERIC_ACOS)) imaginary = work.negative(imaginary);
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

std::optional<complex_enclosure> inverse_scaled(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t ax, lmmc_numeric_real_view_t ay, bool negative_x, bool negative_y) {
    const auto exponent = [](lmmc_numeric_real_view_t input) {
        return adjusted(input.numerator) - (input.denominator ? adjusted(input.denominator) : 0);
    };
    const bool xzero = lmmc_decimal_is_zero(ax.numerator) != 0;
    const bool yzero = lmmc_decimal_is_zero(ay.numerator) != 0;
    if (xzero && yzero) return {};
    const auto scale = std::max(xzero ? exponent(ay) : exponent(ax), yzero ? exponent(ax) : exponent(ay));
    if (scale <= work.precision() + 8) return {};
    auto x = magnitude_ratio(work, ax), y = magnitude_ratio(work, ay);
    auto u = bounded_scale(work, x.coefficient, x.exponent - scale);
    auto v = bounded_scale(work, y.coefficient, y.exponent - scale);
    auto one = work.integer(1), two = work.integer(2);
    auto unit = bounded_scale(work, one, -scale);
    if (function == LMMC_NUMERIC_ATAN) {
        if (xzero) {
            auto reciprocal = work.divide(one, y.coefficient);
            reciprocal = output_scale(work, reciprocal, -y.exponent);
            auto imaginary = small_inverse_bound(work, reciprocal, true);
            auto real = work.divide(pi_interval(work), two);
            if (negative_x) real = work.negative(real);
            if (negative_y) imaginary = work.negative(imaginary);
            return complex_enclosure{std::move(real), std::move(imaginary)};
        }
        auto denominator = work.subtract(work.add(work.multiply(u, u), work.multiply(v, v)),
                                         work.multiply(unit, unit));
        auto numerator = work.multiply(two, work.multiply(u, unit));
        auto real = work.divide(angle_interval(work, denominator, numerator, true, false), two);
        Interval imaginary;
        if (yzero) imaginary = work.integer(0);
        else {
            auto gap = work.subtract(v, unit);
            if (lmmc_decimal_sign(gap.lo.get())) {
                if (lmmc_decimal_sign(gap.hi.get())) gap = work.negative(gap);
                else gap.lo = work.small(0);
            }
            auto distance = hypot_interval(work, u, gap);
            auto ratio = work.multiply(work.integer(4), work.divide(work.divide(v, distance), distance));
            ratio = scale_interval(work, ratio, -scale);
            imaginary = work.divide(log1p_interval(work, ratio), work.integer(4));
        }
        if (negative_x) real = work.negative(real);
        if (negative_y) imaginary = work.negative(imaginary);
        return complex_enclosure{std::move(real), std::move(imaginary)};
    }
    const int order = work.compare(ax.numerator, ax.denominator ? ax.denominator : one.lo.get());
    auto plus = work.add(u, unit);
    auto gap = order >= 0 ? work.subtract(u, unit) : work.subtract(unit, u);
    if (lmmc_decimal_sign(gap.lo.get())) gap.lo = work.small(0);
    auto r = hypot_interval(work, plus, v), s = hypot_interval(work, gap, v);
    auto rgap = work.multiply(v, work.divide(v, work.add(r, plus)));
    auto sgap = work.multiply(v, work.divide(v, work.add(s, gap)));
    auto correction = work.divide(work.add(rgap, sgap), two);
    auto a_minus_u = order >= 0 ? Interval{work.copy(correction.lo.get()), work.copy(correction.hi.get())} :
        work.add(gap, correction);
    auto a = work.add(u, a_minus_u);
    auto root = work.multiply(work.monotone(lmmc_decimal_sqrt_q, a_minus_u),
                             work.monotone(lmmc_decimal_sqrt_q, work.add(a, u)));
    auto real = function == LMMC_NUMERIC_ASIN ? angle_interval(work, root, u, false, false) :
                                               angle_interval(work, u, root, negative_x, false);
    if (function == LMMC_NUMERIC_ASIN && negative_x) real = work.negative(real);
    // acosh(A)=ln(A)+ln(1+sqrt(1-A^-2)). A is kept scaled.
    auto reciprocal = work.divide(unit, a);
    auto radicand = work.subtract(one, work.multiply(reciprocal, reciprocal));
    auto tail = work.monotone(lmmc_decimal_ln_q,
        work.add(one, work.monotone(lmmc_decimal_sqrt_q, radicand)));
    auto imaginary = work.add(work.monotone(lmmc_decimal_ln_q, a),
        work.multiply(signed_integer(work, scale), work.monotone(lmmc_decimal_ln_q, work.integer(10))));
    imaginary = work.add(imaginary, tail);
    if (negative_y != (function == LMMC_NUMERIC_ACOS)) imaginary = work.negative(imaginary);
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

std::optional<complex_enclosure> entire_scaled(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t ax, lmmc_numeric_real_view_t ay, bool negative_x, bool negative_y) {
    const bool exponential = function == LMMC_NUMERIC_EXP;
    const auto phase = exponential ? ay : ax;
    const auto radial = exponential ? ax : ay;
    if (lmmc_decimal_is_zero(phase.numerator) || lmmc_decimal_is_zero(radial.numerator)) return {};
    const auto ps = adjusted(phase.numerator) - (phase.denominator ? adjusted(phase.denominator) : 0);
    const auto rs = adjusted(radial.numerator) - (radial.denominator ? adjusted(radial.denominator) : 0);
    if (ps >= -work.precision() - 8 || rs < -work.precision() - 4) return {};
    auto magnitude = magnitude_ratio(work, phase);
    auto sine = relative_bound(work, magnitude.coefficient, false);
    auto cosine = relative_bound(work, work.integer(1), false);
    auto radius = work.ratio(radial.numerator, radial.denominator);
    if (exponential) {
        if (negative_x) radius = work.negative(radius);
        auto amplitude = work.monotone(lmmc_decimal_exp_q, radius);
        auto real = work.multiply(amplitude, cosine);
        auto imaginary = output_scale(work, work.multiply(amplitude, sine), magnitude.exponent);
        if (negative_y) imaginary = work.negative(imaginary);
        return complex_enclosure{std::move(real), std::move(imaginary)};
    }
    auto [sinh, cosh] = hyperbolic_intervals(work, radius);
    if (function == LMMC_NUMERIC_SIN) {
        auto real = output_scale(work, work.multiply(cosh, sine), magnitude.exponent);
        auto imaginary = work.multiply(sinh, cosine);
        if (negative_x) real = work.negative(real);
        if (negative_y) imaginary = work.negative(imaginary);
        return complex_enclosure{std::move(real), std::move(imaginary)};
    }
    auto real = work.multiply(cosh, cosine);
    auto imaginary = output_scale(work, work.multiply(sinh, sine), magnitude.exponent);
    if (negative_x == negative_y) imaginary = work.negative(imaginary);
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

complex_enclosure complex_interval(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y, Execution &execution) {
    const bool negative_x = lmmc_decimal_sign(x.numerator) != 0;
    const bool negative_y = lmmc_decimal_sign(y.numerator) != 0;
    auto xn = negative_x ? work.negate(x.numerator) : work.copy(x.numerator);
    auto yn = negative_y ? work.negate(y.numerator) : work.copy(y.numerator);
    if (function == LMMC_NUMERIC_SIN || function == LMMC_NUMERIC_COS || function == LMMC_NUMERIC_EXP) {
        auto scaled = entire_scaled(work, function, {xn.get(), x.denominator}, {yn.get(), y.denominator},
                                    negative_x, negative_y);
        if (scaled) return std::move(*scaled);
    }
    if (function == LMMC_NUMERIC_ABS || function == LMMC_NUMERIC_SQRT ||
        function == LMMC_NUMERIC_LN || function == LMMC_NUMERIC_LOG10)
        return algebraic_complex(work, function, x, y, {xn.get(), x.denominator},
                                 {yn.get(), y.denominator}, execution);
    if (function == LMMC_NUMERIC_ASIN || function == LMMC_NUMERIC_ACOS || function == LMMC_NUMERIC_ATAN) {
        auto branch = inverse_branch_point(work, function, {xn.get(), x.denominator},
            {yn.get(), y.denominator}, negative_x, negative_y, execution);
        if (branch) return std::move(*branch);
        auto large = inverse_scaled(work, function, {xn.get(), x.denominator}, {yn.get(), y.denominator},
                                    negative_x, negative_y);
        if (large) return std::move(*large);
    }
    auto u = work.ratio(xn.get(), x.denominator), v = work.ratio(yn.get(), y.denominator);
    if (function == LMMC_NUMERIC_COS || function == LMMC_NUMERIC_EXP) {
        auto small = small_complex_entire(work, function, u, v, negative_x, negative_y);
        if (small) return std::move(*small);
    }
    if (function == LMMC_NUMERIC_ASIN || function == LMMC_NUMERIC_ACOS ||
        function == LMMC_NUMERIC_ATAN || function == LMMC_NUMERIC_SIN) {
        auto small = small_complex_inverse(work, function, u, v, negative_x, negative_y);
        if (small) return std::move(*small);
    }
    if (function == LMMC_NUMERIC_ASIN || function == LMMC_NUMERIC_ACOS || function == LMMC_NUMERIC_ATAN)
        return inverse_complex(work, function, u, v, {xn.get(), x.denominator}, negative_x, negative_y,
                               y, execution);
    auto argument = function == LMMC_NUMERIC_EXP ? work.ratio(y.numerator, y.denominator) :
                                                 work.ratio(x.numerator, x.denominator);
    auto sine = trig_interval(work, argument, false), cosine = trig_interval(work, argument, true);
    if (function == LMMC_NUMERIC_EXP) {
        auto one = work.small(1);
        if (!negative_x && work.compare(u.lo.get(), one.get()) > 0) {
            auto half = work.monotone(lmmc_decimal_exp_q,
                work.subtract(u, work.monotone(lmmc_decimal_ln_q, work.integer(2))));
            return {work.multiply(half, work.multiply(work.integer(2), cosine)),
                    work.multiply(half, work.multiply(work.integer(2), sine))};
        }
        auto exponential = work.monotone(lmmc_decimal_exp_q, work.ratio(x.numerator, x.denominator));
        return {work.multiply(exponential, cosine), work.multiply(exponential, sine)};
    }
    auto [hyperbolic_sine, hyperbolic_cosine] = hyperbolic_intervals(work, v);
    if (negative_y) hyperbolic_sine = work.negative(hyperbolic_sine);
    if (function == LMMC_NUMERIC_SIN)
        return {work.multiply(sine, hyperbolic_cosine), work.multiply(cosine, hyperbolic_sine)};
    return {work.multiply(cosine, hyperbolic_cosine), work.negative(work.multiply(sine, hyperbolic_sine))};
}

Interval signed_divide(Work &work, const Interval &a, const Interval &b) {
    auto zero = work.small(0);
    if (work.compare(b.lo.get(), zero.get()) > 0) return work.divide(a, b);
    if (work.compare(b.hi.get(), zero.get()) < 0)
        return work.divide(work.negative(a), work.negative(b));
    throw Refine{};
}

Interval signed_relative_bound(Work &work, const Interval &value, bool above) {
    const bool negative = lmmc_decimal_sign(value.hi.get()) != 0;
    if (negative) return work.negative(relative_bound(work, work.negative(value), above));
    if (lmmc_decimal_sign(value.lo.get())) throw Refine{};
    return relative_bound(work, value, above);
}

Interval expm1_interval(Work &work, const Interval &x) {
    auto bound = work.absolute_bound(x);
    if (lmmc_decimal_is_zero(bound.get())) return work.point(x.lo.get());
    const bool negative = lmmc_decimal_sign(x.hi.get()) != 0;
    auto magnitude = negative ? work.negative(x) :
        Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    if (adjusted(bound.get()) < -work.precision() - 2) {
        auto result = relative_bound(work, magnitude, !negative);
        return negative ? work.negative(result) : std::move(result);
    }
    auto half = work.small(5, -1);
    if (work.compare(bound.get(), half.get()) > 0) {
        // exp(-a)-1 stays finite even when exp(-a) is below etiny.
        auto threshold = work.multiply(work.integer(static_cast<std::uint64_t>(work.precision()) + 4),
            work.monotone(lmmc_decimal_ln_q, work.integer(10)));
        if (negative && work.compare(magnitude.lo.get(), threshold.hi.get()) > 0)
            return work.negative(relative_bound(work, work.integer(1), false));
        return work.subtract(work.monotone(lmmc_decimal_exp_q, x), work.integer(1));
    }
    auto term = Interval{work.copy(magnitude.lo.get()), work.copy(magnitude.hi.get())};
    auto sum = Interval{work.copy(term.lo.get()), work.copy(term.hi.get())};
    auto epsilon = work.small(1, adjusted(bound.get()) - work.precision());
    for (std::uint64_t n = 2;; ++n) {
        work.term(n);
        if (n == std::numeric_limits<std::uint64_t>::max()) resource();
        term = work.divide(work.multiply(term, magnitude), work.integer(n));
        // At |x|<=1/2 every later term is at most half its predecessor.
        auto tail = work.multiply(work.integer(2), term);
        if (work.compare(tail.hi.get(), epsilon.get()) <= 0) {
            sum.hi = work.binary(lmmc_decimal_add_q, sum.hi.get(), tail.hi.get(),
                                 LMMC_DECIMAL_ROUND_CEILING);
            break;
        }
        sum = work.add(sum, term);
    }
    return negative ? work.negative(work.divide(sum, work.add(work.integer(1), sum))) : std::move(sum);
}

complex_enclosure trigonometric_quotient(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y) {
    const bool nx = lmmc_decimal_sign(x.numerator) != 0;
    const bool ny = lmmc_decimal_sign(y.numerator) != 0;
    const bool xzero = lmmc_decimal_is_zero(x.numerator) != 0;
    const bool yzero = lmmc_decimal_is_zero(y.numerator) != 0;
    auto argument = work.ratio(x.numerator, x.denominator);
    auto yn = ny ? work.negate(y.numerator) : work.copy(y.numerator);
    auto v = work.ratio(yn.get(), y.denominator);
    auto one = work.integer(1);
    if (yzero) {
        if (xzero) return {function == LMMC_NUMERIC_SEC ? work.integer(1) : work.point(x.numerator),
            zero_with_sign(work, function == LMMC_NUMERIC_SEC ? nx != ny : ny)};
        auto magnitude = nx ? work.negative(argument) :
            Interval{work.copy(argument.lo.get()), work.copy(argument.hi.get())};
        if (small_inverse(work, magnitude)) {
            Interval real;
            if (function == LMMC_NUMERIC_SEC) real = relative_bound(work, one, true);
            else if (function == LMMC_NUMERIC_TAN) real = relative_bound(work, magnitude, true);
            else real = relative_bound(work, work.divide(one, magnitude), function == LMMC_NUMERIC_CSC);
            if (nx && function != LMMC_NUMERIC_SEC) real = work.negative(real);
            const bool derivative_negative = function == LMMC_NUMERIC_COT || function == LMMC_NUMERIC_CSC ||
                (function == LMMC_NUMERIC_SEC && nx);
            return {std::move(real), zero_with_sign(work, ny != derivative_negative)};
        }
        auto sine = trig_interval(work, argument, false), cosine = trig_interval(work, argument, true);
        const bool use_cosine = function == LMMC_NUMERIC_TAN || function == LMMC_NUMERIC_SEC;
        const auto &denominator = use_cosine ? cosine : sine;
        const auto &numerator = function == LMMC_NUMERIC_TAN ? sine :
            (function == LMMC_NUMERIC_COT ? cosine : one);
        auto real = signed_divide(work, numerator, denominator);
        auto zero = work.small(0);
        const auto &derivative_sign = function == LMMC_NUMERIC_SEC ? sine : cosine;
        if ((function == LMMC_NUMERIC_SEC || function == LMMC_NUMERIC_CSC) &&
            work.compare(derivative_sign.lo.get(), zero.get()) <= 0 &&
            work.compare(derivative_sign.hi.get(), zero.get()) >= 0) throw Refine{};
        const bool derivative_negative = function == LMMC_NUMERIC_COT ||
            (function == LMMC_NUMERIC_SEC && lmmc_decimal_sign(sine.hi.get())) ||
            (function == LMMC_NUMERIC_CSC && !lmmc_decimal_sign(cosine.lo.get()));
        return {std::move(real), zero_with_sign(work, ny != derivative_negative)};
    }
    if (xzero && small_inverse(work, v)) {
        if (function == LMMC_NUMERIC_SEC)
            return {relative_bound(work, one, false), zero_with_sign(work, nx != ny)};
        auto imaginary = function == LMMC_NUMERIC_TAN ? relative_bound(work, v, false) :
            relative_bound(work, work.divide(one, v), function == LMMC_NUMERIC_COT);
        if (ny != (function != LMMC_NUMERIC_TAN)) imaginary = work.negative(imaginary);
        return {zero_with_sign(work, nx), std::move(imaginary)};
    }
    if (!xzero) {
        auto u = nx ? work.negative(argument) :
            Interval{work.copy(argument.lo.get()), work.copy(argument.hi.get())};
        const auto scale = std::max(adjusted(u.hi.get()), adjusted(v.hi.get()));
        if (scale < -work.precision() - 8) {
            if (function == LMMC_NUMERIC_TAN) {
                // tan has the same cubic directions as asin; the bounded
                // higher tail is dominated by the cubic on this disk.
                auto small = small_complex_inverse(work, LMMC_NUMERIC_ASIN, u, v, nx, ny);
                if (small) return std::move(*small);
            } else if (function == LMMC_NUMERIC_COT || function == LMMC_NUMERIC_CSC) {
                auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
                auto denominator = work.add(work.multiply(a, a), work.multiply(b, b));
                // cot(z)=1/z-z/3+O(z^3), csc(z)=1/z+z/6+O(z^3).
                // In each component the factored tail is smaller than its
                // first correction, even for unequal component magnitudes.
                auto real = output_scale(work, work.divide(scale_interval(work, u, -scale), denominator), -scale);
                auto imaginary = output_scale(work, work.divide(scale_interval(work, v, -scale), denominator), -scale);
                real = relative_bound(work, real, function == LMMC_NUMERIC_CSC);
                imaginary = relative_bound(work, imaginary, function == LMMC_NUMERIC_COT);
                if (nx) real = work.negative(real);
                if (!ny) imaginary = work.negative(imaginary);
                return {std::move(real), std::move(imaginary)};
            } else {
                auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
                auto difference = work.subtract(work.multiply(a, a), work.multiply(b, b));
                auto threshold = work.small(1, -work.precision() / 2);
                auto limit = work.negate(threshold.get());
                const bool equal = lmmc_decimal_is_zero(difference.lo.get()) &&
                    lmmc_decimal_is_zero(difference.hi.get());
                const bool above = work.compare(difference.lo.get(), threshold.get()) > 0;
                if (above || equal || work.compare(difference.hi.get(), limit.get()) < 0) {
                    // sec(z)=1+z^2/2+5z^4/24+61z^6/720+...
                    // At x^2=y^2 both first surviving corrections are negative.
                    auto real = relative_bound(work, one, above);
                    auto imaginary = relative_bound(work, work.multiply(u, v), above);
                    if (nx != ny) imaginary = work.negative(imaginary);
                    return {std::move(real), std::move(imaginary)};
                }
            }
        }
    }
    const bool tangent = function == LMMC_NUMERIC_TAN || function == LMMC_NUMERIC_COT;
    const bool cotangent = function == LMMC_NUMERIC_COT;
    if (xzero && tangent) {
        auto threshold = work.multiply(work.integer(static_cast<std::uint64_t>(work.precision()) + 4),
            work.monotone(lmmc_decimal_ln_q, work.integer(10)));
        if (work.compare(v.lo.get(), threshold.hi.get()) > 0) {
            auto imaginary = relative_bound(work, one, cotangent);
            if (ny != cotangent) imaginary = work.negative(imaginary);
            return {zero_with_sign(work, nx), std::move(imaginary)};
        }
    }
    auto sine = trig_interval(work, argument, false), cosine = trig_interval(work, argument, true);
    Interval real, imaginary;
    if (work.compare(v.lo.get(), one.hi.get()) > 0) {
        // Divide numerator and denominator by exp(2|y|). Ratios
        // remain finite where separately computed sin(z),cos(z) overflow.
        auto q = work.monotone(lmmc_decimal_exp_q, work.negative(v));
        if (!tangent && adjusted(q.hi.get()) < -work.precision() - 8) {
            const auto &phase = function == LMMC_NUMERIC_SEC ? cosine : sine;
            const auto &other = function == LMMC_NUMERIC_SEC ? sine : cosine;
            auto square = work.multiply(work.integer(4), work.multiply(other, other));
            auto cr = work.subtract(square, one), ci = work.subtract(square, work.integer(3));
            auto threshold = work.small(1, -work.precision() / 2);
            auto limit = work.negate(threshold.get());
            const auto above = [&](const Interval &correction) {
                if (work.compare(correction.lo.get(), threshold.get()) > 0) return true;
                if (work.compare(correction.hi.get(), limit.get()) < 0) return false;
                throw Refine{};
            };
            // The relative corrections start at q^2*(4*other^2-1)
            // and q^2*(4*other^2-3). Their certified signs avoid
            // forming q^2 when only the (representable) q is needed.
            auto twice_q = work.multiply(work.integer(2), q);
            real = signed_relative_bound(work, work.multiply(twice_q, phase), above(cr));
            imaginary = signed_relative_bound(work, work.multiply(twice_q, other), above(ci));
            if (ny != (function == LMMC_NUMERIC_CSC)) imaginary = work.negative(imaginary);
            if (xzero) {
                if (function == LMMC_NUMERIC_CSC) real = zero_with_sign(work, nx);
                else imaginary = zero_with_sign(work, nx != ny);
            }
            return {std::move(real), std::move(imaginary)};
        }
        auto q2 = work.multiply(q, q);
        auto plus = work.add(one, q2), minus = work.subtract(one, q2);
        const auto &phase = function == LMMC_NUMERIC_TAN || function == LMMC_NUMERIC_SEC ? cosine : sine;
        auto denominator = work.add(work.multiply(minus, minus),
            work.multiply(work.integer(4), work.multiply(q2, work.multiply(phase, phase))));
        if (tangent) {
            real = work.divide(work.multiply(work.integer(4),
                work.multiply(q2, work.multiply(sine, cosine))), denominator);
            auto twice_phase = work.subtract(work.multiply(cosine, cosine), work.multiply(sine, sine));
            auto correction = cotangent ? work.subtract(twice_phase, q2) : work.add(twice_phase, q2);
            correction = work.divide(work.multiply(work.integer(2), work.multiply(q2, correction)), denominator);
            imaginary = cotangent ? work.add(one, correction) : work.subtract(one, correction);
        } else {
            auto twice_q = work.multiply(work.integer(2), q);
            real = work.divide(work.multiply(twice_q, work.multiply(phase, plus)), denominator);
            const auto &other = function == LMMC_NUMERIC_SEC ? sine : cosine;
            imaginary = work.divide(work.multiply(twice_q, work.multiply(other, minus)), denominator);
        }
    } else {
        auto [sinh, cosh] = hyperbolic_intervals(work, v);
        const auto &phase = function == LMMC_NUMERIC_TAN || function == LMMC_NUMERIC_SEC ? cosine : sine;
        auto denominator = work.add(work.multiply(phase, phase), work.multiply(sinh, sinh));
        auto zero = work.small(0);
        if (work.compare(denominator.lo.get(), zero.get()) <= 0) throw Refine{};
        if (tangent) {
            real = work.divide(work.multiply(sine, cosine), denominator);
            imaginary = work.divide(work.multiply(sinh, cosh), denominator);
        } else {
            real = work.divide(work.multiply(phase, cosh), denominator);
            const auto &other = function == LMMC_NUMERIC_SEC ? sine : cosine;
            imaginary = work.divide(work.multiply(other, sinh), denominator);
        }
    }
    if (ny != (cotangent || function == LMMC_NUMERIC_CSC)) imaginary = work.negative(imaginary);
    if (xzero) {
        if (tangent || function == LMMC_NUMERIC_CSC) real = zero_with_sign(work, nx);
        else imaginary = zero_with_sign(work, nx != ny);
    }
    return {std::move(real), std::move(imaginary)};
}

std::optional<complex_enclosure> small_shifted(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y, Execution &execution) {
    if (lmmc_decimal_is_zero(x.numerator) || lmmc_decimal_is_zero(y.numerator)) return {};
    const auto xs = adjusted(x.numerator) - (x.denominator ? adjusted(x.denominator) : 0);
    const auto ys = adjusted(y.numerator) - (y.denominator ? adjusted(y.denominator) : 0);
    if (std::max(xs, ys) - 1 >= -work.precision() - 8) return {};
    const bool nx = lmmc_decimal_sign(x.numerator) != 0;
    const bool ny = lmmc_decimal_sign(y.numerator) != 0;
    auto xn = nx ? work.negate(x.numerator) : work.copy(x.numerator);
    auto yn = ny ? work.negate(y.numerator) : work.copy(y.numerator);
    auto u = work.ratio(xn.get(), x.denominator), v = work.ratio(yn.get(), y.denominator);
    const auto sx = adjusted(u.hi.get()), sy = adjusted(v.hi.get());
    const auto scale = std::max(sx, sy);
    if (scale >= -work.precision() - 8) return {};
    if (sx <= 2 * sy + work.precision() + 4) {
        if (function == LMMC_NUMERIC_LOG1P && nx) {
            Interval real, imaginary;
            if (exact_linear_square_zero(x, y, 2, execution)) {
                // |1+z|^2=1+x^2, and Arg(1+z)/y=1+y^2/6+...
                real = work.divide(log1p_interval(work, work.multiply(u, u)), work.integer(2));
                imaginary = relative_bound(work, v, true);
            } else if (exact_linear_square_zero(x, y, 3, execution)) {
                // Re log1p(z)=y^2/6+y^4/36+...;
                // Im log1p(z)/y=1-y^4/45+...
                real = relative_bound(work, work.divide(u, work.integer(2)), true);
                imaginary = relative_bound(work, v, false);
            } else return {};
            if (ny) imaginary = work.negative(imaginary);
            return complex_enclosure{std::move(real), std::move(imaginary)};
        }
        if (function != LMMC_NUMERIC_EXPM1 || nx) return {};
        Interval real, imaginary;
        if (exact_linear_square_zero(x, y, -2, execution)) {
            // exp(t/2)cos(sqrt(t))-1=-t^2/12-t^3/45-...
            real = work.negative(relative_bound(work, work.divide(work.multiply(u, u), work.integer(3)), true));
            imaginary = relative_bound(work, v, true);
        } else if (exact_linear_square_zero(x, y, -6, execution)) {
            // exp(t/6)cos(sqrt(t))-1=-t/3-t^2/36-...
            // exp(t/6)sin(sqrt(t))/sqrt(t)=1-t^2/180-...
            real = work.negative(relative_bound(work, work.multiply(work.integer(2), u), true));
            imaginary = relative_bound(work, v, false);
        } else return {};
        if (ny) imaginary = work.negative(imaginary);
        return complex_enclosure{std::move(real), std::move(imaginary)};
    }
    auto a = bounded_scale(work, u, -scale), b = bounded_scale(work, v, -scale);
    auto difference = work.subtract(work.multiply(a, a), work.multiply(b, b));
    auto threshold = work.small(1, -work.precision() / 2);
    auto limit = work.negate(threshold.get());
    const bool equal = lmmc_decimal_is_zero(difference.lo.get()) && lmmc_decimal_is_zero(difference.hi.get());
    const bool positive = work.compare(difference.lo.get(), threshold.get()) > 0;
    if (!positive && !equal && work.compare(difference.hi.get(), limit.get()) >= 0) return {};
    // expm1(z)-z starts with z^2/2, log1p(z)-z with -z^2/2.
    // When x^2=y^2, their first nonzero real correction is opposite x.
    // The x versus y^2 test also certifies the sign of the imaginary
    // correction and bounds both relative tails by 10^-precision.
    const bool exponential = function == LMMC_NUMERIC_EXPM1;
    const bool above = !equal && ((positive == exponential) != nx);
    auto real = relative_bound(work, u, above);
    auto imaginary = relative_bound(work, v, nx != exponential);
    if (nx) real = work.negative(real);
    if (ny) imaginary = work.negative(imaginary);
    return complex_enclosure{std::move(real), std::move(imaginary)};
}

complex_enclosure log1p_complex(Work &work, lmmc_numeric_real_view_t x,
    lmmc_numeric_real_view_t y, Execution &execution) {
    const bool ny = lmmc_decimal_sign(y.numerator) != 0;
    const bool yzero = lmmc_decimal_is_zero(y.numerator) != 0;
    auto one = work.integer(1);
    auto minus_one = work.negate(x.denominator ? x.denominator : one.lo.get());
    const int order = work.compare(x.numerator, minus_one.get());
    auto argument = work.ratio(x.numerator, x.denominator);
    if (yzero && order > 0) {
        auto minus_half = work.negate(work.small(5, -1).get());
        if (work.compare(argument.hi.get(), minus_half.get()) <= 0) {
            auto sum = work.add(work.point(x.numerator),
                                work.point(x.denominator ? x.denominator : one.lo.get()));
            auto real = work.monotone(lmmc_decimal_ln_q, sum);
            if (x.denominator)
                real = work.subtract(real, work.monotone(lmmc_decimal_ln_q, work.point(x.denominator)));
            return {std::move(real), zero_with_sign(work, ny)};
        }
        return {lmmc_decimal_is_zero(x.numerator) ? work.point(x.numerator) : signed_log1p(work, argument),
                zero_with_sign(work, ny)};
    }
    // Subtract the exact input numerators before rounding their quotient.
    auto shift = work.add(work.point(x.numerator),
                          work.point(x.denominator ? x.denominator : one.lo.get()));
    if (x.denominator) shift = work.divide(shift, work.point(x.denominator));
    if (order < 0) shift = work.negative(shift);
    auto yn = ny ? work.negate(y.numerator) : work.copy(y.numerator);
    auto v = work.ratio(yn.get(), y.denominator);
    Interval real;
    auto zero = work.small(0);
    if (exact_complex_component(LMMC_NUMERIC_LOG1P, x, y, zero.get(), false, execution)) {
        real = work.integer(0);
    } else {
        auto bound = work.absolute_bound(argument);
        auto half = work.small(5, -1);
        auto three = work.small(3);
        const bool near_unit = work.compare(bound.get(), three.get()) <= 0 &&
            work.compare(v.hi.get(), one.hi.get()) <= 0 &&
            (work.compare(shift.lo.get(), half.get()) >= 0 || work.compare(v.lo.get(), half.get()) >= 0);
        if (near_unit) {
            // |1+z|^2-1=x(x+2)+y^2 retains a tiny real logarithm.
            auto twice_d = work.multiply(work.integer(2),
                work.point(x.denominator ? x.denominator : one.lo.get()));
            auto plus_two = work.add(work.point(x.numerator), twice_d);
            if (x.denominator) plus_two = work.divide(plus_two, work.point(x.denominator));
            auto gap = work.add(work.multiply(argument, plus_two), work.multiply(v, v));
            if (work.compare(gap.lo.get(), zero.get()) <= 0 && work.compare(gap.hi.get(), zero.get()) >= 0 &&
                exact_linear_square_zero(x, y, 2, execution))
                gap = work.multiply(argument, argument);
            real = work.divide(signed_log1p(work, gap), work.integer(2));
        } else {
            const auto scale = std::max(order == 0 ? adjusted(v.hi.get()) : adjusted(shift.hi.get()),
                                        yzero ? adjusted(shift.hi.get()) : adjusted(v.hi.get()));
            auto a = bounded_scale(work, shift, -scale), b = bounded_scale(work, v, -scale);
            auto radius = hypot_interval(work, a, b);
            if (work.compare(radius.lo.get(), zero.get()) <= 0) throw Refine{};
            real = work.add(work.monotone(lmmc_decimal_ln_q, radius),
                work.multiply(signed_integer(work, scale), work.monotone(lmmc_decimal_ln_q, work.integer(10))));
        }
    }
    auto imaginary = angle_interval(work, shift, v, order < 0, ny);
    return {std::move(real), std::move(imaginary)};
}

complex_enclosure elementary_interval(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y, Execution &execution) {
    if (lmmc_decimal_is_zero(x.numerator) && lmmc_decimal_is_zero(y.numerator) &&
        function != LMMC_NUMERIC_ACOSH) {
        if (function == LMMC_NUMERIC_SEC || function == LMMC_NUMERIC_COSH)
            return {work.integer(1), zero_with_sign(work,
                lmmc_decimal_sign(x.numerator) != lmmc_decimal_sign(y.numerator))};
        return {work.point(x.numerator), work.point(y.numerator)};
    }
    if (function == LMMC_NUMERIC_EXPM1 || function == LMMC_NUMERIC_LOG1P) {
        auto small = small_shifted(work, function, x, y, execution);
        if (small) return std::move(*small);
    }
    if (function == LMMC_NUMERIC_TAN || function == LMMC_NUMERIC_COT ||
        function == LMMC_NUMERIC_SEC || function == LMMC_NUMERIC_CSC)
        return trigonometric_quotient(work, function, x, y);
    if (function == LMMC_NUMERIC_LOG1P) return log1p_complex(work, x, y, execution);
    if (function == LMMC_NUMERIC_EXPM1) {
        if (lmmc_decimal_is_zero(y.numerator))
            return {expm1_interval(work, work.ratio(x.numerator, x.denominator)), work.point(y.numerator)};
        auto exponential = complex_interval(work, LMMC_NUMERIC_EXP, x, y, execution);
        auto radial_argument = work.ratio(x.numerator, x.denominator);
        auto bound = work.absolute_bound(radial_argument);
        auto half = work.small(5, -1);
        if (work.compare(bound.get(), half.get()) > 0) {
            exponential.real = work.subtract(exponential.real, work.integer(1));
            return exponential;
        }
        auto argument = work.ratio(y.numerator, y.denominator);
        auto sine = trig_interval(work, work.divide(argument, work.integer(2)), false);
        auto cosine = trig_interval(work, argument, true);
        auto radial = expm1_interval(work, radial_argument);
        exponential.real = work.subtract(work.multiply(radial, cosine),
                                         work.multiply(work.integer(2), work.multiply(sine, sine)));
        return exponential;
    }
    if (function == LMMC_NUMERIC_ACOSH) {
        // acosh(z)=i*acos(z) above the cut, -i*acos(z) below it.
        auto value = complex_interval(work, LMMC_NUMERIC_ACOS, x, y, execution);
        if (lmmc_decimal_sign(y.numerator))
            return {std::move(value.imaginary), work.negative(value.real)};
        return {work.negative(value.imaginary), std::move(value.real)};
    }
    auto minus_y = work.negate(y.numerator);
    const lmmc_numeric_real_view_t rotated{minus_y.get(), y.denominator};
    lmmc_numeric_function_t circular;
    switch (function) {
    case LMMC_NUMERIC_SINH: circular = LMMC_NUMERIC_SIN; break;
    case LMMC_NUMERIC_COSH: circular = LMMC_NUMERIC_COS; break;
    case LMMC_NUMERIC_TANH: circular = LMMC_NUMERIC_TAN; break;
    case LMMC_NUMERIC_ASINH: circular = LMMC_NUMERIC_ASIN; break;
    case LMMC_NUMERIC_ATANH: circular = LMMC_NUMERIC_ATAN; break;
    default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
    // sinh/asinh/tanh/atanh(z)=-i*f(i*z); cosh(z)=cos(i*z).
    auto value = circular == LMMC_NUMERIC_TAN ? trigonometric_quotient(work, circular, rotated, x) :
        complex_interval(work, circular, rotated, x, execution);
    if (function == LMMC_NUMERIC_COSH) return value;
    return {std::move(value.imaginary), work.negative(value.real)};
}

void elementary_domain(Work &work, lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t x, lmmc_numeric_real_view_t y, bool real_only) {
    const bool xzero = lmmc_decimal_is_zero(x.numerator) != 0;
    const bool yzero = lmmc_decimal_is_zero(y.numerator) != 0;
    if ((function == LMMC_NUMERIC_COT || function == LMMC_NUMERIC_CSC) && xzero && yzero)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    if (!yzero) return;
    auto one = work.small(1);
    const auto *d = x.denominator ? x.denominator : one.get();
    if (function == LMMC_NUMERIC_ACOSH && real_only && work.compare(x.numerator, d) < 0)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    if (function == LMMC_NUMERIC_ATANH) {
        auto magnitude = lmmc_decimal_sign(x.numerator) ? work.negate(x.numerator) : work.copy(x.numerator);
        const int order = work.compare(magnitude.get(), d);
        if (order == 0 || (real_only && order > 0)) throw Failure{LMMC_NUMERIC_DOMAIN};
    }
    if (function == LMMC_NUMERIC_LOG1P) {
        auto minus_one = work.negate(d);
        const int order = work.compare(x.numerator, minus_one.get());
        if (order == 0 || (real_only && order < 0)) throw Failure{LMMC_NUMERIC_DOMAIN};
    }
}

} // namespace
} // namespace lmmc::numeric

static lmmc_numeric_result_t real_result(const lmmc_numeric_function_t &function,
    lmmc_numeric_real_view_t input, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    const auto kind = enum_value(function);
    if (kind >= LMMC_NUMERIC_ERF && kind <= LMMC_NUMERIC_LI)
        return certified::special_real(function, input, context);
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        if (infinite_atan(function, input)) {
            auto target = context->decimal;
            Work initial(target.precision, execution);
            auto one = initial.small(1);
            validate_view({one.get(), input.denominator}, execution);
            auto precision = target.precision;
            for (;;) {
                Work work(precision, execution);
                auto angle = work.divide(pi_interval(work), work.integer(2));
                if (lmmc_decimal_sign(input.numerator)) angle = work.negative(angle);
                const auto result = work.publish_open(angle, target);
                if (result.code == LMMC_NUMERIC_OK) return result;
                precision = increased(precision);
            }
        }
        validate_view(input, execution);
        auto target = context->decimal;
        const auto precision = target.precision;
        const auto *numerator = input.numerator, *denominator = input.denominator;
        Work initial(precision, execution);
        if (kind > LMMC_NUMERIC_LOG1P)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        const bool zero = lmmc_decimal_is_zero(numerator) != 0;
        if (function >= LMMC_NUMERIC_TAN && function <= LMMC_NUMERIC_LOG1P) {
            auto imaginary = initial.small(0);
            const lmmc_numeric_real_view_t y{imaginary.get(), nullptr};
            elementary_domain(initial, function, input, y, true);
            auto working_precision = precision;
            for (;;) {
                Work work(working_precision, execution, true);
                try {
                    auto value = elementary_interval(work, function, input, y, execution);
                    const bool open = work.compare(value.real.lo.get(), value.real.hi.get()) != 0;
                    const auto result = open ? work.publish_open(value.real, target) : work.publish(value.real, target);
                    if (result.code == LMMC_NUMERIC_OK) return result;
                } catch (const Refine &) {
                }
                working_precision = increased(working_precision);
            }
        }
        if (function == LMMC_NUMERIC_ASIN || function == LMMC_NUMERIC_ACOS || function == LMMC_NUMERIC_ATAN) {
            const bool negative = lmmc_decimal_sign(numerator) != 0;
            auto magnitude = negative ? initial.negate(numerator) : initial.copy(numerator);
            auto one = initial.small(1);
            const int order = initial.compare(magnitude.get(), denominator ? denominator : one.get());
            if (function != LMMC_NUMERIC_ATAN && order > 0) throw Failure{LMMC_NUMERIC_DOMAIN};
            const bool exact = (zero && function != LMMC_NUMERIC_ACOS) ||
                (function == LMMC_NUMERIC_ACOS && !negative && order == 0);
            auto working_precision = precision;
            for (;;) {
                Work work(working_precision, execution);
                auto value = inverse_interval(work, function, {magnitude.get(), denominator}, negative, order);
                const auto result = exact ? work.publish(value, target) : work.publish_open(value, target);
                if (result.code == LMMC_NUMERIC_OK) return result;
                working_precision = increased(working_precision);
            }
        }
        if ((function == LMMC_NUMERIC_LN || function == LMMC_NUMERIC_LOG10) &&
            (zero || lmmc_decimal_sign(numerator)))
            throw Failure{LMMC_NUMERIC_DOMAIN};
        if (function == LMMC_NUMERIC_SQRT && !zero && lmmc_decimal_sign(numerator))
            throw Failure{LMMC_NUMERIC_DOMAIN};
        if (function == LMMC_NUMERIC_ABS) {
            auto magnitude = lmmc_decimal_sign(numerator) ? initial.negate(numerator) : initial.copy(numerator);
            auto result = initial.make();
            execution.step(denominator ?
                product(1 + lmmc_decimal_digits(numerator) / 19, 1 + lmmc_decimal_digits(denominator) / 19) :
                lmmc_decimal_digits(numerator));
            std::uint32_t status = 0;
            const int ok = denominator ? lmmc_decimal_divide_q(result.get(), magnitude.get(), denominator, &target, &status) :
                lmmc_decimal_finalize_q(result.get(), magnitude.get(), &target, &status);
            decimal_checked(ok, status);
            if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
                throw Failure{LMMC_NUMERIC_RANGE, status};
            execution.coefficient(result.get());
            return {LMMC_NUMERIC_OK, status, result.release()};
        }
        if (zero) {
            if (function == LMMC_NUMERIC_SIN || function == LMMC_NUMERIC_SQRT)
                return initial.publish(initial.point(numerator), target);
            if (function == LMMC_NUMERIC_COS || function == LMMC_NUMERIC_EXP)
                return initial.publish(initial.integer(1), target);
        }
        Unary operation = nullptr;
        switch (function) {
        case LMMC_NUMERIC_EXP: operation = lmmc_decimal_exp_q; break;
        case LMMC_NUMERIC_LN: operation = lmmc_decimal_ln_q; break;
        case LMMC_NUMERIC_LOG10: operation = lmmc_decimal_log10_q; break;
        case LMMC_NUMERIC_SQRT: operation = lmmc_decimal_sqrt_q; break;
        case LMMC_NUMERIC_SIN: case LMMC_NUMERIC_COS: break;
        default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
        const bool scaled_logarithm = denominator &&
            (function == LMMC_NUMERIC_LN || function == LMMC_NUMERIC_LOG10) &&
            certified::ratio_scale(input) <= LMMC_DECIMAL_MIN_EMIN;
        auto working_precision = precision;
        if (!operation) {
            auto exponent = lmmc_decimal_exponent(numerator) +
                static_cast<std::int64_t>(lmmc_decimal_digits(numerator));
            if (denominator) exponent -= lmmc_decimal_exponent(denominator) +
                static_cast<std::int64_t>(lmmc_decimal_digits(denominator)) - 1;
            if (exponent > 0) {
                if (exponent > LMMC_DECIMAL_MAX_PRECISION - working_precision) resource();
                working_precision += exponent;
            }
        }
        for (;;) {
            Work work(working_precision, execution);
            lmmc_numeric_result_t result{};
            if (operation) {
                auto bounds = scaled_logarithm ? logarithm_ratio(work, operation, numerator, denominator) :
                    work.monotone(operation, work.ratio(numerator, denominator));
                result = work.publish(bounds, target);
                if (function == LMMC_NUMERIC_SQRT && result.code == LMMC_NUMERIC_NONCONVERGENCE) {
                    if (exact_linear_square_zero(input, {bounds.lo.get(), nullptr}, -1, execution))
                        result = work.publish(work.point(bounds.lo.get()), target);
                    else if (exact_linear_square_zero(input, {bounds.hi.get(), nullptr}, -1, execution))
                        result = work.publish(work.point(bounds.hi.get()), target);
                    else
                        result = work.publish_open(bounds, target);
                }
            } else {
                auto argument = work.ratio(numerator, denominator);
                result = trigonometric(work, argument, function == LMMC_NUMERIC_COS, target);
            }
            if (result.code == LMMC_NUMERIC_OK) return result;
            working_precision = increased(working_precision);
        }
    });
}

lmmc_numeric_result_t lmmc_numeric_real_q(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t input, const lmmc_numeric_context_t *context) {
    return real_result(function, input, context);
}

lmmc_numeric_result_t lmmc_numeric_pi_q(const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        auto target = context->decimal;
        auto working_precision = target.precision;
        for (;;) {
            Work work(working_precision, execution);
            const auto result = work.publish(pi_interval(work), target);
            if (result.code == LMMC_NUMERIC_OK) return result;
            working_precision = increased(working_precision);
        }
    });
}

lmmc_numeric_result_t lmmc_numeric_log10_phase_q(const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        auto target = context->decimal;
        auto working_precision = target.precision;
        for (;;) {
            Work work(working_precision, execution);
            auto pi = pi_interval(work), ten = work.integer(10);
            auto logarithm = work.monotone(lmmc_decimal_ln_q, ten);
            auto phase = work.divide(pi, logarithm);
            const auto result = work.publish(phase, target);
            if (result.code == LMMC_NUMERIC_OK) return result;
            working_precision = increased(working_precision);
        }
    });
}

lmmc_numeric_complex_result_t lmmc_numeric_real_principal_q(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t input, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_complex_result_t>([&]() -> lmmc_numeric_complex_result_t {
        Execution execution(context);
        if (!infinite_atan(function, input)) validate_view(input, execution);
        const auto kind = enum_value(function);
        if (kind >= LMMC_NUMERIC_TAN && kind <= LMMC_NUMERIC_LI && kind != LMMC_NUMERIC_LOG_GAMMA) {
            auto zero = execution.make();
            return lmmc_numeric_complex_q(function, input, {zero.get(), nullptr}, context);
        }
        if (kind == LMMC_NUMERIC_ASIN || kind == LMMC_NUMERIC_ACOS) {
            auto target = context->decimal;
            Work initial(target.precision, execution);
            const bool negative = lmmc_decimal_sign(input.numerator) != 0;
            auto magnitude = negative ? initial.negate(input.numerator) : initial.copy(input.numerator);
            auto one = initial.small(1);
            if (initial.compare(magnitude.get(), input.denominator ? input.denominator : one.get()) > 0) {
                auto precision = target.precision;
                for (;;) {
                    Work work(precision, execution);
                    auto imaginary = acosh_positive(work, {magnitude.get(), input.denominator});
                    auto real = work.integer(0);
                    if (function == LMMC_NUMERIC_ASIN) {
                        real = work.divide(pi_interval(work), work.integer(2));
                        if (negative) real = work.negative(real);
                    } else {
                        if (negative) real = pi_interval(work);
                        imaginary = work.negative(imaginary);
                    }
                    const auto result = publish_pair(work, real, imaginary, target,
                        function == LMMC_NUMERIC_ASIN || negative, true);
                    if (result.code == LMMC_NUMERIC_OK) return result;
                    precision = increased(precision);
                }
            }
        }
        const bool extended = lmmc_decimal_sign(input.numerator) && !lmmc_decimal_is_zero(input.numerator) &&
            (kind == LMMC_NUMERIC_SQRT || kind == LMMC_NUMERIC_LN || kind == LMMC_NUMERIC_LOG10);
        Decimal magnitude;
        if (extended) {
            magnitude = execution.make();
            execution.step(lmmc_decimal_digits(input.numerator));
            std::uint32_t flags = 0;
            const int ok = lmmc_decimal_copy_abs_q(magnitude.get(), input.numerator, &flags);
            decimal_checked(ok, flags);
            input.numerator = magnitude.get();
        }
        const auto component = real_result(function, input, context);
        Decimal real(component.value);
        if (component.code != LMMC_NUMERIC_OK) throw Failure{component.code, component.status};
        std::uint32_t status = component.status;
        Decimal imaginary;
        if (extended && function != LMMC_NUMERIC_SQRT) {
            const auto phase = function == LMMC_NUMERIC_LN ? lmmc_numeric_pi_q(context) :
                                                             lmmc_numeric_log10_phase_q(context);
            imaginary.reset(phase.value);
            if (phase.code != LMMC_NUMERIC_OK) throw Failure{phase.code, phase.status};
            status |= phase.status;
        } else {
            imaginary = execution.make();
            std::uint32_t flags = 0;
            const int ok = lmmc_decimal_finalize_q(imaginary.get(), imaginary.get(), &context->decimal, &flags);
            decimal_checked(ok, flags);
            if (function == LMMC_NUMERIC_ACOS) {
                execution.step();
                const int negated = lmmc_decimal_copy_negate_q(imaginary.get(), imaginary.get(), &flags);
                decimal_checked(negated, flags);
            }
            status |= flags;
            if (extended) std::swap(real, imaginary);
        }
        return {LMMC_NUMERIC_OK, status, real.release(), imaginary.release()};
    });
}

lmmc_numeric_complex_result_t lmmc_numeric_real_power_q(lmmc_numeric_real_view_t base,
    lmmc_numeric_real_view_t exponent, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_complex_result_t>([&]() -> lmmc_numeric_complex_result_t {
        Execution execution(context);
        validate_view(base, execution);
        validate_view(exponent, execution);
        auto target = context->decimal;
        Work initial(target.precision, execution);
        const bool zero = lmmc_decimal_is_zero(base.numerator) != 0;
        const bool zero_exponent = lmmc_decimal_is_zero(exponent.numerator) != 0;
        if (zero && (zero_exponent || lmmc_decimal_sign(exponent.numerator)))
            throw Failure{LMMC_NUMERIC_DOMAIN};
        if (zero || zero_exponent) {
            auto real = initial.integer(zero ? 0 : 1);
            if (zero && lmmc_decimal_sign(base.numerator)) {
                const auto phase = power_exponent(exponent, execution);
                if (lmmc_decimal_is_zero(phase.remainder.get()) && phase.odd)
                    real = initial.negative(real);
            }
            return publish_pair(initial, real, initial.integer(0), target);
        }
        const bool negative = lmmc_decimal_sign(base.numerator) != 0;
        auto magnitude = negative ? initial.negate(base.numerator) : initial.copy(base.numerator);
        base.numerator = magnitude.get();
        const auto phase = power_exponent(exponent, execution);
        const bool integral = lmmc_decimal_is_zero(phase.remainder.get()) != 0;
        auto working_precision = target.precision;
        for (;;) {
            Work work(working_precision, execution);
            auto radius = power_magnitude(work, base, exponent, phase);
            auto real = work.integer(0), imaginary = work.integer(0);
            if (!negative || integral) {
                real = negative && phase.odd ? work.negative(radius) : std::move(radius);
            } else if (phase.half) {
                imaginary = phase.odd != (lmmc_decimal_sign(phase.remainder.get()) != 0) ?
                    work.negative(radius) : std::move(radius);
            } else {
                if (phase.fraction) {
                    // Scale the radius before squaring: its square need not
                    // fit Decimal's exponent range although both components do.
                    const auto scale = adjusted(radius.hi.get());
                    auto coefficient = scale_interval(work, radius, -scale);
                    auto squared = work.multiply(coefficient, coefficient);
                    auto factor = phase.fraction == 4 ? work.small(5, -1) : work.small(75, -2);
                    auto component = work.monotone(lmmc_decimal_sqrt_q,
                        work.multiply(squared, work.point(factor.get())));
                    component = scale_interval(work, component, scale);
                    if (work.compare(component.lo.get(), component.hi.get()) != 0) {
                        auto candidate = certified_power(work, component, base, phase,
                            lmmc_decimal_sign(exponent.numerator) != 0, factor.get());
                        if (candidate) component = work.point(candidate.get());
                    }
                    if (phase.fraction == 4) {
                        real = {work.copy(component.lo.get()), work.copy(component.hi.get())};
                        imaginary = std::move(component);
                    } else {
                        auto half = work.small(5, -1);
                        real = work.multiply(radius, work.point(half.get()));
                        imaginary = std::move(component);
                        if (phase.fraction == 6) std::swap(real, imaginary);
                    }
                    if (lmmc_decimal_sign(phase.remainder.get())) imaginary = work.negative(imaginary);
                } else {
                    auto reduced = work.ratio(phase.remainder.get(), phase.divisor.get());
                    auto pi = pi_interval(work);
                    auto angle = work.multiply(reduced, pi);
                    auto cosine = taylor(work, angle, true), sine = taylor(work, angle, false);
                    real = work.multiply(radius, cosine);
                    imaginary = work.multiply(radius, sine);
                }
                if (phase.odd) {
                    real = work.negative(real);
                    imaginary = work.negative(imaginary);
                }
            }
            const auto result = publish_pair(work, real, imaginary, target);
            if (result.code == LMMC_NUMERIC_OK) return result;
            working_precision = increased(working_precision);
        }
    });
}

lmmc_numeric_result_t lmmc_numeric_arg_q(lmmc_numeric_real_view_t real,
    lmmc_numeric_real_view_t imaginary, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        validate_view(real, execution);
        validate_view(imaginary, execution);
        if (lmmc_decimal_is_zero(real.numerator) && lmmc_decimal_is_zero(imaginary.numerator))
            throw Failure{LMMC_NUMERIC_DOMAIN};
        const bool negative_x = lmmc_decimal_sign(real.numerator) != 0;
        const bool negative_y = lmmc_decimal_sign(imaginary.numerator) != 0;
        auto target = context->decimal;
        auto precision = target.precision;
        for (;;) {
            Work work(precision, execution, true);
            try {
                auto x = negative_x ? work.negate(real.numerator) : work.copy(real.numerator);
                auto y = negative_y ? work.negate(imaginary.numerator) : work.copy(imaginary.numerator);
                auto angle = scaled_angle(work, magnitude_ratio(work, {x.get(), real.denominator}),
                    magnitude_ratio(work, {y.get(), imaginary.denominator}), negative_x, negative_y);
                const auto result = work.publish(angle, target);
                if (result.code == LMMC_NUMERIC_OK) return result;
            } catch (const Refine &) {
            }
            precision = increased(precision);
        }
    });
}

lmmc_numeric_complex_result_t lmmc_numeric_complex_q(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_complex_result_t>([&]() -> lmmc_numeric_complex_result_t {
        Execution execution(context);
        validate_view(real, execution);
        validate_view(imaginary, execution);
        const auto kind = enum_value(function);
        if (kind > LMMC_NUMERIC_LI || kind == LMMC_NUMERIC_LOG_GAMMA)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        const bool real_zero = lmmc_decimal_is_zero(real.numerator) != 0;
        const bool imaginary_zero = lmmc_decimal_is_zero(imaginary.numerator) != 0;
        if ((function == LMMC_NUMERIC_LN || function == LMMC_NUMERIC_LOG10) &&
            real_zero && imaginary_zero) throw Failure{LMMC_NUMERIC_DOMAIN};
        auto target = context->decimal;
        Work initial(target.precision, execution);
        const bool special = kind >= LMMC_NUMERIC_ERF;
        if (special && imaginary_zero && kind < LMMC_NUMERIC_EI &&
            !(kind == LMMC_NUMERIC_LAMBERT_W_MINUS_ONE && lmmc_decimal_sign(imaginary.numerator))) {
            auto result = certified::special_real(function, real, context);
            Decimal value(result.value);
            if (result.code == LMMC_NUMERIC_OK) {
                const bool decreasing = kind == LMMC_NUMERIC_ERFC || kind == LMMC_NUMERIC_ELLIPTIC_E ||
                    kind == LMMC_NUMERIC_LAMBERT_W_MINUS_ONE;
                auto zero = zero_with_sign(initial, decreasing != (lmmc_decimal_sign(imaginary.numerator) != 0));
                return {LMMC_NUMERIC_OK, result.status, value.release(), zero.lo.release()};
            }
            if (result.code != LMMC_NUMERIC_DOMAIN ||
                (kind != LMMC_NUMERIC_LAMBERT_W && kind != LMMC_NUMERIC_LAMBERT_W_MINUS_ONE &&
                 kind != LMMC_NUMERIC_ELLIPTIC_E && kind != LMMC_NUMERIC_ELLIPTIC_K))
                throw Failure{result.code, result.status};
        }
        if (!special && function >= LMMC_NUMERIC_TAN)
            elementary_domain(initial, function, real, imaginary, false);
        if (function == LMMC_NUMERIC_ATAN && real_zero) {
            auto magnitude = lmmc_decimal_sign(imaginary.numerator) ?
                initial.negate(imaginary.numerator) : initial.copy(imaginary.numerator);
            auto one = initial.small(1);
            if (initial.compare(magnitude.get(), imaginary.denominator ? imaginary.denominator : one.get()) == 0)
                throw Failure{LMMC_NUMERIC_DOMAIN};
        }
        auto precision = target.precision + (special ? 16 : 0);
        if (function == LMMC_NUMERIC_SIN || function == LMMC_NUMERIC_COS || function == LMMC_NUMERIC_EXP) {
            const auto input = function == LMMC_NUMERIC_EXP ? imaginary : real;
            const auto scale = adjusted(input.numerator) -
                (input.denominator ? adjusted(input.denominator) : 0) + 1;
            if (scale > 0) {
                if (scale > LMMC_DECIMAL_MAX_PRECISION - precision) resource();
                precision += scale;
            }
        }
        for (;;) {
            Work work(precision, execution, true);
            try {
                auto value = special ? certified::special_complex(work, function, real, imaginary) :
                    function >= LMMC_NUMERIC_TAN ?
                    elementary_interval(work, function, real, imaginary, execution) :
                    complex_interval(work, function, real, imaginary, execution);
                // Nonzero elementary components at rational complex inputs
                // are strict here; algebraic paths first certify endpoints
                // and target-grid candidates, including exact ties.
                const bool real_open = work.compare(value.real.lo.get(), value.real.hi.get()) != 0;
                const bool imaginary_open = work.compare(value.imaginary.lo.get(), value.imaginary.hi.get()) != 0;
                const auto result = publish_pair(work, value.real, value.imaginary, target,
                                                real_open, imaginary_open);
                if (result.code == LMMC_NUMERIC_OK) return result;
            } catch (const Refine &) {
            }
            precision = increased(precision);
        }
    });
}
