#include "certified_real.hpp"

namespace lmmc::numeric::certified {
namespace {

Interval erf_series(Work &work, const Interval &x, const Interval &square,
                    const Interval &root_pi, const Interval &epsilon) {
    auto one = work.integer(1);
    auto twice_square = work.multiply(work.integer(2), square);
    auto term = Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    auto sum = Interval{work.copy(x.lo.get()), work.copy(x.hi.get())};
    for (std::uint64_t n = 0;; ++n) {
        work.term(n + 1);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 3) / 2) resource();
        auto ratio = work.divide(twice_square, work.integer(2 * n + 3));
        auto next = work.multiply(term, ratio);
        if (work.compare(ratio.hi.get(), one.lo.get()) < 0) {
            // DLMF 7.6.2: all terms are positive and successive ratios decrease.
            // The omitted tail is strictly between zero and next/(1-ratio).
            auto tail = work.divide(next, work.subtract(one, ratio));
            auto tolerance = work.multiply(sum, epsilon);
            if (work.compare(tail.hi.get(), tolerance.lo.get()) <= 0) {
                sum.hi = work.binary(lmmc_decimal_add_q, sum.hi.get(), tail.hi.get(),
                                     LMMC_DECIMAL_ROUND_CEILING);
                auto factor = work.divide(work.integer(2), root_pi);
                auto decay = work.monotone(lmmc_decimal_exp_q, work.negative(square));
                return work.multiply(work.multiply(sum, factor), decay);
            }
        }
        sum = work.add(sum, next);
        term = std::move(next);
    }
}

Interval erfc_fraction(Work &work, const Interval &x, const Interval &square,
                       const Interval &root_pi) {
    auto one = work.integer(1), two = work.integer(2);
    auto twice_x = work.multiply(two, x);
    auto epsilon_value = work.small(1, -std::max<std::int64_t>(1, work.precision() / 2));
    auto epsilon = work.point(epsilon_value.get());
    Decimal previous_width;
    for (std::uint64_t depth = 1;; depth *= 2) {
        work.term(depth);
        if (depth == std::numeric_limits<std::uint64_t>::max()) resource();
        auto bound = work.divide(work.integer(depth + 1), twice_x);
        Interval tail{work.small(0), std::move(bound.hi)};
        // DLMF 7.9.1, equivalent form 1/(x+(1/2)/(x+1/(x+...))).
        // At level depth+1 the true tail lies strictly in (0,(depth+1)/(2x)).
        for (std::uint64_t k = depth; k != 0; --k) {
            work.term(k);
            tail = work.divide(work.integer(k), work.multiply(two, work.add(x, tail)));
        }
        auto fraction = work.divide(one, work.add(x, tail));
        auto width = work.binary(lmmc_decimal_subtract_q, fraction.hi.get(), fraction.lo.get(),
                                 LMMC_DECIMAL_ROUND_CEILING);
        auto tolerance = work.multiply(fraction, epsilon);
        if (work.compare(width.get(), tolerance.lo.get()) <= 0 ||
            (previous_width && work.compare(width.get(), previous_width.get()) >= 0)) {
            // Stagnation only ends this enclosure attempt; the caller refines
            // precision unless these strict bounds certify final rounding.
            auto decay = work.monotone(lmmc_decimal_exp_q, work.negative(square));
            return work.multiply(work.divide(fraction, root_pi), decay);
        }
        previous_width = std::move(width);
        if (depth > std::numeric_limits<std::uint64_t>::max() / 2) resource();
    }
}

} // namespace

Interval error_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input) {
    if (lmmc_decimal_is_zero(input.numerator))
        return function == LMMC_NUMERIC_ERF ? work.point(input.numerator) : work.integer(1);

    const bool negative = lmmc_decimal_sign(input.numerator);
    const auto scale = ratio_scale(input);
    // |erf(x)| < 2|x| < 2*10^(scale+1) < one tenth of the target minimum.
    if (function == LMMC_NUMERIC_ERF && scale <= work.target_etiny() - 3)
        throw FinalUnderflow{negative};
    auto one = work.integer(1);
    auto epsilon_value = work.small(1, -work.precision());
    auto epsilon = work.point(epsilon_value.get());
    if (function == LMMC_NUMERIC_ERFC && scale <= -work.precision() - 2) {
        // 0 < erf(|x|) < 2|x| < 2*10^(scale+1) < epsilon.
        // Enclose the bounded image without materializing the tiny quotient.
        Interval correction{work.small(0), std::move(epsilon.hi)};
        return negative ? work.add(one, correction) : work.subtract(one, correction);
    }
    const auto limiting_image = [&] {
        Interval tail{work.small(0), std::move(epsilon.hi)};
        auto result = function == LMMC_NUMERIC_ERF ? work.subtract(one, tail) :
            work.subtract(work.integer(2), tail);
        return negative && function == LMMC_NUMERIC_ERF ? work.negative(result) : std::move(result);
    };
    Decimal tail_cutoff;
    if (function == LMMC_NUMERIC_ERF || negative) {
        tail_cutoff = work.small(static_cast<std::uint64_t>(work.precision()) + 1);
        // The decade bound certifies the tail before rounding a huge quotient.
        if (scale > static_cast<std::int64_t>(lmmc_decimal_digits(tail_cutoff.get())))
            return limiting_image();
    } else if (scale > 10) throw FinalUnderflow{};

    auto value = work.ratio(input.numerator, input.denominator);
    auto x = negative ? work.negative(value) : std::move(value);
    auto zero = work.small(0);
    if (work.compare(x.lo.get(), zero.get()) <= 0) throw Refine{};

    if (tail_cutoff && work.compare(x.lo.get(), tail_cutoff.get()) >= 0) {
        // Mills' bound gives 0 < erfc(x) < exp(-x*x) < 10^-precision.
        return limiting_image();
    }

    if (function == LMMC_NUMERIC_ERFC && !negative) {
        // x >= 3*10^9 implies x*x > 3*(1-MIN_ETINY), hence erfc(x)
        // < exp(-x*x) < 10^(MIN_ETINY-1), since ln(10) < 3.
        constexpr std::uint64_t cutoff = UINT64_C(3000000000);
        constexpr auto exponent_bound = UINT64_C(3) *
            static_cast<std::uint64_t>(1 - LMMC_DECIMAL_MIN_ETINY);
        static_assert(cutoff > exponent_bound / cutoff);
        auto limit = work.integer(cutoff);
        if (work.compare(x.lo.get(), limit.hi.get()) >= 0) throw FinalUnderflow{};
    }

    auto root_pi = work.monotone(lmmc_decimal_sqrt_q, pi_interval(work));
    if (work.compare(x.hi.get(), epsilon.lo.get()) < 0) {
        // 1-x*x < exp(-t*t) < 1 for 0<t<x. Avoid squaring tiny x.
        auto leading = work.divide(work.multiply(work.integer(2), x), root_pi);
        auto lower = work.multiply(leading, work.subtract(one, epsilon));
        Interval result{std::move(lower.lo), std::move(leading.hi)};
        if (negative) result = work.negative(result);
        return function == LMMC_NUMERIC_ERF ? std::move(result) : work.subtract(one, result);
    }

    auto square = work.multiply(x, x);
    auto cutoff = work.integer(static_cast<std::uint64_t>(std::max<std::int64_t>(4, work.precision() / 4)));
    if (work.compare(square.hi.get(), cutoff.lo.get()) <= 0) {
        auto result = erf_series(work, x, square, root_pi, epsilon);
        if (negative) result = work.negative(result);
        return function == LMMC_NUMERIC_ERF ? std::move(result) : work.subtract(one, result);
    }
    auto tail = erfc_fraction(work, x, square, root_pi);
    if (function == LMMC_NUMERIC_ERFC)
        return negative ? work.subtract(work.integer(2), tail) : std::move(tail);
    auto result = work.subtract(one, tail);
    return negative ? work.negative(result) : std::move(result);
}

} // namespace lmmc::numeric::certified
