#include "certified_real.hpp"

namespace lmmc::numeric::certified {
namespace {
enum class equation { positive, negative, positive_log, negative_log, lower_log };

Interval residual(Work &work, equation equation, const Interval &t, const Interval &a) {
    if (equation == equation::positive || equation == equation::negative) {
        auto exponential = equation == equation::positive ? work.monotone(lmmc_decimal_exp_q, t) :
            work.monotone(lmmc_decimal_exp_q, work.negative(t));
        return work.subtract(work.multiply(t, exponential), a);
    }
    auto logarithm = work.monotone(lmmc_decimal_ln_q, t);
    if (equation == equation::positive_log) return work.subtract(work.add(t, logarithm), a);
    if (equation == equation::negative_log) return work.subtract(work.subtract(logarithm, t), a);
    return work.subtract(work.subtract(t, logarithm), a);
}

Interval derivative(Work &work, equation equation, const Interval &t, const Interval &one) {
    if (equation == equation::positive)
        return work.multiply(work.monotone(lmmc_decimal_exp_q, t), work.add(one, t));
    if (equation == equation::negative)
        return work.multiply(work.monotone(lmmc_decimal_exp_q, work.negative(t)), work.subtract(one, t));
    auto reciprocal = work.divide(one, t);
    if (equation == equation::positive_log) return work.add(one, reciprocal);
    if (equation == equation::negative_log) return work.subtract(reciprocal, one);
    return work.subtract(one, reciprocal);
}

void branch_bracket(Work &work, const Interval &logarithm, bool lower, Interval &bracket) {
    const auto one = work.integer(1);
    const auto delta = work.subtract(logarithm, one);
    if (lmmc_decimal_sign(delta.lo.get()) || lmmc_decimal_is_zero(delta.lo.get())) return;
    const auto twice = work.multiply(work.integer(2), delta);
    const auto root = work.monotone(lmmc_decimal_sqrt_q, twice);
    const auto shifted = work.add(delta,
        work.monotone(lmmc_decimal_sqrt_q, work.add(work.multiply(delta, delta), twice)));
    // Integrate u/(1+u) or u/(1-u) between zero and |t-1|.
    auto bottom = lower ? work.add(one, root) : work.subtract(one, root);
    auto top = lower ? work.add(one, shifted) : work.subtract(one, work.divide(twice, shifted));
    if (work.compare(bottom.lo.get(), bracket.lo.get()) > 0) bracket.lo = std::move(bottom.lo);
    if (work.compare(top.hi.get(), bracket.hi.get()) < 0) bracket.hi = std::move(top.hi);
}

// Every starting endpoint is strict. Bisection uses certified residual signs;
// interval Newton uses the mean value theorem, widened before intersection.
Interval solve(Work &work, equation equation, const Interval &a, Interval bracket) {
    const auto zero = work.small(0);
    const auto one = work.integer(1);
    const auto two = work.integer(2);
    for (;;) {
        work.term(0);
        auto sum = work.binary(lmmc_decimal_add_q, bracket.lo.get(), bracket.hi.get(), LMMC_DECIMAL_ROUND_FLOOR);
        auto middle = work.binary(lmmc_decimal_divide_q, sum.get(), two.lo.get(), LMMC_DECIMAL_ROUND_FLOOR);
        if (work.compare(middle.get(), bracket.lo.get()) <= 0 ||
            work.compare(middle.get(), bracket.hi.get()) >= 0) return bracket;
        Interval point{work.copy(middle.get()), std::move(middle)};
        auto value = residual(work, equation, point, a);
        bool changed = false;
        if (work.compare(value.hi.get(), zero.get()) < 0) {
            bracket.lo = work.copy(point.lo.get());
            changed = true;
        } else if (work.compare(value.lo.get(), zero.get()) > 0) {
            bracket.hi = work.copy(point.hi.get());
            changed = true;
        }
        auto slope = derivative(work, equation, bracket, one);
        if (work.compare(slope.lo.get(), zero.get()) > 0) {
            auto next = work.subtract(point, work.divide(value, slope));
            const auto adjusted = lmmc_decimal_exponent(bracket.hi.get()) +
                static_cast<std::int64_t>(lmmc_decimal_digits(bracket.hi.get())) - 1;
            auto radius = work.small(1, adjusted - work.precision() + 1);
            next = work.widen(next, radius.get());
            if (work.compare(next.lo.get(), bracket.lo.get()) > 0) {
                bracket.lo = std::move(next.lo);
                changed = true;
            }
            if (work.compare(next.hi.get(), bracket.hi.get()) < 0) {
                bracket.hi = std::move(next.hi);
                changed = true;
            }
            auto width = work.binary(lmmc_decimal_subtract_q, bracket.hi.get(), bracket.lo.get(),
                                     LMMC_DECIMAL_ROUND_CEILING);
            auto tolerance = work.small(2, adjusted - work.precision() + 1);
            if (work.compare(width.get(), tolerance.get()) <= 0) return bracket;
        }
        if (!changed) return bracket;
    }
}
} // namespace

Interval lambert_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input) {
    const bool lower = function == LMMC_NUMERIC_LAMBERT_W_MINUS_ONE;
    if (lmmc_decimal_is_zero(input.numerator)) {
        if (lower) throw Failure{LMMC_NUMERIC_DOMAIN};
        return work.point(input.numerator);
    }
    const bool negative = lmmc_decimal_sign(input.numerator);
    if (lower && !negative) throw Failure{LMMC_NUMERIC_DOMAIN};
    const auto scale = ratio_scale(input);
    if (negative && scale >= 1) throw Failure{LMMC_NUMERIC_DOMAIN};
    // For |x|<1/4, |W0(x)|<2|x|<2*10^(scale+1).
    if (!lower && scale <= work.target_etiny() - 3) throw FinalUnderflow{negative};
    const auto one = work.integer(1);
    const auto two = work.integer(2);
    const bool logarithmic = (lower && scale <= -2) || (!negative && scale >= 2);
    auto a = logarithmic ? log_magnitude_ratio(work, input) :
        work.ratio(input.numerator, input.denominator);
    if (!logarithmic && negative) a = work.negative(a);
    if (negative && !logarithmic) {
        const auto boundary = work.monotone(lmmc_decimal_exp_q, work.negative(one));
        if (work.compare(a.lo.get(), boundary.hi.get()) > 0) throw Failure{LMMC_NUMERIC_DOMAIN};
        if (work.compare(a.hi.get(), boundary.lo.get()) >= 0) throw Refine{};
    }
    Interval bracket;
    equation equation;
    if (lower) {
        // With L=-log(-x)>1, 1<t<2L brackets t-log(t)=L.
        if (!logarithmic) a = work.monotone(lmmc_decimal_ln_q, a);
        a = work.negative(a);
        auto upper = work.multiply(two, a);
        bracket = {work.small(1), std::move(upper.hi)};
        branch_bracket(work, a, true, bracket);
        equation = equation::lower_log;
    } else if (negative && work.compare(a.hi.get(), work.small(25, -2).get()) > 0) {
        // On (0,1), log(t)-t is increasing; -W0(x) lies in (-x,1).
        bracket = {work.copy(a.lo.get()), work.small(1)};
        a = work.monotone(lmmc_decimal_ln_q, a);
        branch_bracket(work, work.negative(a), false, bracket);
        equation = equation::negative_log;
    } else if (!negative && (logarithmic || work.compare(a.lo.get(), one.lo.get()) >= 0)) {
        // W0(x)>1/2, and W0(x)<log(x)+1 for x>=1.
        auto bottom = work.small(5, -1);
        if (!logarithmic) a = work.monotone(lmmc_decimal_ln_q, a);
        auto top = work.add(a, one);
        bracket = {std::move(bottom), std::move(top.hi)};
        equation = equation::positive_log;
    } else if (negative) {
        auto top = work.multiply(two, a);
        bracket = {work.copy(a.lo.get()), std::move(top.hi)};
        equation = equation::negative;
    } else {
        if (work.compare(a.hi.get(), one.hi.get()) > 0) throw Refine{};
        auto bottom = work.divide(a, work.add(one, a));
        bracket = {std::move(bottom.lo), work.copy(a.hi.get())};
        equation = equation::positive;
    }
    auto result = solve(work, equation, a, std::move(bracket));
    return negative ? work.negative(result) : std::move(result);
}
} // namespace lmmc::numeric::certified
