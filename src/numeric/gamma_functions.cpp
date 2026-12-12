#include "certified_real.hpp"
#include "decimal_arithmetic.hpp"

namespace lmmc::numeric::certified {
namespace {

Interval copy(Work &work, const Interval &value) {
    return {work.copy(value.lo.get()), work.copy(value.hi.get())};
}

bool is(Work &work, const Interval &value, std::uint64_t n) {
    auto integer = work.small(n);
    return work.compare(value.lo.get(), integer.get()) == 0 &&
        work.compare(value.hi.get(), integer.get()) == 0;
}

std::uint64_t small_integer(Work &work, const Interval &value) {
    if (work.compare(value.lo.get(), value.hi.get()) != 0) return 0;
    const auto limit = static_cast<std::uint64_t>(work.precision()) * 2 + 8;
    auto bound = work.small(limit);
    if (work.compare(value.lo.get(), bound.get()) > 0) return 0;
    auto integral = work.integral(value.lo.get());
    if (work.compare(value.lo.get(), integral.get()) != 0) return 0;
    work.term(1);
    std::uint64_t n = 0;
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_get_u64_q(&n, integral.get(), &status);
    checked(ok, status);
    return n;
}

Interval log1p(Work &work, const Interval &value) {
    // 2 atanh(x/(2+x)) retains small x even when 1+x rounds to one.
    return work.multiply(work.integer(2), inverse_series(work,
        work.divide(value, work.add(work.integer(2), value)), true));
}

class stirling {
public:
    explicit stirling(Work &work)
        : work_(work), tangent_(Allocator<Interval>(work.allocator())),
          factorial_(work.integer(1)), fourth_power_(work.integer(4)),
          epsilon_(work.small(1, -work.precision())) {
        tangent_.push_back(work.integer(1));
    }

    Interval correction(const Interval &x, bool psi = false) {
        // Bound the tail before forming a reciprocal that may underflow.
        auto large = work_.small(1, work_.precision());
        if (work_.compare(x.lo.get(), large.get()) >= 0)
            return work_.widen(work_.integer(0), epsilon_.get());
        auto inverse = work_.divide(work_.integer(1), x);
        auto square = work_.multiply(inverse, inverse);
        auto power = psi ? copy(work_, square) : copy(work_, inverse);
        auto sum = work_.integer(0);
        for (std::uint64_t n = 1;; ++n) {
            work_.term(n);
            auto term = work_.multiply(coefficient(n), power);
            if (psi) term = work_.multiply(term, work_.integer(2 * n - 1));
            // DLMF 5.11(ii): positive-real Stirling remainders have the
            // first omitted term's sign and no greater magnitude. Doubling
            // its upper bound makes both returned endpoints strict.
            if (work_.compare(term.hi.get(), epsilon_.get()) <= 0) {
                auto radius = work_.multiply(term, work_.integer(2));
                return work_.widen(sum, radius.hi.get());
            }
            sum = (n % 2 != 0) != psi ? work_.add(sum, term) : work_.subtract(sum, term);
            power = work_.multiply(power, square);
            if (n >= static_cast<std::uint64_t>(work_.precision()) + 8) throw Refine{};
        }
    }

    Interval logarithm(const Interval &input, bool psi = false) {
        auto x = copy(work_, input);
        auto shift = work_.integer(psi ? 0 : 1);
        auto threshold = work_.small(static_cast<std::uint64_t>(work_.precision()) + 8);
        for (std::uint64_t n = 0; work_.compare(x.lo.get(), threshold.get()) < 0; ++n) {
            work_.term(n + 1);
            shift = psi ? work_.add(shift, work_.divide(work_.integer(1), x)) :
                work_.multiply(shift, x);
            x = work_.add(x, work_.integer(1));
        }
        auto logarithm = work_.monotone(lmmc_decimal_ln_q, x);
        auto half = work_.divide(work_.integer(1), work_.integer(2));
        if (psi) {
            auto large = work_.small(1, work_.precision());
            if (work_.compare(x.lo.get(), large.get()) >= 0) {
                // 0 < log(x)-psi(x) < 1/x for positive x.
                auto lower = work_.subtract(logarithm, work_.point(epsilon_.get()));
                return work_.subtract({std::move(lower.lo), std::move(logarithm.hi)}, shift);
            }
            auto main = work_.subtract(logarithm, work_.divide(half, x));
            return work_.subtract(work_.add(main, correction(x, true)), shift);
        }
        auto main = work_.subtract(work_.multiply(work_.subtract(x, half), logarithm), x);
        main = work_.add(main, constant());
        main = work_.add(main, correction(x));
        return work_.subtract(main, work_.monotone(lmmc_decimal_ln_q, shift));
    }

    Interval constant() {
        if (!constant_.lo) constant_ = work_.divide(
            work_.monotone(lmmc_decimal_ln_q, work_.multiply(work_.integer(2), pi_interval(work_))),
            work_.integer(2));
        return copy(work_, constant_);
    }

private:
    Interval coefficient(std::uint64_t n) {
        // tan(z)=sum t_n*z^(2n-1), tan'=1+tan^2. All operations in
        // (2n-1)t_n=sum t_k*t_(n-k) are positive: unlike Bernoulli's
        // subtractive recurrence, increasing n does not lose precision.
        while (tangent_.size() < n) {
            const auto m = static_cast<std::uint64_t>(tangent_.size()) + 1;
            work_.term(m);
            auto next = work_.integer(0);
            for (std::uint64_t k = 1; k < m; ++k) {
                work_.term(k);
                next = work_.add(next, work_.multiply(tangent_[static_cast<std::size_t>(k - 1)],
                    tangent_[static_cast<std::size_t>(m - k - 1)]));
            }
            tangent_.push_back(work_.divide(next, work_.integer(2 * m - 1)));
        }
        // Each correction restarts at n=1, but shares the tangent table.
        if (n == 1) {
            factorial_ = work_.integer(1);
            fourth_power_ = work_.integer(4);
        } else {
            factorial_ = work_.multiply(factorial_, work_.integer(2 * n - 3));
            factorial_ = work_.multiply(factorial_, work_.integer(2 * n - 2));
            fourth_power_ = work_.multiply(fourth_power_, work_.integer(4));
        }
        auto numerator = work_.multiply(tangent_[static_cast<std::size_t>(n - 1)], factorial_);
        auto denominator = work_.multiply(fourth_power_, work_.subtract(fourth_power_, work_.integer(1)));
        return work_.divide(numerator, denominator);
    }

    Work &work_;
    std::vector<Interval, Allocator<Interval>> tangent_;
    Interval factorial_;
    Interval fourth_power_;
    Decimal epsilon_;
    Interval constant_;
};

void positive(Work &work, const Interval &value) {
    auto zero = work.small(0);
    if (work.compare(value.hi.get(), zero.get()) <= 0) throw Failure{LMMC_NUMERIC_DOMAIN};
    if (work.compare(value.lo.get(), zero.get()) <= 0) throw Refine{};
}

Interval reciprocal(Work &work, lmmc_numeric_real_view_t input) {
    if (input.denominator) return work.ratio(input.denominator, input.numerator);
    return work.divide(work.integer(1), work.point(input.numerator));
}

Interval integer_beta(Work &work, std::uint64_t n, const Interval &b) {
    auto result = work.divide(work.integer(1), b);
    for (std::uint64_t k = 1; k < n; ++k) {
        work.term(k);
        result = work.multiply(result, work.divide(work.integer(k),
            work.add(b, work.integer(k))));
    }
    // Keep each factor bounded instead of materializing b(b+1)... .
    return result;
}

} // namespace

Interval gamma_stirling_correction(Work &work, const Interval &input) {
    return stirling(work).correction(input);
}

Interval gamma_function(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t source) {
    const auto scale = ratio_scale(source);
    if (function == LMMC_NUMERIC_DIGAMMA && scale > work.precision() + 2) {
        auto epsilon = work.small(1, -work.precision());
        auto logarithm = log_magnitude_ratio(work, source);
        auto lower = work.subtract(logarithm, work.point(epsilon.get()));
        return {std::move(lower.lo), std::move(logarithm.hi)};
    }
    if (scale < -work.precision() - 2) {
        if (function == LMMC_NUMERIC_LOG_GAMMA) {
            auto epsilon = work.small(1, -work.precision());
            // Gamma(x)=Gamma(1+x)/x and -2x < log Gamma(1+x) < 0
            // for 0<x<.1. The quotient itself need not be representable.
            auto logarithm = work.negative(log_magnitude_ratio(work, source));
            auto lower = work.subtract(logarithm, work.point(epsilon.get()));
            return {std::move(lower.lo), std::move(logarithm.hi)};
        }
        auto inverse = reciprocal(work, source);
        if (function == LMMC_NUMERIC_DIGAMMA) inverse = work.negative(inverse);
        auto lower = work.subtract(inverse, work.integer(1));
        return {std::move(lower.lo), std::move(inverse.hi)};
    }
    auto input = work.ratio(source.numerator, source.denominator);
    positive(work, input);
    if (function == LMMC_NUMERIC_LOG_GAMMA && (is(work, input, 1) || is(work, input, 2)))
        return work.integer(0);
    if (function == LMMC_NUMERIC_GAMMA) {
        const auto n = small_integer(work, input);
        if (n) {
            auto result = work.integer(1);
            for (std::uint64_t k = 2; k < n; ++k) {
                work.term(k);
                result = work.multiply(result, work.integer(k));
            }
            return result;
        }
        auto half = work.small(5, -1);
        if (work.compare(input.lo.get(), half.get()) == 0 &&
            work.compare(input.hi.get(), half.get()) == 0)
            return work.monotone(lmmc_decimal_sqrt_q, pi_interval(work));
    }
    auto epsilon = work.small(1, -work.precision());
    if (function != LMMC_NUMERIC_LOG_GAMMA && work.compare(input.hi.get(), epsilon.get()) < 0) {
        auto inverse = reciprocal(work, source);
        // For 0<x<.1, 1/x-1 < Gamma(x) < 1/x and
        // -1/x-1 < psi(x) < -1/x. These avoid resolving 1+tiny x.
        if (function == LMMC_NUMERIC_DIGAMMA) inverse = work.negative(inverse);
        auto lower = work.subtract(inverse, work.integer(1));
        return {std::move(lower.lo), std::move(inverse.hi)};
    }
    stirling stirling(work);
    auto result = stirling.logarithm(input, function == LMMC_NUMERIC_DIGAMMA);
    return function == LMMC_NUMERIC_GAMMA ? work.monotone(lmmc_decimal_exp_q, result) : std::move(result);
}

Interval reflected_gamma(Work &work, lmmc_numeric_real_view_t input, const exponent_parts &phase) {
    const bool negative = phase.odd != (lmmc_decimal_sign(phase.remainder.get()) != 0);
    const auto scale = ratio_scale(input);
    // For t > 10^20, Gamma(1+t) > exp(t). The reduced nonzero distance
    // to an integer is at least 10^-MAX_PRECISION, and |sin(pi*t)| >= 2*dist.
    if (scale > 20) throw FinalUnderflow{negative};
    if (scale < -work.precision() - 2) {
        // Convexity between 1/2 and 1 gives 1 < Gamma(1-t) < 1+2t.
        auto magnitude = work.negate(input.numerator);
        auto inverse = work.negative(reciprocal(work, {magnitude.get(), input.denominator}));
        auto lower = work.subtract(inverse, work.integer(2));
        return {std::move(lower.lo), std::move(inverse.hi)};
    }
    // Reduce modulo two before rounding the input. Even when x rounds
    // to a pole, the exact remainder retains the distance and its side.
    auto pi = pi_interval(work);
    if (!phase.half) {
        auto reduced = work.ratio(phase.remainder.get(), phase.divisor.get());
        if (lmmc_decimal_sign(phase.remainder.get())) reduced = work.negative(reduced);
        auto sine = trig_interval(work, work.multiply(pi, reduced), false);
        if (lmmc_decimal_sign(sine.lo.get()) || lmmc_decimal_is_zero(sine.lo.get())) throw Refine{};
        pi = work.divide(pi, sine);
    }
    auto reflected = work.subtract(work.integer(1), work.ratio(input.numerator, input.denominator));
    auto logarithm = work.subtract(work.monotone(lmmc_decimal_ln_q, pi), stirling(work).logarithm(reflected));
    auto result = work.monotone(lmmc_decimal_exp_q, logarithm);
    return negative ? work.negative(result) : std::move(result);
}

Interval beta_function(Work &work, lmmc_numeric_real_view_t left_source, lmmc_numeric_real_view_t right_source) {
    auto left_scale = ratio_scale(left_source), right_scale = ratio_scale(right_source);
    if (left_scale > right_scale) {
        std::swap(left_scale, right_scale);
        std::swap(left_source, right_source);
    }
    auto epsilon = work.small(1, -work.precision());
    auto one = work.integer(1);
    auto exponent = work.integer(static_cast<std::uint64_t>(-(LMMC_DECIMAL_MIN_ETINY + 1)) + 2);
    auto limit = work.multiply(work.integer(3), exponent);
    // Both shapes exceed 10^20, so the integrand bound 4^(1-min(a,b))
    // is already below the global minimum subnormal.
    if (left_scale > 20) throw FinalUnderflow{};
    if (left_scale < -work.precision() - 24) {
        auto inverse = reciprocal(work, left_source);
        const auto order = work.compare(right_source.numerator,
            right_source.denominator ? right_source.denominator : one.lo.get());
        if (order > 0) {
            // 0 < 1/a-B(a,b) < 1+log(b); the raw logarithm stays finite.
            auto radius = work.add(one, log_magnitude_ratio(work, right_source));
            auto lower = work.subtract(inverse, radius);
            return {std::move(lower.lo), std::move(inverse.hi)};
        }
        if (order < 0) {
            auto other_inverse = reciprocal(work, right_source);
            auto sum = work.add(inverse, other_inverse);
            if (right_scale < -work.precision() - 2) {
                // B(a,b)=B(a,b+1)+B(a+1,b); each deficit is <2.
                auto lower = work.subtract(sum, work.integer(4));
                return {std::move(lower.lo), std::move(sum.hi)};
            }
            return {std::move(inverse.lo), std::move(sum.hi)};
        }
    }
    if (right_scale > 2 * std::max<std::int64_t>(left_scale, 0) + work.precision() + 8) {
        auto a = work.ratio(left_source.numerator, left_source.denominator);
        const auto n = small_integer(work, a);
        if (n && right_scale < LMMC_DECIMAL_MAX_EMAX - 2)
            return integer_beta(work, n, work.ratio(right_source.numerator, right_source.denominator));
        // Integrating log(t)-1/t < psi(t) < log(t) over [b,b+a]
        // bounds |log B(a,b)-log Gamma(a)+a log(b)| by (a+1)^2/b.
        auto main = work.subtract(gamma_function(work, LMMC_NUMERIC_LOG_GAMMA, left_source),
            work.multiply(a, log_magnitude_ratio(work, right_source)));
        const auto order = work.compare(a.lo.get(), one.hi.get());
        Interval result;
        // Convexity of log Gamma places the correction below zero for
        // a>1, above zero for 0<a<1; retain those strict boundary sides.
        if (order > 0) {
            auto lower = work.subtract(main, work.point(epsilon.get()));
            result = {std::move(lower.lo), std::move(main.hi)};
        } else if (work.compare(a.hi.get(), one.lo.get()) < 0) {
            auto upper = work.add(main, work.point(epsilon.get()));
            result = {std::move(main.lo), std::move(upper.hi)};
        } else throw Refine{};
        auto negative_limit = work.negative(limit);
        if (work.compare(result.hi.get(), negative_limit.lo.get()) < 0) throw FinalUnderflow{};
        return work.monotone(lmmc_decimal_exp_q, result);
    }
    auto left = work.ratio(left_source.numerator, left_source.denominator);
    auto right = work.ratio(right_source.numerator, right_source.denominator);
    positive(work, left);
    positive(work, right);
    const Interval *a = &left, *b = &right;
    if (work.compare(a->lo.get(), b->lo.get()) > 0) {
        std::swap(a, b);
        std::swap(left_source, right_source);
    }
    auto half = work.small(5, -1);
    if (work.compare(a->lo.get(), half.get()) == 0 && work.compare(a->hi.get(), half.get()) == 0 &&
        work.compare(b->lo.get(), half.get()) == 0 && work.compare(b->hi.get(), half.get()) == 0)
        return pi_interval(work);

    auto large_shape = work.add(one, limit);
    // If both shapes exceed m>=1, the beta integrand is bounded by
    // [t(1-t)]^(m-1)<=4^(1-m). ln(4)>1 and ln(10)<3 suffice here.
    if (work.compare(a->lo.get(), large_shape.hi.get()) > 0) throw FinalUnderflow{};
    if (work.compare(a->hi.get(), epsilon.get()) < 0) {
        auto inverse = reciprocal(work, left_source);
        if (work.compare(b->lo.get(), one.hi.get()) > 0) {
            // 0 < 1/a-B(a,b) < 1+log(b), from the beta integral.
            auto radius = work.add(one, work.monotone(lmmc_decimal_ln_q, *b));
            auto lower = work.subtract(inverse, radius);
            auto relative = work.multiply(*a, radius);
            if (work.compare(relative.hi.get(), epsilon.get()) < 0)
                return {std::move(lower.lo), std::move(inverse.hi)};
        } else if (work.compare(b->hi.get(), one.lo.get()) < 0) {
            auto other_inverse = reciprocal(work, right_source);
            auto sum = work.add(inverse, other_inverse);
            if (work.compare(b->hi.get(), epsilon.get()) < 0) {
                // B(a,b)=B(a,b+1)+B(a+1,b); bound both deficits.
                auto radius = work.integer(4);
                auto lower = work.subtract(sum, radius);
                if (work.compare(lower.lo.get(), inverse.lo.get()) < 0)
                    lower.lo = work.copy(inverse.lo.get());
                if (work.compare(lower.lo.get(), other_inverse.lo.get()) < 0)
                    lower.lo = work.copy(other_inverse.lo.get());
                return {std::move(lower.lo), std::move(sum.hi)};
            }
            return {std::move(inverse.lo), std::move(sum.hi)};
        }
    }
    if (const auto n = small_integer(work, *a)) return integer_beta(work, n, *b);
    if (const auto n = small_integer(work, *b)) return integer_beta(work, n, *a);

    stirling stirling(work);
    auto y = copy(work, *b);
    auto shift = work.integer(0);
    auto threshold = work.small(static_cast<std::uint64_t>(work.precision()) + 8);
    for (std::uint64_t n = 0; work.compare(y.lo.get(), threshold.get()) < 0; ++n) {
        work.term(n + 1);
        shift = work.add(shift, log1p(work, work.divide(*a, y)));
        y = work.add(y, one);
    }
    const auto logarithm = work.monotone(lmmc_decimal_ln_q, y);
    const auto ratio_logarithm = log1p(work, work.divide(*a, y));
    const auto half_interval = work.divide(one, work.integer(2));
    Interval result;
    if (work.compare(a->lo.get(), threshold.get()) >= 0) {
        // Combine Stirling's leading terms before evaluation. In particular,
        // never subtract log Gamma(b) from log Gamma(a+b) for huge b.
        result = work.multiply(work.subtract(*a, half_interval), work.monotone(lmmc_decimal_ln_q, *a));
        result = work.add(result, work.add(stirling.constant(), stirling.correction(*a)));
    } else result = work.add(stirling.logarithm(*a), *a);
    result = work.subtract(result, work.multiply(*a, logarithm));
    auto factor = work.add(y, work.subtract(*a, half_interval));
    result = work.subtract(result, work.multiply(factor, ratio_logarithm));
    result = work.add(result, stirling.correction(y));
    result = work.subtract(result, stirling.correction(work.add(*a, y)));
    result = work.add(result, shift);
    // ln(10)<3, so this also proves the stronger bound required by the
    // shared final-underflow publisher without evaluating exp out of range.
    limit = work.negative(limit);
    if (work.compare(result.hi.get(), limit.lo.get()) < 0) throw FinalUnderflow{};
    return work.monotone(lmmc_decimal_exp_q, result);
}

} // namespace lmmc::numeric::certified
