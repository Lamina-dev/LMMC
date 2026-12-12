#include "certified_real.hpp"

namespace lmmc::numeric::certified {
namespace {

Interval zeta_tail(Work &work) {
    // Integral test: 0 < zeta(s)-1 < 2^-s (1+2/(s-1)) for s>1.
    return work.add(work.integer(1), {work.small(0), work.small(1, -work.precision())});
}

Interval positive_zeta(Work &work, const Interval &s) {
    auto one = work.integer(1), two = work.integer(2);
    const auto precision = static_cast<std::uint64_t>(work.precision());
    auto cutoff = work.small(4 * precision + 2);
    if (work.compare(s.lo.get(), cutoff.get()) >= 0) return zeta_tail(work);

    auto exponent = work.negative(s);
    const bool point = work.compare(s.lo.get(), s.hi.get()) == 0;
    const auto inverse_power = [&](const Interval &base) {
        if (point) return work.power(base.lo.get(), exponent.lo.get());
        auto logarithm = work.monotone(lmmc_decimal_ln_q, base);
        return work.monotone(lmmc_decimal_exp_q, work.multiply(exponent, logarithm));
    };
    auto second = inverse_power(two);
    auto divisor = work.subtract(one, work.multiply(two, second));
    const bool negative = lmmc_decimal_sign(divisor.hi.get());
    if (negative) divisor = work.negative(divisor);
    if (lmmc_decimal_sign(divisor.lo.get()) || lmmc_decimal_is_zero(divisor.lo.get()))
        throw Refine{};

    // For s>0, eta(s) is the expectation of 1/(1+u), u=exp(-Gamma(s,1)).
    // Replace it by (1-Q(u)/Q(-1))/(1+u), Q(u)=T_n(1-2u). Since |Q|<=1
    // on [0,1], the strict error is <1/T_n(3) < 2/5^n. The j-th moment
    // of u is (j+1)^-s. Form the polynomial coefficients from the high
    // end, normalizing the leading coefficient's magnitude to one.
    const auto n = 3 * precision / 2 + 2;
    auto coefficient = work.integer(1), weight = work.integer(1), sum = work.integer(0);
    for (std::uint64_t k = n; k != 0; --k) {
        work.term(k);
        auto term = k == 1 ? Interval{} : work.multiply(weight,
            k == 2 ? std::move(second) : inverse_power(work.integer(k)));
        const auto &value = k == 1 ? weight : term;
        sum = k % 2 ? work.add(sum, value) : work.subtract(sum, value);
        // |q_(k-1)/q_k| = k(2k-1) / (2(n+k-1)(n-k+1)).
        auto numerator = work.multiply(work.integer(k), work.integer(2 * k - 1));
        auto denominator = work.multiply(work.integer(2 * (n + k - 1)), work.integer(n - k + 1));
        coefficient = work.multiply(coefficient, work.divide(numerator, denominator));
        weight = work.add(weight, coefficient);
    }
    // coefficient is now |q_0| in the same normalization as Q(-1).
    auto eta = work.divide(work.widen(sum, coefficient.hi.get()), weight);
    auto result = work.divide(eta, divisor);
    return negative ? work.negative(result) : std::move(result);
}

} // namespace

Interval zeta_function(Work &work, lmmc_numeric_real_view_t input) {
    auto one = work.integer(1);
    if (work.compare(input.numerator, input.denominator ? input.denominator : one.lo.get()) == 0)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    const bool negative = lmmc_decimal_sign(input.numerator);
    const auto scale = ratio_scale(input);
    if (lmmc_decimal_is_zero(input.numerator) || scale <= -work.precision() - 2) {
        auto half = work.negative(work.divide(one, work.integer(2)));
        if (lmmc_decimal_is_zero(input.numerator)) return half;
        // Integration by parts gives eta(s)=E[(1+exp(-T))^-2] for
        // T~Gamma(1+s,1). The integrand is increasing and 1-Lipschitz;
        // gamma additivity gives |eta(s)-1/2| <= |s|. For |s|<.1 this
        // puts zeta(s) strictly within 3|s| of -1/2, on the opposite side.
        Interval delta{work.small(0), work.small(1, -work.precision())};
        return negative ? work.add(half, delta) : work.subtract(half, delta);
    }
    if (scale > 20) {
        if (!negative) return zeta_tail(work);
        // x=-s>10^20. The exact nonzero distance to 2Z is at least
        // 10^(-MAX_EMAX-1), also a lower bound on |sin(pi*x/2)|.
        // Integrating over [x,x+1] gives Gamma(1+x) > x^x exp(-x-1);
        // even after division by pi*(2*pi)^x the result overflows.
        throw Failure{LMMC_NUMERIC_RANGE,
            LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
    }
    auto s = work.ratio(input.numerator, input.denominator);
    if (!negative) return positive_zeta(work, s);

    // The trivial zeros were removed using the exact ratio before rounding.
    // For x=-s>0 use zeta(-x) = -sin(pi*x/2) Gamma(1+x) zeta(1+x) /
    // (pi (2*pi)^x). Combine the factors in log space before exponentiating.
    auto pi = pi_interval(work), two = work.integer(2);
    auto sine = trig_interval(work, work.multiply(work.divide(pi, two), s), false);
    const bool below = lmmc_decimal_sign(sine.hi.get());
    if (below) sine = work.negative(sine);
    if (lmmc_decimal_sign(sine.lo.get()) || lmmc_decimal_is_zero(sine.lo.get())) throw Refine{};
    auto x = work.negate(input.numerator);
    auto logarithm = gamma_function(work, LMMC_NUMERIC_LOG_GAMMA, {x.get(), input.denominator});
    logarithm = work.add(logarithm, log_magnitude_ratio(work, input));
    logarithm = work.add(logarithm, work.multiply(s,
        work.monotone(lmmc_decimal_ln_q, work.multiply(two, pi))));
    auto factor = work.multiply(work.divide(sine, pi), positive_zeta(work, work.subtract(one, s)));
    if (lmmc_decimal_sign(factor.lo.get()) || lmmc_decimal_is_zero(factor.lo.get())) throw Refine{};
    logarithm = work.add(logarithm, work.monotone(lmmc_decimal_ln_q, factor));
    auto result = work.monotone(lmmc_decimal_exp_q, logarithm);
    return below ? work.negative(result) : std::move(result);
}

Interval elliptic_integral(Work &work, lmmc_numeric_function_t function, lmmc_numeric_real_view_t input) {
    const bool second = function == LMMC_NUMERIC_ELLIPTIC_E;
    auto one = work.integer(1), two = work.integer(2);
    const auto *denominator = input.denominator ? input.denominator : one.lo.get();
    const auto order = work.compare(input.numerator, denominator);
    if (order > 0 || (!second && order == 0)) throw Failure{LMMC_NUMERIC_DOMAIN};
    if (order == 0) return one;
    if (lmmc_decimal_is_zero(input.numerator)) return work.divide(pi_interval(work), two);
    if (ratio_scale(input) <= -work.precision() - 2) {
        // Both integrands differ from one by less than |m| for |m| < .1.
        auto epsilon = work.small(1, -work.precision());
        return work.widen(work.divide(pi_interval(work), two), epsilon.get());
    }

    // Start the AGM at 1/2 and sqrt(1-m)/2 to keep squares in range
    // even for the largest negative parameter. For m>0 subtract before
    // dividing so a rounded quotient cannot erase the distance to the pole.
    const bool negative = lmmc_decimal_sign(input.numerator);
    auto four = work.integer(4);
    auto quarter = work.divide(one, four);
    auto numerator = negative ? work.point(input.numerator) :
        work.subtract(work.point(denominator), work.point(input.numerator));
    auto complement = work.divide(numerator, four);
    if (input.denominator) complement = work.divide(complement, work.point(denominator));
    if (negative) complement = work.subtract(quarter, complement);
    auto a = work.divide(one, two), b = work.monotone(lmmc_decimal_sqrt_q, complement);
    if (negative) std::swap(a, b);
    auto correction = second ? work.divide(work.add(quarter, complement), two) : Interval{};
    auto weight = second ? work.integer(1) : Interval{};
    Decimal previous;
    for (std::uint64_t n = 0;; ++n) {
        work.term(n + 1);
        auto gap = work.subtract(a, b);
        if (lmmc_decimal_sign(gap.lo.get())) gap.lo = work.small(0);
        // b <= AGM <= a. At working precision the enclosure eventually
        // stops shrinking; only the caller decides if rounding is certified.
        const bool done = lmmc_decimal_is_zero(gap.hi.get()) ||
            (previous && work.compare(gap.hi.get(), previous.get()) >= 0);
        if (second) {
            // E/(4K) = (2-m)/8-sum 2^n c_n^2 with c_n=(a_n-b_n)/2.
            // c_(n+1) <= c_n/2, so the omitted sum is at most twice its
            // first term, including when the starting means were exchanged.
            auto c = work.divide(gap, two);
            auto term = work.multiply(weight, work.multiply(c, c));
            if (done) {
                auto lower = work.subtract(correction, work.multiply(two, term));
                correction.lo = std::move(lower.lo);
            } else {
                correction = work.subtract(correction, term);
                weight = work.multiply(weight, two);
            }
        }
        if (done) {
            Interval mean{std::move(b.lo), std::move(a.hi)};
            auto ratio = work.divide(pi_interval(work), mean);
            return second ? work.multiply(ratio, correction) : work.divide(ratio, four);
        }
        previous = std::move(gap.hi);
        auto arithmetic = work.divide(work.add(a, b), two);
        b = work.monotone(lmmc_decimal_sqrt_q, work.multiply(a, b));
        a = std::move(arithmetic);
    }
}

} // namespace lmmc::numeric::certified
