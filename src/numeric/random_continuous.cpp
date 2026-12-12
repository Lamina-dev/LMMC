#include "random_sampling.hpp"

#include <algorithm>

namespace lmmc::numeric::random {
namespace {

void shift(distribution::Kernel &k, D *out, const D *value, std::int64_t exponent) {
    auto power = k.a.make();
    k.a.integer(power.get(), exponent);
    k.a.execution.step();
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_scaleb_q(out, value, power.get(), &k.context.decimal, &flags);
    k.a.check(ok, flags, out);
}

// Keep the exponent outside Decimal: a ratio of two finite inputs need not
// itself fit the global exponent range.
std::int64_t normalized(distribution::Kernel &k, D *out, lmmc_numeric_real_view_t value) {
    if (Arithmetic::zero(value.numerator)) { k.a.integer(out, 0); return 0; }
    const auto ne = certified::ratio_scale({value.numerator, nullptr});
    const auto de = value.denominator ? certified::ratio_scale({value.denominator, nullptr}) : 0;
    shift(k, out, value.numerator, -ne);
    if (value.denominator) {
        auto denominator = k.a.make();
        shift(k, denominator.get(), value.denominator, -de);
        k.a.divide(out, out, denominator.get());
    }
    const auto adjustment = certified::ratio_scale({out, nullptr});
    if (adjustment) shift(k, out, out, -adjustment);
    return ne - de + adjustment;
}

void align(distribution::Kernel &k, D *value, std::int64_t exponent) {
    if (exponent < -k.context.decimal.precision - 32) k.a.integer(value, 0);
    else shift(k, value, value, exponent);
}

// Marsaglia and Bray, SIAM Review 6 (1964), 260-264,
// doi:10.1137/1006063. Discard the second variate; there is no cached spare.
void standard_normal(Sampler &s, D *out) {
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 5);
    for (;;) {
        a.execution.step();
        s.unit(v[0]); s.unit(v[1]);
        a.multiply(v[0], v[0], k.two.get()); a.subtract(v[0], v[0], k.one.get());
        a.multiply(v[1], v[1], k.two.get()); a.subtract(v[1], v[1], k.one.get());
        a.multiply(v[2], v[0], v[0]); a.fma(v[2], v[1], v[1], v[2]);
        if (Arithmetic::zero(v[2]) || a.compare(v[2], k.one.get()) >= 0) continue;
        k.logarithm(v[3], v[2]); a.multiply(v[3], v[3], k.two.get());
        a.negate(v[3], v[3]); a.divide(v[3], v[3], v[2]);
        a.sqrt(v[4], v[3]); a.multiply(out, v[0], v[4]);
        return;
    }
}

struct gamma_components {
    Decimal base, power, correction;
    std::int64_t exponent = 0, correction_exponent = 0;
    explicit gamma_components(Arithmetic &a) : base(a.make()), power(a.make()), correction(a.make()) {}
};

// Marsaglia and Tsang, ACM TOMS 26 (2000), 363-372,
// doi:10.1145/358407.358414. Store log(Gamma(a+1)) and log(U)/a
// separately for a<1; never exponentiate the boost before forming a ratio.
gamma_components gamma_parts(Sampler &s, lmmc_numeric_real_view_t shape, bool half) {
    auto &k = s.k;
    auto &a = k.a;
    gamma_components result(a);
    Values v(a, 14);
    auto exponent = normalized(k, v[0], shape);
    if (half) {
        a.multiply(v[0], v[0], k.half.get());
        if (a.compare(v[0], k.one.get()) < 0) { shift(k, v[0], v[0], 1); --exponent; }
    }
    const bool boost = exponent < 0;
    const auto margin = k.context.decimal.precision + 32;
    a.integer(result.power.get(), 0);
    a.integer(result.correction.get(), 0);
    k.log_ratio(v[1], shape);
    if (half) { k.logarithm(v[2], k.two.get()); a.subtract(v[1], v[1], v[2]); }
    // Beyond this bound, both the shape correction and the rejection exponent
    // are below the uniform grid gap, even at its largest polar variate.
    const bool large = exponent > 2 * (k.context.decimal.precision - 24);
    if (!large) {
        if (exponent < -margin) a.integer(v[2], 0);
        else shift(k, v[2], v[0], exponent);
        if (boost) a.add(v[2], v[2], k.one.get());
        a.rational(v[3], 1, 3); a.subtract(v[2], v[2], v[3]);
        k.logarithm(v[1], v[2]);
        a.sqrt(v[3], v[2]); a.integer(v[4], 3);
        a.multiply(v[3], v[3], v[4]); a.divide(v[3], k.one.get(), v[3]);
    }
    for (;;) {
        a.execution.step();
        standard_normal(s, v[4]);
        if (large) {
            s.unit(v[5]);
            a.copy(result.base.get(), v[1]);
            a.copy(v[6], v[0]);
            if (exponent % 2) shift(k, v[6], v[6], 1);
            a.sqrt(v[6], v[6]);
            a.divide(result.correction.get(), v[4], v[6]);
            result.correction_exponent = -(exponent / 2);
            // log(G/a) = x/sqrt(a) - (x*x/6+1/3)/a
            // + O((|x|+|x|^3)/a^(3/2)). Keep the second term:
            // a grid variate x can be much smaller than one.
            a.multiply(v[7], v[4], v[4]); a.integer(v[8], 6);
            a.divide(v[7], v[7], v[8]); a.rational(v[8], 1, 3);
            a.add(v[7], v[7], v[8]); a.divide(v[7], v[7], v[0]); a.negate(v[7], v[7]);
            const auto adjustment = certified::ratio_scale({result.correction.get(), nullptr});
            shift(k, result.correction.get(), result.correction.get(), -adjustment);
            result.correction_exponent += adjustment;
            const auto common = std::max(result.correction_exponent, -exponent);
            align(k, result.correction.get(), result.correction_exponent - common);
            align(k, v[7], -exponent - common);
            a.add(result.correction.get(), result.correction.get(), v[7]);
            result.correction_exponent = common;
            break;
        }
        a.multiply(v[5], v[3], v[4]); // t = x/(3 sqrt(d))
        a.add(v[6], k.one.get(), v[5]);
        if (a.compare(v[6], k.zero.get()) <= 0) continue;
        s.unit(v[7]);
        a.multiply(v[8], v[4], v[4]);
        a.multiply(v[9], v[8], v[8]); a.text(v[10], "0.0331");
        a.multiply(v[9], v[9], v[10]); a.subtract(v[9], k.one.get(), v[9]);
        bool accepted = a.compare(v[7], v[9]) < 0;
        if (!accepted) {
            a.abs(v[9], v[5]);
            if (a.compare(v[9], k.half.get()) <= 0) {
                // x^2/2+d(1-v+log(v)), v=(1+t)^3, equals
                // 3d sum(n>=4) (-1)^(n+1)t^n/n. The quadratic
                // and cubic cancellations are algebraic, not rounded.
                a.multiply(v[9], v[5], v[5]); a.multiply(v[9], v[9], v[8]);
                a.integer(v[10], -12); a.divide(v[9], v[9], v[10]);
                a.copy(v[11], v[9]);
                for (std::uint64_t n = 4; ; ++n) {
                    a.execution.step();
                    a.multiply(v[9], v[9], v[5]); a.negate(v[9], v[9]);
                    a.unsigned_integer(v[10], n); a.multiply(v[9], v[9], v[10]);
                    a.unsigned_integer(v[10], n + 1); a.divide(v[9], v[9], v[10]);
                    a.add(v[11], v[11], v[9]);
                    if (k.small(v[9], v[11])) break;
                }
            } else {
                a.multiply(v[9], v[6], v[6]); a.multiply(v[9], v[9], v[6]);
                k.function(v[10], LMMC_NUMERIC_LOG1P, v[5]);
                a.integer(v[11], 3); a.multiply(v[10], v[10], v[11]);
                a.subtract(v[11], k.one.get(), v[9]); a.add(v[11], v[11], v[10]);
                a.multiply(v[11], v[11], v[2]);
                a.multiply(v[12], v[8], k.half.get()); a.add(v[11], v[11], v[12]);
            }
            k.logarithm(v[12], v[7]); accepted = a.compare(v[12], v[11]) < 0;
        }
        if (accepted) {
            k.function(v[9], LMMC_NUMERIC_LOG1P, v[5]); a.integer(v[10], 3);
            a.fma(result.base.get(), v[9], v[10], v[1]);
            break;
        }
    }
    if (boost) {
        s.unit(v[13]); k.logarithm(v[13], v[13]);
        a.divide(result.power.get(), v[13], v[0]); result.exponent = -exponent;
    }
    return result;
}

// Combine powers before clipping. In particular, two individually enormous
// log(U)/shape terms can cancel. The cap exceeds every finite input log-scale
// and every target log-range; it is only used after that cancellation.
void gamma_log(distribution::Kernel &k, D *out, const gamma_components &first,
    const gamma_components *second = nullptr) {
    auto &a = k.a;
    Values v(a, 3);
    a.copy(v[0], first.power.get());
    auto exponent = first.exponent;
    if (second) {
        a.copy(v[1], second->power.get());
        if (Arithmetic::zero(v[0])) exponent = second->exponent;
        const auto other = Arithmetic::zero(v[1]) ? exponent : second->exponent;
        const auto common = std::max(exponent, other);
        align(k, v[0], exponent - common); align(k, v[1], other - common);
        a.subtract(v[0], v[0], v[1]); exponent = common;
        a.subtract(v[2], first.base.get(), second->base.get());
    } else a.copy(v[2], first.base.get());
    if (!Arithmetic::zero(v[0])) {
        const auto adjusted = certified::ratio_scale({v[0], nullptr}) + exponent;
        if (adjusted > 24) a.text(v[0], lmmc_decimal_sign(v[0]) ? "-1e25" : "1e25");
        else if (adjusted < -k.context.decimal.precision - 32) a.integer(v[0], 0);
        else shift(k, v[0], v[0], exponent);
    }
    a.add(out, v[0], v[2]);
    a.copy(v[0], first.correction.get());
    exponent = first.correction_exponent;
    if (second) {
        a.copy(v[1], second->correction.get());
        if (Arithmetic::zero(v[0])) exponent = second->correction_exponent;
        const auto other = Arithmetic::zero(v[1]) ? exponent : second->correction_exponent;
        const auto common = std::max(exponent, other);
        align(k, v[0], exponent - common); align(k, v[1], other - common);
        a.subtract(v[0], v[0], v[1]); exponent = common;
    }
    if (!Arithmetic::zero(v[0])) {
        // At a limiting value retain the side of the infinitesimal. Its
        // magnitude cannot affect target digits, but directed rounding can.
        const auto adjusted = certified::ratio_scale({v[0], nullptr}) + exponent;
        if (adjusted < 20 - k.context.decimal.precision) {
            const bool negative = lmmc_decimal_sign(v[0]) != 0;
            a.copy(v[0], k.epsilon.get());
            if (negative) a.negate(v[0], v[0]);
        } else shift(k, v[0], v[0], exponent);
        a.add(out, out, v[0]);
    }
}

} // namespace

Decimal normal(Sampler &s, lmmc_numeric_real_view_t mean, lmmc_numeric_real_view_t scale) {
    s.positive(scale);
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 4);
    standard_normal(s, v[0]);
    auto se = normalized(k, v[1], scale);
    auto me = normalized(k, v[2], mean);
    a.multiply(v[1], v[1], v[0]);
    if (Arithmetic::zero(v[1])) se = me;
    if (Arithmetic::zero(v[2])) me = se;
    const auto exponent = std::max(se, me);
    auto affine_align = [&](D *value, std::int64_t shift_exponent) {
        if (!Arithmetic::zero(value) && shift_exponent < -k.context.decimal.precision - 32) {
            const bool negative = lmmc_decimal_sign(value) != 0;
            a.copy(value, k.epsilon.get());
            if (negative) a.negate(value, value);
        } else align(k, value, shift_exponent);
    };
    affine_align(v[1], se - exponent); affine_align(v[2], me - exponent);
    a.add(v[1], v[1], v[2]);
    if (Arithmetic::zero(v[1])) return s.finish(v[1]);
    const auto shift_limit = 2 * (s.target.decimal.emax + s.target.decimal.precision);
    if (exponent > shift_limit || exponent < -shift_limit) {
        const bool negative = lmmc_decimal_sign(v[1]) != 0;
        a.abs(v[1], v[1]); k.logarithm(v[1], v[1]);
        a.integer(v[2], 10); k.logarithm(v[2], v[2]); a.integer(v[3], exponent);
        a.fma(v[1], v[2], v[3], v[1]);
        return s.exponential_result(v[1], negative);
    }
    // Scale directly under the target policy, including gradual underflow.
    a.integer(v[3], exponent);
    auto result = a.make();
    a.execution.step();
    const int ok = lmmc_decimal_scaleb_q(result.get(), v[1], v[3], &s.target.decimal, &s.status);
    decimal_checked(ok, s.status);
    if (s.status & LMMC_DECIMAL_OVERFLOW) throw Failure{LMMC_NUMERIC_RANGE, s.status};
    a.execution.coefficient(result.get());
    return result;
}

Decimal exponential(Sampler &s, lmmc_numeric_real_view_t rate) {
    s.positive(rate);
    auto &k = s.k;
    Values v(k.a, 2);
    s.unit(v[0]); k.logarithm(v[0], v[0]); k.a.negate(v[0], v[0]);
    k.logarithm(v[0], v[0]); k.log_ratio(v[1], rate); k.a.subtract(v[0], v[0], v[1]);
    return s.exponential_result(v[0]);
}

Decimal gamma(Sampler &s, lmmc_numeric_real_view_t shape, lmmc_numeric_real_view_t scale) {
    s.positive(shape); s.positive(scale);
    auto parts = gamma_parts(s, shape, false);
    Values v(s.k.a, 2);
    gamma_log(s.k, v[0], parts); s.k.log_ratio(v[1], scale);
    s.k.a.add(v[0], v[0], v[1]);
    return s.exponential_result(v[0]);
}

Decimal beta(Sampler &s, lmmc_numeric_real_view_t alpha, lmmc_numeric_real_view_t beta_shape) {
    s.positive(alpha); s.positive(beta_shape);
    auto first = gamma_parts(s, alpha, false);
    auto second = gamma_parts(s, beta_shape, false);
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 4);
    gamma_log(k, v[0], second, &first); // log(G_beta/G_alpha)
    const bool positive = a.compare(v[0], k.zero.get()) >= 0;
    a.abs(v[1], v[0]); a.negate(v[1], v[1]); k.logarithm(v[2], k.epsilon.get());
    if (a.compare(v[1], v[2]) < 0) {
        if (positive) a.negate(v[3], v[0]);
        else a.negate(v[3], k.epsilon.get()); // strictly below one under directed rounding
    } else {
        k.exponential(v[1], v[1]); k.function(v[3], LMMC_NUMERIC_LOG1P, v[1]);
        if (positive) a.add(v[3], v[3], v[0]);
        a.negate(v[3], v[3]);
    }
    return s.exponential_result(v[3]);
}

Decimal chi_squared(Sampler &s, lmmc_numeric_real_view_t df) {
    s.positive(df);
    auto parts = gamma_parts(s, df, true);
    Values v(s.k.a, 2);
    gamma_log(s.k, v[0], parts); s.k.logarithm(v[1], s.k.two.get());
    s.k.a.add(v[0], v[0], v[1]);
    return s.exponential_result(v[0]);
}

Decimal student_t(Sampler &s, lmmc_numeric_real_view_t df) {
    s.positive(df);
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 4);
    standard_normal(s, v[0]);
    const bool negative = lmmc_decimal_sign(v[0]) != 0;
    auto parts = gamma_parts(s, df, true);
    if (Arithmetic::zero(v[0])) return s.finish(v[0]);
    a.abs(v[0], v[0]); k.logarithm(v[0], v[0]);
    gamma_log(k, v[1], parts); k.logarithm(v[2], k.two.get());
    a.add(v[1], v[1], v[2]); k.log_ratio(v[3], df); a.subtract(v[1], v[1], v[3]);
    a.multiply(v[1], v[1], k.half.get()); a.subtract(v[0], v[0], v[1]);
    return s.exponential_result(v[0], negative);
}

Decimal fisher_f(Sampler &s, lmmc_numeric_real_view_t first_df, lmmc_numeric_real_view_t second_df) {
    s.positive(first_df); s.positive(second_df);
    auto first = gamma_parts(s, first_df, true);
    auto second = gamma_parts(s, second_df, true);
    Values v(s.k.a, 3);
    gamma_log(s.k, v[0], first, &second);
    s.k.log_ratio(v[1], first_df); s.k.log_ratio(v[2], second_df);
    s.k.a.subtract(v[0], v[0], v[1]); s.k.a.add(v[0], v[0], v[2]);
    return s.exponential_result(v[0]);
}

} // namespace lmmc::numeric::random
