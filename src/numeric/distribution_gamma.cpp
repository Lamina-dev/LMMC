#include "distribution_internal.hpp"

namespace lmmc::numeric::distribution {

void gamma_kernel(Kernel &k, D *out, const D *shape, const D *x) {
    auto &a = k.a;
    Values v(a, 2);
    if (a.compare(shape, k.one.get()) < 0) {
        k.logarithm(v[0], x); a.multiply(v[0], v[0], shape);
        a.subtract(v[0], v[0], x);
        k.function(v[1], LMMC_NUMERIC_LOG_GAMMA, shape);
        a.subtract(out, v[0], v[1]);
    } else {
        k.deviance(v[0], shape, x);
        k.stirling(v[1], shape);
        a.add(v[0], v[0], v[1]);
        k.logarithm(v[1], shape); a.multiply(v[1], v[1], k.half.get());
        a.subtract(v[1], v[1], k.log_root_tau.get());
        a.subtract(out, v[1], v[0]);
    }
}

namespace {
void from_log(Kernel &k, D *out, const D *logarithm, bool complement, bool log_output) {
    if (log_output && !complement) { k.a.copy(out, logarithm); return; }
    if (complement) {
        k.function(out, LMMC_NUMERIC_EXPM1, logarithm);
        k.a.negate(out, out);
    } else k.exponential(out, logarithm);
    k.probability(out);
    if (log_output) k.logarithm(out, out);
}

void small_shape_upper(Kernel &k, D *out, const D *shape, const D *x) {
    auto &a = k.a;
    Values v(a, 10);
    k.logarithm(v[0], x);
    // log Gamma(1+a) is O(a). Preserve its relative accuracy before the
    // expm1 subtraction, including shapes smaller than the working ULP of 1.
    const auto scale = certified::ratio_scale({shape, nullptr});
    if (a.compare(shape, k.epsilon.get()) < 0) {
        // |log Gamma(1+a)+EulerGamma*a| < a^2 for 0<a<1/2.
        k.function(v[1], LMMC_NUMERIC_DIGAMMA, k.one.get());
        a.multiply(v[1], v[1], shape);
    } else {
        auto local = k.context;
        const auto extra = scale < 0 ? -scale : 0;
        if (extra > LMMC_DECIMAL_MAX_PRECISION - local.decimal.precision)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        local.decimal.precision += extra;
        std::uint32_t flags = 0;
        Arithmetic precise(&local, flags);
        precise.add(v[2], k.one.get(), shape);
        auto result = lmmc_numeric_real_q(LMMC_NUMERIC_LOG_GAMMA, {v[2], nullptr}, &local);
        Decimal owned(result.value);
        if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
        a.copy(v[1], owned.get());
    }
    a.multiply(v[0], v[0], shape); a.subtract(v[0], v[0], v[1]);
    k.function(v[3], LMMC_NUMERIC_EXPM1, v[0]); a.negate(v[3], v[3]);
    k.exponential(v[4], v[0]);
    a.integer(v[5], 1); a.integer(v[6], 0);
    bool converged = false;
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        a.unsigned_integer(v[7], n); a.add(v[7], v[7], k.one.get());
        a.multiply(v[5], v[5], x); a.divide(v[5], v[5], v[7]); a.negate(v[5], v[5]);
        a.add(v[8], shape, v[7]); a.divide(v[9], v[5], v[8]);
        a.add(v[6], v[6], v[9]);
        // At x<=1 the alternating remainder is bounded by this term.
        if (k.small(v[9], v[6])) { converged = true; break; }
    }
    if (!converged) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    a.multiply(v[6], v[6], shape); a.multiply(v[6], v[6], v[4]);
    a.subtract(out, v[3], v[6]);
    k.probability(out);
}

void upper_denominator(Kernel &k, D *out, const D *shape, const D *x) {
    auto &a = k.a;
    Values v(a, 10);
    a.subtract(v[0], x, shape); a.add(v[0], v[0], k.one.get());
    // Modified Lentz; the sentinel is tied to the actual working precision.
    lmmc_decimal_triple_t t{LMMC_DECIMAL_FINITE, 0, 0, 1, -2 * k.context.decimal.precision};
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_from_triple_q(v[3], &t, &flags);
    a.check(ok, flags, v[3]);
    auto nonzero = [&](D *value) {
        if (Arithmetic::zero(value)) a.copy(value, v[3]);
    };
    nonzero(v[0]); a.copy(v[1], v[0]); a.integer(v[2], 0); a.copy(out, v[0]);
    unsigned stable = 0;
    bool converged = false;
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        a.unsigned_integer(v[4], n); a.add(v[4], v[4], k.one.get());
        a.subtract(v[5], shape, v[4]); a.multiply(v[5], v[5], v[4]);
        a.multiply(v[6], v[4], k.two.get()); a.add(v[6], v[6], v[0]);
        a.multiply(v[7], v[5], v[2]); a.add(v[2], v[6], v[7]); nonzero(v[2]);
        a.divide(v[2], k.one.get(), v[2]);
        a.divide(v[7], v[5], v[1]); a.add(v[1], v[6], v[7]); nonzero(v[1]);
        a.multiply(v[8], v[1], v[2]); a.multiply(out, out, v[8]);
        a.subtract(v[9], v[8], k.one.get());
        stable = k.small(v[9], k.one.get()) ? stable + 1 : 0;
        if (stable >= 3 || Arithmetic::zero(v[5])) { converged = true; break; }
    }
    if (!converged || a.compare(out, k.zero.get()) <= 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

void upper_fraction(Kernel &k, D *out, const D *shape, const D *x, bool upper, bool log_output) {
    Values v(k.a, 2);
    upper_denominator(k, v[0], shape, x);
    gamma_kernel(k, v[1], shape, x);
    k.logarithm(v[0], v[0]); k.a.subtract(v[1], v[1], v[0]);
    from_log(k, out, v[1], !upper, log_output);
}

void lower_series(Kernel &k, D *sum, const D *shape, const D *x, const D *tolerance) {
    auto &a = k.a;
    Values v(a, 5);
    auto *term = v[0], *denominator = v[1], *ratio = v[2], *tail = v[3], *bound = v[4];
    a.integer(term, 1); a.integer(sum, 1); a.copy(denominator, shape);
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        a.add(denominator, denominator, k.one.get());
        a.divide(ratio, x, denominator); a.multiply(term, term, ratio);
        a.add(sum, sum, term);
        if (a.compare(ratio, k.one.get()) < 0) {
            // All subsequent ratios decrease: a geometric majorant bounds
            // the unsummed positive tail, also at x=a for large shapes.
            a.subtract(tail, k.one.get(), ratio);
            a.divide(tail, term, tail);
            a.multiply(bound, sum, tolerance);
            if (a.compare(tail, bound) <= 0) return;
        }
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}
}

void normal_probability(Kernel &k, D *out, D *density, const D *z, bool centered) {
    auto &a = k.a;
    if (Arithmetic::zero(z) && !centered) { a.copy(out, k.half.get()); return; }
    Values v(a, 3);
    auto *x = v[0], *ratio = v[1], *scratch = v[2];
    a.multiply(x, z, z); a.multiply(x, x, k.half.get());
    k.constant();
    a.add(scratch, x, k.log_root_tau.get()); a.negate(scratch, scratch);
    k.exponential(density, scratch);
    // For z <= 6, Q(z) >= Q(6) > 9e-10. Ten extra places in the
    // positive series cover the subtraction without a slow fraction at z ~ 2.
    a.integer(scratch, 18);
    if (a.compare(x, scratch) <= 0) {
        a.text(scratch, "1e-10"); a.multiply(scratch, scratch, k.epsilon.get());
        lower_series(k, ratio, k.half.get(), x, scratch);
        a.multiply(ratio, ratio, z); a.multiply(out, density, ratio);
        if (!centered) a.subtract(out, k.half.get(), out);
    } else {
        // Q(z)/phi(z) = z/(2 F), where F is the upper gamma denominator.
        upper_denominator(k, ratio, k.half.get(), x);
        a.multiply(ratio, ratio, k.two.get()); a.divide(ratio, z, ratio);
        a.multiply(out, density, ratio);
        if (Arithmetic::zero(out)) throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW |
            LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
        if (centered) a.subtract(out, k.half.get(), out);
    }
}

void gamma_tail(Kernel &k, D *out, const D *shape, const D *x, bool upper, bool log_output) {
    auto &a = k.a;
    if (Arithmetic::zero(x)) {
        if (log_output && !upper) throw Failure{LMMC_NUMERIC_RANGE};
        a.integer(out, upper && !log_output ? 1 : 0); return;
    }
    Values v(a, 3);
    if (a.compare(shape, k.one.get()) < 0 && a.compare(x, k.one.get()) <= 0) {
        k.logarithm(v[0], x); a.multiply(v[0], v[0], shape); a.negate(v[0], v[0]);
        if (upper || a.compare(v[0], k.half.get()) < 0) {
            small_shape_upper(k, out, shape, x);
            if (!upper) a.subtract(out, k.one.get(), out);
            if (log_output) k.logarithm(out, out);
            return;
        }
    }
    a.add(v[0], shape, k.one.get());
    if (a.compare(x, v[0]) >= 0) { upper_fraction(k, out, shape, x, upper, log_output); return; }
    lower_series(k, v[0], shape, x, k.epsilon.get());
    gamma_kernel(k, v[1], shape, x);
    k.logarithm(v[2], v[0]); a.add(v[1], v[1], v[2]);
    k.logarithm(v[2], shape); a.subtract(v[1], v[1], v[2]);
    // A small upper tail cannot be obtained by subtracting a rounded P.
    if (upper && a.compare(v[1], k.zero.get()) >= 0) {
        upper_fraction(k, out, shape, x, true, log_output); return;
    }
    from_log(k, out, v[1], upper, log_output);
}

void gamma_log_argument(Kernel &k, D *out, const D *log_x, const D *shape,
    const D *log_scale, bool density, bool log_output) {
    auto &a = k.a;
    Values v(a, 8);
    a.subtract(v[0], log_x, log_scale);
    k.logarithm(v[1], k.epsilon.get());
    if (a.compare(v[0], v[1]) < 0) {
        // Omitting exp(-z) in the density or the lower gamma integral
        // changes the result by at most exp(z)-1, where z=x/scale.
        k.function(v[2], LMMC_NUMERIC_LOG_GAMMA, shape);
        a.multiply(v[3], shape, v[0]); a.subtract(v[3], v[3], v[2]);
        if (density) a.subtract(v[3], v[3], log_x);
        else { k.logarithm(v[4], shape); a.subtract(v[3], v[3], v[4]); }
        if (log_output) a.copy(out, v[3]);
        else k.exponential(out, v[3]);
    } else {
        if (!log_output) {
            k.logarithm(v[2], shape); a.subtract(v[3], v[0], v[2]);
            a.abs(v[4], log_x); a.abs(v[5], v[2]); a.add(v[4], v[4], v[5]);
            a.integer(v[5], -LMMC_DECIMAL_MIN_ETINY); a.integer(v[6], 3);
            a.multiply(v[5], v[5], v[6]); a.add(v[4], v[4], v[5]);
            a.integer(v[5], 16); a.multiply(v[4], v[4], v[5]);
            if (a.compare(shape, v[4]) > 0) {
                if (Arithmetic::zero(v[3])) {
                    if (!density && certified::ratio_scale({shape, nullptr}) > 2 * k.target + 32) {
                        a.copy(out, k.half.get()); return;
                    }
                    if (density) {
                        gamma_kernel(k, v[2], shape, shape);
                        a.subtract(v[2], v[2], log_x); k.exponential(out, v[2]); return;
                    }
                } else {
                    k.logarithm(v[5], k.two.get()); a.abs(v[6], v[3]);
                    if (a.compare(v[6], v[5]) > 0) a.rational(v[6], 1, 8);
                    else { k.exponential(v[6], v[3]); k.deviance(v[6], k.one.get(), v[6]); }
                    if (!Arithmetic::zero(v[6])) {
                        k.logarithm(v[6], v[6]); a.add(v[6], v[6], v[2]);
                        k.logarithm(v[7], v[4]);
                        if (a.compare(v[6], v[7]) > 0) {
                            if (!density && a.compare(v[3], k.zero.get()) > 0) { a.integer(out, 1); return; }
                            throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
                        }
                    }
                }
            } else {
                a.add(v[5], shape, k.one.get()); a.multiply(v[5], v[5], v[5]);
                a.integer(v[6], 16); a.multiply(v[5], v[5], v[6]);
                a.integer(v[6], 4); a.multiply(v[4], v[4], v[6]); a.add(v[5], v[5], v[4]);
                k.logarithm(v[5], v[5]);
                if (a.compare(v[0], v[5]) > 0) {
                    if (!density) { a.integer(out, 1); return; }
                    throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
                }
            }
        }
        k.exponential(v[1], v[0]);
        if (!density) gamma_tail(k, out, shape, v[1], false, log_output);
        else {
            gamma_kernel(k, v[2], shape, v[1]);
            a.subtract(v[2], v[2], log_x);
            if (log_output) a.copy(out, v[2]);
            else k.exponential(out, v[2]);
        }
    }
}

} // namespace lmmc::numeric::distribution
