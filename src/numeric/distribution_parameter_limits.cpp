#include "distribution_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::distribution {
namespace {
bool tiny(lmmc_numeric_real_view_t value, std::int64_t precision) {
    return value.numerator && !Arithmetic::zero(value.numerator) &&
        certified::ratio_scale(value) < LMMC_DECIMAL_MIN_EMIN + precision;
}

void positive(Kernel &k, lmmc_numeric_real_view_t value) {
    if (k.a.compare(value.numerator, k.zero.get()) <= 0)
        throw Failure{LMMC_NUMERIC_DOMAIN};
}

void small_product(Kernel &k, const D *log_parameter, const D *bound) {
    Values v(k.a, 3);
    k.logarithm(v[0], bound); k.a.add(v[0], v[0], log_parameter);
    k.a.integer(v[1], 16); k.logarithm(v[1], v[1]);
    k.logarithm(v[2], k.epsilon.get()); k.a.subtract(v[2], v[2], v[1]);
    if (k.a.compare(v[0], v[2]) >= 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

// log(1+exp(x)), without forming an unrepresentable exponential.
void softplus(Kernel &k, D *out, const D *x) {
    auto &a = k.a;
    Values v(a, 3);
    a.abs(v[0], x); a.negate(v[0], v[0]);
    k.logarithm(v[1], k.epsilon.get());
    if (a.compare(v[0], v[1]) < 0) {
        if (a.compare(x, k.zero.get()) > 0) a.copy(out, x);
        else a.integer(out, 0);
        return;
    }
    k.exponential(v[2], v[0]); k.function(v[2], LMMC_NUMERIC_LOG1P, v[2]);
    if (a.compare(x, k.zero.get()) > 0) a.add(out, x, v[2]);
    else a.copy(out, v[2]);
}

void coordinates(Kernel &k, D *lx, D *ly, const D *logit) {
    auto t = k.a.make();
    softplus(k, ly, logit); k.a.negate(ly, ly);
    k.a.negate(t.get(), logit); softplus(k, lx, t.get()); k.a.negate(lx, lx);
}

void weighted_log(Kernel &k, D *out, const D *shape, const D *log_shape,
    const D *coordinate, const D *other, bool logistic) {
    auto &a = k.a;
    if (!Arithmetic::zero(coordinate)) {
        a.multiply(out, shape, coordinate);
        if (!logistic || !Arithmetic::zero(other)) return;
    } else a.integer(out, 0);
    // Restore the scaled log correction even when its unweighted value
    // was suppressed. Logistic coordinates use -log(1+u); beta uses log(1-u).
    const D *log_u = Arithmetic::zero(coordinate) ? other : coordinate;
    Values v(a, 5);
    k.logarithm(v[0], k.epsilon.get()); k.logarithm(v[1], k.two.get());
    a.subtract(v[0], v[0], v[1]); a.copy(v[2], log_u);
    for (std::uint64_t n = 1;; ++n) {
        a.execution.step(); a.unsigned_integer(v[3], n); k.logarithm(v[3], v[3]);
        a.add(v[4], log_shape, v[2]); a.subtract(v[4], v[4], v[3]);
        if (a.compare(v[4], v[0]) < 0) break;
        k.exponential(v[4], v[4]);
        if (logistic && n % 2 == 0) a.add(out, out, v[4]);
        else a.subtract(out, out, v[4]);
        a.add(v[2], v[2], log_u);
    }
}

void tail(Kernel &k, D *out, const D *log_small, bool complement, bool logarithm) {
    if (!complement) {
        if (logarithm) k.a.copy(out, log_small);
        else k.exponential(out, log_small);
        return;
    }
    auto cutoff = k.a.make(); k.logarithm(cutoff.get(), k.epsilon.get());
    if (k.a.compare(log_small, cutoff.get()) < 0) {
        k.a.integer(out, logarithm ? 0 : 1);
        return;
    }
    k.function(out, LMMC_NUMERIC_EXPM1, log_small); k.a.negate(out, out);
    if (logarithm) k.logarithm(out, out);
}

// E1(z)=integral_z^infinity exp(-t)/t dt. The small-z series is
// alternating; the large-z fraction is the a=0 upper-gamma fraction.
void log_e1(Kernel &k, D *out, const D *log_z) {
    auto &a = k.a;
    Values v(a, 13);
    k.logarithm(v[0], k.epsilon.get());
    if (a.compare(log_z, v[0]) < 0) {
        k.function(v[1], LMMC_NUMERIC_DIGAMMA, k.one.get());
        a.subtract(v[1], v[1], log_z); k.logarithm(out, v[1]);
        return;
    }
    k.exponential(v[0], log_z);
    if (a.compare(v[0], k.one.get()) <= 0) {
        k.function(v[1], LMMC_NUMERIC_DIGAMMA, k.one.get());
        a.subtract(v[1], v[1], log_z); a.integer(v[2], 1);
        for (std::size_t n = 0; n < k.iterations; ++n) {
            a.execution.step(); a.unsigned_integer(v[3], n); a.add(v[3], v[3], k.one.get());
            a.multiply(v[2], v[2], v[0]); a.divide(v[2], v[2], v[3]); a.negate(v[2], v[2]);
            a.divide(v[4], v[2], v[3]); a.subtract(v[1], v[1], v[4]);
            if (k.small(v[4], v[1])) { k.logarithm(out, v[1]); return; }
        }
    } else {
        a.add(v[1], v[0], k.one.get()); a.copy(v[2], v[1]);
        a.integer(v[3], 0); a.copy(v[4], v[1]);
        unsigned stable = 0;
        for (std::size_t n = 0; n < k.iterations; ++n) {
            a.execution.step(); a.unsigned_integer(v[5], n); a.add(v[5], v[5], k.one.get());
            a.multiply(v[6], v[5], v[5]); a.negate(v[6], v[6]);
            a.multiply(v[7], v[5], k.two.get()); a.add(v[7], v[7], v[1]);
            a.fma(v[8], v[6], v[3], v[7]); a.divide(v[3], k.one.get(), v[8]);
            a.divide(v[8], v[6], v[2]); a.add(v[2], v[7], v[8]);
            a.multiply(v[8], v[2], v[3]); a.multiply(v[4], v[4], v[8]);
            a.subtract(v[9], v[8], k.one.get());
            stable = k.small(v[9], k.one.get()) ? stable + 1 : 0;
            if (stable >= 3) {
                k.logarithm(v[10], v[4]); a.negate(out, v[0]); a.subtract(out, out, v[10]); return;
            }
        }
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

// J_a(x)=integral_0^x t^(a-1)/(1-t) dt. At x near one use
// -log(1-x)-gamma-psi(a)-sum (1-a)_n (1-x)^n/(n*n!).
// Else J_a=x^a sum x^n/(a+n), with a geometric remainder bound.
void log_beta_integral(Kernel &k, D *out, const D *shape, const D *log_shape,
    const D *lx, const D *ly, bool logistic) {
    auto &a = k.a;
    Values v(a, 13);
    k.logarithm(v[0], k.epsilon.get());
    if (a.compare(lx, v[0]) < 0) {
        weighted_log(k, out, shape, log_shape, lx, ly, logistic);
        a.subtract(out, out, log_shape); return;
    }
    a.add(v[1], shape, k.one.get()); k.logarithm(v[1], v[1]); a.add(v[1], v[1], ly);
    k.logarithm(v[2], k.half.get());
    if (a.compare(v[1], v[2]) < 0) {
        k.function(v[3], LMMC_NUMERIC_DIGAMMA, k.one.get());
        k.function(v[4], LMMC_NUMERIC_DIGAMMA, shape);
        a.subtract(v[3], v[3], v[4]); a.subtract(v[3], v[3], ly);
        if (a.compare(v[1], v[0]) < 0) { k.logarithm(out, v[3]); return; }
        k.exponential(v[4], ly); a.integer(v[5], 1);
        for (std::size_t n = 0; n < k.iterations; ++n) {
            a.execution.step(); a.unsigned_integer(v[6], n); a.add(v[6], v[6], k.one.get());
            a.subtract(v[7], v[6], shape); a.multiply(v[5], v[5], v[7]);
            a.multiply(v[5], v[5], v[4]); a.divide(v[5], v[5], v[6]);
            a.divide(v[7], v[5], v[6]); a.subtract(v[3], v[3], v[7]);
            // Subsequent absolute term ratios are <= (a+1)y < 1/2.
            a.multiply(v[8], v[7], k.two.get());
            if (k.small(v[8], v[3])) { k.logarithm(out, v[3]); return; }
        }
    } else {
        k.exponential(v[1], lx); k.exponential(v[2], ly);
        a.integer(v[3], 1); a.divide(v[4], k.one.get(), shape);
        for (std::size_t n = 0; n < k.iterations; ++n) {
            a.execution.step(); a.unsigned_integer(v[5], n); a.add(v[5], v[5], k.one.get());
            a.add(v[6], shape, v[5]); a.multiply(v[3], v[3], v[1]);
            a.divide(v[7], v[3], v[6]); a.add(v[4], v[4], v[7]);
            a.divide(v[8], v[7], v[2]);
            if (k.small(v[8], v[4])) {
                k.logarithm(v[9], v[4]); weighted_log(k, v[10], shape, log_shape, lx, ly, logistic);
                a.add(out, v[10], v[9]); return;
            }
        }
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

void gamma_limit(Kernel &k, D *out, const D *log_shape, const D *log_x,
    const D *log_scale, bool density, bool upper, bool logarithm) {
    auto &a = k.a;
    Values v(a, 5);
    a.subtract(v[0], log_x, log_scale);
    a.abs(v[1], v[0]); a.integer(v[2], 8); a.add(v[1], v[1], v[2]);
    // |log Gamma(1+a)|<2a. The log-relative error in Q/(a E1(z))
    // is <4a(|log z|+2) under the smallness test below.
    small_product(k, log_shape, v[1]);
    if (!density && !upper) {
        // Q(a,z)<=2a E1(z), and E1(z)<=max(0,-log z)+1.
        a.integer(out, logarithm ? 0 : 1); return;
    }
    if (density) {
        a.subtract(v[3], log_shape, log_x); k.logarithm(v[4], k.epsilon.get());
        if (a.compare(v[0], v[4]) >= 0) {
            a.abs(v[1], v[3]); a.integer(v[2], -LMMC_DECIMAL_MIN_ETINY);
            a.multiply(v[2], v[2], k.two.get()); a.add(v[1], v[1], v[2]);
            a.multiply(v[1], v[1], k.two.get()); k.logarithm(v[1], v[1]);
            if (a.compare(v[0], v[1]) > 0)
                throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
            k.exponential(v[4], v[0]); a.subtract(v[3], v[3], v[4]);
        }
        if (logarithm) a.copy(out, v[3]); else k.exponential(out, v[3]);
    } else {
        log_e1(k, v[3], v[0]); a.add(v[3], v[3], log_shape);
        tail(k, out, v[3], !upper, logarithm);
    }
}

void beta_limit(Kernel &k, D *out, const D *la, const D *lb,
    const D *lx, const D *ly, const D *divisor, bool density, bool upper, bool logarithm, bool logistic) {
    auto &a = k.a;
    Values v(a, 11);
    a.abs(v[0], lx); a.abs(v[1], ly); a.add(v[0], v[0], v[1]);
    a.integer(v[1], 16); a.add(v[0], v[0], v[1]);
    k.logarithm(v[1], v[0]); a.add(v[2], v[1], a.compare(la, lb) > 0 ? la : lb);
    k.logarithm(v[3], k.epsilon.get()); a.integer(v[4], 32); k.logarithm(v[4], v[4]);
    a.subtract(v[3], v[3], v[4]);
    if (a.compare(v[2], v[3]) < 0) {
        // Both endpoint singularities survive: I_x(a,b)=b/(a+b)
        // with relative error <8(a+b)(1+|log x|+|log(1-x)|).
        a.subtract(v[4], la, lb); softplus(k, v[5], v[4]);
        if (density) {
            a.subtract(v[6], la, v[5]); a.subtract(v[6], v[6], divisor);
        } else {
            if (upper) { a.negate(v[4], v[4]); softplus(k, v[5], v[4]); }
            a.negate(v[6], v[5]);
        }
        if (logarithm) a.copy(out, v[6]); else k.exponential(out, v[6]);
        return;
    }
    const bool first_small = a.compare(la, lb) < 0;
    const D *small = first_small ? la : lb, *large = first_small ? lb : la;
    const D *cx = first_small ? ly : lx, *cy = first_small ? lx : ly;
    k.exponential(v[4], large);
    a.divide(v[5], k.two.get(), v[4]); a.abs(v[6], large); a.add(v[5], v[5], v[6]);
    a.abs(v[6], cy); a.add(v[5], v[5], v[6]); a.integer(v[6], 8); a.add(v[5], v[5], v[6]);
    // |log(s B(a,s))| <= s(2/a+|log a|+4); on the truncated
    // integral, |s log(1-t)| <= s |log(1-x)|.
    small_product(k, small, v[5]);
    if (!density && first_small != upper) {
        // J_a(x)<=1/a-log(1-x), already covered by the bound above.
        a.integer(out, logarithm ? 0 : 1); return;
    }
    if (density) {
        a.abs(v[8], small); a.abs(v[9], divisor); a.add(v[8], v[8], v[9]);
        a.integer(v[9], -LMMC_DECIMAL_MIN_ETINY); a.multiply(v[9], v[9], k.two.get());
        a.add(v[8], v[8], v[9]); a.multiply(v[8], v[8], k.two.get()); k.logarithm(v[8], v[8]);
        if (Arithmetic::zero(cx)) a.add(v[9], large, cy);
        else { a.abs(v[9], cx); k.logarithm(v[9], v[9]); a.add(v[9], v[9], large); }
        if (a.compare(v[9], v[8]) > 0)
            throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
        weighted_log(k, v[7], v[4], large, cx, cy, logistic);
        a.add(v[7], v[7], small); a.subtract(v[7], v[7], divisor);
        if (logarithm) a.copy(out, v[7]); else k.exponential(out, v[7]);
    } else {
        log_beta_integral(k, v[7], v[4], large, cx, cy, logistic); a.add(v[7], v[7], small);
        tail(k, out, v[7], first_small != upper, logarithm);
    }
}

void positive_forward(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r,
    const D *log_x, bool upper, bool logarithm) {
    auto &a = k.a;
    Values v(a, 8);
    const bool density = r.operation == LMMC_NUMERIC_DIST_DENSITY;
    k.log_ratio(v[0], r.first);
    if (r.distribution == LMMC_NUMERIC_DIST_GAMMA || r.distribution == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        if (r.distribution == LMMC_NUMERIC_DIST_CHI_SQUARED) {
            k.logarithm(v[1], k.two.get()); a.subtract(v[0], v[0], v[1]);
        } else k.log_ratio(v[1], r.second);
        if (!tiny(r.first, k.context.decimal.precision)) {
            k.ratio(v[2], r.first);
            if (upper && !density) {
                a.subtract(v[3], log_x, v[1]); k.logarithm(v[4], k.epsilon.get());
                if (a.compare(v[3], v[4]) < 0) {
                    gamma_log_argument(k, v[5], log_x, v[2], v[1], false, true);
                    tail(k, out, v[5], true, logarithm);
                } else {
                    k.exponential(v[3], v[3]); gamma_tail(k, out, v[2], v[3], true, logarithm);
                }
            } else gamma_log_argument(k, out, log_x, v[2], v[1], density, logarithm);
        } else gamma_limit(k, out, v[0], log_x, v[1], density, upper, logarithm);
        return;
    }
    k.log_ratio(v[1], r.second);
    if (r.distribution == LMMC_NUMERIC_DIST_F) {
        a.subtract(v[2], v[0], v[1]); a.add(v[2], v[2], log_x);
        coordinates(k, v[3], v[4], v[2]);
        k.logarithm(v[5], k.two.get()); a.subtract(v[0], v[0], v[5]); a.subtract(v[1], v[1], v[5]);
        a.copy(v[6], log_x);
    } else {
        a.copy(v[3], log_x);
        if (Arithmetic::zero(log_x)) throw Failure{LMMC_NUMERIC_RANGE};
        k.function(v[4], LMMC_NUMERIC_EXPM1, log_x); a.negate(v[4], v[4]); k.logarithm(v[4], v[4]);
        a.add(v[6], v[3], v[4]);
    }
    beta_limit(k, out, v[0], v[1], v[3], v[4], v[6], density, upper, logarithm,
        r.distribution == LMMC_NUMERIC_DIST_F);
}

void discrete_limit(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r) {
    auto &a = k.a;
    Values v(a, 6);
    const bool binomial = r.distribution == LMMC_NUMERIC_DIST_BINOMIAL;
    if (binomial && r.count > r.trials) { a.integer(out, r.operation == LMMC_NUMERIC_DIST_DENSITY ? 0 : 1); return; }
    k.log_ratio(v[0], r.first); a.unsigned_integer(v[1], binomial ? r.trials : 1);
    if (!Arithmetic::zero(v[1])) small_product(k, v[0], v[1]);
    if (r.operation == LMMC_NUMERIC_DIST_CUMULATIVE || !r.count) { a.integer(out, 1); return; }
    a.unsigned_integer(v[1], r.count); a.multiply(v[0], v[0], v[1]);
    if (binomial) {
        a.add(v[1], v[1], k.one.get()); a.unsigned_integer(v[2], r.trials - r.count);
        a.add(v[2], v[2], k.one.get()); beta_log(k, v[3], v[1], v[2]);
        a.unsigned_integer(v[4], r.trials); a.add(v[4], v[4], k.one.get()); k.logarithm(v[4], v[4]);
        a.subtract(v[0], v[0], v[3]); a.subtract(v[0], v[0], v[4]);
    } else {
        a.add(v[1], v[1], k.one.get()); k.function(v[2], LMMC_NUMERIC_LOG_GAMMA, v[1]);
        a.subtract(v[0], v[0], v[2]);
    }
    k.exponential(out, v[0]);
}

bool central_mass(Kernel &k, const lmmc_numeric_distribution_request_t &r) {
    const D *pd = r.argument.denominator ? r.argument.denominator : k.one.get();
    const D *ad = r.first.denominator ? r.first.denominator : k.one.get();
    const D *bd = r.second.denominator ? r.second.denominator : k.one.get();
    const auto span = std::max(certified::ratio_scale({pd, nullptr}),
        certified::ratio_scale({r.argument.numerator, nullptr})) -
        std::min(lmmc_decimal_exponent(pd), lmmc_decimal_exponent(r.argument.numerator)) + 1;
    const auto digits = span + static_cast<std::int64_t>(lmmc_decimal_digits(r.argument.numerator) +
        lmmc_decimal_digits(r.first.numerator) + lmmc_decimal_digits(r.second.numerator) +
        lmmc_decimal_digits(ad) + lmmc_decimal_digits(bd)) + 4;
    if (digits > LMMC_DECIMAL_MAX_PRECISION) return false;
    auto context = k.context; context.decimal.precision = std::max(context.decimal.precision, digits);
    std::uint32_t flags = 0;
    Arithmetic exact(&context, flags); exact.execution.digits(static_cast<std::size_t>(context.decimal.precision));
    Values v(exact, 6);
    exact.subtract(v[0], pd, r.argument.numerator);
    const D *left[] = {r.argument.numerator, r.first.numerator, bd};
    const D *right[] = {v[0], r.second.numerator, ad};
    auto product = [&](D *out, const D *const *factors) {
        exact.integer(out, 1);
        std::int64_t exponent = 0;
        for (unsigned i = 0; i != 3; ++i) {
            const auto scale = certified::ratio_scale({factors[i], nullptr});
            exponent += scale; exact.integer(v[3], -scale);
            std::uint32_t status = 0; exact.execution.step();
            const int ok = lmmc_decimal_scaleb_q(v[4], factors[i], v[3], &context.decimal, &status);
            exact.check(ok, status, v[4]); exact.multiply(out, out, v[4]);
        }
        return exponent;
    };
    const auto le = product(v[1], left), re = product(v[2], right);
    if (le - re > 3 || re - le > 3) return false;
    exact.integer(v[3], le - re);
    std::uint32_t status = 0; exact.execution.step();
    const int ok = lmmc_decimal_scaleb_q(v[5], v[1], v[3], &context.decimal, &status);
    exact.check(ok, status, v[5]);
    return exact.compare(v[5], v[2]) == 0;
}

bool central_quantile(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r,
    const D *log_probability, bool upper, const lmmc_numeric_context_t &target, std::uint32_t &status) {
    if ((r.distribution != LMMC_NUMERIC_DIST_BETA && r.distribution != LMMC_NUMERIC_DIST_F) ||
        !central_mass(k, r)) return false;
    auto &a = k.a;
    Values v(a, 5);
    k.log_ratio(v[0], r.first); k.log_ratio(v[1], r.second);
    a.integer(v[2], 256);
    small_product(k, a.compare(v[0], v[1]) > 0 ? v[0] : v[1], v[2]);
    // Split the beta integrals at 1/2 and use -log(1-t)<=2t on
    // [0,1/2]. Their exponential-series remainder bounds give
    // |logit(x_{b/(a+b)})|<32(a+b) for 0<a,b<1/8.
    // Thus the root error, not merely a flat CDF residual, is bounded.
    if (r.distribution == LMMC_NUMERIC_DIST_BETA) a.copy(out, k.half.get());
    else { a.subtract(v[2], v[1], v[0]); k.exponential(out, v[2]); }
    Arithmetic final(&target, status); final.round(out, out);
    if (status & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW))
        throw Failure{LMMC_NUMERIC_RANGE, status};
    k.logarithm(v[2], out); parameter_log_tail(k, v[3], r, v[2], upper);
    a.subtract(v[4], v[3], log_probability);
    if (!k.small(v[4], k.one.get())) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    return true;
}
}

bool has_parameter_limits(const lmmc_numeric_distribution_request_t &r, std::int64_t precision) {
    if (r.distribution == LMMC_NUMERIC_DIST_NORMAL)
        return r.operation == LMMC_NUMERIC_DIST_QUANTILE && tiny(r.second, precision);
    if (tiny(r.first, precision)) return true;
    return (r.distribution == LMMC_NUMERIC_DIST_GAMMA || r.distribution == LMMC_NUMERIC_DIST_F ||
        r.distribution == LMMC_NUMERIC_DIST_BETA) && tiny(r.second, precision);
}

void parameter_log_tail(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    const D *log_x, bool upper) {
    if (request.distribution == LMMC_NUMERIC_DIST_STUDENT_T) {
        Values v(k.a, 4);
        k.log_ratio(v[0], request.first); k.a.abs(v[1], v[0]); k.a.abs(v[2], log_x);
        k.a.add(v[1], v[1], v[2]); k.a.integer(v[3], 16); k.a.add(v[1], v[1], v[3]);
        small_product(k, v[0], v[1]); k.logarithm(out, k.half.get()); return;
    }
    auto r = request; r.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
    positive_forward(k, out, r, log_x, upper, true);
}

bool parameter_limits(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r,
    const lmmc_numeric_context_t &target, std::uint32_t &status) {
    if (!has_parameter_limits(r, k.context.decimal.precision)) return false;
    auto &a = k.a;
    if (r.distribution != LMMC_NUMERIC_DIST_NORMAL) positive(k, r.first);
    const bool paired = r.distribution == LMMC_NUMERIC_DIST_NORMAL || r.distribution == LMMC_NUMERIC_DIST_GAMMA ||
        r.distribution == LMMC_NUMERIC_DIST_BETA || r.distribution == LMMC_NUMERIC_DIST_F;
    if (paired) positive(k, r.second);
    Values v(a, 8);
    if (r.operation == LMMC_NUMERIC_DIST_QUANTILE) {
        const D *denominator = r.argument.denominator ? r.argument.denominator : k.one.get();
        a.subtract(v[0], denominator, r.argument.numerator);
        if (a.compare(r.argument.numerator, k.zero.get()) <= 0 || a.compare(v[0], k.zero.get()) <= 0)
            throw Failure{LMMC_NUMERIC_DOMAIN};
        if (r.distribution == LMMC_NUMERIC_DIST_STUDENT_T && a.compare(r.argument.numerator, v[0]) == 0) {
            a.integer(out, 0); Arithmetic final(&target, status); final.round(out, out); return true;
        }
        const bool upper = a.compare(r.argument.numerator, v[0]) > 0;
        k.log_ratio(v[1], upper ? lmmc_numeric_real_view_t{v[0], denominator} : r.argument);
        if (central_quantile(k, out, r, v[1], upper, target, status)) return true;
        log_quantile(k, out, r, v[1], upper, target, status);
        return true;
    }
    if (r.distribution >= LMMC_NUMERIC_DIST_BINOMIAL) { discrete_limit(k, out, r); return true; }
    const bool density = r.operation == LMMC_NUMERIC_DIST_DENSITY;
    const int sign = a.compare(r.argument.numerator, k.zero.get());
    if (r.distribution == LMMC_NUMERIC_DIST_STUDENT_T) {
        k.log_ratio(v[0], r.first); a.abs(v[1], v[0]); a.integer(v[2], 16);
        if (sign) {
            a.abs(v[3], r.argument.numerator); k.log_ratio(v[3], {v[3], r.argument.denominator});
            a.abs(v[4], v[3]); a.add(v[1], v[1], v[4]);
        }
        // The omitted PDF logarithm and the absolute CDF correction
        // are each <2*df*(|log df|+|log |x||+16).
        a.add(v[1], v[1], v[2]); small_product(k, v[0], v[1]);
        if (!density) { a.copy(out, k.half.get()); return true; }
        a.multiply(v[1], v[0], k.half.get()); k.logarithm(v[2], k.two.get()); a.subtract(v[1], v[1], v[2]);
        if (sign) {
            a.multiply(v[3], v[3], k.two.get()); a.subtract(v[3], v[3], v[0]); softplus(k, v[4], v[3]);
            a.multiply(v[4], v[4], k.half.get()); a.subtract(v[1], v[1], v[4]);
        }
        k.exponential(out, v[1]); return true;
    }
    const D *denominator = r.argument.denominator ? r.argument.denominator : k.one.get();
    const int right = r.distribution == LMMC_NUMERIC_DIST_BETA ? a.compare(r.argument.numerator, denominator) : -1;
    if (sign <= 0 || right >= 0) {
        if (!density) a.integer(out, right >= 0 ? 1 : 0);
        else if (sign < 0 || right > 0) a.integer(out, 0);
        else {
            const auto endpoint = right == 0 ? r.second : r.first;
            const D *d = endpoint.denominator ? endpoint.denominator : k.one.get();
            // Chi's endpoint shape is df/2 rather than df.
            if (r.distribution == LMMC_NUMERIC_DIST_CHI_SQUARED) { a.multiply(v[0], d, k.two.get()); d = v[0]; }
            const int order = a.compare(endpoint.numerator, d);
            if (order < 0) throw Failure{LMMC_NUMERIC_RANGE};
            if (order > 0) a.integer(out, 0);
            else if (r.distribution == LMMC_NUMERIC_DIST_BETA) {
                k.log_ratio(v[0], right == 0 ? r.first : r.second); k.exponential(out, v[0]);
            }
            else if (r.distribution == LMMC_NUMERIC_DIST_F) a.integer(out, 1);
            else { k.log_ratio(v[0], r.second); a.negate(v[0], v[0]); k.exponential(out, v[0]); }
        }
        return true;
    }
    k.log_ratio(v[0], r.argument); positive_forward(k, out, r, v[0], false, false);
    return true;
}

} // namespace lmmc::numeric::distribution
