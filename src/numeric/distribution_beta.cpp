#include "distribution_internal.hpp"

namespace lmmc::numeric::distribution {
namespace {
void ratio_correction(Kernel &k, D *out, const D *small, const D *large) {
    auto &a = k.a;
    Values v(a, 5);
    a.divide(v[0], small, large);
    k.function(v[1], LMMC_NUMERIC_LOG1P, v[0]);
    a.subtract(v[2], small, k.half.get()); a.add(v[2], v[2], large);
    a.multiply(v[1], v[1], v[2]); a.subtract(out, v[1], small);
    a.add(v[2], large, small);
    k.stirling(v[3], v[2]); k.stirling(v[4], large);
    a.add(out, out, v[3]); a.subtract(out, out, v[4]);
}
}

void beta_log(Kernel &k, D *out, const D *first, const D *second) {
    auto &a = k.a;
    const D *small = first, *large = second;
    if (a.compare(first, second) > 0) { small = second; large = first; }
    if (k.beta_log_value && a.compare(small, k.beta_left.get()) == 0 &&
        a.compare(large, k.beta_right.get()) == 0) {
        a.copy(out, k.beta_log_value.get()); return;
    }
    Values v(a, 4);
    a.integer(v[0], k.context.decimal.precision + 8);
    if (a.compare(large, v[0]) < 0) {
        auto result = lmmc_numeric_beta_q({small, nullptr}, {large, nullptr}, &k.context);
        Decimal owned(result.value);
        if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
        k.logarithm(out, owned.get());
    } else {
        k.function(v[1], LMMC_NUMERIC_LOG_GAMMA, small);
        k.logarithm(v[2], large); a.multiply(v[2], v[2], small);
        ratio_correction(k, v[3], small, large);
        a.subtract(out, v[1], v[2]); a.subtract(out, out, v[3]);
    }
    if (!k.beta_left) { k.beta_left = a.make(); k.beta_right = a.make(); k.beta_log_value = a.make(); }
    a.copy(k.beta_left.get(), small); a.copy(k.beta_right.get(), large); a.copy(k.beta_log_value.get(), out);
}

void beta_kernel(Kernel &k, D *out, const D *x, const D *y, const D *first, const D *second, bool density) {
    auto &a = k.a;
    Values v(a, 5);
    a.integer(v[0], k.context.decimal.precision + 8);
    const bool large_a = a.compare(first, v[0]) >= 0;
    const bool large_b = a.compare(second, v[0]) >= 0;
    if (large_a && large_b) {
        a.add(v[1], first, second);
        k.stirling(v[2], v[1]); k.stirling(v[3], first); a.subtract(v[2], v[2], v[3]);
        k.stirling(v[3], second); a.subtract(v[2], v[2], v[3]);
        a.multiply(v[3], v[1], x); k.deviance(v[4], first, v[3]); a.subtract(v[2], v[2], v[4]);
        a.multiply(v[3], v[1], y); k.deviance(v[4], second, v[3]); a.subtract(v[2], v[2], v[4]);
        k.logarithm(v[3], first); k.logarithm(v[4], second); a.add(v[3], v[3], v[4]);
        k.logarithm(v[4], v[1]); a.subtract(v[3], v[3], v[4]); a.multiply(v[3], v[3], k.half.get());
        a.add(out, v[2], v[3]); a.subtract(out, out, k.log_root_tau.get());
    } else if (large_a || large_b) {
        const D *small = large_a ? second : first, *large = large_a ? first : second;
        const D *sx = large_a ? y : x, *lx = large_a ? x : y;
        a.multiply(v[1], large, sx); k.logarithm(v[1], v[1]); a.multiply(v[1], v[1], small);
        k.log_probability(v[2], lx, sx); a.multiply(v[2], v[2], large); a.add(v[1], v[1], v[2]);
        k.function(v[2], LMMC_NUMERIC_LOG_GAMMA, small); a.subtract(v[1], v[1], v[2]);
        ratio_correction(k, v[3], small, large); a.add(out, v[1], v[3]);
    } else {
        if (density) {
            a.subtract(v[0], first, k.one.get()); a.subtract(v[4], second, k.one.get());
        }
        k.log_probability(v[1], x, y); a.multiply(v[1], v[1], density ? v[0] : first);
        k.log_probability(v[2], y, x); a.multiply(v[2], v[2], density ? v[4] : second);
        beta_log(k, v[3], first, second);
        a.add(out, v[1], v[2]); a.subtract(out, out, v[3]);
    }
    if (density && (large_a || large_b)) {
        k.log_probability(v[1], x, y); k.log_probability(v[2], y, x);
        a.subtract(out, out, v[1]); a.subtract(out, out, v[2]);
    }
}

namespace {
void fraction(Kernel &k, D *out, const D *x, const D *y, const D *alpha, const D *beta) {
    auto &a = k.a;
    Values v(a, 21);
    a.add(v[0], alpha, k.one.get());
    a.subtract(v[1], alpha, k.one.get());
    a.subtract(v[2], k.one.get(), beta); a.multiply(v[2], v[2], x); a.divide(v[2], v[2], v[0]);
    a.add(v[2], y, v[2]);
    lmmc_decimal_triple_t t{LMMC_DECIMAL_FINITE, 0, 0, 1, -2 * k.context.decimal.precision};
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_from_triple_q(v[20], &t, &flags);
    a.check(ok, flags, v[20]);
    auto nonzero = [&](D *value) { if (Arithmetic::zero(value)) a.copy(value, v[20]); };
    nonzero(v[2]); a.divide(v[2], k.one.get(), v[2]);
    a.integer(v[3], 1); a.copy(out, v[2]);
    unsigned stable = 0;
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        a.unsigned_integer(v[4], n); a.add(v[4], v[4], k.one.get());
        a.multiply(v[5], v[4], k.two.get());
        a.add(v[6], alpha, v[5]); a.add(v[7], v[1], v[5]); a.add(v[8], v[0], v[5]);
        a.subtract(v[9], beta, v[4]); a.multiply(v[9], v[9], x); a.divide(v[9], v[9], v[6]);
        a.multiply(v[9], v[9], v[4]); a.divide(v[9], v[9], v[7]);
        // Pair the even and odd Lentz steps. Form 1+odd from y,
        // retaining tiny complements when the odd coefficient is near -1.
        a.add(v[10], k.one.get(), v[5]); a.subtract(v[10], v[10], beta);
        a.multiply(v[10], v[10], x); a.divide(v[10], v[10], v[8]);
        a.multiply(v[10], v[10], alpha); a.divide(v[10], v[10], v[6]);
        a.add(v[11], v[5], v[4]); a.add(v[11], v[11], k.two.get()); a.subtract(v[11], v[11], beta);
        a.multiply(v[11], v[11], x); a.divide(v[11], v[11], v[8]);
        a.multiply(v[11], v[11], v[4]); a.divide(v[11], v[11], v[6]);
        a.add(v[10], v[10], v[11]); a.add(v[10], v[10], y);
        a.divide(v[12], v[9], v[3]); a.multiply(v[13], v[9], v[2]);
        a.add(v[14], v[10], v[12]); a.add(v[15], v[10], v[13]);
        a.add(v[16], k.one.get(), v[12]); a.add(v[17], k.one.get(), v[13]);
        nonzero(v[14]); nonzero(v[15]); nonzero(v[16]); nonzero(v[17]);
        a.divide(v[3], v[14], v[16]); a.divide(v[2], v[17], v[15]);
        a.divide(v[18], v[14], v[15]); a.multiply(out, out, v[18]);
        a.subtract(v[19], v[18], k.one.get());
        stable = k.small(v[19], k.one.get()) ? stable + 1 : 0;
        if (stable >= 3 || Arithmetic::zero(v[9])) {
            if (a.compare(out, k.zero.get()) <= 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
            return;
        }
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}
}

namespace {
void tail_value(Kernel &k, D *out, const D *logarithm, bool complement, bool log_output) {
    if (log_output && !complement) { k.a.copy(out, logarithm); return; }
    if (complement) {
        k.function(out, LMMC_NUMERIC_EXPM1, logarithm); k.a.negate(out, out);
    } else k.exponential(out, logarithm);
    k.probability(out);
    if (log_output) k.logarithm(out, out);
}
}

void beta_tail(Kernel &k, D *out, const D *x, const D *y, const D *first, const D *second,
    bool upper, bool log_output) {
    auto &a = k.a;
    if (Arithmetic::zero(x) || Arithmetic::zero(y)) {
        const bool one = Arithmetic::zero(x) == upper;
        if (!one && log_output) throw Failure{LMMC_NUMERIC_RANGE};
        a.integer(out, one && !log_output ? 1 : 0); return;
    }
    if (a.compare(first, second) == 0 && a.compare(x, y) == 0) {
        if (log_output) k.logarithm(out, k.half.get());
        else a.copy(out, k.half.get());
        return;
    }
    Values v(a, 5);
    // B(a,1) and B(1,b) are elementary, also for enormous shapes.
    if (a.compare(second, k.one.get()) == 0) {
        k.log_probability(v[0], x, y); a.multiply(v[0], v[0], first);
        tail_value(k, out, v[0], upper, log_output);
        return;
    }
    if (a.compare(first, k.one.get()) == 0) {
        k.log_probability(v[0], y, x); a.multiply(v[0], v[0], second);
        tail_value(k, out, v[0], !upper, log_output);
        return;
    }
    a.add(v[0], second, k.one.get()); a.multiply(v[0], v[0], x);
    a.add(v[1], first, k.one.get()); a.multiply(v[1], v[1], y);
    const bool lower = a.compare(v[0], v[1]) < 0;
    const D *sx = lower ? x : y, *sy = lower ? y : x;
    const D *alpha = lower ? first : second, *beta = lower ? second : first;
    fraction(k, v[2], sx, sy, alpha, beta);
    beta_kernel(k, v[3], sx, sy, alpha, beta, false);
    k.logarithm(v[4], v[2]); a.add(v[3], v[3], v[4]);
    k.logarithm(v[4], alpha); a.subtract(v[3], v[3], v[4]);
    tail_value(k, out, v[3], lower == upper, log_output);
}

void beta_log_argument(Kernel &k, D *out, const D *log_x, const D *first, const D *second,
    const D *log_divisor, bool density, bool upper, bool log_output) {
    auto &a = k.a;
    Values v(a, 7);
    k.logarithm(v[0], second); a.add(v[1], v[0], log_x);
    k.logarithm(v[2], k.epsilon.get());
    a.add(v[3], second, k.one.get()); k.logarithm(v[3], v[3]); a.add(v[3], v[3], log_x);
    if (a.compare(v[3], v[2]) < 0) {
        // On [0,x], |(b-1)log(1-t)| <= 2(b+1)x. The omitted
        // logarithmic correction is below twice the series tolerance.
        beta_log(k, v[4], first, second);
        a.multiply(v[5], first, log_x); a.subtract(v[5], v[5], v[4]);
        if (density) {
            a.subtract(v[5], v[5], log_divisor);
            if (log_output) a.copy(out, v[5]);
            else k.exponential(out, v[5]);
        } else {
            k.logarithm(v[6], first); a.subtract(v[5], v[5], v[6]);
            tail_value(k, out, v[5], upper, log_output);
        }
        return;
    }
    k.exponential(v[3], v[1]);
    a.add(v[4], first, v[3]); a.add(v[4], v[4], k.one.get());
    k.logarithm(v[4], v[4]); a.multiply(v[4], v[4], k.two.get());
    a.integer(v[5], 4); k.logarithm(v[5], v[5]); a.add(v[4], v[4], v[5]);
    a.subtract(v[4], v[4], v[0]);
    // beta(a,b), with z=b*x: the normalization and integrand together
    // have log-relative error <4(a+z+1)^2/b in this small-x domain.
    if (a.compare(v[4], v[2]) >= 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    if (!density) gamma_tail(k, out, first, v[3], upper, log_output);
    else {
        gamma_kernel(k, v[4], first, v[3]);
        a.subtract(v[4], v[4], log_divisor);
        if (log_output) a.copy(out, v[4]);
        else k.exponential(out, v[4]);
    }
}

} // namespace lmmc::numeric::distribution
