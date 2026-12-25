#include "distribution_internal.hpp"

namespace lmmc::numeric::distribution {
namespace {
void normal_root(Kernel &k, D *z, const D *probability, lmmc_numeric_real_view_t p,
    lmmc_numeric_real_view_t q) {
    auto &a = k.a;
    Values v(a, 6);
    auto *distance = v[0], *image = v[1], *density = v[2], *residual = v[3];
    auto *step = v[4], *scratch = v[5];
    a.rational(scratch, 1, 8);
    const bool centered = a.compare(probability, scratch) >= 0;
    k.constant();
    if (centered) {
        // p and q have a common denominator. Subtract before dividing so
        // even a displacement below one working ulp of 1/2 survives.
        a.subtract(distance, p.numerator, q.numerator); a.abs(distance, distance);
        a.divide(distance, distance, q.denominator); a.multiply(distance, distance, k.half.get());
        probability = distance;
        k.exponential(scratch, k.log_root_tau.get()); a.multiply(z, distance, scratch);
    } else {
        // Invert the leading Mills term: z^2 ~ w - log(w) - log(2*pi).
        k.logarithm(z, probability); a.multiply(z, z, k.two.get()); a.negate(z, z);
        k.logarithm(scratch, z); a.subtract(z, z, scratch);
        a.multiply(scratch, k.two.get(), k.log_root_tau.get()); a.subtract(z, z, scratch);
        a.sqrt(z, z);
    }
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        normal_probability(k, image, density, z, centered);
        if (centered) a.subtract(residual, probability, image);
        else a.subtract(residual, image, probability);
        // Halley's correction uses phi'(z) = -z phi(z). Check both
        // probability and displacement before the affine transformation.
        a.divide(step, residual, density);
        if (k.small(residual, probability) && k.small(step, z)) return;
        a.multiply(scratch, z, step); a.multiply(scratch, scratch, k.half.get());
        a.subtract(scratch, k.one.get(), scratch);
        a.divide(step, step, scratch); a.add(z, z, step);
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

void bracketed_root(Kernel &k, Values &v, lmmc_numeric_distribution_t family, const D *probability,
    const D *first, const D *second, bool upper, bool median) {
    auto &a = k.a;
    lmmc_numeric_distribution_t normalized = family;
    const D *alpha = first, *beta = second;
    if (family == LMMC_NUMERIC_DIST_GAMMA) beta = k.one.get();
    if (family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        normalized = LMMC_NUMERIC_DIST_GAMMA;
        a.multiply(v[17], first, k.half.get()); alpha = v[17]; beta = k.one.get();
    }
    a.integer(v[0], 0); a.integer(v[1], 1);
    if (normalized == LMMC_NUMERIC_DIST_GAMMA && a.compare(alpha, k.one.get()) > 0) a.copy(v[1], alpha);
    if (family == LMMC_NUMERIC_DIST_BETA) {
        a.add(v[2], first, second); a.divide(v[2], first, v[2]);
    } else a.multiply(v[2], v[1], k.half.get());
    if (median) a.integer(v[2], 0);
    else {
        bool bracketed = family == LMMC_NUMERIC_DIST_BETA;
        for (std::size_t n = 0; !bracketed && n < k.iterations; ++n) {
            a.execution.step();
            continuous(k, v[3], normalized, v[1], alpha, beta, false, upper);
            const int comparison = a.compare(v[3], probability);
            a.subtract(v[14], v[3], probability); a.abs(v[14], v[14]);
            // Start at the closer bracket endpoint; its residual and Newton
            // step below also certify roots lying exactly on that endpoint.
            a.copy(v[2], n == 0 || a.compare(v[14], v[15]) <= 0 ? v[1] : v[0]);
            a.copy(v[15], v[14]);
            if (upper ? comparison <= 0 : comparison >= 0) bracketed = true;
            else {
                a.copy(v[0], v[1]); a.multiply(v[1], v[1], k.two.get());
            }
        }
        if (!bracketed) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        if (family == LMMC_NUMERIC_DIST_BETA &&
            (a.compare(v[2], v[0]) <= 0 || a.compare(v[2], v[1]) >= 0)) {
            a.add(v[2], v[0], v[1]); a.multiply(v[2], v[2], k.half.get());
        }
    }
    bool converged = false;
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        continuous(k, v[6], normalized, v[2], alpha, beta, false, upper);
        a.subtract(v[7], v[6], probability); a.abs(v[8], v[7]);
        if (Arithmetic::zero(v[7])) { converged = true; break; }
        const bool below = upper ? a.compare(v[6], probability) > 0 : a.compare(v[6], probability) < 0;
        a.copy(below ? v[0] : v[1], v[2]);
        continuous(k, v[9], normalized, v[2], alpha, beta, true);
        if (!Arithmetic::zero(v[9])) {
            a.divide(v[10], v[7], v[9]);
            if (upper) a.negate(v[10], v[10]);
            a.subtract(v[11], v[2], v[10]);
            a.abs(v[12], v[10]); a.abs(v[13], v[2]); a.multiply(v[13], v[13], k.epsilon.get());
            if (a.compare(v[8], v[5]) <= 0 && a.compare(v[12], v[13]) <= 0) {
                converged = true; break;
            }
        } else a.copy(v[11], v[0]);
        if (a.compare(v[11], v[0]) <= 0 || a.compare(v[11], v[1]) >= 0) {
            a.add(v[11], v[0], v[1]); a.multiply(v[11], v[11], k.half.get());
        }
        if (a.compare(v[11], v[2]) == 0 || a.compare(v[11], v[0]) == 0 || a.compare(v[11], v[1]) == 0)
            throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        a.copy(v[2], v[11]);
    }
    if (!converged) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}
} // namespace

void quantile(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    lmmc_numeric_real_view_t p, lmmc_numeric_real_view_t q, const D *first, const D *second,
    const lmmc_numeric_context_t &target, std::uint32_t &status) {
    auto &a = k.a;
    const bool normal = family == LMMC_NUMERIC_DIST_NORMAL;
    Values v(a, normal ? 6 : 18);
    const bool symmetric = normal || family == LMMC_NUMERIC_DIST_STUDENT_T;
    const int order = a.compare(p.numerator, q.numerator);
    const bool reflect = symmetric && order < 0;
    const bool upper = symmetric || order > 0;
    auto *probability = v[4];
    a.divide(probability, order > 0 ? q.numerator : p.numerator, q.denominator);
    // The final tail residual allows three guard digits. Resolve the working
    // root before its single final rounding, including affine cancellation.
    const auto digits = k.target > 3 ? k.target - 3 : 1;
    lmmc_decimal_triple_t t{LMMC_DECIMAL_FINITE, 0, 0, 1, -digits};
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_from_triple_q(v[5], &t, &flags);
    a.check(ok, flags, v[5]);
    a.multiply(v[5], v[5], probability);
    if (normal) {
        if (!order) a.integer(v[2], 0);
        else normal_root(k, v[2], probability, p, q);
    } else bracketed_root(k, v, family, probability, first, second, upper, symmetric && !order);
    if (reflect) a.negate(v[2], v[2]);
    if (family == LMMC_NUMERIC_DIST_NORMAL) a.fma(out, v[2], second, first);
    else if (family == LMMC_NUMERIC_DIST_GAMMA) a.multiply(out, v[2], second);
    else if (family == LMMC_NUMERIC_DIST_CHI_SQUARED) a.multiply(out, v[2], k.two.get());
    else a.copy(out, v[2]);
    std::uint32_t final_flags = 0;
    Arithmetic final(&target, final_flags);
    final.round(out, out);
    if (final_flags & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW))
        throw Failure{LMMC_NUMERIC_RANGE, final_flags};
    continuous(k, v[0], family, out, first, second, false, order > 0);
    a.subtract(v[1], v[0], probability); a.abs(v[1], v[1]);
    if (a.compare(v[1], v[5]) > 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    status = final_flags;
}

} // namespace lmmc::numeric::distribution
