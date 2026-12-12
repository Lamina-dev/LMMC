#include "distribution_internal.hpp"

namespace lmmc::numeric::distribution {

void quantile(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    const D *p, const D *q, const D *first, const D *second,
    const lmmc_numeric_context_t &target, std::uint32_t &status) {
    auto &a = k.a;
    Values v(a, 18);
    const bool symmetric = family == LMMC_NUMERIC_DIST_NORMAL || family == LMMC_NUMERIC_DIST_STUDENT_T;
    const bool reflect = symmetric && a.compare(p, q) < 0;
    const bool upper = symmetric || a.compare(p, q) > 0;
    const D *probability = a.compare(p, q) < 0 ? p : q;
    if (!symmetric && !upper) probability = p;
    lmmc_numeric_distribution_t normalized = family;
    const D *alpha = first, *beta = second;
    if (family == LMMC_NUMERIC_DIST_NORMAL) { alpha = k.zero.get(); beta = k.one.get(); }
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
    if (symmetric && a.compare(p, q) == 0) a.integer(v[2], 0);
    else {
        bool bracketed = family == LMMC_NUMERIC_DIST_BETA;
        for (std::size_t n = 0; !bracketed && n < k.iterations; ++n) {
            a.execution.step();
            continuous(k, v[3], normalized, v[1], alpha, beta, false, upper);
            const int order = a.compare(v[3], probability);
            a.subtract(v[14], v[3], probability); a.abs(v[14], v[14]);
            // Start at the closer bracket endpoint; its residual and Newton
            // step below also certify roots lying exactly on that endpoint.
            a.copy(v[2], n == 0 || a.compare(v[14], v[15]) <= 0 ? v[1] : v[0]);
            a.copy(v[15], v[14]);
            if (upper ? order <= 0 : order >= 0) bracketed = true;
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
    // The final tail residual allows three guard digits. Resolve the working
    // root before its single final rounding, including affine cancellation.
    const auto digits = k.target > 3 ? k.target - 3 : 1;
    lmmc_decimal_triple_t t{LMMC_DECIMAL_FINITE, 0, 0, 1, -digits};
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_from_triple_q(v[4], &t, &flags);
    a.check(ok, flags, v[4]);
    a.multiply(v[5], v[4], probability);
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
    const bool final_upper = a.compare(p, q) > 0;
    const D *final_probability = final_upper ? q : p;
    continuous(k, v[14], family, out, first, second, false, final_upper);
    a.subtract(v[15], v[14], final_probability); a.abs(v[15], v[15]);
    a.multiply(v[16], final_probability, v[4]);
    if (a.compare(v[15], v[16]) > 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    status = final_flags;
}

} // namespace lmmc::numeric::distribution
