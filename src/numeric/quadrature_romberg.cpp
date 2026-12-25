#include "quadrature_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::quadrature {
void romberg(Problem &p) {
    auto &a = p.a;
    const auto levels = std::min(p.request.maximum_levels,
                                static_cast<std::size_t>(std::numeric_limits<std::size_t>::digits));
    Values previous(a, levels), current(a, levels), v(a, 10);
    auto *half = v[0], *h = v[1], *sum = v[2], *sample = v[3], *x = v[4];
    auto *index = v[5], *factor = v[6], *denominator = v[7], *delta = v[8], *four = v[9];
    p.half_width(half, p.lower, p.upper);
    p.sample(sum, p.lower);
    p.sample(sample, p.upper);
    a.add(sum, sum, sample);
    a.multiply(previous[0], half, sum);
    p.publish(previous[0]);
    a.integer(four, 4);
    std::size_t panels = 1;
    Decimal disagreement;
    for (std::size_t level = 1; level < p.request.maximum_levels; ++level) {
        if (level >= levels || panels > std::numeric_limits<std::size_t>::max() / 2)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT};
        p.room(panels);
        a.unsigned_integer(index, panels);
        a.divide(h, half, index);
        if (a.zero(h)) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        a.integer(sum, 0);
        for (std::size_t i = 0; i < panels; ++i) {
            a.unsigned_integer(index, 2 * i + 1);
            a.fma(x, index, h, p.lower);
            if (a.compare(x, p.lower) <= 0 || a.compare(x, p.upper) >= 0)
                throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
            p.sample(sample, x);
            a.add(sum, sum, sample);
        }
        a.multiply(current[0], previous[0], p.half());
        a.fma(current[0], h, sum, current[0]);
        a.copy(factor, four);
        for (std::size_t j = 1; j <= level; ++j) {
            a.subtract(delta, current[j - 1], previous[j - 1]);
            a.subtract(denominator, factor, p.one());
            a.divide(delta, delta, denominator);
            a.add(current[j], current[j - 1], delta);
            if (j < level) a.multiply(factor, factor, four);
        }
        a.subtract(delta, current[level], previous[level - 1]);
        a.abs(delta, delta);
        p.publish(current[level], delta);
        ++p.result.refinements;
        if (level == 1 && p.converged(current[level], delta)) {
            p.cross_check(p.lower, p.upper, current[level], delta);
            if (!p.converged(current[level], delta)) {
                disagreement = a.make();
                a.copy(disagreement.get(), delta);
            }
            p.publish(current[level], delta);
        } else if (disagreement) {
            // Unchanged nested grids cannot resolve an off-grid discrepancy.
            if (a.zero(delta)) {
                a.copy(delta, disagreement.get());
                p.publish(current[level], delta);
            } else disagreement.reset();
        }
        if (p.converged(current[level], delta)) return;
        current.swap(previous);
        panels *= 2;
    }
    throw Stopped{LMMC_NUMERIC_QUADRATURE_LEVEL_LIMIT};
}
} // namespace lmmc::numeric::quadrature
