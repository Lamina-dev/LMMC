#include "quadrature_internal.hpp"

namespace lmmc::numeric::quadrature {
namespace {
void exponential(Arithmetic &a, D *out, const D *value) {
    a.execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_exp_q(out, value, &a.context().decimal, &flags);
    a.check(ok, flags, out);
}
}

void tanh_sinh(Problem &p) {
    // A square-root endpoint singularity needs twice the coordinate precision.
    // Coordinates keep their guard digits, but ScalarFunction uses the public context.
    auto context = guarded_context(p.a, 2, 16);
    Arithmetic a(&context, p.result.status);
    Values v(a, 22);
    auto *h = v[0], *t = v[1], *et = v[2], *inverse = v[3], *sinh = v[4], *cosh = v[5];
    auto *q = v[6], *denominator = v[7], *distance = v[8], *weight = v[9];
    auto *xleft = v[10], *xright = v[11], *sample = v[12], *sum = v[13];
    auto *magnitude = v[14], *last = v[15], *threshold = v[16], *epsilon = v[17];
    auto *previous = v[18], *error = v[19], *half = v[20], *center = v[21];
    auto pi_result = lmmc_numeric_pi_q(&context);
    Decimal pi(pi_result.value);
    if (pi_result.code != LMMC_NUMERIC_OK) throw Failure{pi_result.code, pi_result.status};
    a.check(1, pi_result.status, pi.get());
    p.midpoint(center, p.lower, p.upper, a);
    if (a.compare(center, p.lower) <= 0 || a.compare(center, p.upper) >= 0)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    p.half_width(half, p.lower, p.upper, a);
    a.integer(epsilon, 10);
    a.integer(t, -p.a.context().decimal.precision - 4);
    a.power(epsilon, epsilon, t);
    a.integer(h, 1);
    for (std::size_t level = 0; level < p.request.maximum_levels; ++level) {
        p.sample(sample, center);
        a.multiply(weight, half, pi.get());
        a.multiply(weight, weight, p.half());
        a.multiply(sum, sample, weight);
        a.integer(last, 0);
        std::size_t small = 0;
        bool endpoint = false;
        for (std::size_t k = 1;; ++k) {
            a.unsigned_integer(t, k);
            a.multiply(t, t, h);
            exponential(a, et, t);
            a.divide(inverse, p.one(), et);
            a.subtract(sinh, et, inverse);
            a.multiply(sinh, sinh, p.half());
            a.add(cosh, et, inverse);
            a.multiply(cosh, cosh, p.half());
            a.multiply(q, pi.get(), sinh);
            a.negate(q, q);
            exponential(a, q, q);
            a.add(denominator, p.one(), q);
            a.divide(distance, q, denominator);
            a.divide(weight, distance, denominator);
            a.multiply(weight, weight, cosh);
            a.multiply(weight, weight, pi.get());
            a.multiply(weight, weight, half);
            a.multiply(weight, weight, p.two());
            a.multiply(distance, distance, half);
            a.multiply(distance, distance, p.two());
            a.add(xleft, p.lower, distance);
            a.subtract(xright, p.upper, distance);
            if (a.zero(weight) || a.compare(xleft, p.lower) <= 0 ||
                a.compare(xright, p.upper) >= 0) {
                if (k == 1) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
                endpoint = true;
                break;
            }
            p.room(2);
            p.sample(sample, xleft);
            a.multiply(sample, sample, weight);
            a.add(sum, sum, sample);
            a.abs(magnitude, sample);
            p.sample(sample, xright);
            a.multiply(sample, sample, weight);
            a.add(sum, sum, sample);
            a.abs(sample, sample);
            a.add(magnitude, magnitude, sample);
            a.abs(threshold, sum);
            if (a.compare(threshold, p.one()) < 0) a.copy(threshold, p.one());
            a.multiply(threshold, threshold, epsilon);
            // Tail truncation also follows the requested integral tolerance.
            a.multiply(inverse, sum, h);
            a.abs(inverse, inverse);
            a.multiply(inverse, inverse, p.request.relative_tolerance);
            if (a.compare(inverse, p.request.absolute_tolerance) < 0)
                a.copy(inverse, p.request.absolute_tolerance);
            a.divide(inverse, inverse, h);
            a.multiply(inverse, inverse, p.half());
            a.multiply(inverse, inverse, p.half());
            if (a.compare(inverse, threshold) < 0) a.copy(threshold, inverse);
            if (a.compare(magnitude, threshold) <= 0 && a.compare(magnitude, last) <= 0) ++small;
            else small = 0;
            a.copy(last, magnitude);
            if (small >= 2) break;
            if (k == std::numeric_limits<std::size_t>::max())
                throw Stopped{LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT};
        }
        a.multiply(sum, sum, h);
        a.multiply(last, last, h);
        a.multiply(last, last, p.two());
        if (!level) p.publish(sum);
        else {
            a.subtract(error, sum, previous);
            a.abs(error, error);
            const bool unchanged = a.zero(error);
            // Include the last omitted-tail scale, not just agreement of two grids.
            if (a.compare(error, last) < 0) a.copy(error, last);
            p.publish(sum, error);
            ++p.result.refinements;
            if (p.converged(sum, error)) return;
            if (endpoint && unchanged) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        }
        a.copy(previous, sum);
        a.multiply(h, h, p.half());
        if (a.zero(h)) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    }
    throw Stopped{LMMC_NUMERIC_QUADRATURE_LEVEL_LIMIT};
}
} // namespace lmmc::numeric::quadrature
