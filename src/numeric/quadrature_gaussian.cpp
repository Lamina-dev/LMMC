#include "quadrature_internal.hpp"

namespace lmmc::numeric::quadrature {
namespace {

// Monic orthogonal polynomials: P[k+1]=(x-alpha[k])*P[k]-beta[k]*P[k-1].
class polynomials {
public:
    polynomials(Arithmetic &arithmetic, std::size_t n, lmmc_numeric_quadrature_method_t method)
        : a(arithmetic), alpha(a, n), beta(a, n), scratch(a, 8) {
        for (std::size_t k = 0; k < n; ++k) {
            const auto i = static_cast<std::int64_t>(k);
            a.integer(alpha[k], method == LMMC_NUMERIC_QUADRATURE_LAGUERRE ? 2 * i + 1 : 0);
            if (!k) a.integer(beta[k], 0);
            else if (method == LMMC_NUMERIC_QUADRATURE_LEGENDRE)
                a.rational(beta[k], i * i, 4 * i * i - 1);
            else if (method == LMMC_NUMERIC_QUADRATURE_HERMITE) a.rational(beta[k], i, 2);
            else a.integer(beta[k], i * i);
        }
    }
    void evaluate(const D *x, std::size_t n, D *value, D *derivative, D *previous) {
        a.integer(scratch[0], 1);
        a.integer(scratch[1], 0);
        a.integer(scratch[2], 0);
        a.integer(scratch[3], 0);
        for (std::size_t k = 0; k < n; ++k) {
            a.subtract(scratch[7], x, alpha[k]);
            a.multiply(scratch[6], beta[k], scratch[1]);
            a.negate(scratch[6], scratch[6]);
            a.fma(scratch[4], scratch[7], scratch[0], scratch[6]);
            a.multiply(scratch[6], beta[k], scratch[3]);
            a.subtract(scratch[6], scratch[0], scratch[6]);
            a.fma(scratch[5], scratch[7], scratch[2], scratch[6]);
            scratch.swap_elements(1, 0);
            scratch.swap_elements(0, 4);
            scratch.swap_elements(3, 2);
            scratch.swap_elements(2, 5);
        }
        a.copy(value, scratch[0]);
        a.copy(derivative, scratch[2]);
        a.copy(previous, scratch[1]);
    }
    Arithmetic &a;
    Values alpha, beta, scratch;
};

void root(polynomials &polynomial, std::size_t degree, std::size_t index,
          const D *left, const D *right, const D *epsilon, const D *one,
          const D *half, Values &v, D *out) {
    auto &a = polynomial.a;
    auto *lo = v[0], *hi = v[1], *x = v[2], *value = v[3], *derivative = v[4];
    auto *previous = v[5], *next = v[6], *delta = v[7], *bound = v[8], *width = v[9];
    auto *correction = v[10];
    a.copy(lo, left);
    a.copy(hi, right);
    a.subtract(width, hi, lo);
    a.copy(correction, width);
    a.add(x, lo, hi);
    a.multiply(x, x, half);
    const bool left_negative = (degree - index) % 2 != 0;
    const auto limit = static_cast<std::size_t>(a.context().decimal.precision) * 8 + 64;
    for (std::size_t iteration = 0; iteration < limit; ++iteration) {
        polynomial.evaluate(x, degree, value, derivative, previous);
        if (a.zero(value)) { a.copy(out, x); return; }
        if ((lmmc_decimal_sign(value) != 0) == left_negative) a.copy(lo, x);
        else a.copy(hi, x);
        if (!a.zero(derivative)) {
            a.divide(delta, value, derivative);
            a.subtract(next, x, delta);
            a.abs(delta, delta);
            a.abs(bound, x);
            if (a.compare(bound, one) < 0) a.copy(bound, one);
            a.multiply(bound, bound, epsilon);
            if (a.compare(delta, bound) <= 0) { a.copy(out, next); return; }
        }
        bool bisect = false;
        // Either the bracket or the Newton correction must contract.
        if (iteration % 4 == 3) {
            a.subtract(bound, hi, lo);
            a.multiply(width, width, half);
            a.multiply(correction, correction, half);
            bisect = a.compare(bound, width) > 0 &&
                (a.zero(derivative) || a.compare(delta, correction) > 0);
            if (!a.zero(derivative)) a.copy(correction, delta);
            a.copy(width, bound);
        }
        if (a.zero(derivative) || bisect ||
            a.compare(next, lo) <= 0 || a.compare(next, hi) >= 0) {
            a.add(next, lo, hi);
            a.multiply(next, next, half);
        }
        if (a.compare(next, lo) <= 0 || a.compare(next, hi) >= 0) {
            a.copy(out, x);
            return;
        }
        a.copy(x, next);
    }
    throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
}
}

void gaussian(Problem &p) {
    // Guarded node payloads are borrowed by callbacks; their context remains public-p.
    // The recurrence loses digits near a root, so root/weight generation uses p+16.
    auto context = guarded_context(p.a, 1, 16);
    Arithmetic a(&context, p.result.status);
    const auto n = p.request.order;
    const auto method = p.request.method;
    polynomials polynomial(a, n, method);
    Values old(a, n), nodes(a, n), work(a, 11), v(a, 14);
    auto *left = v[0], *right = v[1], *epsilon = v[2], *exponent = v[3];
    auto *norm = v[4], *value = v[5], *derivative = v[6], *previous = v[7];
    auto *weight = v[8], *sum = v[9], *sample = v[10], *x = v[11];
    auto *center = v[12], *half_width = v[13];
    a.integer(left, method == LMMC_NUMERIC_QUADRATURE_LAGUERRE ? 0 :
                    method == LMMC_NUMERIC_QUADRATURE_LEGENDRE ? -1 : -2 * static_cast<std::int64_t>(n));
    a.integer(right, method == LMMC_NUMERIC_QUADRATURE_LAGUERRE ? 4 * static_cast<std::int64_t>(n) + 2 :
                     method == LMMC_NUMERIC_QUADRATURE_LEGENDRE ? 1 : 2 * static_cast<std::int64_t>(n));
    a.integer(epsilon, 10);
    a.integer(exponent, -context.decimal.precision + 8);
    a.power(epsilon, epsilon, exponent);
    for (std::size_t degree = 1; degree <= n; ++degree) {
        for (std::size_t i = 0; i < degree; ++i) {
            if (method != LMMC_NUMERIC_QUADRATURE_LAGUERRE && degree % 2 && i == degree / 2)
                a.integer(nodes[i], 0);
            else if (method != LMMC_NUMERIC_QUADRATURE_LAGUERRE && i >= (degree + 1) / 2)
                a.negate(nodes[i], nodes[degree - i - 1]);
            else root(polynomial, degree, i, i ? old[i - 1] : left,
                      i + 1 < degree ? old[i] : right, epsilon, p.one(), p.half(), work, nodes[i]);
        }
        nodes.swap(old);
    }
    if (method == LMMC_NUMERIC_QUADRATURE_HERMITE) {
        auto pi = lmmc_numeric_pi_q(&context);
        Decimal owned(pi.value);
        if (pi.code != LMMC_NUMERIC_OK) throw Failure{pi.code, pi.status};
        a.check(1, pi.status, owned.get());
        a.sqrt(norm, owned.get());
    } else a.integer(norm, method == LMMC_NUMERIC_QUADRATURE_LEGENDRE ? 2 : 1);
    for (std::size_t k = 1; k < n; ++k) a.multiply(norm, norm, polynomial.beta[k]);
    if (method == LMMC_NUMERIC_QUADRATURE_LEGENDRE) {
        p.midpoint(center, p.lower, p.upper, a);
        p.half_width(half_width, p.lower, p.upper, a);
    }
    a.integer(sum, 0);
    for (std::size_t i = 0; i < n; ++i) {
        polynomial.evaluate(old[i], n, value, derivative, previous);
        a.multiply(weight, derivative, previous);
        a.divide(weight, norm, weight);
        if (a.compare(weight, p.zero()) <= 0)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        if (method == LMMC_NUMERIC_QUADRATURE_LEGENDRE)
            a.fma(x, half_width, old[i], center);
        else a.copy(x, old[i]);
        p.sample(sample, x);
        a.fma(sum, weight, sample, sum);
    }
    if (method == LMMC_NUMERIC_QUADRATURE_LEGENDRE) a.multiply(sum, sum, half_width);
    p.publish(sum);
}
} // namespace lmmc::numeric::quadrature
