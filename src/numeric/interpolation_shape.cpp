#include "interpolation_internal.hpp"

namespace lmmc::numeric::interpolation {
namespace {
bool same_sign(const D *a, const D *b) {
    return !Arithmetic::zero(a) && !Arithmetic::zero(b) &&
        lmmc_decimal_sign(a) == lmmc_decimal_sign(b);
}

void endpoint(Arithmetic &a, D *out, const D *h1, const D *h2,
    const D *s1, const D *s2, Values &t, const D *two, const D *three) {
    a.fma(t[0], two, h1, h2);
    a.multiply(t[0], t[0], s1);
    a.multiply(t[1], h1, s2);
    a.subtract(t[0], t[0], t[1]);
    a.add(t[1], h1, h2);
    a.divide(out, t[0], t[1]);
    if (!same_sign(out, s1)) a.integer(out, 0);
    else if (!same_sign(s1, s2)) {
        a.abs(t[0], out);
        a.multiply(t[1], three, s1);
        a.abs(t[2], t[1]);
        if (a.compare(t[0], t[2]) > 0) a.copy(out, t[1]);
    }
}
} // namespace

void shape(Arithmetic &a, const lmmc_numeric_interpolation_request_t &r,
    const Values &h, const Values &slopes, Values &b, Values &c, Values &d) {
    const auto n = r.count;
    Values derivative(a, n), t(a, 4), constants(a, 3);
    auto *two = constants[0], *three = constants[1], *zero = constants[2];
    a.integer(two, 2); a.integer(three, 3); a.integer(zero, 0);
    if (r.method == LMMC_NUMERIC_INTERPOLATION_PCHIP) {
        if (n == 2) {
            a.copy(derivative[0], slopes[0]);
            a.copy(derivative[1], slopes[0]);
        } else {
            endpoint(a, derivative[0], h[0], h[1], slopes[0], slopes[1], t, two, three);
            endpoint(a, derivative[n - 1], h[n - 2], h[n - 3], slopes[n - 2], slopes[n - 3], t, two, three);
            for (std::size_t i = 1; i + 1 < n; ++i) {
                if (!same_sign(slopes[i - 1], slopes[i])) a.copy(derivative[i], zero);
                else {
                    a.fma(t[0], two, h[i], h[i - 1]);
                    a.fma(t[1], two, h[i - 1], h[i]);
                    a.add(t[2], t[0], t[1]);
                    a.divide(t[0], t[0], slopes[i - 1]);
                    a.divide(t[1], t[1], slopes[i]);
                    a.add(t[0], t[0], t[1]);
                    a.divide(derivative[i], t[2], t[0]);
                }
            }
        }
    } else {
        if (n > std::numeric_limits<std::size_t>::max() - 3) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        Values m(a, n + 3);
        for (std::size_t i = 0; i + 1 < n; ++i) a.copy(m[i + 2], slopes[i]);
        a.multiply(t[0], two, m[2]); a.subtract(m[1], t[0], m[3]);
        a.multiply(t[0], two, m[1]); a.subtract(m[0], t[0], m[2]);
        a.multiply(t[0], two, m[n]); a.subtract(m[n + 1], t[0], m[n - 1]);
        a.multiply(t[0], two, m[n + 1]); a.subtract(m[n + 2], t[0], m[n]);
        for (std::size_t i = 0; i < n; ++i) {
            a.subtract(t[0], m[i + 3], m[i + 2]); a.abs(t[0], t[0]);
            a.subtract(t[1], m[i + 1], m[i]); a.abs(t[1], t[1]);
            a.add(t[2], t[0], t[1]);
            if (Arithmetic::zero(t[2]) || a.compare(t[2], r.controls.akima_tolerance) < 0) {
                a.add(t[3], m[i + 1], m[i + 2]);
                a.divide(derivative[i], t[3], two);
            } else {
                a.multiply(t[3], t[0], m[i + 1]);
                a.fma(t[3], t[1], m[i + 2], t[3]);
                a.divide(derivative[i], t[3], t[2]);
            }
        }
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {
        a.copy(b[i], derivative[i]);
        a.multiply(t[0], three, slopes[i]);
        a.multiply(t[1], two, derivative[i]);
        a.subtract(t[0], t[0], t[1]);
        a.subtract(t[0], t[0], derivative[i + 1]);
        a.divide(c[i], t[0], h[i]);
        a.add(t[0], derivative[i], derivative[i + 1]);
        a.multiply(t[1], two, slopes[i]);
        a.subtract(t[0], t[0], t[1]);
        a.divide(t[0], t[0], h[i]);
        a.divide(d[i], t[0], h[i]);
    }
}
} // namespace lmmc::numeric::interpolation
