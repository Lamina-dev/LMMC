#include "interpolation_internal.hpp"

namespace lmmc::numeric::interpolation {
namespace {
void solve(Arithmetic &a, std::size_t n, const Values &sub, Values &dia,
    const Values &sup, Values &rhs, Values &t) {
    for (std::size_t i = 1; i < n; ++i) {
        if (Arithmetic::zero(dia[i - 1])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        a.divide(t[0], sub[i], dia[i - 1]);
        a.multiply(t[1], t[0], sup[i - 1]);
        a.subtract(dia[i], dia[i], t[1]);
        a.multiply(t[1], t[0], rhs[i - 1]);
        a.subtract(rhs[i], rhs[i], t[1]);
    }
    if (Arithmetic::zero(dia[n - 1])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    a.divide(rhs[n - 1], rhs[n - 1], dia[n - 1]);
    for (std::size_t i = n - 1; i > 0; --i) {
        a.multiply(t[0], sup[i - 1], rhs[i]);
        a.subtract(t[0], rhs[i - 1], t[0]);
        a.divide(rhs[i - 1], t[0], dia[i - 1]);
    }
}
} // namespace

void spline(Arithmetic &a, const lmmc_numeric_interpolation_request_t &r,
    const Values &h, const Values &slopes, Values &b, Values &c, Values &d) {
    const auto n = r.count, last = n - 1;
    const auto boundary = r.controls.boundary;
    Values moments(a, n), sub(a, n), dia(a, n), sup(a, n), rhs(a, n), t(a, 6), constants(a, 4);
    auto *one = constants[0], *two = constants[1], *three = constants[2], *six = constants[3];
    a.integer(one, 1); a.integer(two, 2); a.integer(three, 3); a.integer(six, 6);
    for (std::size_t i = 0; i < n; ++i) {
        a.integer(sub[i], 0); a.integer(dia[i], 0); a.integer(sup[i], 0); a.integer(rhs[i], 0);
    }
    const std::size_t offset = boundary == LMMC_NUMERIC_SPLINE_NOT_A_KNOT ? 1 : 0;
    for (std::size_t i = 1; i < last; ++i) {
        const auto row = i - offset;
        a.copy(sub[row], h[i - 1]);
        a.add(t[0], h[i - 1], h[i]);
        a.multiply(dia[row], two, t[0]);
        a.copy(sup[row], h[i]);
        a.subtract(t[0], slopes[i], slopes[i - 1]);
        a.multiply(rhs[row], six, t[0]);
    }
    if (boundary == LMMC_NUMERIC_SPLINE_NOT_A_KNOT) {
        if (n == 3) {
            a.add(t[0], h[0], h[1]);
            a.multiply(t[0], three, t[0]);
            a.divide(moments[0], rhs[0], t[0]);
            a.copy(moments[1], moments[0]); a.copy(moments[2], moments[0]);
        } else {
            const auto count = n - 2;
            a.add(t[0], h[0], h[1]);
            a.multiply(t[1], h[0], t[0]);
            a.divide(t[1], t[1], h[1]);
            a.fma(dia[0], two, t[0], t[1]);
            a.multiply(t[1], h[0], h[0]);
            a.divide(t[1], t[1], h[1]);
            a.subtract(sup[0], h[1], t[1]);
            a.integer(sub[0], 0);
            const auto *ha = h[n - 3], *hb = h[n - 2];
            a.multiply(t[1], hb, hb); a.divide(t[1], t[1], ha);
            a.subtract(sub[count - 1], ha, t[1]);
            a.add(t[0], ha, hb);
            a.multiply(t[1], hb, t[0]); a.divide(t[1], t[1], ha);
            a.fma(dia[count - 1], two, t[0], t[1]);
            a.integer(sup[count - 1], 0);
            solve(a, count, sub, dia, sup, rhs, t);
            for (std::size_t i = 0; i < count; ++i) a.copy(moments[i + 1], rhs[i]);
            a.add(t[0], h[0], h[1]); a.multiply(t[0], t[0], moments[1]);
            a.multiply(t[1], h[0], moments[2]); a.subtract(t[0], t[0], t[1]);
            a.divide(moments[0], t[0], h[1]);
            a.add(t[0], ha, hb); a.multiply(t[0], t[0], moments[n - 2]);
            a.multiply(t[1], hb, moments[n - 3]); a.subtract(t[0], t[0], t[1]);
            a.divide(moments[last], t[0], ha);
        }
    } else if (boundary == LMMC_NUMERIC_SPLINE_PERIODIC) {
        const auto count = last;
        const auto *corner = h[count - 1];
        Values auxiliary(a, count), diagonal_copy(a, count);
        a.add(t[0], corner, h[0]); a.multiply(dia[0], two, t[0]);
        a.copy(sup[0], h[0]);
        a.subtract(t[0], slopes[0], slopes[count - 1]); a.multiply(rhs[0], six, t[0]);
        // Sherman-Morrison also handles three samples: the two off-diagonal
        // contributions then share the same matrix entry and must add.
        a.negate(t[2], dia[0]);
        a.subtract(dia[0], dia[0], t[2]);
        a.multiply(t[0], corner, corner); a.divide(t[0], t[0], t[2]);
        a.subtract(dia[count - 1], dia[count - 1], t[0]);
        a.integer(sup[count - 1], 0);
        for (std::size_t i = 0; i < count; ++i) {
            a.integer(auxiliary[i], 0);
            a.copy(diagonal_copy[i], dia[i]);
        }
        a.copy(auxiliary[0], t[2]); a.copy(auxiliary[count - 1], corner);
        solve(a, count, sub, dia, sup, rhs, t);
        solve(a, count, sub, diagonal_copy, sup, auxiliary, t);
        a.divide(t[3], corner, t[2]);
        a.fma(t[4], t[3], rhs[count - 1], rhs[0]);
        a.fma(t[5], t[3], auxiliary[count - 1], auxiliary[0]);
        a.add(t[5], one, t[5]);
        if (Arithmetic::zero(t[5])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        a.divide(t[4], t[4], t[5]);
        for (std::size_t i = 0; i < count; ++i) {
            a.multiply(t[0], auxiliary[i], t[4]);
            a.subtract(moments[i], rhs[i], t[0]);
        }
        a.copy(moments[last], moments[0]);
    } else {
        a.copy(dia[0], one); a.copy(dia[last], one);
        if (boundary == LMMC_NUMERIC_SPLINE_CLAMPED) {
            a.multiply(dia[0], two, h[0]); a.copy(sup[0], h[0]);
            a.subtract(t[0], slopes[0], r.controls.derivative_left); a.multiply(rhs[0], six, t[0]);
            a.copy(sub[last], h[last - 1]); a.multiply(dia[last], two, h[last - 1]);
            a.subtract(t[0], r.controls.derivative_right, slopes[last - 1]); a.multiply(rhs[last], six, t[0]);
        }
        solve(a, n, sub, dia, sup, rhs, t);
        moments.copy(rhs, a);
    }
    for (std::size_t i = 0; i < last; ++i) {
        a.divide(c[i], moments[i], two);
        a.subtract(t[0], moments[i + 1], moments[i]);
        a.divide(t[0], t[0], six); a.divide(d[i], t[0], h[i]);
        a.fma(t[0], two, moments[i], moments[i + 1]);
        a.multiply(t[0], h[i], t[0]); a.divide(t[0], t[0], six);
        a.subtract(b[i], slopes[i], t[0]);
    }
    a.fma(t[0], two, moments[last], moments[last - 1]);
    a.multiply(t[0], h[last - 1], t[0]); a.divide(t[0], t[0], six);
    a.add(b[last], slopes[last - 1], t[0]);
}
} // namespace lmmc::numeric::interpolation
