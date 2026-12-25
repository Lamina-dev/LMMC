#pragma once

#include "certified_real.hpp"

namespace lmmc::numeric::certified {

class complex_functions {
public:
    using C = complex_enclosure;

    explicit complex_functions(Work &work)
        : w(work), one(w.integer(1)), two(w.integer(2)),
          tolerance(w.small(1, 4 - w.precision())) {}

    C integral(lmmc_numeric_function_t function, const C &z);
    C error(const C &z, bool complement);
    C gamma(const C &z, bool psi = false);
    C zeta(const C &s);
    C lambert(const C &z, bool lower);
    C elliptic(const C &m, bool second);

private:
    Work &w;
    const Interval one, two;
    const Decimal tolerance;
    Interval pi_, euler_;

    const Interval &pi() {
        if (!pi_.lo) pi_ = pi_interval(w);
        return pi_;
    }

    static bool zero(const Interval &a) {
        return lmmc_decimal_is_zero(a.lo.get()) && lmmc_decimal_is_zero(a.hi.get());
    }
    static bool positive(const Interval &a) {
        return !lmmc_decimal_sign(a.lo.get()) && !lmmc_decimal_is_zero(a.lo.get());
    }
    static bool negative(const Interval &a) {
        return lmmc_decimal_sign(a.hi.get()) && !lmmc_decimal_is_zero(a.hi.get());
    }
    Interval copy(const Interval &a) { return {w.copy(a.lo.get()), w.copy(a.hi.get())}; }
    C copy(const C &z) { return {copy(z.real), copy(z.imaginary)}; }
    C integer(std::uint64_t n) { return {w.integer(n), w.integer(0)}; }
    C neg(const C &z) { return {w.negative(z.real), w.negative(z.imaginary)}; }
    C rotate(const C &z) { return {w.negative(z.imaginary), copy(z.real)}; }
    C add(const C &a, const C &b) {
        return {w.add(a.real, b.real), w.add(a.imaginary, b.imaginary)};
    }
    C sub(const C &a, const C &b) {
        return {w.subtract(a.real, b.real), w.subtract(a.imaginary, b.imaginary)};
    }
    C shift(const C &a, const Interval &b) { return {w.add(a.real, b), copy(a.imaginary)}; }
    C mul(const C &a, const Interval &b) {
        return {w.multiply(a.real, b), w.multiply(a.imaginary, b)};
    }
    C mul(const C &a, const C &b) {
        if (zero(b.imaginary)) return mul(a, b.real);
        if (zero(a.imaginary)) return mul(b, a.real);
        return {w.subtract(w.multiply(a.real, b.real), w.multiply(a.imaginary, b.imaginary)),
                w.add(w.multiply(a.real, b.imaginary), w.multiply(a.imaginary, b.real))};
    }
    C div(const C &a, const Interval &b) {
        if (!positive(b)) throw Refine{};
        return {w.divide(a.real, b), w.divide(a.imaginary, b)};
    }
    C div(const C &a, const C &b) {
        if (zero(b.imaginary)) {
            if (negative(b.real)) return neg(div(a, w.negative(b.real)));
            return div(a, b.real);
        }
        auto denominator = norm(b);
        return div(mul(a, {copy(b.real), w.negative(b.imaginary)}), denominator);
    }
    Interval norm(const C &a) {
        auto value = w.add(w.multiply(a.real, a.real), w.multiply(a.imaginary, a.imaginary));
        if (lmmc_decimal_sign(value.lo.get())) value.lo = w.small(0);
        return value;
    }
    Decimal bound(const C &a) {
        return w.binary(lmmc_decimal_add_q, w.absolute_bound(a.real).get(),
                        w.absolute_bound(a.imaginary).get(), LMMC_DECIMAL_ROUND_CEILING);
    }
    C widen(const C &a, const lmmc_decimal_t *radius) {
        return {w.widen(a.real, radius), w.widen(a.imaginary, radius)};
    }
    C exp(const C &z) {
        auto magnitude = w.monotone(lmmc_decimal_exp_q, z.real);
        if (zero(z.imaginary)) return {std::move(magnitude), copy(z.imaginary)};
        return {w.multiply(magnitude, trig_interval(w, z.imaginary, true)),
                w.multiply(magnitude, trig_interval(w, z.imaginary, false))};
    }
    C log(const C &z);
    C sqrt(const C &z);
    C pi_trig(const C &z, bool cotangent = false);
    C fraction(const C &z, bool gaussian);
    C asymptotic(const C &z, bool gaussian);
    C ei(const C &z, bool e1);
    C series(const C &z, bool gaussian);
};

} // namespace lmmc::numeric::certified
