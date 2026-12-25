#include "special_complex.hpp"

namespace lmmc::numeric::certified {

using C = complex_enclosure;

// The Laplace fractions for sqrt(pi) w(i*z) and sqrt(u) exp(u) E1(u),
// u=z^2, differ only in their partial numerators (DLMF 7.9 and 6.9).
C complex_functions::fraction(const C &z, bool gaussian) {
    auto p = integer(1), previous_p = integer(0);
    auto q = copy(z), previous_q = integer(1);
    auto determinant = copy(one);
    auto square = w.multiply(z.real, z.real);
    auto epsilon = w.multiply(w.point(tolerance.get()), w.point(tolerance.get()));
    for (std::uint64_t n = 1; n <= 16 * static_cast<std::uint64_t>(w.precision()); ++n) {
        w.term(n);
        auto a = gaussian ? w.divide(w.integer(n), two) : w.integer((n + 1) / 2);
        determinant = w.multiply(determinant, a);
        // The tail t=a/(z+...) has Re t >= 0 and |t| <= a/Re z.
        // Re(q/q_prev) >= Re z, so |q+t*q_prev| >= Re(z)*|q_prev|.
        // Bound the convergent error using the continuant determinant.
        auto denominator = w.multiply(square, w.multiply(norm(q), norm(previous_q)));
        if (!positive(denominator)) throw Refine{};
        auto numerator = w.multiply(determinant, determinant);
        if (w.compare(numerator.hi.get(), w.multiply(denominator, epsilon).lo.get()) < 0)
            return widen(div(p, q), tolerance.get());
        auto next_p = add(mul(z, p), mul(previous_p, a));
        auto next_q = add(mul(z, q), mul(previous_q, a));
        previous_p = std::move(p);
        previous_q = std::move(q);
        p = std::move(next_p);
        q = std::move(next_q);
    }
    throw Refine{};
}

// Expand 1/(1+t/z) in the Stieltjes integral with weight
// exp(-t)*t^(a-1)/Gamma(a), a=1 or 1/2. Rotate the path by +/-pi/4
// towards z. Then |1+t/z| >= 1/sqrt(2) even at either lip of the cut,
// and replacing exp(-t) by exp(-|t|/sqrt(2)) costs at most 2^(n+1).
C complex_functions::asymptotic(const C &z, bool gaussian) {
    auto inverse = div(integer(1), neg(z));
    auto sum = integer(1), term = integer(1);
    auto factor = copy(two);
    for (std::uint64_t n = 1; n <= 4 * static_cast<std::uint64_t>(w.precision()); ++n) {
        w.term(n);
        auto a = gaussian ? w.divide(w.integer(2 * n - 1), two) : w.integer(n);
        term = mul(mul(term, inverse), a);
        factor = w.multiply(factor, two);
        auto radius = w.multiply(factor, w.point(bound(term).get()));
        if (w.compare(radius.hi.get(), tolerance.get()) < 0)
            return widen(sum, radius.hi.get());
        sum = add(sum, term);
    }
    throw Refine{};
}

C complex_functions::series(const C &z, bool gaussian) {
    auto limit = w.multiply(two, w.point(bound(z).get()));
    auto term = integer(1), sum = integer(gaussian ? 1 : 0);
    for (std::uint64_t n = 1;; ++n) {
        w.term(n);
        if (n > (std::numeric_limits<std::uint64_t>::max() - 1) / 2) resource();
        auto k = w.integer(n);
        term = div(mul(term, z), k);
        auto contribution = div(term, gaussian ? w.integer(2 * n + 1) : std::move(k));
        if (n > 1 && w.compare(limit.hi.get(), w.small(n).get()) < 0) {
            // Subsequent ratios have modulus below 1/2.
            auto radius = w.multiply(two, w.point(bound(contribution).get()));
            if (w.compare(radius.hi.get(), tolerance.get()) < 0)
                return widen(sum, radius.hi.get());
        }
        sum = add(sum, contribution);
    }
}

C complex_functions::ei(const C &z, bool e1) {
    const bool axis = zero(z.imaginary);
    const bool below = lmmc_decimal_sign(z.imaginary.lo.get());
    auto u = e1 ? copy(z) : neg(z);
    auto magnitude = w.monotone(lmmc_decimal_sqrt_q, norm(u));
    const auto precision = static_cast<std::uint64_t>(w.precision());
    const bool far = w.compare(magnitude.lo.get(), w.small(6 * precision).get()) >= 0;
    const bool use_fraction = !far && w.compare(magnitude.lo.get(), w.small(precision / 3).get()) > 0 &&
        w.compare(u.real.lo.get(), w.negative(w.divide(magnitude, two)).hi.get()) >= 0;
    C value;
    if (far || use_fraction) {
        if (far) {
            value = div(asymptotic(u, false), u);
        } else {
            auto root = sqrt(u);
            value = div(fraction(root, false), root);
        }
        value = mul(exp(neg(u)), value);
        if (!e1) {
            value = neg(value);
            if (!axis) value.imaginary = below ? w.subtract(value.imaginary, pi()) :
                                                w.add(value.imaginary, pi());
        }
    } else {
        if (!euler_.lo) euler_ = w.negative(gamma_function(w, LMMC_NUMERIC_DIGAMMA,
                                                          {one.lo.get(), nullptr}));
        value = add(shift(log(z), euler_), series(neg(u), false));
        if (e1) value = neg(value);
    }
    if (axis) {
        if (!positive(z.real) && !negative(z.real)) throw Refine{};
        value.imaginary = negative(z.real) ? copy(pi()) : w.integer(0);
        if (below != e1) value.imaginary = w.negative(value.imaginary);
    }
    return value;
}

C complex_functions::integral(lmmc_numeric_function_t function, const C &z) {
    if (function == LMMC_NUMERIC_LI) return ei(log(z), false);
    if (function == LMMC_NUMERIC_EI || function == LMMC_NUMERIC_E1)
        return ei(z, function == LMMC_NUMERIC_E1);

    const bool sine = function == LMMC_NUMERIC_SI;
    const bool left = negative(z.real);
    const bool below = lmmc_decimal_sign(z.imaginary.lo.get());
    auto iz = left ? neg(rotate(z)) : rotate(z);
    if (sine && w.compare(bound(z).get(), one.lo.get()) < 0) {
        // Use the entire parts alone to avoid cancelling logarithms at zero.
        auto value = rotate(div(sub(series(neg(iz), false), series(iz, false)), two));
        if (zero(z.real)) value.real = copy(z.real);
        return left ? neg(value) : std::move(value);
    }
    auto a = ei(iz, false);
    if (!sine && zero(z.imaginary)) {
        auto phase = left ? copy(pi()) : w.integer(0);
        if (below) phase = w.negative(phase);
        return {std::move(a.real), std::move(phase)};
    }
    auto b = ei(neg(iz), false);
    if (zero(z.real)) {
        if (sine) return {copy(z.real), w.divide(w.subtract(b.real, a.real), two)};
        auto phase = w.divide(pi(), two);
        if (below) phase = w.negative(phase);
        return {w.divide(w.add(a.real, b.real), two), std::move(phase)};
    }
    if (sine) {
        auto value = div(rotate(sub(b, a)), two);
        value.real = w.subtract(value.real, w.divide(pi(), two));
        return left ? neg(value) : std::move(value);
    }
    auto value = div(add(a, b), two);
    if (left) value.imaginary = below ? w.subtract(value.imaginary, pi()) : w.add(value.imaginary, pi());
    return value;
}

C complex_functions::error(const C &z, bool complement) {
    if (negative(z.real)) {
        auto value = neg(error(neg(z), complement));
        return complement ? shift(value, two) : std::move(value);
    }
    auto square = mul(z, z);
    auto root_pi = w.monotone(lmmc_decimal_sqrt_q, pi());
    auto size = norm(z);
    const auto precision = static_cast<std::uint64_t>(w.precision());
    const bool far = w.compare(size.lo.get(), w.small(6 * precision).get()) >= 0;
    const bool use_fraction = !far && w.compare(w.multiply(z.real, z.real).lo.get(),
                                                 w.small(precision / 3).get()) > 0;
    C value;
    if (far || use_fraction) {
        // erfc(z) = exp(-z^2) w(i*z); never subtract the small tail from one.
        auto scaled = far ? div(asymptotic(square, true), z) : fraction(z, true);
        value = div(mul(exp(neg(square)), scaled), root_pi);
        if (!complement) value = sub(integer(1), value);
    } else {
        value = mul(mul(z, series(neg(square), true)), w.divide(two, root_pi));
        if (complement) value = sub(integer(1), value);
    }
    if (zero(z.real)) value.real = complement ? copy(one) : copy(z.real);
    return value;
}

Interval exponential_integral(Work &work, lmmc_numeric_function_t function,
                              lmmc_numeric_real_view_t input) {
    if (lmmc_decimal_is_zero(input.numerator) ||
        (lmmc_decimal_sign(input.numerator) && function != LMMC_NUMERIC_EI))
        throw Failure{LMMC_NUMERIC_DOMAIN};
    if (function == LMMC_NUMERIC_LI && work.compare(input.numerator,
            input.denominator ? input.denominator : work.small(1).get()) == 0)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    C z{work.ratio(input.numerator, input.denominator), work.integer(0)};
    return complex_functions(work).integral(function, z).real;
}

} // namespace lmmc::numeric::certified
