#include "special_complex.hpp"
#include "stirling_coefficients.hpp"

namespace lmmc::numeric::certified {

using C = complex_enclosure;

C complex_functions::log(const C &z) {
    const bool nx = negative(z.real), ny = lmmc_decimal_sign(z.imaginary.lo.get());
    auto x = nx ? w.negative(z.real) : copy(z.real);
    auto y = ny ? w.negative(z.imaginary) : copy(z.imaginary);
    if (zero(y)) {
        if (!positive(x)) throw Refine{};
        auto phase = nx ? copy(pi()) : w.integer(0);
        if (ny) phase = w.negative(phase);
        return {w.monotone(lmmc_decimal_ln_q, x), std::move(phase)};
    }
    if (!positive(y)) throw Refine{};
    auto square = norm(z);
    if (!positive(square)) throw Refine{};
    auto magnitude = w.divide(w.monotone(lmmc_decimal_ln_q, square), two);
    if (!positive(x) && !zero(x)) {
        // A unit-circle input to li can put Log(z) exactly on the imaginary axis.
        auto radius = w.divide(w.point(w.absolute_bound(x).get()), y);
        auto phase = w.widen(w.divide(pi(), two), radius.hi.get());
        if (ny) phase = w.negative(phase);
        return {std::move(magnitude), std::move(phase)};
    }
    return {std::move(magnitude), angle_interval(w, x, y, nx, ny)};
}

C complex_functions::sqrt(const C &z) {
    const bool nx = negative(z.real), ny = lmmc_decimal_sign(z.imaginary.lo.get());
    auto magnitude = w.monotone(lmmc_decimal_sqrt_q, norm(z));
    auto square = nx ? w.subtract(magnitude, z.real) : w.add(magnitude, z.real);
    if (!positive(square)) throw Refine{};
    auto large = w.monotone(lmmc_decimal_sqrt_q, w.divide(square, two));
    auto small = w.divide(z.imaginary, w.multiply(two, large));
    if (!nx) return {std::move(large), std::move(small)};
    if (!zero(z.imaginary) && !positive(z.imaginary) && !negative(z.imaginary)) throw Refine{};
    if (ny) return {w.negative(small), w.negative(large)};
    return {std::move(small), std::move(large)};
}

C complex_functions::pi_trig(const C &z, bool cotangent) {
    // Reduce before multiplying by pi: exact odd integers would otherwise
    // straddle a half-period rounding boundary at every working precision.
    auto turns = w.integral(w.divide(z.real, two).lo.get());
    auto reduced = w.subtract(z.real, w.multiply(two, w.point(turns.get())));
    if (w.compare(w.absolute_bound(reduced).get(), w.small(11, -1).get()) > 0) throw Refine{};
    auto iz = mul(C{w.negative(z.imaginary), std::move(reduced)}, pi());
    auto a = exp(iz), b = exp(neg(iz));
    auto twice_sine = rotate(sub(b, a));
    return cotangent ? div(add(a, b), twice_sine) : div(twice_sine, two);
}

C complex_functions::gamma(const C &z, bool psi) {
    if (negative(z.real)) {
        auto reflected = gamma(sub(integer(1), z), psi);
        if (psi) return sub(reflected, mul(pi_trig(z, true), pi()));
        return div({copy(pi()), w.integer(0)}, mul(pi_trig(z), reflected));
    }
    auto x = copy(z), recurrence = integer(psi ? 0 : 1);
    const auto limit = static_cast<std::uint64_t>(w.precision()) + 8;
    auto threshold = w.small(limit);
    while (w.compare(x.real.lo.get(), threshold.get()) < 0) {
        w.term(1);
        recurrence = psi ? add(recurrence, div(integer(1), x)) : mul(recurrence, x);
        x.real = w.add(x.real, one);
    }
    auto half = w.divide(one, two);
    auto main = log(x);
    auto inverse = div(integer(1), x);
    auto square = mul(inverse, inverse);
    if (psi) {
        main = sub(main, mul(inverse, half));
    } else {
        main = sub(mul(shift(x, w.negative(half)), main), x);
        main.real = w.add(main.real, w.divide(w.monotone(lmmc_decimal_ln_q, w.multiply(two, pi())), two));
    }
    auto power = psi ? copy(square) : std::move(inverse);
    auto factor = w.integer(psi ? 4 : 2);
    stirling_coefficients coefficients(w);
    for (std::uint64_t n = 1; n <= limit; ++n) {
        w.term(n);
        auto term = mul(power, coefficients.coefficient(n));
        if (psi) term = mul(term, w.integer(2 * n - 1));
        // DLMF 5.11(ii): sec(arg(x)/2) <= sqrt(2); psi takes one extra factor.
        auto radius = w.multiply(factor, w.point(bound(term).get()));
        if (w.compare(radius.hi.get(), tolerance.get()) < 0) {
            auto value = widen(main, radius.hi.get());
            return psi ? sub(value, recurrence) : div(exp(value), recurrence);
        }
        main = (n % 2 != 0) != psi ? add(main, term) : sub(main, term);
        power = mul(power, square);
        factor = w.multiply(factor, two);
    }
    throw Refine{};
}

C complex_functions::zeta(const C &s) {
    if (negative(s.real)) {
        auto other = sub(integer(1), s);
        auto power = exp(mul(s, w.monotone(lmmc_decimal_ln_q, w.multiply(two, pi()))));
        auto phase = pi_trig(div(s, two));
        return div(mul(mul(power, phase), mul(gamma(other), zeta(other))), pi());
    }
    if (w.compare(s.real.lo.get(), w.small(8 * static_cast<std::uint64_t>(w.precision())).get()) >= 0) {
        // The tail past 2^-s is at most 2*3^-Re(s). Bound it relative
        // to the first correction so a tiny imaginary part survives.
        auto leading = exp(mul(neg(s), w.monotone(lmmc_decimal_ln_q, two)));
        auto radius = w.multiply(w.point(tolerance.get()), w.point(bound(leading).get()));
        return shift(widen(leading, radius.hi.get()), one);
    }
    auto height = w.absolute_bound(s.imaginary);
    if (w.compare(height.get(), w.small(std::numeric_limits<std::size_t>::max() / 2).get()) > 0)
        resource();
    auto nearest = w.integral(height.get());
    std::uint64_t t = 0;
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_get_u64_q(&t, nearest.get(), &status);
    checked(ok, status);
    const auto n = static_cast<std::uint64_t>(w.precision()) + 8 + t / 2;
    auto exponent = neg(s);
    auto power = [&](const Interval &k) { return exp(mul(exponent, w.monotone(lmmc_decimal_ln_q, k))); };
    auto sum = integer(1);
    for (std::uint64_t k = 2; k < n; ++k) {
        w.term(k);
        sum = add(sum, power(w.integer(k)));
    }
    auto cutoff = w.integer(n);
    auto last = power(cutoff);
    sum = add(sum, add(div(last, two), div(mul(last, cutoff), shift(s, w.negative(one)))));
    auto factor = div(mul(last, s), cutoff);
    auto square = w.multiply(cutoff, cutoff);
    stirling_coefficients coefficients(w);
    for (std::uint64_t k = 1; k <= n; ++k) {
        w.term(k);
        auto term = mul(factor, coefficients.coefficient(k));
        sum = k % 2 ? add(sum, term) : sub(sum, term);
        // Euler-Maclaurin with |B_2k({x})| <= |B_2k|. After integrating
        // |x^(-s-2k)|, the last term costs at most 1+|Im s|/(Re s+2k-1).
        auto odd = w.integer(2 * k - 1), even = w.integer(2 * k);
        auto ratio = w.divide(w.point(height.get()), w.add(s.real, odd));
        auto radius = w.multiply(w.add(one, ratio), w.point(bound(term).get()));
        if (w.compare(radius.hi.get(), tolerance.get()) < 0) return widen(sum, radius.hi.get());
        auto rising = mul(shift(s, odd), shift(s, even));
        factor = div(mul(factor, rising), w.multiply(square, w.multiply(odd, even)));
    }
    throw Refine{};
}

C complex_functions::lambert(const C &z, bool lower) {
    auto logarithm = log(z);
    if (lower) logarithm.imaginary = w.subtract(logarithm.imaginary, w.multiply(two, pi()));
    auto delta = shift(mul(z, w.monotone(lmmc_decimal_exp_q, one)), one);
    C x;
    if (!lower && w.compare(norm(z).hi.get(), w.small(4, -2).get()) <= 0) {
        x = copy(z);
    } else if ((!lower || !lmmc_decimal_sign(z.imaginary.lo.get())) &&
               w.compare(norm(delta).hi.get(), w.small(5, -1).get()) < 0) {
        // The two germs at -1/e have opposite square-root signs (DLMF 4.13).
        auto p = sqrt(mul(delta, two));
        if (lower) p = neg(p);
        x = sub(sub(p, integer(1)), div(mul(delta, two), w.integer(3)));
    } else if (!lower && !negative(z.real)) {
        x = log(shift(z, one));
    } else if (!lower && w.compare(norm(z).hi.get(), one.lo.get()) <= 0) {
        x = sub(sqrt(mul(delta, two)), integer(1));
    } else {
        auto correction = log(logarithm);
        x = add(sub(logarithm, correction), div(correction, logarithm));
    }
    Decimal previous;
    for (std::uint64_t k = 1; k <= 64; ++k) {
        w.term(k);
        // Halley iterates need not enclose the root. Check the residual at
        // a point, so interval dependency does not grow between iterations.
        x.real.hi = w.copy(x.real.lo.get());
        x.imaginary.hi = w.copy(x.imaginary.lo.get());
        auto residual = sub(x, mul(z, exp(neg(x))));
        auto slope = shift(x, one);
        auto derivative = w.monotone(lmmc_decimal_sqrt_q, norm(slope));
        if (!positive(derivative)) throw Refine{};
        auto radius = w.divide(w.multiply(w.integer(4), w.point(bound(residual).get())), derivative);
        if (w.compare(radius.hi.get(), tolerance.get()) < 0 ||
            (previous && w.compare(radius.hi.get(), previous.get()) >= 0)) {
            // For |h|=r<1, the nonlinear part of (x+h)exp(h) is at most
            // (|x|+2)r^2. Rouche then isolates a root of w exp(w)-z.
            auto curvature = w.add(w.point(bound(x).get()), two);
            if (w.compare(radius.hi.get(), one.lo.get()) >= 0)
                throw Failure{LMMC_NUMERIC_STAGNATION};
            if (w.compare(w.multiply(w.multiply(two, radius), curvature).hi.get(), derivative.lo.get()) >= 0) {
                // At a double root a residual of order eps only locates
                // the root to sqrt(eps). Refine that case, not a stalled step.
                if (w.compare(w.multiply(radius, radius).hi.get(), tolerance.get()) <= 0) throw Refine{};
                throw Failure{LMMC_NUMERIC_STAGNATION};
            }
            auto result = widen(x, radius.hi.get());
            if (!lower && w.compare(bound(result).get(), w.small(5, -1).get()) < 0) return result;
            // A small residual alone cannot distinguish neighbouring sheets.
            auto argument = log(result);
            auto phase = w.subtract(w.add(result.imaginary, argument.imaginary), logarithm.imaginary);
            if (w.compare(w.absolute_bound(phase).get(), pi().lo.get()) >= 0)
                throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
            return result;
        }
        previous = std::move(radius.hi);
        auto correction = div(mul(residual, shift(x, two)), mul(slope, two));
        x = sub(x, div(residual, sub(slope, correction)));
    }
    throw Failure{LMMC_NUMERIC_ITERATION_LIMIT};
}

C complex_functions::elliptic(const C &m, bool second) {
    auto a = integer(1);
    auto b = sqrt({w.subtract(one, m.real), w.negative(m.imaginary)});
    auto correction = second ? sub(a, div(m, two)) : C{};
    auto weight = copy(one);
    Decimal previous;
    for (std::uint64_t k = 1;; ++k) {
        w.term(k);
        auto c = div(sub(a, b), two);
        auto gap = bound(c);
        // Both means stay in the same quadrant; |(sqrt(a)-sqrt(b))/
        // (sqrt(a)+sqrt(b))| <= 1. Thus |c_next| <= |c|/2, and the
        // geometric majorants for the mean and the E correction both halve.
        const bool done = w.compare(gap.get(), tolerance.get()) < 0 ||
            (previous && w.compare(gap.get(), previous.get()) >= 0);
        if (second) {
            if (done) {
                auto size = w.point(gap.get());
                auto tail = w.multiply(w.multiply(two, weight), w.multiply(size, size));
                correction = widen(correction, tail.hi.get());
            } else {
                correction = sub(correction, mul(mul(c, c), weight));
                weight = w.multiply(weight, two);
            }
        }
        if (done) {
            auto radius = w.multiply(two, w.point(gap.get()));
            auto mean = widen(a, radius.hi.get());
            auto first = div({w.divide(pi(), two), w.integer(0)}, mean);
            return second ? mul(first, correction) : std::move(first);
        }
        previous = std::move(gap);
        auto next = div(add(a, b), two);
        b = sqrt(mul(a, b));
        a = std::move(next);
    }
}

C special_complex(Work &work, lmmc_numeric_function_t function,
                  lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary) {
    if (lmmc_decimal_is_zero(imaginary.numerator)) {
        if (lmmc_decimal_is_zero(real.numerator)) throw Failure{LMMC_NUMERIC_DOMAIN};
        if ((function == LMMC_NUMERIC_LI || function == LMMC_NUMERIC_ELLIPTIC_K) &&
            work.compare(real.numerator, real.denominator ? real.denominator : work.small(1).get()) == 0)
            throw Failure{LMMC_NUMERIC_DOMAIN};
    }
    C z{work.ratio(real.numerator, real.denominator), work.ratio(imaginary.numerator, imaginary.denominator)};
    complex_functions functions(work);
    switch (function) {
    case LMMC_NUMERIC_GAMMA: return functions.gamma(z);
    case LMMC_NUMERIC_DIGAMMA: return functions.gamma(z, true);
    case LMMC_NUMERIC_ZETA: return functions.zeta(z);
    case LMMC_NUMERIC_ERF: case LMMC_NUMERIC_ERFC:
        return functions.error(z, function == LMMC_NUMERIC_ERFC);
    case LMMC_NUMERIC_LAMBERT_W: case LMMC_NUMERIC_LAMBERT_W_MINUS_ONE:
        return functions.lambert(z, function == LMMC_NUMERIC_LAMBERT_W_MINUS_ONE);
    case LMMC_NUMERIC_ELLIPTIC_K: case LMMC_NUMERIC_ELLIPTIC_E:
        return functions.elliptic(z, function == LMMC_NUMERIC_ELLIPTIC_E);
    case LMMC_NUMERIC_EI: case LMMC_NUMERIC_E1: case LMMC_NUMERIC_LI:
    case LMMC_NUMERIC_SI: case LMMC_NUMERIC_CI:
        return functions.integral(function, z);
    default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
}

} // namespace lmmc::numeric::certified
