#include "random_sampling.hpp"

#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_quantum.h>

namespace lmmc::numeric::random {
namespace {
void floor(distribution::Kernel &k, D *out, const D *value) {
    k.a.execution.coefficient(value);
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_floor_q(out, value, &k.context.decimal, &flags);
    k.a.check(ok, flags, out);
}

std::size_t sample(distribution::Kernel &k, const D *value) {
    k.a.execution.coefficient(value);
    std::uint64_t result = 0;
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_get_u64_q(&result, value, &flags);
    if (flags & LMMC_DECIMAL_MALLOC_ERROR) decimal_checked(ok, flags);
    if (!ok || flags || result > std::numeric_limits<std::size_t>::max())
        throw Failure{LMMC_NUMERIC_RANGE};
    return static_cast<std::size_t>(result);
}

// If the mean is below the midpoint grid's upper gap, Markov's inequality
// puts every available inversion uniform inside the atom at zero. Comparing
// logarithms also covers exact ratios below the Decimal exponent range.
bool zero_atom(Sampler &s, const D *log_mean) {
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 3);
    a.integer(v[0], 10); k.logarithm(v[0], v[0]);
    a.integer(v[1], s.target.decimal.precision + 16);
    a.multiply(v[0], v[0], v[1]);
    k.logarithm(v[1], k.two.get()); a.add(v[0], v[0], v[1]);
    a.negate(v[0], v[0]);
    if (a.compare(log_mean, v[0]) >= 0) return false;
    s.unit(v[2]);
    return true;
}

void poisson_mass(distribution::Kernel &k, D *out, const D *x, const D *mean) {
    auto &a = k.a;
    if (Arithmetic::zero(x)) { a.negate(out, mean); return; }
    Values v(a, 2);
    k.deviance(out, x, mean); k.stirling(v[0], x);
    a.add(out, out, v[0]);
    k.logarithm(v[1], x); a.multiply(v[1], v[1], k.half.get());
    a.add(out, out, v[1]); a.add(out, out, k.log_root_tau.get());
    a.negate(out, out);
}

// Loader's deviance form of log C(n,x)p^x q^(n-x). The large terms
// cancel analytically, not by subtracting three log-gamma evaluations.
void binomial_mass(distribution::Kernel &k, D *out, const D *x, const D *n,
    const D *p, const D *q, const D *np, const D *nq) {
    auto &a = k.a;
    Values v(a, 4);
    a.subtract(v[0], n, x);
    if (Arithmetic::zero(x) || Arithmetic::zero(v[0])) {
        k.log_probability(out, Arithmetic::zero(x) ? q : p, Arithmetic::zero(x) ? p : q);
        a.multiply(out, out, n);
        return;
    }
    k.stirling(out, n);
    k.stirling(v[1], x); a.subtract(out, out, v[1]);
    k.stirling(v[1], v[0]); a.subtract(out, out, v[1]);
    k.deviance(v[1], x, np); a.subtract(out, out, v[1]);
    k.deviance(v[1], v[0], nq); a.subtract(out, out, v[1]);
    a.divide(v[2], v[0], n); a.multiply(v[2], v[2], x);
    k.logarithm(v[3], v[2]); a.multiply(v[3], v[3], k.half.get());
    a.subtract(out, out, v[3]); a.subtract(out, out, k.log_root_tau.get());
}

// Hörmann's decomposed transformed-rejection proposal shared by PTRD and
// BTRD (1993). All constants are exact decimal inputs; candidates are floored
// before any machine-integer conversion. No spare uniform is cached.
class proposal {
public:
    explicit proposal(Sampler &source) : s(source), v(s.k.a, 10) {}
    D *a() { return v[0]; }
    D *b() { return v[1]; }
    D *center() { return v[2]; }
    D *alpha() { return v[3]; }
    D *vr() { return v[4]; }
    void prepare() {
        s.k.a.text(v[5], "0.86"); s.k.a.multiply(v[5], v[5], vr());
    }
    bool draw(D *candidate, D *weight) {
        auto &k = s.k;
        auto &ar = k.a;
        s.unit(weight);
        const bool squeeze = ar.compare(weight, v[5]) <= 0;
        if (squeeze) {
            ar.divide(v[6], weight, vr()); ar.text(v[7], "0.43");
            ar.subtract(v[6], v[6], v[7]);
        } else if (ar.compare(weight, vr()) >= 0) {
            s.unit(v[6]); ar.subtract(v[6], v[6], k.half.get());
        } else {
            ar.divide(v[6], weight, vr()); ar.text(v[7], "0.93");
            ar.subtract(v[6], v[6], v[7]);
            ar.copy(v[7], k.half.get());
            if (lmmc_decimal_sign(v[6])) ar.negate(v[7], v[7]);
            ar.subtract(v[6], v[7], v[6]);
            s.unit(weight); ar.multiply(weight, weight, vr());
        }
        ar.abs(v[7], v[6]); ar.subtract(v[7], k.half.get(), v[7]);
        ar.multiply(v[8], a(), k.two.get()); ar.divide(v[8], v[8], v[7]);
        ar.add(v[8], v[8], b()); ar.fma(v[8], v[8], v[6], center());
        floor(k, candidate, v[8]);
        if (!squeeze) {
            ar.multiply(v[9], v[7], v[7]); ar.divide(v[9], a(), v[9]);
            ar.add(v[9], v[9], b()); ar.multiply(weight, weight, alpha());
            ar.divide(weight, weight, v[9]);
        }
        return squeeze;
    }
private:
    Sampler &s;
    Values v;
};
}

std::size_t poisson(Sampler &s, lmmc_numeric_real_view_t rate) {
    s.positive(rate);
    auto &k = s.k;
    auto &a = k.a;
    Values v(a, 7);
    k.log_ratio(v[0], rate);
    if (zero_atom(s, v[0])) return 0;
    k.ratio(v[0], rate);
    a.integer(v[1], 10);
    if (a.compare(v[0], v[1]) < 0) {
        a.negate(v[1], v[0]); k.exponential(v[1], v[1]);
        s.unit(v[2]);
        std::size_t x = 0;
        while (a.compare(v[2], v[1]) > 0) {
            a.execution.step();
            a.subtract(v[2], v[2], v[1]);
            if (x == std::numeric_limits<std::size_t>::max()) throw Failure{LMMC_NUMERIC_RANGE};
            a.unsigned_integer(v[3], ++x);
            a.multiply(v[1], v[1], v[0]); a.divide(v[1], v[1], v[3]);
        }
        return x;
    }
    // PTRD: Hörmann, Insurance: Mathematics and Economics 12 (1993), 39-45.
    proposal proposal(s);
    a.sqrt(v[1], v[0]); a.text(v[2], "2.53"); a.text(v[3], "0.931");
    a.fma(proposal.b(), v[1], v[2], v[3]);
    a.text(v[2], "0.02483"); a.text(v[3], "-0.059");
    a.fma(proposal.a(), proposal.b(), v[2], v[3]);
    a.text(v[2], "3.4"); a.subtract(v[2], proposal.b(), v[2]);
    a.text(v[3], "1.1328"); a.divide(v[2], v[3], v[2]);
    a.text(v[3], "1.1239"); a.add(proposal.alpha(), v[2], v[3]);
    a.subtract(v[2], proposal.b(), k.two.get());
    a.text(v[3], "3.6224"); a.divide(v[2], v[3], v[2]);
    a.text(v[3], "0.9277"); a.subtract(proposal.vr(), v[3], v[2]);
    a.text(v[2], "0.445"); a.add(proposal.center(), v[0], v[2]);
    proposal.prepare();
    for (;;) {
        a.execution.step();
        const bool squeeze = proposal.draw(v[4], v[5]);
        if (a.compare(v[4], k.zero.get()) < 0) continue;
        if (squeeze) return sample(k, v[4]);
        poisson_mass(k, v[6], v[4], v[0]); k.logarithm(v[5], v[5]);
        if (a.compare(v[5], v[6]) <= 0) return sample(k, v[4]);
    }
}

std::size_t binomial(Sampler &s, std::size_t trials, lmmc_numeric_real_view_t probability) {
    auto &k = s.k;
    auto &a = k.a;
    const D *denominator = probability.denominator ? probability.denominator : k.one.get();
    const int upper = a.compare(probability.numerator, denominator);
    if (a.compare(probability.numerator, k.zero.get()) < 0 || upper > 0)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (!trials || Arithmetic::zero(probability.numerator)) return 0;
    if (!upper) return trials;
    Values v(a, 14);
    a.multiply(v[0], denominator, k.half.get());
    const bool reflect = a.compare(probability.numerator, v[0]) > 0;
    lmmc_numeric_real_view_t small = probability;
    if (reflect) {
        a.subtract(v[0], denominator, probability.numerator);
        small = {v[0], probability.denominator};
    }
    a.unsigned_integer(v[1], trials);
    k.log_ratio(v[2], small); k.logarithm(v[3], v[1]); a.add(v[2], v[2], v[3]);
    if (zero_atom(s, v[2])) return reflect ? trials : 0;
    k.ratio(v[2], small); k.complement(v[3], small);
    a.multiply(v[4], v[1], v[2]); a.multiply(v[5], v[1], v[3]);
    a.integer(v[6], 30);
    if (a.compare(v[4], v[6]) < 0) {
        k.log_probability(v[6], v[3], v[2]); a.multiply(v[6], v[6], v[1]);
        k.exponential(v[6], v[6]); s.unit(v[7]);
        std::size_t x = 0;
        while (a.compare(v[7], v[6]) > 0 && x < trials) {
            a.execution.step();
            a.subtract(v[7], v[7], v[6]);
            a.unsigned_integer(v[8], trials - x);
            a.multiply(v[8], v[8], v[2]);
            a.unsigned_integer(v[9], ++x); a.multiply(v[9], v[9], v[3]);
            a.divide(v[8], v[8], v[9]); a.multiply(v[6], v[6], v[8]);
        }
        return reflect ? trials - x : x;
    }
    // BTRD: Hörmann, J. Statistical Computation and Simulation 46 (1993),
    // 101-110. Use the full log-mass test instead of fixed-precision squeezes.
    proposal proposal(s);
    a.multiply(v[6], v[4], v[3]); a.sqrt(v[6], v[6]);
    a.text(v[7], "2.53"); a.text(v[8], "1.15");
    a.fma(proposal.b(), v[6], v[7], v[8]);
    a.text(v[7], "0.0248"); a.text(v[8], "-0.0873");
    a.fma(proposal.a(), proposal.b(), v[7], v[8]);
    a.text(v[7], "0.01"); a.fma(proposal.a(), v[2], v[7], proposal.a());
    a.add(proposal.center(), v[4], k.half.get());
    a.text(v[7], "5.1"); a.divide(v[7], v[7], proposal.b());
    a.text(v[8], "2.83"); a.add(v[7], v[7], v[8]);
    a.multiply(proposal.alpha(), v[7], v[6]);
    a.text(v[7], "4.2"); a.divide(v[7], v[7], proposal.b());
    a.text(v[8], "0.92"); a.subtract(proposal.vr(), v[8], v[7]);
    proposal.prepare();
    a.add(v[7], v[4], v[2]); floor(k, v[7], v[7]);
    bool have_mode_mass = false;
    for (;;) {
        a.execution.step();
        const bool squeeze = proposal.draw(v[11], v[12]);
        if (a.compare(v[11], k.zero.get()) < 0 || a.compare(v[11], v[1]) > 0) continue;
        if (!squeeze) {
            if (!have_mode_mass) {
                binomial_mass(k, v[10], v[7], v[1], v[2], v[3], v[4], v[5]);
                have_mode_mass = true;
            }
            binomial_mass(k, v[13], v[11], v[1], v[2], v[3], v[4], v[5]);
            a.subtract(v[13], v[13], v[10]); k.logarithm(v[12], v[12]);
            if (a.compare(v[12], v[13]) > 0) continue;
        }
        const auto x = sample(k, v[11]);
        return reflect ? trials - x : x;
    }
}
} // namespace lmmc::numeric::random
