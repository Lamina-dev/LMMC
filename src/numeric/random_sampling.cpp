#include "random_sampling.hpp"

#include <lmmc/decimal_digits.h>
#include <algorithm>

namespace lmmc::numeric::random {
namespace {
std::int64_t working_precision(const lmmc_numeric_context_t &context,
    std::initializer_list<lmmc_numeric_real_view_t> parameters) {
    Execution execution(&context);
    Decimal scratch;
    std::size_t width = 1;
    for (const auto value : parameters) {
        validate_view(value, execution);
        for (const auto *part : {value.numerator, value.denominator}) {
            if (!part) continue;
            const auto digits = lmmc_decimal_digits(part);
            if (digits < 2) continue;
            const auto words = 1 + digits / 19;
            if (digits > std::numeric_limits<std::size_t>::max() / words)
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            execution.step(digits * words);
            if (!scratch) scratch = execution.make();
            std::uint32_t flags = 0;
            const int copied = lmmc_decimal_copy_q(scratch.get(), part, &flags);
            decimal_checked(copied, flags);
            std::size_t zeros = 0;
            const int ok = lmmc_decimal_trailing_zeros_q(&zeros, scratch.get(), &flags);
            decimal_checked(ok, flags);
            width = std::max(width, digits - zeros);
        }
    }
    const auto p = context.decimal.precision;
    if (p > LMMC_DECIMAL_MAX_PRECISION - 64 ||
        width > static_cast<std::uint64_t>((LMMC_DECIMAL_MAX_PRECISION - p - 64) / 2) ||
        static_cast<std::uint64_t>(p) > std::numeric_limits<std::size_t>::max() - 16)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return p + 64 + 2 * static_cast<std::int64_t>(width);
}
constexpr std::array<std::uint64_t, 20> decimal_powers() {
    std::array<std::uint64_t, 20> result{};
    result[0] = 1;
    for (std::size_t i = 1; i < result.size(); ++i) result[i] = result[i - 1] * 10;
    return result;
}
constexpr auto powers = decimal_powers();
}

Sampler::Sampler(State &source, const lmmc_numeric_context_t &policy,
    std::initializer_list<lmmc_numeric_real_view_t> parameters)
    : state(source), target(policy),
      k(policy, working_precision(policy, parameters), std::numeric_limits<std::size_t>::max()),
      places_(static_cast<std::size_t>(policy.decimal.precision) + 16),
      coefficient_(k.a.make()), word_(k.a.make()), radix_(k.a.make()), shift_(k.a.make()) {
    k.a.integer(shift_.get(), -static_cast<std::int64_t>(places_));
}

void Sampler::unit(D *out) {
    auto &a = k.a;
    a.integer(coefficient_.get(), 0);
    std::size_t remaining = places_;
    while (remaining) {
        const auto count = std::min<std::size_t>(remaining, 19);
        a.unsigned_integer(radix_.get(), powers[count]);
        a.multiply(coefficient_.get(), coefficient_.get(), radix_.get());
        a.unsigned_integer(word_.get(), bounded(state, powers[count], a.execution));
        a.add(coefficient_.get(), coefficient_.get(), word_.get());
        remaining -= count;
    }
    a.add(coefficient_.get(), coefficient_.get(), k.half.get());
    a.execution.step(places_);
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_scaleb_q(out, coefficient_.get(), shift_.get(), &k.context.decimal, &flags);
    a.check(ok, flags, out);
}

void Sampler::positive(lmmc_numeric_real_view_t value) {
    if (lmmc_decimal_sign(value.numerator) || Arithmetic::zero(value.numerator))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
}

Decimal Sampler::finish(const D *value) {
    auto result = k.a.make();
    k.a.execution.coefficient(value);
    k.a.execution.step(lmmc_decimal_digits(value));
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_finalize_q(result.get(), value, &target.decimal, &flags);
    decimal_checked(ok, flags);
    if ((flags & LMMC_DECIMAL_OVERFLOW) || lmmc_decimal_kind(result.get()) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_RANGE, flags};
    k.a.execution.coefficient(result.get());
    status |= flags;
    return result;
}

Decimal Sampler::exponential_result(const D *logarithm, bool negative) {
    auto result = k.a.make();
    // Decimal exp certifies HALF_EVEN. Evaluate at guarded work precision,
    // then apply the caller's rounding policy to the signed sample.
    const auto &policy = k.context.decimal;
    k.a.execution.coefficient(logarithm);
    const auto digits = std::max(lmmc_decimal_digits(logarithm), static_cast<std::size_t>(policy.precision));
    const auto words = 1 + digits / 19;
    if (digits > std::numeric_limits<std::size_t>::max() / words / words)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    k.a.execution.step(digits * words * words);
    std::uint32_t flags = 0;
    const int ok = lmmc_decimal_exp_q(result.get(), logarithm, &policy, &flags);
    decimal_checked(ok, flags);
    if ((flags & LMMC_DECIMAL_OVERFLOW) || lmmc_decimal_kind(result.get()) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_RANGE, flags};
    const bool inexact = (flags & LMMC_DECIMAL_INEXACT) != 0;
    if (inexact && Arithmetic::zero(result.get())) {
        // Work etiny lies at least 64 places below target etiny. Every value
        // in this underflow cell selects the same target rounding result.
        const lmmc_decimal_triple_t tiny{LMMC_DECIMAL_FINITE, 0, 0, 1,
            target.decimal.emin - target.decimal.precision};
        flags = 0;
        const int represented = lmmc_decimal_from_triple_q(result.get(), &tiny, &flags);
        decimal_checked(represented, flags);
    } else if (inexact && k.a.compare(result.get(), k.one.get()) == 0) {
        // exp(x) lies strictly on the sign-selected side of one for x != 0.
        flags = 0;
        const int adjacent = lmmc_decimal_sign(logarithm) ?
            lmmc_decimal_next_minus_q(result.get(), result.get(), &policy, &flags) :
            lmmc_decimal_next_plus_q(result.get(), result.get(), &policy, &flags);
        decimal_checked(adjacent, flags);
    }
    if (negative) {
        flags = 0;
        const int negated = lmmc_decimal_copy_negate_q(result.get(), result.get(), &flags);
        decimal_checked(negated, flags);
    }
    k.a.execution.coefficient(result.get());
    k.a.execution.step(lmmc_decimal_digits(result.get()));
    flags = 0;
    const int finalized = lmmc_decimal_finalize_q(result.get(), result.get(), &target.decimal, &flags);
    decimal_checked(finalized, flags);
    if ((flags & LMMC_DECIMAL_OVERFLOW) || lmmc_decimal_kind(result.get()) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_RANGE, flags};
    k.a.execution.coefficient(result.get());
    if (inexact) {
        flags |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
        if (flags & LMMC_DECIMAL_SUBNORMAL) flags |= LMMC_DECIMAL_UNDERFLOW;
    }
    status |= flags;
    return result;
}
} // namespace lmmc::numeric::random

namespace {
using namespace lmmc::numeric;
namespace rng_ops = lmmc::numeric::random;

template<class F> lmmc_numeric_result_t sample(lmmc_numeric_rng_t *rng,
    const lmmc_numeric_context_t *context,
    std::initializer_list<lmmc_numeric_real_view_t> parameters, F &&operation) {
    return guarded<lmmc_numeric_result_t>([&] {
        Execution execution(context);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        rng_ops::Sampler sampler(state, *context, parameters);
        auto value = operation(sampler);
        execution.step(0);
        rng->state = state;
        return lmmc_numeric_result_t{LMMC_NUMERIC_OK, sampler.status, value.release()};
    });
}
template<class F> lmmc_numeric_rng_status_t discrete(lmmc_numeric_rng_t *rng, size_t *out,
    const lmmc_numeric_context_t *context, lmmc_numeric_real_view_t parameter, F &&operation) {
    return guarded<lmmc_numeric_rng_status_t>([&] {
        Execution execution(context);
        if (!rng || !out) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        rng_ops::Sampler sampler(state, *context, {parameter});
        const auto value = operation(sampler);
        execution.step(0);
        rng->state = state;
        *out = value;
        return lmmc_numeric_rng_status_t{LMMC_NUMERIC_OK, sampler.status};
    });
}
}

extern "C" lmmc_numeric_result_t lmmc_numeric_rng_normal_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t mean, lmmc_numeric_real_view_t scale, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {mean, scale}, [&](rng_ops::Sampler &s) { return rng_ops::normal(s, mean, scale); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_exponential_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t rate, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {rate}, [&](rng_ops::Sampler &s) { return rng_ops::exponential(s, rate); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_gamma_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t shape, lmmc_numeric_real_view_t scale, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {shape, scale}, [&](rng_ops::Sampler &s) { return rng_ops::gamma(s, shape, scale); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_beta_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t alpha, lmmc_numeric_real_view_t beta, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {alpha, beta}, [&](rng_ops::Sampler &s) { return rng_ops::beta(s, alpha, beta); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_chi_squared_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t df, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {df}, [&](rng_ops::Sampler &s) { return rng_ops::chi_squared(s, df); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_student_t_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t df, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {df}, [&](rng_ops::Sampler &s) { return rng_ops::student_t(s, df); });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_f_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t first, lmmc_numeric_real_view_t second, const lmmc_numeric_context_t *context) {
    return sample(rng, context, {first, second}, [&](rng_ops::Sampler &s) { return rng_ops::fisher_f(s, first, second); });
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_poisson_q(lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t rate, size_t *out, const lmmc_numeric_context_t *context) {
    return discrete(rng, out, context, rate, [&](rng_ops::Sampler &s) { return rng_ops::poisson(s, rate); });
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_binomial_q(lmmc_numeric_rng_t *rng,
    size_t trials, lmmc_numeric_real_view_t probability, size_t *out, const lmmc_numeric_context_t *context) {
    return discrete(rng, out, context, probability, [&](rng_ops::Sampler &s) { return rng_ops::binomial(s, trials, probability); });
}
