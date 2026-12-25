#include "certified_real.hpp"
#include "complex_exact.hpp"

namespace lmmc::numeric::certified {
namespace {
lmmc_numeric_result_t publish(Work &work, const Interval &value,
                              const lmmc_decimal_context_t &target) {
    if (work.compare(value.lo.get(), value.hi.get()) == 0)
        return work.publish(value, target);
    auto result = work.publish_open(value, target);
    Decimal owned(result.value);
    if (result.code != LMMC_NUMERIC_OK) return result;
    // Excluding the rounded value from the strict enclosure certifies INEXACT.
    if (work.compare(value.lo.get(), owned.get()) < 0 &&
        work.compare(owned.get(), value.hi.get()) < 0)
        return {LMMC_NUMERIC_NONCONVERGENCE, 0, nullptr};
    result.value = owned.release();
    return result;
}

void positive(lmmc_numeric_real_view_t input) {
    if (lmmc_decimal_sign(input.numerator) || lmmc_decimal_is_zero(input.numerator))
        throw Failure{LMMC_NUMERIC_DOMAIN};
}

[[noreturn]] void underflow(Work &work, const lmmc_decimal_context_t &target, bool negative) {
    auto minimum = work.small(1, target.emin - target.precision + 1);
    auto ten = work.small(10);
    auto value = work.make();
    work.term(1);
    std::uint32_t status = 0;
    if (negative) {
        const int ok = lmmc_decimal_copy_negate_q(minimum.get(), minimum.get(), &status);
        decimal_checked(ok, status);
    }
    const int ok = lmmc_decimal_divide_q(value.get(), minimum.get(), ten.get(), &target, &status);
    decimal_checked(ok, status);
    throw Failure{LMMC_NUMERIC_RANGE, status};
}

lmmc_numeric_result_t ratio(const lmmc_decimal_t *numerator, const lmmc_decimal_t *denominator,
    const lmmc_decimal_context_t &target, Execution &execution) {
    execution.step(product(1 + lmmc_decimal_digits(numerator) / 19,
                           1 + lmmc_decimal_digits(denominator) / 19));
    auto value = execution.make();
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_divide_q(value.get(), numerator, denominator, &target, &status);
    decimal_checked(ok, status);
    if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
        throw Failure{LMMC_NUMERIC_RANGE, status};
    execution.coefficient(value.get());
    return {LMMC_NUMERIC_OK, status, value.release()};
}
} // namespace

lmmc_numeric_result_t special_real(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t input, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        validate_view(input, execution);
        exponent_parts phase;
        if (function == LMMC_NUMERIC_GAMMA || function == LMMC_NUMERIC_DIGAMMA) {
            if (lmmc_decimal_is_zero(input.numerator)) throw Failure{LMMC_NUMERIC_DOMAIN};
            if (lmmc_decimal_sign(input.numerator)) {
                phase = power_exponent(input, execution, false);
                if (lmmc_decimal_is_zero(phase.remainder.get())) throw Failure{LMMC_NUMERIC_DOMAIN};
            }
        } else if (function == LMMC_NUMERIC_LOG_GAMMA)
            positive(input);
        auto target = context->decimal;
        auto precision = target.precision;
        if (function >= LMMC_NUMERIC_EI) precision += 12;
        if (function == LMMC_NUMERIC_ZETA && lmmc_decimal_sign(input.numerator) &&
            !lmmc_decimal_is_zero(input.numerator)) {
            const auto reduced = power_exponent(input, execution, false);
            if (!reduced.odd && lmmc_decimal_is_zero(reduced.remainder.get())) {
                Work work(precision, execution);
                return work.publish(work.integer(0), target);
            }
        }
        for (;;) {
            Work work(precision, execution, true);
            try {
                auto value = [&] {
                    if (phase.remainder) return reflected_gamma(work, input, phase, function == LMMC_NUMERIC_DIGAMMA);
                    if (function == LMMC_NUMERIC_SI) return sine_integral(work, input);
                    if (function == LMMC_NUMERIC_ZETA) return zeta_function(work, input);
                    if (function >= LMMC_NUMERIC_EI) return exponential_integral(work, function, input);
                    if (function >= LMMC_NUMERIC_ELLIPTIC_E) return elliptic_integral(work, function, input);
                    if (function >= LMMC_NUMERIC_GAMMA && function <= LMMC_NUMERIC_DIGAMMA)
                        return gamma_function(work, function, input);
                    return function <= LMMC_NUMERIC_ERFC ? error_function(work, function, input) :
                        lambert_function(work, function, input);
                }();
                auto result = publish(work, value, target);
                if (result.code == LMMC_NUMERIC_OK) return result;
            } catch (const FinalUnderflow &failure) {
                underflow(work, target, failure.negative);
            } catch (const Refine &) {}
            precision = increased(precision);
        }
    });
}

lmmc_numeric_result_t beta(lmmc_numeric_real_view_t left, lmmc_numeric_real_view_t right,
                            const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_result_t>([&]() -> lmmc_numeric_result_t {
        Execution execution(context);
        validate_view(left, execution);
        validate_view(right, execution);
        positive(left);
        positive(right);
        auto target = context->decimal;
        Work initial(target.precision, execution);
        const auto one = initial.small(1);
        if (initial.compare(left.numerator, left.denominator ? left.denominator : one.get()) == 0)
            return ratio(right.denominator ? right.denominator : one.get(), right.numerator, target, execution);
        if (initial.compare(right.numerator, right.denominator ? right.denominator : one.get()) == 0)
            return ratio(left.denominator ? left.denominator : one.get(), left.numerator, target, execution);
        auto precision = target.precision;
        for (;;) {
            Work work(precision, execution, true);
            try {
                if (auto exact = exact_beta_integer_shape(left, right, precision, execution)) return *exact;
                const auto value = beta_function(work, left, right);
                auto result = publish(work, value, target);
                if (result.code == LMMC_NUMERIC_OK) return result;
            } catch (const FinalUnderflow &failure) {
                underflow(work, target, failure.negative);
            } catch (const Refine &) {}
            precision = increased(precision);
        }
    });
}
} // namespace lmmc::numeric::certified

lmmc_numeric_result_t lmmc_numeric_beta_q(lmmc_numeric_real_view_t left,
    lmmc_numeric_real_view_t right, const lmmc_numeric_context_t *context) {
    return lmmc::numeric::certified::beta(left, right, context);
}
