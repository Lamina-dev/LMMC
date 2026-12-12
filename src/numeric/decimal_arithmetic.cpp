#include "decimal_arithmetic.hpp"
#include <lmmc/decimal_integer.h>

#include <algorithm>
#include <cstring>

namespace lmmc::numeric {

void Arithmetic::finite(const D *value) const {
    if (!value) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (lmmc_decimal_kind(value) != LMMC_DECIMAL_FINITE) throw Failure{LMMC_NUMERIC_DOMAIN};
    execution.coefficient(value);
}
void Arithmetic::check(int ok, std::uint32_t flags, const D *out) {
    status_ |= flags;
    if (flags & LMMC_DECIMAL_OVERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
    decimal_checked(ok, flags);
    if (out) finite(out);
}
void Arithmetic::text(D *out, const char *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_set_text_exact_q(out, value, std::strlen(value), &flags);
    check(ok, flags, out);
}
void Arithmetic::integer(D *out, std::int64_t value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_set_i64_exact_q(out, value, &flags);
    check(ok, flags, out);
}
void Arithmetic::unsigned_integer(D *out, std::uint64_t value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_set_u64_exact_q(out, value, &flags);
    check(ok, flags, out);
}
void Arithmetic::rational(D *out, std::int64_t numerator, std::int64_t denominator) {
    if (!denominator_) denominator_ = make();
    integer(out, numerator);
    integer(denominator_.get(), denominator);
    divide(out, out, denominator_.get());
}
void Arithmetic::copy(D *out, const D *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_copy_q(out, value, &flags);
    check(ok, flags, out);
}
void Arithmetic::round(D *out, const D *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_finalize_q(out, value, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::add(D *out, const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_add_q(out, a, b, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::subtract(D *out, const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_subtract_q(out, a, b, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::multiply(D *out, const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_multiply_q(out, a, b, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::divide(D *out, const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_divide_q(out, a, b, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::fma(D *out, const D *a, const D *b, const D *c) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_fma_q(out, a, b, c, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::negate(D *out, const D *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_copy_negate_q(out, value, &flags);
    check(ok, flags, out);
}
void Arithmetic::abs(D *out, const D *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_copy_abs_q(out, value, &flags);
    check(ok, flags, out);
}
void Arithmetic::sqrt(D *out, const D *value) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_sqrt_q(out, value, &context().decimal, &flags);
    check(ok, flags, out);
}
void Arithmetic::power(D *out, const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_pow_q(out, a, b, &context().decimal, &flags);
    check(ok, flags, out);
}
int Arithmetic::compare(const D *a, const D *b) {
    execution.step();
    std::uint32_t flags = 0;
    const auto ae = lmmc_decimal_exponent(a), be = lmmc_decimal_exponent(b);
    if (lmmc_decimal_kind(a) == LMMC_DECIMAL_FINITE &&
        lmmc_decimal_kind(b) == LMMC_DECIMAL_FINITE &&
        lmmc_decimal_sign(a) == lmmc_decimal_sign(b) && !zero(a) && !zero(b) && ae != be) {
        const auto ad = lmmc_decimal_digits(a), bd = lmmc_decimal_digits(b);
        const auto high_digits = ae > be ? ad : bd, low_digits = ae > be ? bd : ad;
        const auto gap = ae > be ? std::uint64_t(ae) - std::uint64_t(be) :
                                  std::uint64_t(be) - std::uint64_t(ae);
        // Only equal adjusted exponents need a scaled coefficient workspace.
        if (high_digits < low_digits && gap == low_digits - high_digits) {
            if (!comparison_) {
                comparison_.reset(lmmc_decimal_new(&context().allocator, &flags));
                check(comparison_ != nullptr, flags);
            }
            const auto ok = lmmc_decimal_compare_q(comparison_.get(), a, b, &context().decimal, &flags);
            check(ok, flags);
            return zero(comparison_.get()) ? 0 : lmmc_decimal_sign(comparison_.get()) ? -1 : 1;
        }
    }
    int order = 0;
    const auto ok = lmmc_decimal_order_q(&order, a, b, &flags);
    check(ok, flags);
    return order;
}

Decimal positive_gcd(const D *a, const D *b, Execution &execution) {
    auto x = execution.make(), y = execution.make(), remainder = execution.make();
    const auto copy = [&](D *out, const D *value) {
        execution.step(lmmc_decimal_digits(value));
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_copy_q(out, value, &flags);
        decimal_checked(ok, flags);
    };
    copy(x.get(), a);
    copy(y.get(), b);
    while (!lmmc_decimal_is_zero(y.get())) {
        const auto dx = lmmc_decimal_digits(x.get()), dy = lmmc_decimal_digits(y.get());
        const auto width = std::max(lmmc_decimal_exponent(x.get()) + static_cast<std::int64_t>(dx),
                                    lmmc_decimal_exponent(y.get()) + static_cast<std::int64_t>(dy));
        if (width > LMMC_DECIMAL_MAX_PRECISION) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        execution.digits(static_cast<std::size_t>(width));
        if (dy > std::numeric_limits<std::size_t>::max() / dx)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        execution.step(dx * dy);
        lmmc_decimal_context_t policy;
        lmmc_decimal_context_init(&policy, width);
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_remainder_q(remainder.get(), x.get(), y.get(), &policy, &flags);
        decimal_checked(ok, flags);
        execution.coefficient(remainder.get());
        x.swap(y);
        y.swap(remainder);
    }
    return x;
}

void scaled_norm(Arithmetic &a, D *out, const Values &values, std::size_t first,
                 std::size_t count, std::size_t stride, D *scale, D *term, D *sum) {
    a.integer(scale, 0);
    for (std::size_t i = 0; i < count; ++i) {
        a.abs(term, values[first + i * stride]);
        if (a.compare(term, scale) > 0) a.copy(scale, term);
    }
    a.integer(sum, 0);
    if (!a.zero(scale)) {
        for (std::size_t i = 0; i < count; ++i) {
            a.divide(term, values[first + i * stride], scale);
            a.fma(sum, term, term, sum);
        }
        a.sqrt(sum, sum);
        a.multiply(sum, sum, scale);
    }
    a.copy(out, sum);
}

} // namespace lmmc::numeric
