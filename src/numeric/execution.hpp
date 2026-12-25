#pragma once

#include <lmmc/numeric.h>
#include <lmmc/decimal_inspect.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

namespace lmmc::numeric {

struct Failure {
    lmmc_numeric_code_t code;
    std::uint32_t status = 0;
};

// Numeric enum domains are nonnegative. Inspect C representations without an enum load.
template<class Enum>
std::make_unsigned_t<std::underlying_type_t<Enum>> enum_value(const Enum &value) noexcept {
    std::make_unsigned_t<std::underlying_type_t<Enum>> bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline void callback_checked(const lmmc_numeric_code_t &code, std::uint32_t status = 0) {
    if (enum_value(code) > LMMC_NUMERIC_ITERATION_LIMIT)
        throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT, status};
    if (code != LMMC_NUMERIC_OK) throw Failure{code, status};
}

struct DeleteDecimal {
    void operator()(lmmc_decimal_t *value) const noexcept { lmmc_decimal_delete(value); }
};
using Decimal = std::unique_ptr<lmmc_decimal_t, DeleteDecimal>;

inline void decimal_checked(int ok, std::uint32_t status) {
    if (!ok || (status & LMMC_DECIMAL_MALLOC_ERROR))
        throw Failure{LMMC_NUMERIC_ALLOCATION_FAILURE, status | LMMC_DECIMAL_MALLOC_ERROR};
    if (status & LMMC_DECIMAL_INVALID_CONTEXT)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT, status};
    if (status & LMMC_DECIMAL_ERRORS) throw Failure{LMMC_NUMERIC_DOMAIN, status};
    if (status & LMMC_DECIMAL_NOT_IMPLEMENTED)
        throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT, status};
}

class Execution {
public:
    explicit Execution(const lmmc_numeric_context_t *context) : context_(context) {
        if (!context || !lmmc_decimal_context_valid(&context->decimal) ||
            !context->allocator.allocate || !context->allocator.deallocate)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        step(0);
    }

    const lmmc_numeric_context_t &context() const noexcept { return *context_; }
    void step(std::size_t count = 1) const {
        if (context_->charge && !context_->charge(context_->work_user, count))
            throw Failure{LMMC_NUMERIC_INTERRUPTED};
    }
    void integer_bits(std::size_t count) const {
        step(0);
        if (count > context_->max_coefficient_bits)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    }
    void digits(std::size_t count) const {
        step(0);
        if (count && count - 1 > context_->max_coefficient_bits / 3)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    }
    void coefficient(const lmmc_decimal_t *value) const {
        step();
        std::size_t bits = 0;
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_coefficient_bits_q(&bits, value, &status);
        decimal_checked(ok, status);
        integer_bits(bits);
    }
    Decimal make() const {
        step();
        std::uint32_t status = 0;
        Decimal value(lmmc_decimal_new(&context_->allocator, &status));
        decimal_checked(value != nullptr, status);
        return value;
    }

private:
    const lmmc_numeric_context_t *context_;
};

inline void validate_view(lmmc_numeric_real_view_t value, const Execution &execution) {
    if (!value.numerator) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (lmmc_decimal_kind(value.numerator) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    execution.coefficient(value.numerator);
    if (!value.denominator) return;
    if (lmmc_decimal_kind(value.denominator) != LMMC_DECIMAL_FINITE ||
        lmmc_decimal_sign(value.denominator) || lmmc_decimal_is_zero(value.denominator))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    execution.coefficient(value.denominator);
    const auto exponent = lmmc_decimal_exponent(value.denominator);
    if (exponent >= 0) return;
    const auto digits = lmmc_decimal_digits(value.denominator);
    if (std::uint64_t(0) - std::uint64_t(exponent) >= digits)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    int integral = 0;
    std::uint32_t status = 0;
    Decimal temporary;
    // A single decimal word needs no trailing-zero workspace allocation.
    // Larger coefficients may allocate, so query an execution-owned copy.
    if (digits > LMMC_DECIMAL_WORD_DIGITS) {
        temporary.reset(lmmc_decimal_new(&execution.context().allocator, &status));
        decimal_checked(temporary != nullptr, status);
        const int copied = lmmc_decimal_copy_q(temporary.get(), value.denominator, &status);
        decimal_checked(copied, status);
        value.denominator = temporary.get();
    }
    const int ok = lmmc_decimal_is_integer_q(&integral, value.denominator, &status);
    decimal_checked(ok, status);
    if (!integral) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
}

template<class Result, class F>
Result guarded(F &&operation) noexcept {
    try { return operation(); }
    catch (const Failure &failure) {
        Result result{};
        result.code = failure.code;
        result.status = failure.status;
        return result;
    }
    catch (const std::bad_alloc &) {
        Result result{};
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status = LMMC_DECIMAL_MALLOC_ERROR;
        return result;
    }
    catch (const std::length_error &) {
        Result result{};
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        return result;
    }
}

} // namespace lmmc::numeric
