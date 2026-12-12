#pragma once

#include "execution.hpp"
#include <lmmc/decimal_roots.h>
#include <lmmc/decimal_transcend.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace lmmc::numeric {
using D = lmmc_decimal_t;

template<class T> class Allocator {
public:
    using value_type = T;
    using propagate_on_container_swap = std::true_type;
    explicit Allocator(lmmc_decimal_allocator_t value) : value_(value) {}
    template<class U> Allocator(const Allocator<U> &other) : value_(other.value()) {}
    T *allocate(std::size_t count) {
        std::uint32_t status = 0;
        auto *result = lmmc_decimal_buffer_allocate(count, sizeof(T), 0, &value_, &status);
        decimal_checked(count == 0 || result != nullptr, status);
        return static_cast<T *>(result);
    }
    void deallocate(T *value, std::size_t) noexcept { lmmc_decimal_buffer_free(value, &value_); }
    const lmmc_decimal_allocator_t &value() const noexcept { return value_; }
    template<class U> bool operator==(const Allocator<U> &other) const noexcept {
        const auto &b = other.value();
        return value_.user == b.user && value_.allocate == b.allocate && value_.deallocate == b.deallocate;
    }
    template<class U> bool operator!=(const Allocator<U> &other) const noexcept { return !(*this == other); }
private:
    lmmc_decimal_allocator_t value_;
};

class Arithmetic {
public:
    Arithmetic(const lmmc_numeric_context_t *context, std::uint32_t &status)
        : execution(context), status_(status) {}
    Execution execution;
    const lmmc_numeric_context_t &context() const noexcept { return execution.context(); }
    Decimal make() const { return execution.make(); }
    void finite(const D *value) const;
    void check(int ok, std::uint32_t flags, const D *out = nullptr);
    void text(D *out, const char *value);
    void integer(D *out, std::int64_t value);
    void unsigned_integer(D *out, std::uint64_t value);
    void rational(D *out, std::int64_t numerator, std::int64_t denominator);
    void copy(D *out, const D *value);
    void round(D *out, const D *value);
    void add(D *out, const D *a, const D *b);
    void subtract(D *out, const D *a, const D *b);
    void multiply(D *out, const D *a, const D *b);
    void divide(D *out, const D *a, const D *b);
    void fma(D *out, const D *a, const D *b, const D *c);
    void negate(D *out, const D *value);
    void abs(D *out, const D *value);
    void sqrt(D *out, const D *value);
    void power(D *out, const D *a, const D *b);
    int compare(const D *a, const D *b);
    static bool zero(const D *value) noexcept { return lmmc_decimal_is_zero(value) != 0; }
private:
    std::uint32_t &status_;
    Decimal denominator_;
    Decimal comparison_;
};

class Values {
public:
    explicit Values(Arithmetic &arithmetic, std::size_t size = 0)
        : values_(Allocator<Decimal>(arithmetic.context().allocator)) {
        values_.reserve(size);
        for (std::size_t i = 0; i < size; ++i) values_.push_back(arithmetic.make());
    }
    std::size_t size() const noexcept { return values_.size(); }
    void reserve(std::size_t count) { values_.reserve(count); }
    void append(Decimal value) { values_.push_back(std::move(value)); }
    D *operator[](std::size_t i) noexcept { return values_[i].get(); }
    const D *operator[](std::size_t i) const noexcept { return values_[i].get(); }
    void swap(Values &other) noexcept { values_.swap(other.values_); }
    void swap_elements(std::size_t a, std::size_t b) noexcept { values_[a].swap(values_[b]); }
    void copy(const Values &other, Arithmetic &arithmetic) {
        for (std::size_t i = 0; i < size(); ++i) arithmetic.copy((*this)[i], other[i]);
    }
private:
    std::vector<Decimal, Allocator<Decimal>> values_;
};

Decimal positive_gcd(const D *a, const D *b, Execution &execution);

/* Scratch values must be distinct from each other and the input. */
void scaled_norm(Arithmetic &a, D *out, const Values &values, std::size_t first,
                 std::size_t count, std::size_t stride, D *scale, D *term, D *sum);

} // namespace lmmc::numeric
