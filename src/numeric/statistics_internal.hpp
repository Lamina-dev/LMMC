#pragma once

#include <lmmc/numeric_statistics.h>
#include <lmmc/decimal_digits.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_quantum.h>
#include "numeric_array_internal.hpp"

#include <algorithm>
#include <limits>

namespace lmmc::numeric::statistics {
using View = lmmc_numeric_real_view_t;
using Inputs = const View *;

std::size_t extent(std::size_t count, std::size_t width);
std::size_t digits(std::size_t count);

// Every intermediate is exact; only publish() applies the caller's policy.
class Exact : public Arithmetic {
public:
    Exact(const lmmc_numeric_context_t *context, std::uint32_t &status)
        : Arithmetic(context, status), status_(status) {}
    void copy(D *out, const D *value);
    int compare(const D *a, const D *b);
    void add(D *out, const D *a, const D *b);
    void subtract(D *out, const D *a, const D *b);
    void multiply(D *out, const D *a, const D *b);
    void divide(D *out, const D *a, const D *b);
    void shift(D *out, const D *value, std::int64_t exponent, D *scratch);
    void exact() const;
private:
    std::uint32_t &status_;
    void work(const D *a, const D *b, bool product);
};

struct Column {
    Inputs input;
    std::size_t count, stride;
    std::int64_t low = 0, high = 0, scale = 0;
    std::size_t denominator_digits = 0;
    Decimal common_denominator;

    Column(Arithmetic &a, Inputs values, std::size_t size, std::size_t step);
    std::size_t width() const;
    void denominator(Exact &a, D *out) const;
    const D *value(Exact &a, std::size_t i, const D *denominator, D *out, D *factor) const;
};

lmmc_numeric_context_t working_context(const lmmc_numeric_context_t &context,
    std::size_t width, std::size_t count, unsigned degree);
void sum(Exact &a, const Column &column, const D *denominator, D *out, Values &scratch);
void moment(Exact &a, const Column &x, const Column &y, const D *dx, const D *dy,
    const D *sx, const D *sy, const D *count, D *out, Values &scratch);
std::uint32_t rational_into(Exact &a, D *out, const D *numerator, const D *denominator,
    const lmmc_numeric_context_t *context, std::int64_t scale, Values &scratch);
lmmc_numeric_result_t publish(Exact &a, const D *numerator, const D *denominator,
    bool radical, bool negative, const lmmc_numeric_context_t *context, std::int64_t scale = 0);
lmmc_numeric_result_t selection(Exact &a, const Column &column, const D *denominator,
    View probability, const lmmc_numeric_context_t *context);
lmmc_numeric_array_result_t histogram(Exact &a, const Column &column, const D *denominator,
    std::size_t bins, const lmmc_numeric_context_t *context);
} // namespace lmmc::numeric::statistics
