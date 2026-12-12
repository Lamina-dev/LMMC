#include "statistics_internal.hpp"

namespace lmmc::numeric::statistics {
namespace {
std::size_t index(Exact &a, const D *value) {
    a.execution.step(lmmc_decimal_digits(value));
    std::uint64_t result = 0;
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_get_u64_q(&result, value, &flags);
    a.check(ok, flags);
    if (result > std::numeric_limits<std::size_t>::max()) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return static_cast<std::size_t>(result);
}
void quotient(Exact &a, D *out, const D *numerator, const D *denominator) {
    a.execution.step(extent(1 + lmmc_decimal_digits(numerator) / 19, 1 + lmmc_decimal_digits(denominator) / 19));
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_divint_q(out, numerator, denominator, &a.context().decimal, &flags);
    a.check(ok, flags, out);
    a.exact();
}
bool distinguishable(Exact &a, const D *lo, const D *hi, const D *value, const D *denominator,
    D *scratch, const lmmc_numeric_context_t *context) {
    try {
        auto lower = publish(a, lo, denominator, false, false, context);
        Decimal left(lower.value);
        auto upper = publish(a, hi, denominator, false, false, context);
        Decimal right(upper.value);
        a.multiply(scratch, left.get(), denominator);
        if (a.compare(scratch, value) >= 0) return false;
        a.multiply(scratch, right.get(), denominator);
        return a.compare(scratch, value) > 0;
    } catch (const Failure &failure) {
        if (failure.code != LMMC_NUMERIC_RANGE) throw;
        return false;
    }
}
bool within_range(Exact &a, const D *value, const D *denominator,
    const lmmc_numeric_context_t *context) {
    auto policy = *context;
    policy.decimal.round = LMMC_DECIMAL_ROUND_UP;
    try {
        auto result = publish(a, value, denominator, false, false, &policy);
        Decimal owned(result.value);
        return true;
    } catch (const Failure &failure) {
        if (failure.code != LMMC_NUMERIC_RANGE) throw;
        return false;
    }
}
} // namespace

lmmc_numeric_result_t selection(Exact &a, const Column &column, const D *denominator,
    View probability, const lmmc_numeric_context_t *context) {
    Values v(a, 9);
    a.integer(v[0], 0);
    a.integer(v[1], 1);
    const auto *pd = probability.denominator ? probability.denominator : v[1];
    if (a.compare(probability.numerator, v[0]) < 0 || a.compare(probability.numerator, pd) > 0)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    std::vector<std::size_t, Allocator<std::size_t>> order{Allocator<std::size_t>(a.context().allocator)};
    extent(column.count, sizeof(std::size_t));
    a.execution.step(column.count);
    order.resize(column.count);
    for (std::size_t i = 0; i < column.count; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        const auto *left = column.value(a, i, denominator, v[2], v[4]);
        const auto *right = column.value(a, j, denominator, v[3], v[4]);
        return a.compare(left, right) < 0;
    });
    a.unsigned_integer(v[2], column.count - 1);
    a.multiply(v[2], v[2], probability.numerator);
    quotient(a, v[3], v[2], pd);
    const auto lower = index(a, v[3]);
    a.multiply(v[4], v[3], pd);
    a.subtract(v[4], v[2], v[4]);
    const auto *left = column.value(a, order[lower], denominator, v[5], v[7]);
    if (lower == column.count - 1 || Arithmetic::zero(v[4]))
        return publish(a, left, denominator, false, false, context, column.scale);
    const auto *right = column.value(a, order[lower + 1], denominator, v[6], v[7]);
    a.subtract(v[6], right, left);
    a.multiply(v[6], v[6], v[4]);
    a.multiply(v[5], left, pd);
    a.add(v[5], v[5], v[6]);
    a.multiply(v[8], denominator, pd);
    return publish(a, v[5], v[8], false, false, context, column.scale);
}

lmmc_numeric_array_result_t histogram(Exact &a, const Column &column, const D *denominator,
    std::size_t bins, const lmmc_numeric_context_t *context) {
    Values v(a, 11);
    auto *lo = v[0], *hi = v[1], *temp = v[2], *factor = v[3], *span = v[4];
    auto *b = v[5], *den = v[6], *edge = v[7], *position = v[8], *q = v[9];
    const auto *first = column.value(a, 0, denominator, temp, factor);
    a.copy(lo, first); a.copy(hi, first);
    for (std::size_t i = 1; i < column.count; ++i) {
        const auto *value = column.value(a, i, denominator, temp, factor);
        if (a.compare(value, lo) < 0) a.copy(lo, value);
        if (a.compare(value, hi) > 0) a.copy(hi, value);
    }
    if (a.compare(lo, hi) == 0) {
        a.copy(v[10], lo);
        a.text(factor, "0.5");
        a.multiply(temp, denominator, factor);
        a.subtract(lo, v[10], temp);
        a.add(hi, v[10], temp);
        if (!distinguishable(a, lo, hi, v[10], denominator, temp, context)) {
            a.multiply(temp, v[10], factor);
            a.text(factor, "1.5");
            a.multiply(edge, v[10], factor);
            if (!within_range(a, edge, denominator, context)) a.copy(edge, v[10]);
            if (lmmc_decimal_sign(v[10])) { a.copy(lo, edge); a.copy(hi, temp); }
            else { a.copy(lo, temp); a.copy(hi, edge); }
        }
    }
    a.subtract(span, hi, lo);
    if (Arithmetic::zero(span)) throw Failure{LMMC_NUMERIC_RANGE};
    a.unsigned_integer(b, bins);
    a.multiply(den, denominator, b);
    std::vector<std::size_t, Allocator<std::size_t>> counts{Allocator<std::size_t>(a.context().allocator)};
    extent(bins, sizeof(std::size_t));
    a.execution.step(bins);
    counts.resize(bins, 0);
    for (std::size_t i = 0; i < column.count; ++i) {
        const auto *value = column.value(a, i, denominator, temp, factor);
        std::size_t bin;
        if (a.compare(value, hi) >= 0) bin = bins - 1;
        else if (a.compare(value, lo) <= 0) bin = 0;
        else {
            a.subtract(position, value, lo);
            a.multiply(position, position, b);
            quotient(a, q, position, span);
            bin = index(a, q);
        }
        ++counts[bin];
        a.execution.step();
    }
    auto result = make_array(a, 2 * bins + 1);
    std::uint32_t status = 0;
    a.multiply(temp, lo, b);
    for (std::size_t i = 0; i <= bins; ++i) {
        a.unsigned_integer(factor, i);
        a.multiply(edge, span, factor);
        a.add(edge, edge, temp);
        auto entry = publish(a, edge, den, false, false, context);
        Decimal owned(entry.value);
        a.copy(result->values[i], owned.get());
        status |= entry.status;
    }
    for (std::size_t i = 0; i < bins; ++i) a.unsigned_integer(result->values[bins + 1 + i], counts[i]);
    return {LMMC_NUMERIC_OK, status, result.release()};
}
} // namespace lmmc::numeric::statistics
