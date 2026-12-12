#include "statistics_internal.hpp"

#include <optional>

namespace lmmc::numeric::statistics {
namespace {
bool paired(lmmc_numeric_statistic_t statistic) {
    return statistic >= LMMC_NUMERIC_STAT_COVARIANCE_POPULATION &&
        statistic <= LMMC_NUMERIC_STAT_CORRELATION_SAMPLE;
}
bool sample(lmmc_numeric_statistic_t statistic) {
    return statistic == LMMC_NUMERIC_STAT_VARIANCE_SAMPLE || statistic == LMMC_NUMERIC_STAT_STDDEV_SAMPLE ||
        statistic == LMMC_NUMERIC_STAT_COVARIANCE_SAMPLE || statistic == LMMC_NUMERIC_STAT_CORRELATION_SAMPLE;
}
} // namespace
} // namespace lmmc::numeric::statistics

extern "C" lmmc_numeric_result_t lmmc_numeric_statistic_q(lmmc_numeric_statistic_t statistic,
    const lmmc_numeric_real_view_t *x, const lmmc_numeric_real_view_t *y, std::size_t count,
    lmmc_numeric_real_view_t probability, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::statistics;
    return guarded<lmmc_numeric_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic input(context, status);
        const auto kind = enum_value(statistic);
        if (kind > LMMC_NUMERIC_STAT_QUANTILE ||
            !count || (sample(statistic) && count < 2)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        Column cx(input, x, count, 1);
        std::optional<Column> cy;
        if (paired(statistic)) cy.emplace(input, y, count, 1);
        auto width = cx.width();
        if (cy) width = std::max(width, cy->width());
        const bool correlation = statistic == LMMC_NUMERIC_STAT_CORRELATION_POPULATION ||
            statistic == LMMC_NUMERIC_STAT_CORRELATION_SAMPLE;
        const bool select = statistic == LMMC_NUMERIC_STAT_MEDIAN || statistic == LMMC_NUMERIC_STAT_QUANTILE;
        cx.scale = cx.high ? cx.high - 1 : 0;
        if (cy) cy->scale = cy->high ? cy->high - 1 : 0;
        if (statistic == LMMC_NUMERIC_STAT_QUANTILE) {
            Column p(input, &probability, 1, 1);
            p.low = std::min<std::int64_t>(p.low, 0);
            p.high = std::max<std::int64_t>(p.high, 1);
            const auto extra = p.width();
            if (extra > static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION) - width)
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            width += extra;
        }
        auto policy = working_context(*context, width, count,
            correlation ? 4 : statistic == LMMC_NUMERIC_STAT_MEAN ? 1 : 2);
        std::uint32_t working_status = 0;
        Exact a(&policy, working_status);
        const bool mean = statistic == LMMC_NUMERIC_STAT_MEAN;
        Values v(a, select ? 2 : mean ? 4 : correlation ? 9 : cy ? 7 : 5);
        auto *dx = v[0];
        cx.denominator(a, dx);
        if (select) {
            if (statistic == LMMC_NUMERIC_STAT_MEDIAN) {
                a.text(v[1], "0.5");
                probability = {v[1], nullptr};
            }
            return selection(a, cx, dx, probability, context);
        }
        Values scratch(a, mean ? 3 : 4);
        auto *sx = v[1], *n = v[2], *den = v[3];
        auto *dy = cy ? v[5] : nullptr, *sy = cy ? v[6] : nullptr;
        a.unsigned_integer(n, count);
        sum(a, cx, dx, sx, scratch);
        if (statistic == LMMC_NUMERIC_STAT_MEAN) {
            a.multiply(den, dx, n);
            return publish(a, sx, den, false, false, context, cx.scale);
        }
        if (cy) {
            cy->denominator(a, dy);
            sum(a, *cy, dy, sy, scratch);
        }
        moment(a, cx, cy ? *cy : cx, dx, cy ? dy : dx, sx, cy ? sy : sx, n, v[4], scratch);
        if (correlation) {
            moment(a, cx, cx, dx, dx, sx, sx, n, v[7], scratch);
            moment(a, *cy, *cy, dy, dy, sy, sy, n, v[8], scratch);
            if (Arithmetic::zero(v[7]) || Arithmetic::zero(v[8])) throw Failure{LMMC_NUMERIC_DOMAIN};
            const bool negative = lmmc_decimal_sign(v[4]) != 0;
            a.multiply(v[4], v[4], v[4]);
            a.multiply(den, v[7], v[8]);
            return publish(a, v[4], den, true, negative, context);
        }
        a.unsigned_integer(den, count - (sample(statistic) ? 1 : 0));
        a.multiply(den, den, n);
        a.multiply(den, den, dx);
        a.multiply(den, den, cy ? dy : dx);
        const bool radical = statistic == LMMC_NUMERIC_STAT_STDDEV_POPULATION || statistic == LMMC_NUMERIC_STAT_STDDEV_SAMPLE;
        return publish(a, v[4], den, radical, false, context,
            radical ? cx.scale : cx.scale + (cy ? cy->scale : cx.scale));
    });
}

extern "C" lmmc_numeric_array_result_t lmmc_numeric_statistics_matrix_q(
    lmmc_numeric_matrix_statistic_t statistic, const lmmc_numeric_real_view_t *values,
    std::size_t rows, std::size_t columns, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::statistics;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic input(context, status);
        const auto kind = enum_value(statistic);
        const bool mean = kind == LMMC_NUMERIC_STAT_COLUMN_MEAN;
        const bool sample = kind == LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_SAMPLE ||
            kind == LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE;
        const bool correlation = kind == LMMC_NUMERIC_STAT_CORRELATION_MATRIX_POPULATION ||
            kind == LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE;
        if (kind > LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE ||
            !rows || !columns || !values || (sample && rows < 2)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        extent(extent(rows, columns), sizeof(View));
        const auto size = mean ? columns : extent(columns, columns);
        extent(size, sizeof(Decimal));
        extent(columns, sizeof(Column));
        std::vector<Column, Allocator<Column>> views{Allocator<Column>(context->allocator)};
        input.execution.step(columns);
        views.reserve(columns);
        std::size_t width = 0;
        for (std::size_t j = 0; j < columns; ++j) {
            views.emplace_back(input, values + j, rows, columns);
            width = std::max(width, views.back().width());
        }
        auto policy = working_context(*context, width, rows, mean ? 1 : correlation ? 4 : 2);
        std::uint32_t working_status = 0;
        Exact a(&policy, working_status);
        Values denominators(a, columns), sums(a, columns), variances(a, correlation ? columns : 0);
        Values scratch(a, 4), v(a, 5);
        auto result = make_array(a, size);
        a.unsigned_integer(v[0], rows);
        if (!mean) {
            a.unsigned_integer(v[1], rows - (sample ? 1 : 0));
            a.multiply(v[1], v[1], v[0]);
        }
        for (std::size_t j = 0; j < columns; ++j) {
            views[j].denominator(a, denominators[j]);
            views[j].scale = views[j].high ? views[j].high - 1 : 0;
            sum(a, views[j], denominators[j], sums[j], scratch);
            if (mean) {
                a.multiply(v[2], denominators[j], v[0]);
                status |= rational_into(a, result->values[j], sums[j], v[2], context, views[j].scale, scratch);
            } else if (correlation) {
                moment(a, views[j], views[j], denominators[j], denominators[j], sums[j], sums[j],
                    v[0], variances[j], scratch);
                if (Arithmetic::zero(variances[j])) throw Failure{LMMC_NUMERIC_DOMAIN};
            }
        }
        if (!mean) for (std::size_t i = 0; i < columns; ++i) {
            for (std::size_t j = i; j < columns; ++j) {
                if (correlation && i == j) {
                    a.integer(result->values[i * columns + j], 1);
                    continue;
                }
                moment(a, views[i], views[j], denominators[i], denominators[j], sums[i], sums[j],
                    v[0], v[2], scratch);
                bool negative = false;
                if (correlation) {
                    negative = lmmc_decimal_sign(v[2]) != 0;
                    a.multiply(v[2], v[2], v[2]);
                    a.multiply(v[3], variances[i], variances[j]);
                } else {
                    a.multiply(v[3], denominators[i], denominators[j]);
                    a.multiply(v[3], v[3], v[1]);
                }
                auto *out = result->values[i * columns + j];
                if (correlation) {
                    auto entry = publish(a, v[2], v[3], true, negative, context);
                    Decimal owned(entry.value);
                    a.copy(out, owned.get());
                    status |= entry.status;
                } else {
                    status |= rational_into(a, out, v[2], v[3], context, views[i].scale + views[j].scale, scratch);
                }
                if (i != j) a.copy(result->values[j * columns + i], out);
            }
        }
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}

extern "C" lmmc_numeric_array_result_t lmmc_numeric_histogram_q(
    const lmmc_numeric_real_view_t *values, std::size_t count, std::size_t bins,
    const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::statistics;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic input(context, status);
        if (!bins) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        const auto size = extent(bins, 2);
        extent(size + 1, sizeof(Decimal));
        Column column(input, values, count, 1);
        column.low = std::min<std::int64_t>(column.low, -1);
        column.high = std::max<std::int64_t>(column.high, 1);
        auto policy = working_context(*context,
            std::max(column.width(), static_cast<std::size_t>(context->decimal.precision)), std::max(count, bins), 2);
        std::uint32_t working_status = 0;
        Exact a(&policy, working_status);
        auto denominator = a.make();
        column.denominator(a, denominator.get());
        return histogram(a, column, denominator.get(), bins, context);
    });
}
