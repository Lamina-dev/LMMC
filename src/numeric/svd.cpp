#include <lmmc/numeric_svd.h>

#include "svd_internal.hpp"
#include <lmmc/decimal_digits.h>
#include <algorithm>
#include <cstdio>

namespace lmmc::numeric {
namespace {

std::size_t extent(std::size_t rows, std::size_t columns, std::size_t width) {
    const auto limit = static_cast<std::size_t>(PTRDIFF_MAX) / width;
    if (columns && rows > limit / columns) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return rows * columns;
}

lmmc_numeric_context_t working_context(const lmmc_numeric_context_t *context,
    std::size_t rows, std::size_t columns) {
    Execution execution(context);
    std::int64_t guard = 20;
    for (auto n = std::max(rows, columns); n; n /= 10) guard += 2;
    if (context->decimal.precision > LMMC_DECIMAL_MAX_PRECISION - guard)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    auto result = *context;
    result.decimal.precision += guard;
    result.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    result.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    result.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    result.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    execution.digits(static_cast<std::size_t>(result.decimal.precision));
    return result;
}

std::int64_t exponent(const D *value) {
    std::int64_t result = 0;
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_adjusted_exponent_q(&result, value, &flags);
    decimal_checked(ok, flags);
    return result;
}

/* Scaling preserves the entire stored coefficient, even when it exceeds the
 * working precision. Ratios are divided only after both operands are scaled. */
void shift(D *out, const D *value, std::int64_t count, D *scratch, Arithmetic &a) {
    if (Arithmetic::zero(value)) { a.integer(out, 0); return; }
    a.integer(scratch, count);
    auto policy = a.context().decimal;
    const auto digits = lmmc_decimal_digits(value);
    if (digits > static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    policy.precision = std::max(policy.precision, static_cast<std::int64_t>(digits));
    const auto bound = 2 * (policy.emax + policy.precision);
    if (count < -bound || count > bound) throw Failure{LMMC_NUMERIC_RANGE};
    a.execution.step(digits);
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_scaleb_q(out, value, scratch, &policy, &flags);
    a.check(ok, flags, out);
    if (flags & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
}

void materialize(D *out, lmmc_numeric_real_view_t value, std::int64_t scale,
    Values &scratch, Arithmetic &a) {
    if (Arithmetic::zero(value.numerator)) { a.integer(out, 0); return; }
    const auto ne = exponent(value.numerator);
    const auto de = value.denominator ? exponent(value.denominator) : 0;
    shift(scratch[0], value.numerator, -ne, scratch[2], a);
    if (value.denominator) {
        shift(scratch[1], value.denominator, -de, scratch[2], a);
        a.divide(scratch[0], scratch[0], scratch[1]);
    } else a.round(scratch[0], scratch[0]);
    shift(out, scratch[0], ne - de - scale, scratch[2], a);
    if (Arithmetic::zero(out)) throw Failure{LMMC_NUMERIC_RANGE};
}

class jacobi {
public:
    explicit jacobi(Arithmetic &arithmetic, std::int64_t precision)
        : a(arithmetic), t(arithmetic, 18) {
        a.integer(t[16], 1);
        char text[48];
        std::snprintf(text, sizeof(text), "1e-%lld", static_cast<long long>(precision + 4));
        a.text(t[17], text);
    }

    void norm(D *out, const Values &matrix, std::size_t rows, std::size_t columns,
        std::size_t column) {
        scaled_norm(a, out, matrix, column, rows, columns, t[12], t[14], t[13]);
    }

    bool sweep(Values &b, Values *v, Values &sigma, std::size_t m,
        std::size_t n, bool rotate) {
        bool orthogonal = true;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                a.execution.step();
                if (Arithmetic::zero(sigma[p]) || Arithmetic::zero(sigma[q])) continue;
                a.integer(t[0], 0);
                for (std::size_t i = 0; i < m; ++i) {
                    a.divide(t[1], b[i * n + p], sigma[p]);
                    a.divide(t[2], b[i * n + q], sigma[q]);
                    a.fma(t[0], t[1], t[2], t[0]);
                }
                a.abs(t[1], t[0]);
                if (a.compare(t[1], t[17]) <= 0) continue;
                orthogonal = false;
                if (!rotate) return false;
                // Scale the 2x2 Gram block locally; never form A^T A.
                const bool smaller = a.compare(sigma[p], sigma[q]) <= 0;
                a.divide(t[1], smaller ? sigma[p] : sigma[q], smaller ? sigma[q] : sigma[p]);
                a.multiply(t[2], t[1], t[1]);
                a.subtract(t[2], t[16], t[2]);
                if (!smaller) a.negate(t[2], t[2]);
                a.multiply(t[3], t[1], t[0]);
                a.add(t[3], t[3], t[3]);
                if (Arithmetic::zero(t[3])) throw Failure{LMMC_NUMERIC_RANGE};
                a.multiply(t[4], t[2], t[2]);
                a.fma(t[4], t[3], t[3], t[4]);
                a.sqrt(t[4], t[4]);
                a.abs(t[5], t[2]);
                a.add(t[4], t[4], t[5]);
                a.divide(t[5], t[3], t[4]);
                if (lmmc_decimal_sign(t[2])) a.negate(t[5], t[5]);
                a.fma(t[6], t[5], t[5], t[16]);
                a.sqrt(t[6], t[6]);
                a.divide(t[6], t[16], t[6]);
                a.multiply(t[7], t[6], t[5]);
                columns(b, m, n, p, q);
                if (v) columns(*v, n, n, p, q);
                norm(sigma[p], b, m, n, p);
                norm(sigma[q], b, m, n, q);
            }
        }
        return orthogonal;
    }

    void complete(Values &u, const Values &b, const Values &sigma,
        std::size_t m, std::size_t n, bool full) {
        const auto width = full ? m : n;
        std::size_t nonzero = 0;
        while (nonzero < n && !Arithmetic::zero(sigma[nonzero])) {
            for (std::size_t i = 0; i < m; ++i)
                a.divide(u[i * width + nonzero], b[i * n + nonzero], sigma[nonzero]);
            ++nonzero;
        }
        if (!full) return;
        for (std::size_t j = nonzero; j < m; ++j) {
            // Choose the coordinate with largest unprojected component.
            std::size_t axis = 0;
            a.integer(t[0], -1);
            for (std::size_t i = 0; i < m; ++i) {
                a.integer(t[1], 0);
                for (std::size_t k = 0; k < j; ++k)
                    a.fma(t[1], u[i * m + k], u[i * m + k], t[1]);
                a.subtract(t[1], t[16], t[1]);
                if (a.compare(t[1], t[0]) > 0) { axis = i; a.copy(t[0], t[1]); }
            }
            for (std::size_t i = 0; i < m; ++i) a.integer(u[i * m + j], i == axis ? 1 : 0);
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t k = 0; k < j; ++k) {
                    a.integer(t[0], 0);
                    for (std::size_t i = 0; i < m; ++i)
                        a.fma(t[0], u[i * m + j], u[i * m + k], t[0]);
                    a.negate(t[0], t[0]);
                    for (std::size_t i = 0; i < m; ++i)
                        a.fma(u[i * m + j], t[0], u[i * m + k], u[i * m + j]);
                }
            }
            norm(t[0], u, m, m, j);
            if (Arithmetic::zero(t[0])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
            for (std::size_t i = 0; i < m; ++i) a.divide(u[i * m + j], u[i * m + j], t[0]);
        }
    }

private:
    void columns(Values &matrix, std::size_t rows, std::size_t width,
        std::size_t p, std::size_t q) {
        for (std::size_t i = 0; i < rows; ++i) {
            const auto x = matrix[i * width + p], y = matrix[i * width + q];
            a.multiply(t[8], t[6], x);
            a.multiply(t[9], t[7], y);
            a.subtract(t[10], t[8], t[9]);
            a.multiply(t[8], t[7], x);
            a.fma(t[11], t[6], y, t[8]);
            a.copy(x, t[10]);
            a.copy(y, t[11]);
        }
    }
    Arithmetic &a;
    Values t;
};

struct factors {
    Array u, sigma, v;
    std::int64_t scale = 0;
    std::size_t iterations = 0;
};

enum class vectors { None, Thin, Full };

factors factor(const lmmc_numeric_real_view_t *entries, std::size_t rows,
    std::size_t columns, std::size_t maximum_sweeps, std::int64_t precision,
    Arithmetic &a, std::uint32_t &working_status, vectors vectors,
    std::size_t *completed = nullptr) {
    if (!entries || !rows || !columns || !maximum_sweeps)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    const auto count = extent(rows, columns, sizeof(lmmc_numeric_real_view_t));
    const auto m = std::max(rows, columns), n = std::min(rows, columns);
    if (vectors == vectors::Full) extent(m, m, sizeof(Decimal));
    if (vectors != vectors::None) extent(n, n, sizeof(Decimal));
    if (reinterpret_cast<std::uintptr_t>(entries) > UINTPTR_MAX - count * sizeof(*entries))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    factors result;
    bool nonzero = false;
    for (std::size_t i = 0; i < count; ++i) {
        validate_view(entries[i], a.execution);
        if (Arithmetic::zero(entries[i].numerator)) continue;
        const auto scale = exponent(entries[i].numerator) -
            (entries[i].denominator ? exponent(entries[i].denominator) : 0);
        if (!nonzero || scale > result.scale) result.scale = scale;
        nonzero = true;
    }
    Values b(a, count), scratch(a, 3);
    if (vectors != vectors::None) {
        result.u = make_array(a, m * (vectors == vectors::Full ? m : n));
        result.v = make_array(a, n * n);
    }
    result.sigma = make_array(a, n);
    auto &sigma = result.sigma->values;
    auto *v = result.v ? &result.v->values : nullptr;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j)
            materialize(b[i * n + j], entries[rows >= columns ? i * columns + j : j * columns + i],
                result.scale, scratch, a);
    if (v)
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) a.integer((*v)[i * n + j], i == j ? 1 : 0);
    jacobi jacobi(a, precision);
    for (std::size_t j = 0; j < n; ++j) jacobi.norm(sigma[j], b, m, n, j);
    while (!jacobi.sweep(b, v, sigma, m, n, false)) {
        if (result.iterations == maximum_sweeps) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        jacobi.sweep(b, v, sigma, m, n, true);
        ++result.iterations;
        if (completed) *completed = result.iterations;
        if (working_status & LMMC_DECIMAL_UNDERFLOW)
            throw Failure{LMMC_NUMERIC_RANGE, working_status};
    }
    for (std::size_t j = 0; j < n; ++j) {
        auto largest = j;
        for (std::size_t k = j + 1; k < n; ++k)
            if (a.compare(sigma[k], sigma[largest]) > 0) largest = k;
        if (largest == j) continue;
        sigma.swap_elements(j, largest);
        if (v) {
            for (std::size_t i = 0; i < m; ++i) b.swap_elements(i * n + j, i * n + largest);
            for (std::size_t i = 0; i < n; ++i) v->swap_elements(i * n + j, i * n + largest);
        }
    }
    if (result.u) jacobi.complete(result.u->values, b, sigma, m, n, vectors == vectors::Full);
    if (working_status & LMMC_DECIMAL_UNDERFLOW)
        throw Failure{LMMC_NUMERIC_RANGE, working_status};
    return result;
}

std::size_t retained(const factors &factors, lmmc_numeric_real_view_t tolerance,
    std::size_t dimension, std::int64_t precision, Values &scratch, Arithmetic &a) {
    auto cutoff = scratch[3];
    if (Arithmetic::zero(tolerance.numerator) || lmmc_decimal_sign(tolerance.numerator)) {
        a.unsigned_integer(cutoff, dimension);
        a.multiply(cutoff, cutoff, factors.sigma->values[0]);
        shift(cutoff, cutoff, 1 - precision, scratch[2], a);
    } else materialize(cutoff, tolerance, factors.scale, scratch, a);
    std::size_t count = 0;
    while (count < factors.sigma->values.size() && a.compare(factors.sigma->values[count], cutoff) > 0) ++count;
    return count;
}

void transpose(Values &matrix, std::size_t size, Arithmetic &a) {
    for (std::size_t i = 0; i < size; ++i)
        for (std::size_t j = i + 1; j < size; ++j) {
            a.execution.step();
            matrix.swap_elements(i * size + j, j * size + i);
        }
}

} // namespace

ThinSVD thin_svd(const lmmc_numeric_real_view_t *entries, std::size_t rows,
    std::size_t columns, std::size_t maximum_sweeps, const lmmc_numeric_context_t &context) {
    auto work = working_context(&context, rows, columns);
    std::uint32_t flags = 0;
    Arithmetic a(&work, flags);
    auto f = factor(entries, rows, columns, maximum_sweeps, context.decimal.precision,
                    a, flags, vectors::Thin);
    Values scratch(a, 4);
    a.integer(scratch[0], 0);
    const auto rank = retained(f, {scratch[0], nullptr}, std::max(rows, columns),
                               context.decimal.precision, scratch, a);
    for (std::size_t i = 0; i < rank; ++i) {
        auto value = f.sigma->values[i];
        shift(value, value, f.scale, scratch[2], a);
    }
    if (rows < columns) f.u.swap(f.v);
    return {std::move(f.u), std::move(f.sigma), std::move(f.v), rank};
}

} // namespace lmmc::numeric

extern "C" lmmc_numeric_svd_result_t lmmc_numeric_svd_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    size_t maximum_sweeps, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    std::size_t iterations = 0;
    auto outcome = guarded<lmmc_numeric_svd_result_t>([&] {
        auto work = working_context(context, rows, columns);
        std::uint32_t flags = 0;
        Arithmetic a(&work, flags);
        auto factors = factor(entries, rows, columns, maximum_sweeps, context->decimal.precision, a, flags, vectors::Full, &iterations);
        lmmc_numeric_svd_result_t result{};
        Arithmetic output(context, result.status);
        auto scratch = a.make();
        for (std::size_t i = 0; i < factors.sigma->values.size(); ++i) {
            auto value = factors.sigma->values[i];
            shift(value, value, factors.scale, scratch.get(), a);
            output.round(value, value);
        }
        for (std::size_t i = 0; i < factors.u->values.size(); ++i) output.round(factors.u->values[i], factors.u->values[i]);
        for (std::size_t i = 0; i < factors.v->values.size(); ++i) output.round(factors.v->values[i], factors.v->values[i]);
        if (rows >= columns) {
            transpose(factors.v->values, columns, a);
            result.left = factors.u.release();
            result.right_transpose = factors.v.release();
        } else {
            transpose(factors.u->values, columns, a);
            result.left = factors.v.release();
            result.right_transpose = factors.u.release();
        }
        result.singular = factors.sigma.release();
        return result;
    });
    outcome.iterations = iterations;
    return outcome;
}

extern "C" void lmmc_numeric_svd_result_clear(lmmc_numeric_svd_result_t *result) {
    if (!result) return;
    lmmc_numeric_array_delete(result->left);
    lmmc_numeric_array_delete(result->singular);
    lmmc_numeric_array_delete(result->right_transpose);
    result->left = result->singular = result->right_transpose = nullptr;
}

extern "C" lmmc_numeric_effective_rank_result_t lmmc_numeric_effective_rank_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    lmmc_numeric_real_view_t tolerance, size_t maximum_sweeps,
    const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_effective_rank_result_t>([&] {
        auto work = working_context(context, rows, columns);
        std::uint32_t flags = 0;
        Arithmetic a(&work, flags);
        validate_view(tolerance, a.execution);
        auto factors = factor(entries, rows, columns, maximum_sweeps, context->decimal.precision, a, flags, vectors::None);
        Values scratch(a, 4);
        lmmc_numeric_effective_rank_result_t result{};
        result.rank = retained(factors, tolerance, std::max(rows, columns), context->decimal.precision, scratch, a);
        return result;
    });
}

extern "C" lmmc_numeric_array_result_t lmmc_numeric_pinv_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    lmmc_numeric_real_view_t tolerance, size_t maximum_sweeps,
    const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_array_result_t>([&] {
        auto work = working_context(context, rows, columns);
        std::uint32_t flags = 0;
        Arithmetic a(&work, flags);
        validate_view(tolerance, a.execution);
        auto factors = factor(entries, rows, columns, maximum_sweeps, context->decimal.precision, a, flags, vectors::Thin);
        Values scratch(a, 5);
        const auto rank = retained(factors, tolerance, std::max(rows, columns), context->decimal.precision, scratch, a);
        auto values = make_array(a, rows * columns);
        lmmc_numeric_array_result_t result{};
        Arithmetic output(context, result.status);
        const auto &u = rows >= columns ? factors.u->values : factors.v->values;
        const auto &v = rows >= columns ? factors.v->values : factors.u->values;
        const auto width = std::min(rows, columns);
        for (std::size_t i = 0; i < columns; ++i) {
            for (std::size_t j = 0; j < rows; ++j) {
                auto value = values->values[i * rows + j];
                a.integer(value, 0);
                for (std::size_t k = 0; k < rank; ++k) {
                    a.divide(scratch[4], v[i * width + k], factors.sigma->values[k]);
                    a.fma(value, scratch[4], u[j * width + k], value);
                }
                shift(value, value, -factors.scale, scratch[2], a);
                if (flags & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
                output.round(value, value);
            }
        }
        result.array = values.release();
        return result;
    });
}
