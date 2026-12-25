#include "interpolation_internal.hpp"

#include <cstddef>
#include <limits>

namespace lmmc::numeric::interpolation {

lmmc_numeric_context_t working_context(const lmmc_numeric_context_t &context, std::size_t count) {
    std::int64_t extra = 16;
    do { ++extra; count /= 10; } while (count);
    if (context.decimal.precision > LMMC_DECIMAL_MAX_PRECISION - extra)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    auto result = context;
    result.decimal.precision += extra;
    result.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    result.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    result.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    result.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    Execution(&result).digits(static_cast<std::size_t>(result.decimal.precision));
    return result;
}

void finite(Arithmetic &a, const D *value) {
    if (!value || lmmc_decimal_kind(value) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    a.finite(value);
}
void values(Arithmetic &a, Inputs input, std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(*input))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    if (count && !input) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    for (std::size_t i = 0; i < count; ++i) finite(a, input[i]);
}
void axis(Arithmetic &a, Inputs input, std::size_t count) {
    values(a, input, count);
    for (std::size_t i = 1; i < count; ++i)
        if (a.compare(input[i - 1], input[i]) >= 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
}
void nonnegative(Arithmetic &a, const D *value) {
    finite(a, value);
    if (lmmc_decimal_sign(value) && !Arithmetic::zero(value))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
}
std::size_t interval(Arithmetic &a, Inputs x, std::size_t n, const D *query) {
    if (a.compare(query, x[0]) < 0 || a.compare(query, x[n - 1]) > 0)
        throw Failure{LMMC_NUMERIC_DOMAIN};
    std::size_t lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (a.compare(x[mid], query) <= 0) lo = mid;
        else hi = mid;
    }
    return lo;
}

void weights(Arithmetic &a, Inputs x, std::size_t n, Values &out, Values &scratch, std::size_t offset) {
    auto *difference = scratch[0], *one = scratch[1];
    a.integer(one, 1);
    for (std::size_t i = 0; i < n; ++i) {
        a.copy(out[offset + i], one);
        for (std::size_t j = 0; j < n; ++j) {
            a.execution.step();
            if (i == j) continue;
            if (a.compare(x[i], x[j]) == 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            a.subtract(difference, x[i], x[j]);
            a.multiply(out[offset + i], out[offset + i], difference);
        }
        if (Arithmetic::zero(out[offset + i])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        a.divide(out[offset + i], one, out[offset + i]);
    }
}

void basis(Arithmetic &a, Inputs x, std::size_t n, const Values &w,
    std::size_t offset, const D *query, Values &out, Values &scratch) {
    for (std::size_t i = 0; i < n; ++i) {
        if (a.compare(query, x[i]) == 0) {
            for (std::size_t j = 0; j < n; ++j) a.integer(out[j], i == j ? 1 : 0);
            return;
        }
    }
    a.integer(scratch[0], 0);
    for (std::size_t i = 0; i < n; ++i) {
        a.subtract(scratch[1], query, x[i]);
        a.divide(out[i], w[offset + i], scratch[1]);
        a.add(scratch[0], scratch[0], out[i]);
    }
    if (Arithmetic::zero(scratch[0])) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    for (std::size_t i = 0; i < n; ++i) a.divide(out[i], out[i], scratch[0]);
}

namespace {
bool endpoint_matches(Arithmetic &a, const D *left, const D *right, const D *tolerance) {
    const auto order = a.compare(left, right);
    if (order == 0) return true;
    const auto *high = order > 0 ? left : right, *low = order > 0 ? right : left;
    auto policy = a.context();
    std::uint32_t status = 0;
    Arithmetic directed(&policy, status);
    auto difference = a.make();
    for (;;) {
        policy.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
        directed.subtract(difference.get(), high, low);
        if (a.compare(difference.get(), tolerance) <= 0) return true;
        policy.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
        directed.subtract(difference.get(), high, low);
        if (a.compare(difference.get(), tolerance) > 0) return false;
        if (policy.decimal.precision > LMMC_DECIMAL_MAX_PRECISION / 2)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        policy.decimal.precision *= 2;
        a.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
    }
}

void validate(Arithmetic &a, const lmmc_numeric_interpolation_request_t &r) {
    std::size_t minimum;
    switch (enum_value(r.method)) {
    case LMMC_NUMERIC_INTERPOLATION_LINEAR:
    case LMMC_NUMERIC_INTERPOLATION_PCHIP: minimum = 2; break;
    case LMMC_NUMERIC_INTERPOLATION_LAGRANGE: minimum = 1; break;
    case LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE: minimum = 3; break;
    case LMMC_NUMERIC_INTERPOLATION_AKIMA: minimum = 5; break;
    default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
    if (r.count < minimum) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (r.method == LMMC_NUMERIC_INTERPOLATION_LAGRANGE) values(a, r.x, r.count);
    else axis(a, r.x, r.count);
    values(a, r.y, r.count);
    values(a, r.queries, r.query_count);
    if (r.method == LMMC_NUMERIC_INTERPOLATION_AKIMA) nonnegative(a, r.controls.akima_tolerance);
    if (r.method != LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE) return;
    switch (enum_value(r.controls.boundary)) {
    case LMMC_NUMERIC_SPLINE_NATURAL:
    case LMMC_NUMERIC_SPLINE_NOT_A_KNOT: break;
    case LMMC_NUMERIC_SPLINE_CLAMPED:
        finite(a, r.controls.derivative_left);
        finite(a, r.controls.derivative_right);
        break;
    case LMMC_NUMERIC_SPLINE_PERIODIC: {
        nonnegative(a, r.controls.periodic_tolerance);
        if (!endpoint_matches(a, r.y[0], r.y[r.count - 1], r.controls.periodic_tolerance))
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        break;
    }
    default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
}
} // namespace
} // namespace lmmc::numeric::interpolation

extern "C" lmmc_numeric_array_result_t lmmc_numeric_interpolate_q(
    const lmmc_numeric_interpolation_request_t *request, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::interpolation;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic output(context, status);
        if (!request) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto policy = working_context(*context, request->count);
        Arithmetic a(&policy, status);
        const auto &r = *request;
        validate(a, r);
        auto result = make_array(a, r.query_count);
        if (!r.query_count) return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
        Values scratch(a, 3);
        if (r.method == LMMC_NUMERIC_INTERPOLATION_LAGRANGE) {
            Values w(a, r.count), terms(a, r.count);
            weights(a, r.x, r.count, w, scratch);
            for (std::size_t q = 0; q < r.query_count; ++q) {
                basis(a, r.x, r.count, w, 0, r.queries[q], terms, scratch);
                a.integer(scratch[2], 0);
                for (std::size_t i = 0; i < r.count; ++i)
                    a.fma(scratch[2], terms[i], r.y[i], scratch[2]);
                output.round(result->values[q], scratch[2]);
            }
        } else {
            const auto segments = r.count - 1;
            const bool cubic = r.method != LMMC_NUMERIC_INTERPOLATION_LINEAR;
            Values h(a, segments), slopes(a, segments), b(a, cubic ? r.count : 0);
            Values c(a, cubic ? segments : 0), d(a, cubic ? segments : 0);
            for (std::size_t i = 0; i < segments; ++i) {
                a.subtract(h[i], r.x[i + 1], r.x[i]);
                a.subtract(slopes[i], r.y[i + 1], r.y[i]);
                a.divide(slopes[i], slopes[i], h[i]);
            }
            if (r.method == LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE) spline(a, r, h, slopes, b, c, d);
            else if (cubic) shape(a, r, h, slopes, b, c, d);
            for (std::size_t q = 0; q < r.query_count; ++q) {
                const auto i = interval(a, r.x, r.count, r.queries[q]);
                if (a.compare(r.queries[q], r.x[i]) == 0) a.copy(scratch[1], r.y[i]);
                else if (a.compare(r.queries[q], r.x[i + 1]) == 0) a.copy(scratch[1], r.y[i + 1]);
                else {
                    a.subtract(scratch[0], r.queries[q], r.x[i]);
                    a.subtract(scratch[2], r.x[i + 1], r.queries[q]);
                    // Anchor at the nearer sample: q-x[i] may round to h[i].
                    const bool right = a.compare(scratch[0], scratch[2]) > 0;
                    const auto anchor = right ? i + 1 : i;
                    if (right) a.negate(scratch[0], scratch[2]);
                    if (cubic) {
                        if (right) {
                            // Translating a cubic by h changes c to c+3hd.
                            a.add(scratch[2], h[i], h[i]);
                            a.add(scratch[2], scratch[2], h[i]);
                            a.fma(scratch[2], scratch[2], d[i], c[i]);
                        }
                        a.fma(scratch[1], scratch[0], d[i], right ? scratch[2] : c[i]);
                        a.fma(scratch[1], scratch[0], scratch[1], b[anchor]);
                    } else a.copy(scratch[1], slopes[i]);
                    a.fma(scratch[1], scratch[0], scratch[1], r.y[anchor]);
                }
                output.round(result->values[q], scratch[1]);
            }
        }
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}
