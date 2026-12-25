#include "quadrature_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::quadrature {

Problem::Problem(Arithmetic &work, Arithmetic &output_arithmetic, const lmmc_numeric_quadrature_request_t &input,
                 lmmc_numeric_quadrature_result_t &result, Estimate &estimate, int direction)
    : a(work), output(output_arithmetic), request(input), result(result),
      function(output, input.function, input.user, result.evaluations),
      lower(direction < 0 ? input.upper : input.lower),
      upper(direction < 0 ? input.lower : input.upper), constants(a, 4),
      estimate_(estimate), direction_(direction), next_value_(a.make()),
      next_error_(a.make()), tolerance_(a.make()) {
    estimate_.value = a.make();
    estimate_.error = a.make();
    a.integer(constants[0], 0);
    a.integer(constants[1], 1);
    a.integer(constants[2], 2);
    a.text(constants[3], "0.5");
}

void Problem::room(std::size_t count) const {
    if (count > request.maximum_evaluations - result.evaluations)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT};
}
void Problem::sample(D *out, const D *x) {
    room(1);
    function(out, x);
}
void Problem::publish(const D *value, const D *error) {
    if (direction_ < 0) {
        a.negate(next_value_.get(), value);
        output.round(next_value_.get(), next_value_.get());
    } else output.round(next_value_.get(), value);
    if (error) {
        // Grid agreement alone cannot beat the rounding of the returned integral.
        auto *gap = next_error_.get();
        if (direction_ < 0) a.add(gap, value, next_value_.get());
        else a.subtract(gap, value, next_value_.get());
        a.abs(gap, gap);
        output.round(gap, a.compare(gap, error) > 0 ? gap : error);
    }
    estimate_.value.swap(next_value_);
    if (error) estimate_.error.swap(next_error_);
    estimate_.complete = true;
    estimate_.compared = error != nullptr;
}
bool Problem::converged(const D *value, const D *error) {
    a.abs(tolerance_.get(), value);
    a.multiply(tolerance_.get(), tolerance_.get(), request.relative_tolerance);
    if (a.compare(tolerance_.get(), request.absolute_tolerance) < 0)
        a.copy(tolerance_.get(), request.absolute_tolerance);
    return a.compare(error, tolerance_.get()) <= 0;
}
void Problem::midpoint(D *out, const D *left, const D *right) {
    if (lmmc_decimal_sign(left) == lmmc_decimal_sign(right)) {
        a.subtract(out, right, left);
        a.fma(out, out, half(), left);
    } else {
        a.multiply(out, right, half());
        a.fma(out, left, half(), out);
    }
}
void Problem::half_width(D *out, const D *left, const D *right) {
    if (lmmc_decimal_sign(left) == lmmc_decimal_sign(right)) {
        a.subtract(out, right, left);
        a.multiply(out, out, half());
    } else {
        a.multiply(out, left, half());
        a.negate(out, out);
        a.fma(out, right, half(), out);
    }
}

// Two-point Gauss is also exact for cubics, but samples neither dyadic grid.
void Problem::cross_check(const D *left, const D *right, const D *value, D *error) {
    room(2);
    Values v(a, 6);
    auto *width = v[0], *center = v[1], *offset = v[2], *x = v[3], *sum = v[4], *sampled = v[5];
    half_width(width, left, right);
    midpoint(center, left, right);
    a.rational(offset, 1, 3);
    a.sqrt(offset, offset);
    a.multiply(offset, offset, width);
    a.subtract(x, center, offset);
    if (a.compare(x, left) <= 0 || a.compare(x, center) >= 0)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    sample(sum, x);
    a.add(x, center, offset);
    if (a.compare(x, center) <= 0 || a.compare(x, right) >= 0)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    sample(sampled, x);
    a.add(sum, sum, sampled);
    a.multiply(sum, sum, width);
    a.subtract(sum, sum, value);
    a.abs(sum, sum);
    if (a.compare(sum, error) > 0) a.copy(error, sum);
}

void fixed(Problem &p) {
    auto &a = p.a;
    Values v(a, 9);
    auto *sum = v[0], *sample = v[1], *x = v[2], *h = v[3];
    auto *index = v[4], *weight = v[5], *center = v[6], *half = v[7];
    auto *previous = v[8];
    const auto n = p.request.panels;
    const bool simpson = p.request.method == LMMC_NUMERIC_QUADRATURE_SIMPSON;
    p.half_width(half, p.lower, p.upper);
    p.midpoint(center, p.lower, p.upper);
    a.unsigned_integer(index, n);
    a.divide(h, p.two(), index);
    p.sample(sum, p.lower);
    p.sample(sample, p.upper);
    a.add(sum, sum, sample);
    a.copy(previous, p.lower);
    for (std::size_t i = 1; i < n; ++i) {
        a.unsigned_integer(index, i);
        a.multiply(x, index, h);
        a.subtract(x, x, p.one());
        a.fma(x, half, x, center);
        if (a.compare(x, previous) <= 0 || a.compare(x, p.upper) >= 0)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        p.sample(sample, x);
        std::swap(x, previous);
        a.integer(weight, simpson && i % 2 ? 4 : 2);
        a.fma(sum, weight, sample, sum);
    }
    a.integer(weight, simpson ? 3 : 2);
    a.divide(h, h, weight);
    a.multiply(sum, sum, h);
    a.multiply(sum, sum, half);
    p.publish(sum);
}

namespace {
lmmc_numeric_context_t guarded_context(Arithmetic &a, const lmmc_numeric_quadrature_request_t &request) {
    auto context = a.context();
    const auto multiplier = request.method == LMMC_NUMERIC_QUADRATURE_TANH_SINH ? 2 : 1;
    std::int64_t extra = 16;
    const auto *left = request.lower, *right = request.upper;
    if (request.method != LMMC_NUMERIC_QUADRATURE_HERMITE && request.method != LMMC_NUMERIC_QUADRATURE_LAGUERRE &&
        !a.zero(left) && !a.zero(right) && lmmc_decimal_sign(left) == lmmc_decimal_sign(right)) {
        // Translating the grid back to the interval consumes the leading digits
        // shared by both endpoints. The callback still computes at public p.
        const auto scale = [](const D *x) {
            return lmmc_decimal_exponent(x) + static_cast<std::int64_t>(lmmc_decimal_digits(x));
        };
        const auto hi = std::max(scale(left), scale(right));
        if (hi - std::min(scale(left), scale(right)) <= 1) {
            auto width = a.make();
            a.subtract(width.get(), right, left);
            if (a.zero(width.get())) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
            extra += std::max<std::int64_t>(0, hi - scale(width.get()));
        }
    }
    if (context.decimal.precision > (LMMC_DECIMAL_MAX_PRECISION - extra) / multiplier)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    context.decimal.precision = multiplier * context.decimal.precision + extra;
    a.execution.digits(static_cast<std::size_t>(context.decimal.precision));
    return context;
}

void input(const D *value, Arithmetic &a) {
    if (!value || lmmc_decimal_kind(value) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    a.finite(value);
}
int validate(const lmmc_numeric_quadrature_request_t *r, Arithmetic &a) {
    if (!r || !r->function || enum_value(r->method) > LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    int direction = 1;
    if (r->method != LMMC_NUMERIC_QUADRATURE_HERMITE &&
        r->method != LMMC_NUMERIC_QUADRATURE_LAGUERRE) {
        input(r->lower, a);
        input(r->upper, a);
        direction = a.compare(r->upper, r->lower);
    }
    if (r->method == LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD) {
        if (r->breakpoint_count && !r->breakpoints) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        for (std::size_t i = 0; i < r->breakpoint_count; ++i) {
            const auto *x = r->breakpoints[i];
            input(x, a);
            if (a.compare(x, direction < 0 ? r->upper : r->lower) < 0 ||
                a.compare(x, direction < 0 ? r->lower : r->upper) > 0)
                throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
    }
    switch (r->method) {
    case LMMC_NUMERIC_QUADRATURE_TRAPEZOID:
        if (!r->panels) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        break;
    case LMMC_NUMERIC_QUADRATURE_SIMPSON:
        if (r->panels < 2 || r->panels % 2) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        break;
    case LMMC_NUMERIC_QUADRATURE_LEGENDRE:
    case LMMC_NUMERIC_QUADRATURE_HERMITE:
    case LMMC_NUMERIC_QUADRATURE_LAGUERRE:
        if (r->order < 1 || r->order > 20) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        break;
    default:
        input(r->absolute_tolerance, a);
        input(r->relative_tolerance, a);
        if ((lmmc_decimal_sign(r->absolute_tolerance) && !a.zero(r->absolute_tolerance)) ||
            (lmmc_decimal_sign(r->relative_tolerance) && !a.zero(r->relative_tolerance)) ||
            (a.zero(r->absolute_tolerance) && a.zero(r->relative_tolerance)) ||
            ((r->method == LMMC_NUMERIC_QUADRATURE_ROMBERG || r->method == LMMC_NUMERIC_QUADRATURE_TANH_SINH) &&
                !r->maximum_levels))
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
    return direction;
}
}
} // namespace lmmc::numeric::quadrature

extern "C" lmmc_numeric_quadrature_result_t lmmc_numeric_quadrature_q(
    const lmmc_numeric_quadrature_request_t *request, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::quadrature;
    lmmc_numeric_quadrature_result_t result{};
    Estimate estimate;
    try {
        Arithmetic a(context, result.status);
        const int direction = validate(request, a);
        const auto guarded = direction ? guarded_context(a, *request) : a.context();
        Arithmetic work(&guarded, result.status);
        Problem p(work, a, *request, result, estimate, direction);
        if (!direction) {
            const bool adaptive = request->method == LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON ||
                request->method == LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD ||
                request->method == LMMC_NUMERIC_QUADRATURE_ROMBERG ||
                request->method == LMMC_NUMERIC_QUADRATURE_TANH_SINH;
            p.publish(p.zero(), adaptive ? p.zero() : nullptr);
        }
        else switch (request->method) {
        case LMMC_NUMERIC_QUADRATURE_TRAPEZOID:
        case LMMC_NUMERIC_QUADRATURE_SIMPSON: fixed(p); break;
        case LMMC_NUMERIC_QUADRATURE_LEGENDRE:
        case LMMC_NUMERIC_QUADRATURE_HERMITE:
        case LMMC_NUMERIC_QUADRATURE_LAGUERRE: gaussian(p); break;
        case LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON: adaptive(p); break;
        case LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD: gauss_kronrod(p); break;
        case LMMC_NUMERIC_QUADRATURE_ROMBERG: romberg(p); break;
        case LMMC_NUMERIC_QUADRATURE_TANH_SINH: tanh_sinh(p); break;
        }
        if (estimate.compared && !p.converged())
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    } catch (const Stopped &stopped) {
        result.code = LMMC_NUMERIC_NONCONVERGENCE;
        result.stop = stopped.reason;
    } catch (const Failure &failure) {
        result.code = failure.code;
        result.status |= failure.status;
        result.stop = LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE;
    } catch (const std::bad_alloc &) {
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status |= LMMC_DECIMAL_MALLOC_ERROR;
        result.stop = LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE;
    } catch (const std::length_error &) {
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        result.stop = LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE;
    } catch (...) {
        result.code = LMMC_NUMERIC_INTERNAL_INVARIANT;
        result.stop = LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE;
    }
    if (estimate.complete) result.value = estimate.value.release();
    if (estimate.compared) result.absolute_error = estimate.error.release();
    return result;
}
