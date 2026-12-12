#include "quadrature_internal.hpp"

namespace lmmc::numeric::quadrature {

Problem::Problem(Arithmetic &arithmetic, const lmmc_numeric_quadrature_request_t &input,
                 lmmc_numeric_quadrature_result_t &output, Estimate &estimate, int direction)
    : a(arithmetic), request(input), result(output),
      function(a, input.function, input.user, output.evaluations),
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
    a.round(next_value_.get(), value);
    if (direction_ < 0) a.negate(next_value_.get(), next_value_.get());
    if (error) a.round(next_error_.get(), error);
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
void Problem::midpoint(D *out, const D *left, const D *right, Arithmetic &work) {
    if (lmmc_decimal_sign(left) == lmmc_decimal_sign(right)) {
        work.subtract(out, right, left);
        work.fma(out, out, half(), left);
    } else {
        work.multiply(out, right, half());
        work.fma(out, left, half(), out);
    }
}
void Problem::half_width(D *out, const D *left, const D *right, Arithmetic &work) {
    if (lmmc_decimal_sign(left) == lmmc_decimal_sign(right)) {
        work.subtract(out, right, left);
        work.multiply(out, out, half());
    } else {
        work.multiply(out, left, half());
        work.negate(out, out);
        work.fma(out, right, half(), out);
    }
}

lmmc_numeric_context_t guarded_context(Arithmetic &a, std::int64_t multiplier,
                                       std::int64_t extra) {
    auto context = a.context();
    if (context.decimal.precision > (LMMC_DECIMAL_MAX_PRECISION - extra) / multiplier)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    context.decimal.precision = multiplier * context.decimal.precision + extra;
    a.execution.digits(static_cast<std::size_t>(context.decimal.precision));
    return context;
}

void fixed(Problem &p) {
    auto &a = p.a;
    Values v(a, 8);
    auto *sum = v[0], *sample = v[1], *x = v[2], *h = v[3];
    auto *index = v[4], *weight = v[5], *center = v[6], *half = v[7];
    const auto n = p.request.panels;
    const bool simpson = p.request.method == LMMC_NUMERIC_QUADRATURE_SIMPSON;
    p.half_width(half, p.lower, p.upper);
    p.midpoint(center, p.lower, p.upper);
    a.unsigned_integer(index, n);
    a.divide(h, p.two(), index);
    p.sample(sum, p.lower);
    p.sample(sample, p.upper);
    a.add(sum, sum, sample);
    for (std::size_t i = 1; i < n; ++i) {
        a.unsigned_integer(index, i);
        a.multiply(x, index, h);
        a.subtract(x, x, p.one());
        a.fma(x, half, x, center);
        p.sample(sample, x);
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
void input(const D *value, Arithmetic &a) {
    if (!value || lmmc_decimal_kind(value) != LMMC_DECIMAL_FINITE)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    a.finite(value);
}
int validate(const lmmc_numeric_quadrature_request_t *r, Arithmetic &a) {
    if (!r || !r->function || enum_value(r->method) > LMMC_NUMERIC_QUADRATURE_LAGUERRE)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    int direction = 1;
    if (r->method != LMMC_NUMERIC_QUADRATURE_HERMITE &&
        r->method != LMMC_NUMERIC_QUADRATURE_LAGUERRE) {
        input(r->lower, a);
        input(r->upper, a);
        direction = a.compare(r->upper, r->lower);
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
            (r->method != LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON && !r->maximum_levels))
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
        Problem p(a, *request, result, estimate, direction);
        if (!direction) p.publish(p.zero());
        else switch (request->method) {
        case LMMC_NUMERIC_QUADRATURE_TRAPEZOID:
        case LMMC_NUMERIC_QUADRATURE_SIMPSON: fixed(p); break;
        case LMMC_NUMERIC_QUADRATURE_LEGENDRE:
        case LMMC_NUMERIC_QUADRATURE_HERMITE:
        case LMMC_NUMERIC_QUADRATURE_LAGUERRE: gaussian(p); break;
        case LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON: adaptive(p); break;
        case LMMC_NUMERIC_QUADRATURE_ROMBERG: romberg(p); break;
        case LMMC_NUMERIC_QUADRATURE_TANH_SINH: tanh_sinh(p); break;
        }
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
