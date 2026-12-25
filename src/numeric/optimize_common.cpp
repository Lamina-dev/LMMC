#include "optimize_internal.hpp"

#include <lmmc/decimal_quantum.h>
#include <cstdio>

namespace lmmc::numeric::optimize {
namespace {
bool differences(const lmmc_numeric_optimize_request_t &r) {
    return r.method == LMMC_NUMERIC_OPTIMIZE_BROYDEN ||
        ((r.method == LMMC_NUMERIC_OPTIMIZE_NEWTON || r.method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT) && !r.jacobian);
}
}
Problem::Problem(Arithmetic &arithmetic, const lmmc_numeric_optimize_request_t &input,
    lmmc_numeric_optimize_result_t &output)
    : a(arithmetic), request(input), result(output),
      inputs_(input.dimension, nullptr, Allocator<const D *>(a.context().allocator)),
      outputs_(Allocator<D *>(a.context().allocator)), poison_(a.make()), scratch_(a, 5),
      difference_state_(a, differences(input) ? input.dimension : 0),
      difference_value_(a, differences(input) ? output.residual_count : 0) {
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_set_text_exact_q(poison_.get(), "NaN", 3, &flags);
    a.check(ok, flags);
    const bool supplied = (input.method == LMMC_NUMERIC_OPTIMIZE_NEWTON ||
        input.method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT) && input.jacobian;
    outputs_.reserve(supplied ? input.dimension * output.residual_count : output.residual_count);
    if (differences(input)) {
        difference_scale_ = a.make();
        char text[48];
        const auto precision = a.context().decimal.precision;
        std::snprintf(text, sizeof(text), "1e-%lld", static_cast<long long>(precision / 2 + precision % 2));
        a.text(difference_scale_.get(), text);
    }
}
void Problem::evaluate(lmmc_numeric_optimize_callback_t callback, const Values &state,
    Values &output, std::size_t &counter) {
    a.execution.step();
    for (std::size_t i = 0; i < size(); ++i) { a.finite(state[i]); inputs_[i] = state[i]; }
    outputs_.resize(output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
        a.execution.step();
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_copy_q(output[i], poison_.get(), &flags);
        a.check(ok, flags);
        outputs_[i] = output[i];
    }
    if (counter == std::numeric_limits<std::size_t>::max()) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    ++counter;
    const auto code = callback(inputs_.data(), size(), outputs_.data(), output.size(), request.user, &a.context());
    callback_checked(code);
    a.execution.step(0);
    for (std::size_t i = 0; i < output.size(); ++i) a.finite(output[i]);
}
void Problem::function(const Values &state, Values &output) {
    evaluate(request.function, state, output, result.function_evaluations);
}
void Problem::gradient(const Values &state, Values &output) {
    evaluate(request.gradient, state, output, result.gradient_evaluations);
}
void Problem::objective(const Values &state, Values &output) {
    evaluate(request.objective, state, output, result.objective_evaluations);
}
void Problem::jacobian(const Values &state, const Values &base, Values &matrix) {
    if (request.method != LMMC_NUMERIC_OPTIMIZE_BROYDEN && request.jacobian) {
        evaluate(request.jacobian, state, matrix, result.jacobian_evaluations);
        return;
    }
    difference_state_.copy(state, a);
    auto scale = scratch_[0], one = scratch_[1], increment = scratch_[2], numerator = scratch_[3];
    a.integer(one, 1);
    for (std::size_t j = 0; j < size(); ++j) {
        const auto lower = request.lower_bounds ? request.lower_bounds[j] : nullptr;
        const auto upper = request.upper_bounds ? request.upper_bounds[j] : nullptr;
        if (lower && upper && !a.compare(lower, upper)) {
            for (std::size_t i = 0; i < base.size(); ++i) a.integer(matrix[i * size() + j], 0);
            continue;
        }
        a.abs(scale, state[j]);
        if (a.compare(scale, one) < 0) a.copy(scale, one);
        a.multiply(scale, scale, difference_scale_.get());
        bool found = false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            a.execution.step();
            std::uint32_t flags = 0;
            int ok;
            if (attempt == 0) ok = lmmc_decimal_add_q(difference_state_[j], state[j], scale, &a.context().decimal, &flags);
            else if (attempt == 1) ok = lmmc_decimal_subtract_q(difference_state_[j], state[j], scale, &a.context().decimal, &flags);
            else if (attempt == 2) ok = lmmc_decimal_next_plus_q(difference_state_[j], state[j], &a.context().decimal, &flags);
            else ok = lmmc_decimal_next_minus_q(difference_state_[j], state[j], &a.context().decimal, &flags);
            result.status |= flags;
            // An overflowing probe advances to the representable alternatives.
            a.check(ok, flags & ~static_cast<std::uint32_t>(LMMC_DECIMAL_OVERFLOW));
            if (lmmc_decimal_kind(difference_state_[j]) != LMMC_DECIMAL_FINITE) continue;
            a.finite(difference_state_[j]);
            if (upper && a.compare(difference_state_[j], upper) > 0) {
                // Prefer a full backward probe over a tiny gap to the upper bound.
                if (!attempt && (!lower || a.compare(state[j], lower) > 0)) {
                    if (!lower) continue;
                    a.subtract(increment, state[j], lower);
                    a.subtract(numerator, upper, state[j]);
                    if (a.compare(increment, numerator) > 0) continue;
                }
                a.copy(difference_state_[j], upper);
            }
            if (lower && a.compare(difference_state_[j], lower) < 0) a.copy(difference_state_[j], lower);
            a.subtract(increment, difference_state_[j], state[j]);
            if (!Arithmetic::zero(increment)) { found = true; break; }
        }
        if (!found) throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
        function(difference_state_, difference_value_);
        for (std::size_t i = 0; i < base.size(); ++i) {
            a.subtract(numerator, difference_value_[i], base[i]);
            a.divide(matrix[i * size() + j], numerator, increment);
        }
        a.copy(difference_state_[j], state[j]);
    }
}
void Problem::norm(D *out, const Values &values) {
    scaled_norm(a, out, values, 0, values.size(), 1, scratch_[0], scratch_[2], scratch_[1]);
}
void Problem::dot(D *out, const Values &left, const Values &right) {
    a.integer(out, 0);
    for (std::size_t i = 0; i < left.size(); ++i) a.fma(out, left[i], right[i], out);
}
bool Problem::converged(const D *norm_value, const D *initial) {
    if (a.compare(norm_value, request.options.absolute_tolerance) <= 0) return true;
    a.multiply(scratch_[4], request.options.relative_tolerance, initial);
    return a.compare(norm_value, scratch_[4]) <= 0;
}
bool Problem::advance(Values &trial, const Values &state, const Values &direction, const D *scale) {
    bool changed = false;
    for (std::size_t i = 0; i < size(); ++i) {
        if (scale) a.fma(trial[i], scale, direction[i], state[i]);
        else a.add(trial[i], state[i], direction[i]);
        if (a.compare(trial[i], state[i])) changed = true;
    }
    return changed;
}
void Problem::limit() const {
    if (result.iterations == request.options.maximum_iterations)
        throw Stopped{LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT};
}
} // namespace lmmc::numeric::optimize
