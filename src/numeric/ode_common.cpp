#include "ode_internal.hpp"

#include <algorithm>
#include <string>

namespace lmmc::numeric::ode {
namespace {
std::size_t square(std::size_t value) {
    if (value && value > std::numeric_limits<std::size_t>::max() / value)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return value * value;
}
}

Problem::Problem(const lmmc_numeric_ode_request_t &input, const lmmc_numeric_context_t *context,
                 lmmc_numeric_ode_result_t &output)
    : arithmetic(context, output.status), request(input), result(output),
      inputs_(input.dimension, nullptr, Allocator<const D *>(context->allocator)),
      outputs_(Allocator<D *>(context->allocator)), poison_(arithmetic.make()) {
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_set_text_exact_q(poison_.get(), "NaN", 3, &flags);
    arithmetic.check(ok, flags);
    outputs_.reserve(input.jacobian ? square(input.dimension) : input.dimension);
}
void Problem::evaluate(lmmc_numeric_ode_callback_t callback, const D *time,
                       const Values &state, Values &output, std::size_t &counter) {
    auto &a = arithmetic;
    a.execution.step();
    a.finite(time);
    for (std::size_t i = 0; i < dimension(); ++i) {
        a.finite(state[i]);
        inputs_[i] = state[i];
    }
    outputs_.resize(output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
        outputs_[i] = output[i];
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_copy_q(output[i], poison_.get(), &flags);
        a.check(ok, flags);
    }
    if (counter == std::numeric_limits<std::size_t>::max()) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    ++counter;
    const auto code = callback(time, inputs_.data(), outputs_.data(), dimension(), request.user, &a.context());
    const auto value = enum_value(code);
    if (value > LMMC_NUMERIC_INTERNAL_INVARIANT)
        throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT};
    if (code != LMMC_NUMERIC_OK) throw Failure{code};
    a.execution.step(0);
    for (std::size_t i = 0; i < output.size(); ++i) a.finite(output[i]);
}
void Problem::rhs(const D *time, const Values &state, Values &output) {
    evaluate(request.rhs, time, state, output, result.rhs_evaluations);
}
void Problem::difference_step(D *out, const D *value) {
    auto &a = arithmetic;
    auto *scale = difference_scalars_[2].get();
    auto *unit = difference_scalars_[3].get();
    a.abs(scale, value);
    a.integer(unit, 1);
    if (a.compare(scale, unit) < 0) a.copy(scale, unit);
    if (!difference_epsilon_) {
        difference_epsilon_ = a.make();
        const auto exponent = -(a.context().decimal.precision / 2);
        const auto epsilon = std::string("1e") + std::to_string(exponent);
        a.text(difference_epsilon_.get(), epsilon.c_str());
    }
    a.multiply(out, difference_epsilon_.get(), scale);
    if (Arithmetic::zero(out)) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
}
void Problem::jacobian(const D *time, const Values &state, const Values &base_rhs, Values &output) {
    if (request.jacobian) {
        evaluate(request.jacobian, time, state, output, result.jacobian_evaluations);
        return;
    }
    auto &a = arithmetic;
    if (!difference_values_) difference_values_ = std::make_unique<Values>(a, dimension());
    if (!difference_rhs_) difference_rhs_ = std::make_unique<Values>(a, dimension());
    for (auto &value : difference_scalars_) if (!value) value = a.make();
    auto &perturbed = *difference_values_;
    auto &image = *difference_rhs_;
    perturbed.copy(state, a);
    auto *delta = difference_scalars_[0].get();
    auto *difference = difference_scalars_[2].get();
    auto *denominator = difference_scalars_[3].get();
    for (std::size_t column = 0; column < dimension(); ++column) {
        difference_step(delta, state[column]);
        a.add(perturbed[column], state[column], delta);
        a.subtract(denominator, perturbed[column], state[column]);
        if (Arithmetic::zero(denominator)) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
        rhs(time, perturbed, image);
        for (std::size_t row = 0; row < dimension(); ++row) {
            a.subtract(difference, image[row], base_rhs[row]);
            a.divide(output[row * dimension() + column], difference, denominator);
        }
        a.copy(perturbed[column], state[column]);
    }
    ++result.jacobian_evaluations;
}
void Problem::time_derivative(const D *time, const Values &state, const Values &base_rhs, Values &output) {
    if (request.time_derivative) {
        evaluate(request.time_derivative, time, state, output, result.time_derivative_evaluations);
        return;
    }
    auto &a = arithmetic;
    if (!difference_rhs_) difference_rhs_ = std::make_unique<Values>(a, dimension());
    for (auto &value : difference_scalars_) if (!value) value = a.make();
    auto *delta = difference_scalars_[0].get();
    auto *point = difference_scalars_[1].get();
    auto *difference = difference_scalars_[2].get();
    auto *denominator = difference_scalars_[3].get();
    difference_step(delta, time);
    a.add(point, time, delta);
    a.subtract(denominator, point, time);
    if (Arithmetic::zero(denominator)) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
    rhs(point, state, *difference_rhs_);
    for (std::size_t i = 0; i < dimension(); ++i) {
        a.subtract(difference, (*difference_rhs_)[i], base_rhs[i]);
        a.divide(output[i], difference, denominator);
    }
    ++result.time_derivative_evaluations;
}
bool Problem::norm(D *out, const Values &error, const Values &old_state, const Values &new_state) {
    auto &a = arithmetic;
    for (auto &value : norm_scalars_) if (!value) value = a.make();
    auto *sum = norm_scalars_[0].get(), *scale = norm_scalars_[1].get();
    auto *ratio = norm_scalars_[2].get(), *old_abs = norm_scalars_[3].get();
    auto *new_abs = norm_scalars_[4].get(), *count = norm_scalars_[5].get();
    a.integer(sum, 0);
    for (std::size_t i = 0; i < dimension(); ++i) {
        if (Arithmetic::zero(error[i])) continue;
        a.abs(old_abs, old_state[i]);
        a.abs(new_abs, new_state[i]);
        const auto *magnitude = a.compare(old_abs, new_abs) < 0 ? new_abs : old_abs;
        a.fma(scale, request.options.relative_tolerance, magnitude, request.options.absolute_tolerance);
        if (Arithmetic::zero(scale)) return false;
        a.divide(ratio, error[i], scale);
        a.fma(sum, ratio, ratio, sum);
    }
    if (dimension() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    a.integer(count, static_cast<std::int64_t>(dimension()));
    a.divide(sum, sum, count);
    a.sqrt(out, sum);
    return true;
}
} // namespace lmmc::numeric::ode
