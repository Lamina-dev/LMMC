#include "ode_internal.hpp"

#include <algorithm>

using namespace lmmc::numeric;
using namespace lmmc::numeric::ode;

struct lmmc_numeric_ode_solution {
    lmmc_decimal_allocator_t allocator;
    Decimal time;
    Values state;
    std::vector<Decimal, Allocator<Decimal>> times;
    std::vector<Values, Allocator<Values>> samples;

    lmmc_numeric_ode_solution(Arithmetic &a, const lmmc_numeric_ode_request_t &request)
        : allocator(a.context().allocator), time(a.make()), state(a, request.dimension),
          times(Allocator<Decimal>(allocator)), samples(Allocator<Values>(allocator)) {
        times.reserve(request.time_count);
        samples.reserve(request.time_count);
        a.copy(time.get(), request.initial_time);
        for (std::size_t i = 0; i < request.dimension; ++i) a.copy(state[i], request.initial_state[i]);
    }
    void sample(Arithmetic &a) {
        auto point = a.make();
        Values values(a, state.size());
        a.copy(point.get(), time.get());
        values.copy(state, a);
        times.push_back(std::move(point));
        samples.push_back(std::move(values));
    }
};

namespace {
bool adaptive(lmmc_numeric_ode_method_t method) {
    return method == LMMC_NUMERIC_ODE_CASH_KARP || method == LMMC_NUMERIC_ODE_SDIRK4 ||
        method == LMMC_NUMERIC_ODE_GRK4T;
}
bool implicit(lmmc_numeric_ode_method_t method) { return method >= LMMC_NUMERIC_ODE_IMPLICIT_EULER; }
void invalid(bool condition) { if (condition) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT}; }
void positive(const D *value, Arithmetic &a, bool zero_allowed = false) {
    a.finite(value);
    invalid((lmmc_decimal_sign(value) && !Arithmetic::zero(value)) || (!zero_allowed && Arithmetic::zero(value)));
}
int validate(const lmmc_numeric_ode_request_t *request, Arithmetic &a) {
    invalid(!request);
    const auto &r = *request;
    const auto method = enum_value(r.method);
    invalid(method > LMMC_NUMERIC_ODE_GRK4T ||
        !r.dimension || !r.initial_state || !r.rhs || (r.time_count && !r.times));
    const auto &o = r.options;
    invalid(!o.maximum_steps || (implicit(r.method) && !o.maximum_newton_iterations));
    positive(o.initial_step, a);
    positive(o.minimum_step, a, true);
    positive(o.absolute_tolerance, a, true);
    positive(o.relative_tolerance, a, true);
    invalid(adaptive(r.method) && Arithmetic::zero(o.absolute_tolerance) && Arithmetic::zero(o.relative_tolerance));
    if (o.maximum_step) {
        positive(o.maximum_step, a);
        invalid(a.compare(o.minimum_step, o.maximum_step) > 0);
    }
    if (o.safety) {
        positive(o.safety, a);
        auto one = a.make();
        a.integer(one.get(), 1);
        invalid(a.compare(o.safety, one.get()) > 0);
    }
    a.finite(r.initial_time);
    for (std::size_t i = 0; i < r.dimension; ++i) a.finite(r.initial_state[i]);
    int direction = 0;
    auto previous = r.initial_time;
    for (std::size_t i = 0; i < r.time_count; ++i) {
        a.finite(r.times[i]);
        const auto order = a.compare(r.times[i], previous);
        if (order) {
            invalid(direction && direction != order);
            direction = order;
        }
        previous = r.times[i];
    }
    return direction;
}
lmmc_numeric_ode_solution_t *create_solution(Arithmetic &a, const lmmc_numeric_ode_request_t &request) {
    std::uint32_t flags = 0;
    void *memory = lmmc_decimal_buffer_allocate(1, sizeof(lmmc_numeric_ode_solution_t), 0,
        &a.context().allocator, &flags);
    a.check(memory != nullptr, flags);
    try { return new (memory) lmmc_numeric_ode_solution_t(a, request); }
    catch (...) { lmmc_decimal_buffer_free(memory, &a.context().allocator); throw; }
}
void bound_step(D *step, const lmmc_numeric_ode_options_t &options, Arithmetic &a) {
    if (a.compare(step, options.minimum_step) < 0) a.copy(step, options.minimum_step);
    if (options.maximum_step && a.compare(step, options.maximum_step) > 0) a.copy(step, options.maximum_step);
}
void integrate(Problem &problem, lmmc_numeric_ode_solution_t &solution, int direction) {
    auto &a = problem.arithmetic;
    const auto &request = problem.request;
    auto &result = problem.result;
    if (!direction) {
        for (std::size_t i = 0; i < request.time_count; ++i) {
            a.execution.step();
            solution.sample(a);
            ++result.samples;
        }
        return;
    }
    const bool controlled = adaptive(request.method);
    auto stepper = implicit(request.method) ? implicit_stepper(problem) : explicit_stepper(problem);
    Values next(a, request.dimension), error(a, controlled ? request.dimension : 0);
    auto magnitude = a.make(), step = a.make(), end = a.make(), remainder = a.make();
    auto absolute_step = a.make(), following = a.make();
    a.copy(magnitude.get(), request.options.initial_step);
    bound_step(magnitude.get(), request.options, a);
    std::array<Decimal, 6> control;
    if (controlled) {
        for (auto &value : control) value = a.make();
        a.text(control[2].get(), "0.2");
        a.integer(control[3].get(), 5);
        a.text(control[4].get(), request.method == LMMC_NUMERIC_ODE_CASH_KARP ? "-0.2" : "-0.25");
        if (request.options.safety) a.copy(control[5].get(), request.options.safety);
        else a.text(control[5].get(), "0.9");
    }
    auto one = a.make();
    a.integer(one.get(), 1);
    std::size_t attempts = 0;
    for (std::size_t sample = 0; sample < request.time_count; ++sample) {
        const auto *target = request.times[sample];
        while (a.compare(solution.time.get(), target) != 0) {
            a.execution.step();
            if (attempts >= request.options.maximum_steps) throw Stopped{LMMC_NUMERIC_ODE_STEP_LIMIT};
            a.subtract(remainder.get(), target, solution.time.get());
            a.abs(absolute_step.get(), remainder.get());
            if (Arithmetic::zero(absolute_step.get())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            if (a.compare(magnitude.get(), absolute_step.get()) >= 0) {
                a.copy(step.get(), remainder.get());
                a.copy(end.get(), target);
            } else {
                if (direction < 0) a.negate(step.get(), magnitude.get());
                else a.copy(step.get(), magnitude.get());
                a.add(end.get(), solution.time.get(), step.get());
                if (direction * a.compare(end.get(), target) >= 0) {
                    a.copy(step.get(), remainder.get());
                    a.copy(end.get(), target);
                }
            }
            if (direction * a.compare(end.get(), solution.time.get()) <= 0)
                throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            a.abs(absolute_step.get(), step.get());
            ++attempts;
            const bool converged = stepper->advance(solution.time.get(), solution.state,
                step.get(), end.get(), next, error);
            bool norm_finite = false;
            bool accepted = converged;
            if (controlled && converged) {
                norm_finite = problem.norm(control[0].get(), error, solution.state, next);
                accepted = norm_finite && a.compare(control[0].get(), one.get()) <= 0;
            }
            if (accepted) {
                for (std::size_t i = 0; i < next.size(); ++i) a.finite(next[i]);
                solution.state.swap(next);
                solution.time.swap(end);
                ++result.accepted_steps;
                if (a.compare(solution.time.get(), request.times[request.time_count - 1]) == 0) break;
            } else {
                ++result.rejected_steps;
                if (!controlled) throw Stopped{LMMC_NUMERIC_ODE_NEWTON_LIMIT};
            }
            if (!controlled) continue;
            auto *factor = control[1].get();
            if (!converged) a.text(factor, "0.5");
            else if (!norm_finite) a.copy(factor, control[2].get());
            else if (Arithmetic::zero(control[0].get())) a.copy(factor, control[3].get());
            else {
                a.power(factor, control[0].get(), control[4].get());
                a.multiply(factor, factor, control[5].get());
                if (a.compare(factor, control[2].get()) < 0) a.copy(factor, control[2].get());
                if (a.compare(factor, control[3].get()) > 0) a.copy(factor, control[3].get());
            }
            a.multiply(following.get(), absolute_step.get(), factor);
            bound_step(following.get(), request.options, a);
            if (!accepted && a.compare(following.get(), absolute_step.get()) >= 0) {
                if (a.compare(absolute_step.get(), request.options.minimum_step) <= 0)
                    throw Stopped{LMMC_NUMERIC_ODE_STEP_SIZE_LIMIT};
                a.text(factor, "0.5");
                a.multiply(following.get(), absolute_step.get(), factor);
                bound_step(following.get(), request.options, a);
                if (a.compare(following.get(), absolute_step.get()) >= 0)
                    throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            }
            if (Arithmetic::zero(following.get())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            magnitude.swap(following);
        }
        solution.sample(a);
        ++result.samples;
    }
}
}

extern "C" {
lmmc_numeric_ode_result_t lmmc_numeric_ode_solve_q(
    const lmmc_numeric_ode_request_t *request, const lmmc_numeric_context_t *context) {
    lmmc_numeric_ode_result_t result{};
    try {
        Arithmetic arithmetic(context, result.status);
        const int direction = validate(request, arithmetic);
        result.solution = create_solution(arithmetic, *request);
        result.dimension = request->dimension;
        Problem problem(*request, context, result);
        integrate(problem, *result.solution, direction);
    } catch (const Stopped &stopped) {
        result.code = LMMC_NUMERIC_NONCONVERGENCE;
        result.stop = stopped.reason;
    } catch (const Failure &failure) {
        result.code = failure.code;
        result.status |= failure.status;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (const std::bad_alloc &) {
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status |= LMMC_DECIMAL_MALLOC_ERROR;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (const std::length_error &) {
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (...) {
        result.code = LMMC_NUMERIC_INTERNAL_INVARIANT;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    }
    return result;
}
void lmmc_numeric_ode_solution_delete(lmmc_numeric_ode_solution_t *solution) {
    if (!solution) return;
    const auto allocator = solution->allocator;
    solution->~lmmc_numeric_ode_solution();
    lmmc_decimal_buffer_free(solution, &allocator);
}
const D *lmmc_numeric_ode_sample_time(const lmmc_numeric_ode_solution_t *solution, std::size_t sample) {
    return solution && sample < solution->times.size() ? solution->times[sample].get() : nullptr;
}
const D *lmmc_numeric_ode_sample_value(const lmmc_numeric_ode_solution_t *solution, std::size_t sample,
                                     std::size_t component) {
    return solution && sample < solution->samples.size() && component < solution->state.size() ?
        solution->samples[sample][component] : nullptr;
}
const D *lmmc_numeric_ode_last_time(const lmmc_numeric_ode_solution_t *solution) {
    return solution ? solution->time.get() : nullptr;
}
const D *lmmc_numeric_ode_last_value(const lmmc_numeric_ode_solution_t *solution, std::size_t component) {
    return solution && component < solution->state.size() ? solution->state[component] : nullptr;
}
}
