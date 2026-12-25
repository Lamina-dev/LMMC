#include "optimize_internal.hpp"

#include <cstddef>
#include <limits>

using namespace lmmc::numeric;
using namespace lmmc::numeric::optimize;

lmmc_numeric_optimize_solution::lmmc_numeric_optimize_solution(Arithmetic &a,
    const lmmc_numeric_optimize_request_t &request)
    : allocator(a.context().allocator), state(a, request.dimension),
      residual(a.make()), gradient_norm(a.make()), objective(a.make()) {
    for (std::size_t i = 0; i < request.dimension; ++i) a.copy(state[i], request.initial_state[i]);
}

namespace {
void invalid(bool condition) { if (condition) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT}; }
std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return a * b;
}
void extent(std::size_t count, std::size_t element_size) {
    if (count > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / element_size)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
}
void positive(const D *value, Arithmetic &a, bool zero_allowed) {
    a.finite(value);
    invalid((lmmc_decimal_sign(value) && !Arithmetic::zero(value)) ||
        (!zero_allowed && Arithmetic::zero(value)));
}
std::size_t validate(const lmmc_numeric_optimize_request_t *request, Arithmetic &a) {
    invalid(!request);
    const auto &r = *request;
    const auto &o = r.options;
    const auto method = enum_value(r.method);
    invalid(method > LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT ||
        !r.dimension || !r.initial_state || !o.maximum_iterations);
    const bool minimizer = r.method == LMMC_NUMERIC_OPTIMIZE_LBFGS ||
        r.method == LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT;
    const bool lm = r.method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT;
    invalid(!lm && (r.lower_bounds || r.upper_bounds || r.residual_count || r.residual_size));
    invalid(r.residual_count && r.residual_size);
    invalid(minimizer ? (!r.objective || !r.gradient) : !r.function);
    invalid((minimizer || r.method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT) && !o.maximum_trials);
    invalid(r.method == LMMC_NUMERIC_OPTIMIZE_LBFGS && !o.lbfgs_memory);
    // Validate each borrowed or owned array against its representable extent.
    extent(r.dimension, sizeof(const D *));
    extent(r.dimension, sizeof(Decimal));
    if (!minimizer && !lm) extent(product(r.dimension, r.dimension), sizeof(Decimal));
    if (r.method == LMMC_NUMERIC_OPTIMIZE_LBFGS) {
        extent(product(o.lbfgs_memory, r.dimension), sizeof(Decimal));
        extent(o.lbfgs_memory, sizeof(Decimal));
    }
    positive(o.absolute_tolerance, a, true);
    positive(o.relative_tolerance, a, true);
    auto one = a.make();
    a.integer(one.get(), 1);
    invalid(a.compare(o.relative_tolerance, one.get()) >= 0);
    if (lm) positive(o.initial_damping, a, false);
    for (std::size_t i = 0; i < r.dimension; ++i) {
        a.finite(r.initial_state[i]);
        if (r.lower_bounds) {
            a.finite(r.lower_bounds[i]);
            invalid(a.compare(r.initial_state[i], r.lower_bounds[i]) < 0);
        }
        if (r.upper_bounds) {
            a.finite(r.upper_bounds[i]);
            invalid(a.compare(r.initial_state[i], r.upper_bounds[i]) > 0);
        }
    }
    if (!lm) return r.dimension;
    auto m = r.residual_count ? r.residual_count : r.dimension;
    if (r.residual_size) {
        m = 0;
        const auto code = r.residual_size(r.initial_state, r.dimension, &m, r.user, &a.context());
        callback_checked(code);
        invalid(!m);
    }
    extent(product(m, r.dimension), sizeof(lmmc_numeric_real_view_t));
    return m;
}
lmmc_numeric_optimize_solution_t *create_solution(Arithmetic &a,
    const lmmc_numeric_optimize_request_t &request) {
    std::uint32_t flags = 0;
    void *memory = lmmc_decimal_buffer_allocate(1, sizeof(lmmc_numeric_optimize_solution_t), 0,
        &a.context().allocator, &flags);
    a.check(memory != nullptr, flags);
    try { return new (memory) lmmc_numeric_optimize_solution_t(a, request); }
    catch (...) { lmmc_decimal_buffer_free(memory, &a.context().allocator); throw; }
}
}

extern "C" {
lmmc_numeric_optimize_result_t lmmc_numeric_optimize_q(
    const lmmc_numeric_optimize_request_t *request, const lmmc_numeric_context_t *context) {
    lmmc_numeric_optimize_result_t result{};
    try {
        Arithmetic a(context, result.status);
        result.residual_count = validate(request, a);
        result.solution = create_solution(a, *request);
        result.dimension = request->dimension;
        Problem problem(a, *request, result);
        switch (request->method) {
        case LMMC_NUMERIC_OPTIMIZE_NEWTON:
        case LMMC_NUMERIC_OPTIMIZE_BROYDEN: roots(problem, *result.solution); break;
        case LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT: least_squares(problem, *result.solution); break;
        case LMMC_NUMERIC_OPTIMIZE_LBFGS:
        case LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT: minimize(problem, *result.solution); break;
        }
    } catch (const Stopped &stopped) {
        result.code = LMMC_NUMERIC_NONCONVERGENCE;
        result.stop = stopped.reason;
    } catch (const Failure &failure) {
        result.code = failure.code;
        result.status |= failure.status;
        result.stop = LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE;
    } catch (const std::bad_alloc &) {
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status |= LMMC_DECIMAL_MALLOC_ERROR;
        result.stop = LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE;
    } catch (const std::length_error &) {
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        result.stop = LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE;
    } catch (...) {
        result.code = LMMC_NUMERIC_INTERNAL_INVARIANT;
        result.stop = LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE;
    }
    return result;
}
void lmmc_numeric_optimize_solution_delete(lmmc_numeric_optimize_solution_t *solution) {
    if (!solution) return;
    const auto allocator = solution->allocator;
    solution->~lmmc_numeric_optimize_solution();
    lmmc_decimal_buffer_free(solution, &allocator);
}
const D *lmmc_numeric_optimize_value(const lmmc_numeric_optimize_solution_t *solution, std::size_t component) {
    return solution && component < solution->state.size() ? solution->state[component] : nullptr;
}
const D *lmmc_numeric_optimize_residual(const lmmc_numeric_optimize_solution_t *solution) {
    return solution && solution->has_residual ? solution->residual.get() : nullptr;
}
const D *lmmc_numeric_optimize_gradient_norm(const lmmc_numeric_optimize_solution_t *solution) {
    return solution && solution->has_gradient ? solution->gradient_norm.get() : nullptr;
}
const D *lmmc_numeric_optimize_objective(const lmmc_numeric_optimize_solution_t *solution) {
    return solution && solution->has_objective ? solution->objective.get() : nullptr;
}
}
