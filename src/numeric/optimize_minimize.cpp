#include "optimize_internal.hpp"

namespace lmmc::numeric::optimize {
void minimize(Problem &p, lmmc_numeric_optimize_solution_t &solution) {
    auto &a = p.a;
    const auto n = p.size();
    const auto memory = p.request.method == LMMC_NUMERIC_OPTIMIZE_LBFGS ? p.request.options.lbfgs_memory : 0;
    Values gradient(a, n), old_gradient(a, memory ? n : 0), direction(a, n), trial(a, n),
        objective(a, 1), s(a, memory * n), y(a, memory * n), rho(a, memory), alpha(a, memory),
        displacement(a, memory ? n : 0), change(a, memory ? n : 0);
    auto initial = a.make(), norm = a.make(), next_objective = a.make(), step = a.make(),
        half = a.make(), armijo = a.make(), slope = a.make(), bound = a.make();
    auto dot = memory ? a.make() : Decimal{}, beta = memory ? a.make() : Decimal{},
        gamma = memory ? a.make() : Decimal{}, sy = memory ? a.make() : Decimal{},
        yy = memory ? a.make() : Decimal{}, temporary = memory ? a.make() : Decimal{};
    a.text(half.get(), "0.5");
    a.text(armijo.get(), "0.0001");
    p.gradient(solution.state, gradient);
    p.norm(solution.residual.get(), gradient);
    solution.has_residual = true;
    a.copy(solution.gradient_norm.get(), solution.residual.get());
    solution.has_gradient = true;
    p.objective(solution.state, objective);
    a.copy(solution.objective.get(), objective[0]);
    solution.has_objective = true;
    a.copy(initial.get(), solution.residual.get());
    if (p.converged(solution.residual.get(), initial.get())) return;
    std::size_t count = 0, oldest = 0;
    for (;;) {
        direction.copy(gradient, a);
        for (std::size_t k = count; k-- > 0;) {
            const auto index = (oldest + k) % memory;
            a.integer(dot.get(), 0);
            for (std::size_t i = 0; i < n; ++i) a.fma(dot.get(), s[index * n + i], direction[i], dot.get());
            a.multiply(alpha[index], rho[index], dot.get());
            a.negate(temporary.get(), alpha[index]);
            for (std::size_t i = 0; i < n; ++i) a.fma(direction[i], temporary.get(), y[index * n + i], direction[i]);
        }
        if (count) {
            const auto newest = (oldest + count - 1) % memory;
            a.integer(sy.get(), 0);
            a.integer(yy.get(), 0);
            for (std::size_t i = 0; i < n; ++i) {
                a.fma(sy.get(), s[newest * n + i], y[newest * n + i], sy.get());
                a.fma(yy.get(), y[newest * n + i], y[newest * n + i], yy.get());
            }
            if (!Arithmetic::zero(yy.get())) {
                a.divide(gamma.get(), sy.get(), yy.get());
                for (std::size_t i = 0; i < n; ++i) a.multiply(direction[i], direction[i], gamma.get());
            }
        }
        for (std::size_t k = 0; k < count; ++k) {
            const auto index = (oldest + k) % memory;
            a.integer(dot.get(), 0);
            for (std::size_t i = 0; i < n; ++i) a.fma(dot.get(), y[index * n + i], direction[i], dot.get());
            a.multiply(beta.get(), rho[index], dot.get());
            a.subtract(beta.get(), alpha[index], beta.get());
            for (std::size_t i = 0; i < n; ++i) a.fma(direction[i], beta.get(), s[index * n + i], direction[i]);
        }
        for (std::size_t i = 0; i < n; ++i) a.negate(direction[i], direction[i]);
        p.dot(slope.get(), gradient, direction);
        if (!lmmc_decimal_sign(slope.get()) || Arithmetic::zero(slope.get())) {
            count = oldest = 0;
            for (std::size_t i = 0; i < n; ++i) a.negate(direction[i], gradient[i]);
            p.dot(slope.get(), gradient, direction);
            if (!lmmc_decimal_sign(slope.get()) || Arithmetic::zero(slope.get()))
                throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
        }
        a.integer(step.get(), 1);
        bool accepted = false;
        for (std::size_t attempt = 0; attempt < p.request.options.maximum_trials; ++attempt) {
            a.execution.step();
            if (!p.advance(trial, solution.state, direction, step.get()))
                throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
            p.objective(trial, objective);
            a.multiply(bound.get(), armijo.get(), step.get());
            a.fma(bound.get(), bound.get(), slope.get(), solution.objective.get());
            if (a.compare(objective[0], bound.get()) <= 0) { accepted = true; break; }
            if (attempt + 1 < p.request.options.maximum_trials)
                a.multiply(step.get(), step.get(), half.get());
        }
        if (!accepted) throw Stopped{LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED};
        a.copy(next_objective.get(), objective[0]);
        if (memory) {
            for (std::size_t i = 0; i < n; ++i) a.subtract(displacement[i], trial[i], solution.state[i]);
            old_gradient.swap(gradient);
        }
        solution.state.swap(trial);
        solution.objective.swap(next_objective);
        solution.has_residual = solution.has_gradient = false;
        ++p.result.iterations;
        p.gradient(solution.state, gradient);
        p.norm(norm.get(), gradient);
        solution.residual.swap(norm);
        solution.has_residual = true;
        a.copy(solution.gradient_norm.get(), solution.residual.get());
        solution.has_gradient = true;
        // Final diagnostics take precedence over constructing the next history update.
        if (p.converged(solution.residual.get(), initial.get())) return;
        p.limit();
        if (memory) {
            for (std::size_t i = 0; i < n; ++i) a.subtract(change[i], gradient[i], old_gradient[i]);
            p.dot(sy.get(), displacement, change);
            if (!Arithmetic::zero(sy.get()) && !lmmc_decimal_sign(sy.get())) {
                const auto index = (oldest + count) % memory;
                a.integer(temporary.get(), 1);
                a.divide(rho[index], temporary.get(), sy.get());
                for (std::size_t i = 0; i < n; ++i) {
                    a.copy(s[index * n + i], displacement[i]);
                    a.copy(y[index * n + i], change[i]);
                }
                if (count < memory) ++count;
                else oldest = (oldest + 1) % memory;
            }
        }
    }
}
} // namespace lmmc::numeric::optimize
