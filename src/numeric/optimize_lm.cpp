#include "optimize_internal.hpp"

namespace lmmc::numeric::optimize {
void least_squares(Problem &p, lmmc_numeric_optimize_solution_t &solution) {
    auto &a = p.a;
    const auto n = p.size();
    Values value(a, n), next_value(a, n), jacobian(a, n * n), gram(a, n * n),
        augmented(a, n * n), gradient(a, n), rhs(a, n), direction(a, n), trial(a, n);
    LinearSystem linear(a, n);
    auto initial = a.make(), initial_gradient = a.make(), norm = a.make(),
        gradient_norm = a.make(), damping = a.make(), next_damping = a.make(), ten = a.make();
    a.copy(damping.get(), p.request.options.initial_damping);
    a.integer(ten.get(), 10);
    p.function(solution.state, value);
    p.norm(solution.residual.get(), value);
    solution.has_residual = true;
    a.copy(initial.get(), solution.residual.get());
    for (;;) {
        p.jacobian(solution.state, value, jacobian);
        for (std::size_t i = 0; i < n; ++i) {
            a.integer(gradient[i], 0);
            for (std::size_t k = 0; k < n; ++k) a.fma(gradient[i], jacobian[k * n + i], value[k], gradient[i]);
        }
        p.norm(gradient_norm.get(), gradient);
        solution.gradient_norm.swap(gradient_norm);
        solution.has_gradient = true;
        if (!p.result.iterations) a.copy(initial_gradient.get(), solution.gradient_norm.get());
        if (p.converged(solution.residual.get(), initial.get()) ||
            p.converged(solution.gradient_norm.get(), initial_gradient.get())) return;
        p.limit();
        if (p.result.iterations) {
            a.divide(next_damping.get(), damping.get(), ten.get());
            if (Arithmetic::zero(next_damping.get()) || a.compare(next_damping.get(), damping.get()) == 0)
                throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
            damping.swap(next_damping);
        }
        for (std::size_t i = 0; i < n; ++i) {
            a.negate(rhs[i], gradient[i]);
            for (std::size_t j = 0; j <= i; ++j) {
                a.integer(gram[i * n + j], 0);
                for (std::size_t k = 0; k < n; ++k)
                    a.fma(gram[i * n + j], jacobian[k * n + i], jacobian[k * n + j], gram[i * n + j]);
                if (j != i) a.copy(gram[j * n + i], gram[i * n + j]);
            }
        }
        bool accepted = false;
        for (std::size_t attempt = 0; attempt < p.request.options.maximum_trials; ++attempt) {
            a.execution.step();
            augmented.copy(gram, a);
            for (std::size_t i = 0; i < n; ++i) a.add(augmented[i * n + i], augmented[i * n + i], damping.get());
            if (linear.factor(augmented)) {
                linear.solve(rhs, direction);
                if (!p.advance(trial, solution.state, direction, nullptr))
                    throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
                p.function(trial, next_value);
                p.norm(norm.get(), next_value);
                if (a.compare(norm.get(), solution.residual.get()) < 0) { accepted = true; break; }
            }
            if (attempt + 1 < p.request.options.maximum_trials) {
                a.multiply(next_damping.get(), damping.get(), ten.get());
                if (a.compare(next_damping.get(), damping.get()) == 0)
                    throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
                damping.swap(next_damping);
            }
        }
        if (!accepted) throw Stopped{LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED};
        solution.state.swap(trial);
        value.swap(next_value);
        solution.residual.swap(norm);
        solution.has_gradient = false;
        ++p.result.iterations;
    }
}
} // namespace lmmc::numeric::optimize
