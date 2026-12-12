#include "optimize_internal.hpp"

namespace lmmc::numeric::optimize {
void roots(Problem &p, lmmc_numeric_optimize_solution_t &solution) {
    auto &a = p.a;
    const auto n = p.size();
    const bool broyden = p.request.method == LMMC_NUMERIC_OPTIMIZE_BROYDEN;
    Values value(a, n), old_value(a, broyden ? n : 0), matrix(a, n * n),
        direction(a, n), rhs(a, n), trial(a, n);
    LinearSystem linear(a, n);
    auto initial = a.make(), norm = a.make();
    auto denominator = broyden ? a.make() : Decimal{}, scale = broyden ? a.make() : Decimal{},
        sum = broyden ? a.make() : Decimal{}, correction = broyden ? a.make() : Decimal{},
        entry = broyden ? a.make() : Decimal{};
    p.function(solution.state, value);
    p.norm(solution.residual.get(), value);
    solution.has_residual = true;
    a.copy(initial.get(), solution.residual.get());
    for (;;) {
        if (p.converged(solution.residual.get(), initial.get())) return;
        p.limit();
        if (!broyden || !p.result.iterations) p.jacobian(solution.state, value, matrix);
        else {
            // Normalize the actual accepted displacement before its outer product.
            p.norm(scale.get(), direction);
            if (Arithmetic::zero(scale.get())) throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
            for (std::size_t i = 0; i < n; ++i) a.divide(direction[i], direction[i], scale.get());
            p.dot(denominator.get(), direction, direction);
            for (std::size_t i = 0; i < n; ++i) {
                a.integer(sum.get(), 0);
                for (std::size_t j = 0; j < n; ++j) a.fma(sum.get(), matrix[i * n + j], direction[j], sum.get());
                a.subtract(correction.get(), value[i], old_value[i]);
                a.divide(correction.get(), correction.get(), scale.get());
                a.subtract(correction.get(), correction.get(), sum.get());
                a.divide(correction.get(), correction.get(), denominator.get());
                for (std::size_t j = 0; j < n; ++j) {
                    a.fma(entry.get(), correction.get(), direction[j], matrix[i * n + j]);
                    a.copy(matrix[i * n + j], entry.get());
                }
            }
        }
        if (!linear.factor(matrix)) throw Stopped{LMMC_NUMERIC_OPTIMIZE_SINGULAR_JACOBIAN};
        for (std::size_t i = 0; i < n; ++i) a.negate(rhs[i], value[i]);
        linear.solve(rhs, direction);
        if (!p.advance(trial, solution.state, direction, nullptr))
            throw Stopped{LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
        if (broyden) {
            for (std::size_t i = 0; i < n; ++i) a.subtract(direction[i], trial[i], solution.state[i]);
            old_value.swap(value);
        }
        solution.state.swap(trial);
        solution.has_residual = false;
        ++p.result.iterations;
        p.function(solution.state, value);
        p.norm(norm.get(), value);
        solution.residual.swap(norm);
        solution.has_residual = true;
    }
}
} // namespace lmmc::numeric::optimize
