#pragma once

#include "decimal_linear.hpp"
#include <lmmc/numeric_optimize.h>

struct lmmc_numeric_optimize_solution {
    lmmc_decimal_allocator_t allocator;
    lmmc::numeric::Values state;
    lmmc::numeric::Decimal residual, gradient_norm, objective;
    bool has_residual = false, has_gradient = false, has_objective = false;

    lmmc_numeric_optimize_solution(lmmc::numeric::Arithmetic &a,
        const lmmc_numeric_optimize_request_t &request);
};

namespace lmmc::numeric::optimize {

struct Stopped { lmmc_numeric_optimize_stop_t reason; };

class Problem {
public:
    Problem(Arithmetic &a, const lmmc_numeric_optimize_request_t &request,
        lmmc_numeric_optimize_result_t &result);
    Arithmetic &a;
    const lmmc_numeric_optimize_request_t &request;
    lmmc_numeric_optimize_result_t &result;
    std::size_t size() const noexcept { return request.dimension; }
    void evaluate(lmmc_numeric_optimize_callback_t callback, const Values &state,
        Values &output, std::size_t &counter);
    void function(const Values &state, Values &output);
    void gradient(const Values &state, Values &output);
    void objective(const Values &state, Values &output);
    void jacobian(const Values &state, const Values &base, Values &matrix);
    void norm(D *out, const Values &values);
    void dot(D *out, const Values &left, const Values &right);
    bool converged(const D *norm, const D *initial);
    bool advance(Values &trial, const Values &state, const Values &direction, const D *scale);
    void limit() const;
private:
    std::vector<const D *, Allocator<const D *>> inputs_;
    std::vector<D *, Allocator<D *>> outputs_;
    Decimal poison_;
    Values scratch_;
    Values difference_state_, difference_value_;
    Decimal difference_scale_;
};

void roots(Problem &p, lmmc_numeric_optimize_solution_t &solution);
void minimize(Problem &p, lmmc_numeric_optimize_solution_t &solution);
void least_squares(Problem &p, lmmc_numeric_optimize_solution_t &solution);

} // namespace lmmc::numeric::optimize
