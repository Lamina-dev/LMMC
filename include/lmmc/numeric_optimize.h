#ifndef LMMC_NUMERIC_OPTIMIZE_H
#define LMMC_NUMERIC_OPTIMIZE_H

#include <lmmc/numeric.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_optimize_method {
    LMMC_NUMERIC_OPTIMIZE_NEWTON,
    LMMC_NUMERIC_OPTIMIZE_BROYDEN,
    LMMC_NUMERIC_OPTIMIZE_LBFGS,
    LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT,
    LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT
} lmmc_numeric_optimize_method_t;

/* State and outputs are borrowed during the call. Write every output with
 * quiet Decimal operations under context. Function/gradient outputs have
 * dimension entries, Jacobians have dimension*dimension row-major entries,
 * and objectives have one entry. Callback failures stop execution immediately. */
typedef lmmc_numeric_code_t (*lmmc_numeric_optimize_callback_t)(
    const lmmc_decimal_t *const *state, size_t dimension,
    lmmc_decimal_t *const *output, size_t output_count, void *user,
    const lmmc_numeric_context_t *context);

typedef struct lmmc_numeric_optimize_options {
    const lmmc_decimal_t *absolute_tolerance;
    const lmmc_decimal_t *relative_tolerance;
    size_t maximum_iterations;
    size_t maximum_trials;
    size_t lbfgs_memory;
    const lmmc_decimal_t *initial_damping;
} lmmc_numeric_optimize_options_t;

/* Inputs are finite real values; dimension and maximum_iterations are positive.
 * Tolerances satisfy absolute >= 0 and 0 <= relative < 1. A zero pair requests
 * an exact zero stopping norm. The stopping test is norm <= absolute OR
 * norm <= relative*initial_norm. Initial convergence counts zero updates;
 * the last permitted update is checked before reporting an iteration limit.
 *
 * Newton/Broyden use function, with an optional Newton Jacobian. Broyden starts
 * from a finite-difference Jacobian. LM uses function as a dimension-entry
 * residual and accepts an optional Jacobian. LBFGS/gradient descent require
 * objective and gradient. maximum_trials bounds Armijo or LM damping trials
 * and is positive for these three methods; lbfgs_memory is positive for LBFGS;
 * initial_damping is finite and positive for LM. Other method controls and
 * callbacks are unused. All validation precedes user callbacks.
 *
 * Arithmetic and callbacks use the explicit context precision. Stored initial
 * payloads are copied exactly. Finite differences scale 10^(-ceil(p/2)) by
 * max(abs(x[j]),1), use a representable perturbation and its actual increment.
 * Armijo uses coefficient 1/10000 and successive halving. LM scales damping
 * by ten on rejection and one tenth on acceptance. Numerical convergence
 * records a residual/gradient stopping test; LM also accepts stationarity. */
typedef struct lmmc_numeric_optimize_request {
    lmmc_numeric_optimize_method_t method;
    size_t dimension;
    const lmmc_decimal_t *const *initial_state;
    lmmc_numeric_optimize_options_t options;
    lmmc_numeric_optimize_callback_t function;
    lmmc_numeric_optimize_callback_t jacobian;
    lmmc_numeric_optimize_callback_t objective;
    lmmc_numeric_optimize_callback_t gradient;
    void *user;
} lmmc_numeric_optimize_request_t;

typedef enum lmmc_numeric_optimize_stop {
    LMMC_NUMERIC_OPTIMIZE_CONVERGED,
    LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT,
    LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED,
    LMMC_NUMERIC_OPTIMIZE_SINGULAR_JACOBIAN,
    LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT,
    LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE
} lmmc_numeric_optimize_stop_t;

typedef struct lmmc_numeric_optimize_solution lmmc_numeric_optimize_solution_t;

/* Every non-NULL solution transfers ownership, including on execution failure
 * after initialization. It retains the last accepted state. Scientific stopping
 * uses NONCONVERGENCE; execution errors retain their original code. Residual is
 * ||F|| for root/LM tasks and ||gradient|| for minimization. LM gradient_norm is
 * ||J^T F||. Diagnostics refer to the retained state; unavailable diagnostics
 * have NULL views. Status accumulates the solver's Decimal conditions. */
typedef struct lmmc_numeric_optimize_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_optimize_stop_t stop;
    size_t dimension;
    size_t iterations;
    size_t function_evaluations;
    size_t jacobian_evaluations;
    size_t objective_evaluations;
    size_t gradient_evaluations;
    lmmc_numeric_optimize_solution_t *solution;
} lmmc_numeric_optimize_result_t;

LMMC_NUMERIC_API lmmc_numeric_optimize_result_t lmmc_numeric_optimize_q(
    const lmmc_numeric_optimize_request_t *request,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API void lmmc_numeric_optimize_solution_delete(lmmc_numeric_optimize_solution_t *solution);
/* Borrowed views remain valid until solution deletion. Invalid indices and
 * diagnostics unavailable at the retained state return NULL. */
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_optimize_value(
    const lmmc_numeric_optimize_solution_t *solution, size_t component);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_optimize_residual(
    const lmmc_numeric_optimize_solution_t *solution);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_optimize_gradient_norm(
    const lmmc_numeric_optimize_solution_t *solution);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_optimize_objective(
    const lmmc_numeric_optimize_solution_t *solution);

#ifdef __cplusplus
}
#endif
#endif
