#ifndef LMMC_NUMERIC_ROOT_H
#define LMMC_NUMERIC_ROOT_H

#include <lmmc/numeric_scalar.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_root_method {
    LMMC_NUMERIC_ROOT_BISECTION,
    LMMC_NUMERIC_ROOT_NEWTON,
    LMMC_NUMERIC_ROOT_SECANT
} lmmc_numeric_root_method_t;

typedef enum lmmc_numeric_root_step_tolerance {
    LMMC_NUMERIC_ROOT_STEP_MAXIMUM,
    LMMC_NUMERIC_ROOT_STEP_SUM_WITH_UNIT_SCALE
} lmmc_numeric_root_step_tolerance_t;

typedef enum lmmc_numeric_root_stop {
    LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE,
    LMMC_NUMERIC_ROOT_BRACKET_TOLERANCE,
    LMMC_NUMERIC_ROOT_STEP_TOLERANCE,
    LMMC_NUMERIC_ROOT_ITERATION_LIMIT,
    LMMC_NUMERIC_ROOT_DERIVATIVE_LIMIT,
    LMMC_NUMERIC_ROOT_SECANT_LIMIT,
    LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT,
    LMMC_NUMERIC_ROOT_EXECUTION_FAILURE,
    LMMC_NUMERIC_ROOT_STEP_SIZE_LIMIT,
    LMMC_NUMERIC_ROOT_STAGNATION
} lmmc_numeric_root_stop_t;

/* All inputs are borrowed for the synchronous call. Bisection requires finite
 * lower<=upper and an endpoint root or opposite endpoint signs. A degenerate
 * bracket requires its endpoint residual to meet tolerance. A continuous
 * function on the bracket supplies the root-existence premise. Newton requires
 * initial; supplying both bounds enables bracket safeguarding. Secant requires
 * two distinct finite initial values. Other methods ignore second_initial.
 * residual_tolerance, absolute_step_tolerance, relative_step_tolerance and
 * minimum_derivative are finite nonnegative magnitudes. The step criterion is
 * max(absolute_step_tolerance, relative_step_tolerance*abs(current)) by default.
 * STEP_SUM_WITH_UNIT_SCALE uses absolute+relative*max(1,abs(current)).
 * For Newton and secant, relative_residual scales the residual threshold
 * by |f(initial)|. An initial zero is always accepted.
 * Optional minimum_step is finite nonnegative and stops Newton/secant on a
 * strictly smaller step, after tolerance tests, without marking convergence.
 * Newton uses the optional derivative callback; otherwise derivative_step is
 * a positive centered finite-difference increment, scaled by max(1,abs(x)).
 * Probes stay inside the original bracket; updates use the tightened bracket.
 * maximum_iterations counts attempted updates. Each stopping criterion is
 * reported explicitly; step tolerance describes an iterate change.
 * STAGNATION denotes a repeated unbracketed iteration state. */
typedef struct lmmc_numeric_root_request {
    lmmc_numeric_root_method_t method;
    lmmc_numeric_scalar_callback_t function;
    lmmc_numeric_scalar_callback_t derivative;
    void *user;
    const lmmc_decimal_t *initial;
    const lmmc_decimal_t *second_initial;
    const lmmc_decimal_t *lower;
    const lmmc_decimal_t *upper;
    const lmmc_decimal_t *residual_tolerance;
    const lmmc_decimal_t *absolute_step_tolerance;
    const lmmc_decimal_t *relative_step_tolerance;
    const lmmc_decimal_t *minimum_derivative;
    const lmmc_decimal_t *derivative_step;
    size_t maximum_iterations;
    const lmmc_decimal_t *minimum_step;
    lmmc_numeric_root_step_tolerance_t step_tolerance;
    int relative_residual;
} lmmc_numeric_root_request_t;

/* Each non-NULL Decimal is owned and must be deleted with decimal_delete,
 * including on failure. The three value fields publish one completed function
 * evaluation atomically. Numerical limits use NONCONVERGENCE and retain that
 * estimate; execution failures retain the same completed estimate when present.
 * Only residual and bracket tolerance give OK. A small Newton or secant
 * displacement alone returns NONCONVERGENCE with STEP_TOLERANCE.
 * Callback and arithmetic Decimal conditions accumulate in status. */
typedef struct lmmc_numeric_root_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_root_stop_t stop;
    lmmc_decimal_t *root;
    lmmc_decimal_t *function_value;
    lmmc_decimal_t *absolute_residual;
    size_t iterations;
    size_t function_evaluations;
    size_t derivative_evaluations;
} lmmc_numeric_root_result_t;

LMMC_NUMERIC_API lmmc_numeric_root_result_t lmmc_numeric_root_q(
    const lmmc_numeric_root_request_t *request,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
