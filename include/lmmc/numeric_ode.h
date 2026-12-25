#ifndef LMMC_NUMERIC_ODE_H
#define LMMC_NUMERIC_ODE_H

#include <lmmc/numeric.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_ode_method {
    LMMC_NUMERIC_ODE_EULER,
    LMMC_NUMERIC_ODE_RK4,
    LMMC_NUMERIC_ODE_CASH_KARP,
    LMMC_NUMERIC_ODE_IMPLICIT_EULER,
    LMMC_NUMERIC_ODE_TRAPEZOIDAL,
    LMMC_NUMERIC_ODE_SDIRK4,
    LMMC_NUMERIC_ODE_GRK4T
} lmmc_numeric_ode_method_t;

/* Inputs and output objects are borrowed for the callback. Write every output
 * using quiet Decimal operations under context. RHS and time derivative have
 * dimension outputs; Jacobians have dimension*dimension row-major outputs.
 * Objects retain their ownership; a callback error stops the run immediately. */
typedef lmmc_numeric_code_t (*lmmc_numeric_ode_callback_t)(
    const lmmc_decimal_t *time, const lmmc_decimal_t *const *state,
    lmmc_decimal_t *const *output, size_t dimension, void *user,
    const lmmc_numeric_context_t *context);

typedef struct lmmc_numeric_ode_options {
    const lmmc_decimal_t *initial_step;
    const lmmc_decimal_t *minimum_step;
    const lmmc_decimal_t *maximum_step;
    const lmmc_decimal_t *absolute_tolerance;
    const lmmc_decimal_t *relative_tolerance;
    const lmmc_decimal_t *safety;
    size_t maximum_steps;
    size_t maximum_newton_iterations;
} lmmc_numeric_ode_options_t;

/* All numeric inputs are finite Decimal values. Steps are positive magnitudes;
 * zero minimum_step permits steps down to representable progress. A NULL
 * maximum_step permits the remaining interval; NULL safety selects 9/10.
 * Tolerances are nonnegative. Adaptive methods require a positive tolerance.
 * maximum_steps bounds attempted steps, including rejected attempts.
 * Requested times follow one monotone direction from initial_time; repeats
 * and an empty grid are allowed. By default steps clip to each sample; with
 * dense_output only the final time clips steps. Interior samples and events
 * use cubic Hermite interpolation (linear for both Euler methods).
 * The event callback writes one continuous scalar. A nonzero event_direction
 * selects rising (+1) or falling (-1) zeros along the integration direction.
 * Zero direction includes isolated touches. Shared step boundaries use both
 * sides for direction (the next accepted step may be needed); initial and
 * final zeros use one-sided signs. A terminal event stops at the first
 * matching hit in traversal order and returns OK with stop ODE_EVENT.
 * With events, dense interpolation needs up to two extra RHS evaluations
 * per accepted step. Each full scan probes 16 subintervals, refining sign
 * changes and sampled extrema with O(precision) evaluations per candidate.
 * Detection is numerical, not exhaustive: limit maximum_step to resolve
 * clusters and oscillations. Interpolation and roundoff can obscure zeros
 * or make a close approach indistinguishable from a touch.
 * Time and stage coordinates may carry extra digits to retain step offsets.
 * A nonzero net increment lost in any state component stops with ROUNDOFF_LIMIT. */
typedef struct lmmc_numeric_ode_request {
    lmmc_numeric_ode_method_t method;
    size_t dimension;
    const lmmc_decimal_t *initial_time;
    const lmmc_decimal_t *const *initial_state;
    const lmmc_decimal_t *const *times;
    size_t time_count;
    lmmc_numeric_ode_options_t options;
    lmmc_numeric_ode_callback_t rhs;
    lmmc_numeric_ode_callback_t jacobian;
    lmmc_numeric_ode_callback_t time_derivative;
    void *user;
    int dense_output;
    lmmc_numeric_ode_callback_t event;
    int event_direction;
    int terminal;
} lmmc_numeric_ode_request_t;

typedef enum lmmc_numeric_ode_stop {
    LMMC_NUMERIC_ODE_COMPLETE,
    LMMC_NUMERIC_ODE_STEP_LIMIT,
    LMMC_NUMERIC_ODE_STEP_SIZE_LIMIT,
    LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT,
    LMMC_NUMERIC_ODE_NEWTON_LIMIT,
    LMMC_NUMERIC_ODE_EXECUTION_FAILURE,
    LMMC_NUMERIC_ODE_SINGULAR_JACOBIAN,
    LMMC_NUMERIC_ODE_STAGNATION,
    LMMC_NUMERIC_ODE_EVENT
} lmmc_numeric_ode_stop_t;

typedef struct lmmc_numeric_ode_solution lmmc_numeric_ode_solution_t;

/* A non-NULL solution always transfers ownership, including on failure after
 * initialization. It contains complete requested samples and the last accepted
 * state. NONCONVERGENCE distinguishes numerical stopping from execution errors.
 * status accumulates working Decimal conditions; local error estimates control
 * adaptive steps and provide no certified global solution-error bound.
 * local_error_norm borrows the last attempted step's weighted RMS estimate
 * from solution, or is NULL without a finite comparison. A value above one
 * means that candidate was rejected. */
typedef struct lmmc_numeric_ode_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_ode_stop_t stop;
    size_t dimension;
    size_t samples;
    size_t accepted_steps;
    size_t rejected_steps;
    size_t rhs_evaluations;
    size_t jacobian_evaluations;
    size_t time_derivative_evaluations;
    lmmc_numeric_ode_solution_t *solution;
    const lmmc_decimal_t *local_error_norm;
    size_t events;
    size_t event_evaluations;
} lmmc_numeric_ode_result_t;

LMMC_NUMERIC_API lmmc_numeric_ode_result_t lmmc_numeric_ode_solve_q(
    const lmmc_numeric_ode_request_t *request,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API void lmmc_numeric_ode_solution_delete(lmmc_numeric_ode_solution_t *solution);
/* Views remain valid until solution deletion; invalid indices return NULL. */
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_sample_time(
    const lmmc_numeric_ode_solution_t *solution, size_t sample);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_sample_value(
    const lmmc_numeric_ode_solution_t *solution, size_t sample, size_t component);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_event_time(
    const lmmc_numeric_ode_solution_t *solution, size_t event);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_event_value(
    const lmmc_numeric_ode_solution_t *solution, size_t event, size_t component);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_last_time(
    const lmmc_numeric_ode_solution_t *solution);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_ode_last_value(
    const lmmc_numeric_ode_solution_t *solution, size_t component);

#ifdef __cplusplus
}
#endif
#endif
