#ifndef LMMC_NUMERIC_QUADRATURE_H
#define LMMC_NUMERIC_QUADRATURE_H

#include <lmmc/numeric_scalar.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_quadrature_method {
    LMMC_NUMERIC_QUADRATURE_TRAPEZOID,
    LMMC_NUMERIC_QUADRATURE_SIMPSON,
    LMMC_NUMERIC_QUADRATURE_LEGENDRE,
    LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON,
    LMMC_NUMERIC_QUADRATURE_ROMBERG,
    LMMC_NUMERIC_QUADRATURE_TANH_SINH,
    LMMC_NUMERIC_QUADRATURE_HERMITE,
    LMMC_NUMERIC_QUADRATURE_LAGUERRE,
    LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD
} lmmc_numeric_quadrature_method_t;

typedef enum lmmc_numeric_quadrature_stop {
    LMMC_NUMERIC_QUADRATURE_COMPLETE,
    LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT,
    LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT,
    LMMC_NUMERIC_QUADRATURE_LEVEL_LIMIT,
    LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT,
    LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE
} lmmc_numeric_quadrature_stop_t;

/* All inputs are borrowed for the synchronous call. Finite bounds may be
 * reversed. Hermite integrates exp(-x*x)*f(x) over the real line; Laguerre
 * integrates exp(-x)*f(x) over [0,infinity); both ignore lower and upper.
 * Fixed trapezoid uses panels>=1; Simpson uses even panels>=2. Gaussian
 * methods use order in [1,20], generating nodes with precision-dependent guards.
 * Adaptive methods use nonnegative absolute/relative tolerances with at least
 * one positive, testing max(absolute_tolerance, relative_tolerance*abs(value)).
 * maximum_depth applies to adaptive Simpson and Gauss-Kronrod, with each initial panel at depth
 * zero. maximum_levels applies to Romberg and tanh-sinh and must be positive.
 * maximum_evaluations bounds callback invocations for every method. */
typedef struct lmmc_numeric_quadrature_request {
    lmmc_numeric_quadrature_method_t method;
    lmmc_numeric_scalar_callback_t function;
    void *user;
    const lmmc_decimal_t *lower;
    const lmmc_decimal_t *upper;
    size_t panels;
    size_t order;
    const lmmc_decimal_t *absolute_tolerance;
    const lmmc_decimal_t *relative_tolerance;
    size_t maximum_depth;
    size_t maximum_levels;
    size_t maximum_evaluations;
    /* Gauss-Kronrod only. Unordered finite cuts in the closed interval.
     * Repetitions and endpoints are ignored. Cuts are never sampled. */
    const lmmc_decimal_t *const *breakpoints;
    size_t breakpoint_count;
} lmmc_numeric_quadrature_request_t;

/* Each non-NULL Decimal is owned and must be deleted with decimal_delete,
 * including on failure. value is the last complete estimate; absolute_error
 * is an estimator after an adaptive comparison, not a certified bound.
 * Equal bounds give exact zero adaptive error without evaluations.
 * Fixed rules return no error estimate. Nonconvergence preserves completed
 * estimates and reports its scientific stop separately from execution errors.
 * Decimal status accumulates arithmetic and callback conditions. */
typedef struct lmmc_numeric_quadrature_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_quadrature_stop_t stop;
    lmmc_decimal_t *value;
    lmmc_decimal_t *absolute_error;
    size_t evaluations;
    size_t refinements;
} lmmc_numeric_quadrature_result_t;

LMMC_NUMERIC_API lmmc_numeric_quadrature_result_t lmmc_numeric_quadrature_q(
    const lmmc_numeric_quadrature_request_t *request,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
