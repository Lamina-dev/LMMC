#ifndef LMMC_NUMERIC_DISTRIBUTION_H
#define LMMC_NUMERIC_DISTRIBUTION_H

#include <lmmc/numeric.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_distribution {
    LMMC_NUMERIC_DIST_NORMAL,
    LMMC_NUMERIC_DIST_STUDENT_T,
    LMMC_NUMERIC_DIST_CHI_SQUARED,
    LMMC_NUMERIC_DIST_F,
    LMMC_NUMERIC_DIST_GAMMA,
    LMMC_NUMERIC_DIST_BETA,
    LMMC_NUMERIC_DIST_BINOMIAL,
    LMMC_NUMERIC_DIST_POISSON
} lmmc_numeric_distribution_t;

typedef enum lmmc_numeric_distribution_operation {
    LMMC_NUMERIC_DIST_DENSITY,
    LMMC_NUMERIC_DIST_CUMULATIVE,
    LMMC_NUMERIC_DIST_QUANTILE
} lmmc_numeric_distribution_operation_t;

/* Parameters: Normal(location,scale), StudentT(df), ChiSquared(df),
 * F(df1,df2), Gamma(shape,scale), Beta(alpha,beta), Binomial(p), Poisson(rate).
 * All used real views are finite exact ratios. Scales, shapes and df are
 * positive; binomial p is in [0,1], Poisson rate is nonnegative.
 * Continuous tasks consume argument; quantiles require 0 < argument < 1.
 * Discrete density/cumulative tasks consume count, and Binomial also trials.
 * Unused argument, parameters and integer fields are ignored.
 * Continuous density at an infinite-density boundary returns RANGE.
 * Discrete quantiles are INVALID_ARGUMENT.
 * maximum_iterations > 0 bounds each iterative series, fraction or inversion;
 * density ignores this control. Exhaustion returns NONCONVERGENCE.
 * The work callback additionally charges actual arithmetic and loop work. */
typedef struct lmmc_numeric_distribution_request {
    lmmc_numeric_distribution_t distribution;
    lmmc_numeric_distribution_operation_t operation;
    lmmc_numeric_real_view_t argument;
    lmmc_numeric_real_view_t first;
    lmmc_numeric_real_view_t second;
    size_t count;
    size_t trials;
    size_t maximum_iterations;
} lmmc_numeric_distribution_request_t;

/* Success owns a finite Decimal result. Guarded Decimal algorithms evaluate
 * densities, probabilities and inverse probabilities at explicit precision;
 * context controls final rounding and exponent range. Failure returns NULL.
 * Quantile convergence is checked against the requested probability as well
 * as the representable root interval; resource and cancellation errors retain
 * their original codes. The implementation documents its error contract. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_distribution_q(
    const lmmc_numeric_distribution_request_t *request,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
