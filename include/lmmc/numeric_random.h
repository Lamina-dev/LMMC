#ifndef LMMC_NUMERIC_RANDOM_H
#define LMMC_NUMERIC_RANDOM_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_numeric_rng lmmc_numeric_rng_t;

typedef struct lmmc_numeric_rng_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_rng_t *rng;
} lmmc_numeric_rng_result_t;

typedef struct lmmc_numeric_rng_status {
    lmmc_numeric_code_t code;
    uint32_t status;
} lmmc_numeric_rng_status_t;

/* SplitMix64 seeds four xoshiro256** words. Handles are caller-synchronized,
 * not cryptographic generators. Creation and cloning use the supplied
 * allocator; its user data must outlive the handle. Deletion retains that
 * allocator identity, independently of subsequent operation contexts.
 * Failure returns a NULL handle. There is no implicit seed or context. */
LMMC_NUMERIC_API lmmc_numeric_rng_result_t lmmc_numeric_rng_create_q(
    uint64_t seed, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_rng_result_t lmmc_numeric_rng_clone_q(
    const lmmc_numeric_rng_t *source, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API void lmmc_numeric_rng_delete(lmmc_numeric_rng_t *rng);

/* All operations are transactional: failure preserves the generator and any
 * scalar output. Returned owned values/arrays are NULL on failure. Cancellation
 * and work accounting use context->charge, including rejection attempts.
 * Seed consumes no words; next consumes one; jump and long_jump advance by
 * 2^128 and 2^192 steps using the standard xoshiro polynomials. */
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_seed_q(
    lmmc_numeric_rng_t *rng, uint64_t seed, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_next_u64_q(
    lmmc_numeric_rng_t *rng, uint64_t *out, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_jump_q(
    lmmc_numeric_rng_t *rng, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_long_jump_q(
    lmmc_numeric_rng_t *rng, const lmmc_numeric_context_t *context);

/* Unbiased inclusive [lower,upper], including the entire int64 range.
 * Equal bounds consume no words; other bounds use full-word rejection. */
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_integer_q(
    lmmc_numeric_rng_t *rng, int64_t lower, int64_t upper, int64_t *out,
    const lmmc_numeric_context_t *context);

/* Exact finite ratios require lower < upper. Start with k=ceil(10*p/3) bits
 * at precision p, refining k if needed until a dyadic neighbour of the least
 * representable value in [lower,upper) rounds inside the interval. Draw M
 * uniformly from [0,2^k) and round the exact rational
 * lower+(upper-lower)*M/2^k once under the caller's Decimal policy.
 * The first attempt consumes ceil(k/64) words, most-significant word first;
 * a partial last word uses its high bits. No bits are cached between calls.
 * If rounding leaves [lower,upper), monotone searches locate the accepted
 * index interval. Sample it uniformly using ceil(log2(index_count)) bits
 * per rejection attempt; a singleton consumes no further words. This is
 * the same conditional dyadic distribution without rare-endpoint waiting.
 * RANGE is returned before drawing if there is no representable value.
 * Preflight/search consume no words; work/coefficient limits apply throughout.
 * There is no arbitrary retry cap. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_uniform_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t lower,
    lmmc_numeric_real_view_t upper, const lmmc_numeric_context_t *context);

/* Distribution samplers use explicit precision and exact finite parameters.
 * Their guarded Decimal algorithms consume midpoint uniforms
 * (M+1/2)/10^(p+16), with independent unbiased decimal digits. Each block of
 * at most 19 digits consumes full-word rejection draws, most-significant
 * block first. Rejection loops charge work; failure preserves the stream.
 * Positive continuous samples may round to zero with UNDERFLOW status.
 * Final overflow returns RANGE. The SDK documents the numerical algorithms. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_normal_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t mean,
    lmmc_numeric_real_view_t scale, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_exponential_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t rate,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_gamma_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t shape,
    lmmc_numeric_real_view_t scale, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_beta_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t alpha,
    lmmc_numeric_real_view_t beta, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_chi_squared_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t df,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_student_t_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t df,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_rng_f_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t numerator_df,
    lmmc_numeric_real_view_t denominator_df, const lmmc_numeric_context_t *context);

/* Discrete samples retain exact size_t results at every precision.
 * Poisson requires rate > 0; a sample outside size_t returns RANGE.
 * Binomial requires probability in [0,1]; zero trials and endpoint
 * probabilities consume no random words. Only success writes *out. */
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_poisson_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t rate,
    size_t *out, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_rng_status_t lmmc_numeric_rng_binomial_q(
    lmmc_numeric_rng_t *rng, size_t trials, lmmc_numeric_real_view_t probability,
    size_t *out, const lmmc_numeric_context_t *context);

/* Owned uniform batch, equivalent to count successive uniform calls on
 * success. Failure preserves the entire original stream and returns NULL. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_rng_uniform_array_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t lower,
    lmmc_numeric_real_view_t upper, size_t count,
    const lmmc_numeric_context_t *context);

/* Owned exact integer indices [0,count), shuffled by unbiased Fisher-Yates.
 * Counts zero and one return empty/identity arrays without drawing words.
 * Index integers are exact regardless of the context's Decimal precision. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_rng_permutation_q(
    lmmc_numeric_rng_t *rng, size_t count, const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
