#ifndef LMMC_NUMERIC_SVD_H
#define LMMC_NUMERIC_SVD_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_numeric_svd_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t iterations;
    lmmc_numeric_array_t *left;
    lmmc_numeric_array_t *singular;
    lmmc_numeric_array_t *right_transpose;
} lmmc_numeric_svd_result_t;

/* Full real SVD A = U diag(sigma) Vt. entries is a borrowed row-major
 * rows*columns array of finite ratios. Both dimensions, context precision and
 * maximum_sweeps must be positive. On success left contains row-major U
 * (rows*rows), singular contains min(rows,columns) descending nonnegative
 * values, and right_transpose contains row-major Vt (columns*columns).
 * Zero matrices and rank-deficient matrices include orthonormal completions.
 *
 * Cyclic one-sided Jacobi uses guarded Decimal precision and power-of-ten
 * scaling, not an eigensolve of A^T A. Convergence requires every nonzero
 * column pair's normalized inner product to be at most 10^(-precision-4).
 * iterations counts completed rotation sweeps (zero for already orthogonal
 * columns). Exhausting maximum_sweeps returns NONCONVERGENCE, with no arrays.
 * No singular-value cutoff is applied: this is an approximation, not an exact
 * rank test or a certificate of correctly rounded factors. Ill-conditioned
 * small singular values can have poor relative accuracy. Signs and bases of
 * repeated/null subspaces are not unique. Final values follow the caller's
 * rounding/range policy; status contains only final rounding flags. Internal
 * range loss returns RANGE rather than silently discarding small columns.
 * All arrays transfer together, use context->allocator and survive the call.
 * Failures leave all three pointers NULL and never modify input payloads. */
LMMC_NUMERIC_API lmmc_numeric_svd_result_t lmmc_numeric_svd_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    size_t maximum_sweeps, const lmmc_numeric_context_t *context);

/* NULL is accepted; clears owned pointers and preserves diagnostic fields. */
LMMC_NUMERIC_API void lmmc_numeric_svd_result_clear(lmmc_numeric_svd_result_t *result);

typedef struct lmmc_numeric_effective_rank_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t rank;
} lmmc_numeric_effective_rank_result_t;

/* Numerical projections reuse guarded, unrounded SVD factors. A positive
 * finite tolerance is an absolute cutoff: retain sigma strictly greater than
 * tolerance. Finite tolerance <= 0 selects max(rows,columns)*10^(1-p)*sigma_max,
 * where p is context precision. This is effective rank, never exact rank.
 * pinv returns a row-major columns*rows array. Its residual depends on the
 * discarded spectrum and conditioning; it is not an exact generalized inverse.
 * The SVD input, sweep, allocation and failure contracts also apply here. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_pinv_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    lmmc_numeric_real_view_t tolerance, size_t maximum_sweeps,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_effective_rank_result_t lmmc_numeric_effective_rank_q(
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns,
    lmmc_numeric_real_view_t tolerance, size_t maximum_sweeps,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
