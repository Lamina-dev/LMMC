#ifndef LMMC_NUMERIC_EIGEN_H
#define LMMC_NUMERIC_EIGEN_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_numeric_eigen_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t iterations;
    lmmc_numeric_array_t *real_values;
    lmmc_numeric_array_t *imaginary_values;
    lmmc_numeric_array_t *real_vectors;
    lmmc_numeric_array_t *imaginary_vectors;
} lmmc_numeric_eigen_result_t;

/* Finite borrowed size*size real ratios in row-major order; size and
 * maximum_iterations are positive, symmetric and vectors are 0 or 1.
 * Symmetric input must be exactly symmetric. Its eigenvalues are ascending
 * and its eigenvector columns orthonormal; imaginary arrays are NULL.
 * General output has size real/imaginary values, with adjacent conjugate
 * pairs (positive imaginary part first). Requested vectors are row-major
 * size*size arrays whose columns satisfy A*v=lambda*v. Repeated/defective
 * eigenvalues may have dependent vectors; no eigenbasis is promised.
 * Values-only requests return NULL vector arrays and use the same eigenvalue
 * iteration. Iterations counts symmetric sweeps or general Francis steps,
 * globally bounded by maximum_iterations. Exhaustion is NONCONVERGENCE.
 * Guarded Decimal arithmetic precedes caller-policy output rounding; these
 * are numerical approximations, not certified eigenvalue enclosures. Error
 * depends on conditioning, especially near defective spectra.
 * Permuted diagonal blocks retain independent exponent scales; general Schur
 * pairs are normalized locally before forming their quadratic. An intermediate
 * outside the working Decimal range returns RANGE, never a silently lost root.
 * Final underflow/overflow continues to follow the caller's Decimal policy.
 * Success transfers all arrays to the caller. Failure returns NULL arrays;
 * inputs are unchanged. Intermediate rounding flags are not public status. */
LMMC_NUMERIC_API lmmc_numeric_eigen_result_t lmmc_numeric_eigen_q(
    const lmmc_numeric_real_view_t *entries, size_t size, int symmetric,
    int vectors, size_t maximum_iterations, const lmmc_numeric_context_t *context);

/* Releases owned arrays and resets the result. NULL is accepted. */
LMMC_NUMERIC_API void lmmc_numeric_eigen_result_clear(lmmc_numeric_eigen_result_t *result);

typedef struct lmmc_numeric_qz_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t iterations;
    lmmc_numeric_array_t *s;
    lmmc_numeric_array_t *t;
    lmmc_numeric_array_t *q;
    lmmc_numeric_array_t *z;
} lmmc_numeric_qz_result_t;

/* Real generalized Schur form A=Q*S*Z^T, B=Q*T*Z^T. S is quasi-triangular,
 * T triangular, Q and Z orthogonal. B may be singular. Input layout,
 * precision, iteration limit and array ownership follow the eigen API. */
LMMC_NUMERIC_API lmmc_numeric_qz_result_t lmmc_numeric_qz_q(
    const lmmc_numeric_real_view_t *a, const lmmc_numeric_real_view_t *b,
    size_t size, size_t maximum_iterations, const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API void lmmc_numeric_qz_result_clear(lmmc_numeric_qz_result_t *result);

#ifdef __cplusplus
}
#endif
#endif
