#ifndef LMMC_NUMERIC_ITERATIVE_H
#define LMMC_NUMERIC_ITERATIVE_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_numeric_sparse_view {
    size_t rows;
    size_t columns;
    size_t nonzeros;
    const size_t *row_offsets;
    const size_t *column_indices;
    const lmmc_numeric_real_view_t *values;
} lmmc_numeric_sparse_view_t;

/* The callback borrows input components for the call and writes every output
 * component into caller-owned Decimals. Context carries the working precision,
 * allocator and execution budget. Input and output vector sizes follow the
 * chosen forward or transpose action. */
typedef lmmc_numeric_code_t (*lmmc_numeric_operator_callback_t)(
    void *user, const lmmc_decimal_t *const *input, size_t input_size,
    lmmc_decimal_t *const *output, size_t output_size,
    const lmmc_numeric_context_t *context);

typedef struct lmmc_numeric_linear_operator {
    size_t rows;
    size_t columns;
    lmmc_numeric_operator_callback_t forward;
    lmmc_numeric_operator_callback_t transpose;
    void *user;
} lmmc_numeric_linear_operator_t;

typedef enum lmmc_numeric_iterative_method {
    LMMC_NUMERIC_ITERATIVE_CG,
    LMMC_NUMERIC_ITERATIVE_BICGSTAB,
    LMMC_NUMERIC_ITERATIVE_GMRES,
    LMMC_NUMERIC_ITERATIVE_MINRES,
    LMMC_NUMERIC_ITERATIVE_LSQR
} lmmc_numeric_iterative_method_t;

typedef enum lmmc_numeric_preconditioner_kind {
    LMMC_NUMERIC_PRECONDITIONER_NONE,
    LMMC_NUMERIC_PRECONDITIONER_JACOBI,
    LMMC_NUMERIC_PRECONDITIONER_ILU0,
    LMMC_NUMERIC_PRECONDITIONER_ILUT
} lmmc_numeric_preconditioner_kind_t;

typedef struct lmmc_numeric_iterative_options {
    lmmc_numeric_iterative_method_t method;
    lmmc_numeric_real_view_t absolute_tolerance;
    lmmc_numeric_real_view_t relative_tolerance;
    size_t maximum_iterations;
    size_t restart;
    lmmc_numeric_preconditioner_kind_t preconditioner;
    lmmc_numeric_real_view_t drop_tolerance;
    size_t maximum_fill;
} lmmc_numeric_iterative_options_t;

typedef struct lmmc_numeric_iterative_problem {
    const lmmc_numeric_sparse_view_t *matrix;
    const lmmc_numeric_linear_operator_t *operation;
    const lmmc_numeric_real_view_t *rhs;
    const lmmc_numeric_real_view_t *initial_guess;
    lmmc_numeric_iterative_options_t options;
} lmmc_numeric_iterative_problem_t;

typedef struct lmmc_numeric_iterative_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t iterations;
    int converged;
    lmmc_numeric_array_t *solution;
    lmmc_decimal_t *initial_residual_norm;
    lmmc_decimal_t *final_residual_norm;
} lmmc_numeric_iterative_result_t;

/* Supply exactly one positive-dimensional canonical CSR matrix or operator.
 * CSR offsets start at zero, end at nonzeros and are nondecreasing; column
 * indices within each row are strictly increasing and in range. Scalar inputs
 * are borrowed finite real ratios. rhs has rows entries; initial_guess has
 * columns entries, or NULL selects zero. Every method except LSQR is square.
 * CG requires a positive-definite symmetric operator; MINRES requires symmetry.
 * Matrix-free and LSQR tasks use NONE. Explicit MINRES accepts NONE or positive
 * Jacobi; CG/BiCGStab/GMRES accept all four preconditioners.
 *
 * Precision and maximum_iterations are positive. Tolerances are finite and
 * nonnegative. GMRES requires positive restart; ILUT requires nonnegative
 * absolute drop_tolerance and positive maximum_fill. ILUT retains the largest
 * maximum_fill entries on each side of each diagonal (ties by column), always
 * preserving the diagonal; ILU0 retains the supplied CSR pattern. Other methods
 * ignore those controls. Matrix-free LSQR requires both callbacks.
 *
 * Guarded Decimal arithmetic computes the solution. Convergence uses
 * ||b-Ax|| <= absolute_tolerance + relative_tolerance*||b||. LSQR also accepts
 * ||A^T(r/||r||)||/anorm <= relative_tolerance, where anorm is the Golub-Kahan
 * norm estimate; a zero operator with zero gradient is stationary.
 * Diagnostics and convergence are recomputed for the target-rounded solution.
 * Iteration/basis exhaustion returns OK with converged=0 and the last point.
 * Numerical diagnostics have conditioning-dependent accuracy. Domain, range,
 * callback, allocation and execution failures return null owned pointers.
 * Successful outputs use context->allocator and survive the call; inputs remain
 * untouched. Status reports final output rounding. */
LMMC_NUMERIC_API lmmc_numeric_iterative_result_t lmmc_numeric_iterative_q(
    const lmmc_numeric_iterative_problem_t *problem,
    const lmmc_numeric_context_t *context);

/* Releases owned outputs, clears their pointers and retains diagnostic fields.
 * NULL is accepted. */
LMMC_NUMERIC_API void lmmc_numeric_iterative_result_clear(lmmc_numeric_iterative_result_t *result);

#ifdef __cplusplus
}
#endif
#endif
