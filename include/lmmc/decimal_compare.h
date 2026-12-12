#ifndef LMMC_DECIMAL_COMPARE_H
#define LMMC_DECIMAL_COMPARE_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact copies never round or quiet sNaNs. All values are canonical:
 * canonicalization maps to copy_q; radix is 10. */
#define LMMC_DECIMAL_RADIX 10
LMMC_DECIMAL_API int lmmc_decimal_copy_abs_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_copy_negate_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_copy_sign_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, uint32_t *status);

/* Decimal results are exact -1, +0 or +1, not context-rounded. NaNs follow
 * normal propagation and context payload limits. compare signals only sNaNs;
 * compare_signal signals every NaN. Invalid contexts publish NaN as usual. */
LMMC_DECIMAL_API int lmmc_decimal_compare_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_compare_signal_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Integer orders are -1/0/1. order_q returns 2 for any NaN and adds
 * INVALID_OPERATION (the mpd_qcmp rule). Total orders never signal NaNs;
 * they distinguish signs, quantum, NaN class and payload. total_mag ignores
 * both signs. Workspace uses a's allocator. Allocation failure returns 0,
 * adds MALLOC_ERROR, and preserves *order; otherwise return 1. */
LMMC_DECIMAL_API int lmmc_decimal_order_q(int *order,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_compare_total_q(int *order,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_compare_total_mag_q(int *order,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, uint32_t *status);

/* One quiet NaN and one number select the number; sNaNs and two quiet NaNs
 * propagate normally. Magnitude ties use sign, then quantum, just as min/max.
 * The selected operand is finalized once with ctx, preserving signed zero. */
LMMC_DECIMAL_API int lmmc_decimal_min_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_max_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_min_mag_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_max_mag_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Classification is allocation-free and returns 1. class_q publishes a static
 * string: sNaN, NaN, +/-Infinity, +/-Normal, +/-Subnormal or +/-Zero. Normality
 * uses the stored adjusted exponent, not rounding or emax. Invalid contexts
 * publish "NaN" / false and add INVALID_CONTEXT, even for special operands.
 * Neither classification nor the predicates below signal sNaNs. */
LMMC_DECIMAL_API int lmmc_decimal_class_q(const char **out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_is_normal_q(int *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_is_subnormal_q(int *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Stored-value queries, independent of context. Integer/odd/even are false
 * for nonfinite values; odd/even are also false for fractions. Zero is an even
 * integer. trailing_zeros counts coefficient zeros, not exponent places, and
 * returns zero for zero and nonfinite values. Workspace uses a's allocator;
 * return 1 on success, or 0 with MALLOC_ERROR and unchanged *out on failure. */
LMMC_DECIMAL_API int lmmc_decimal_is_integer_q(int *out,
    const lmmc_decimal_t *a, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_is_odd_q(int *out,
    const lmmc_decimal_t *a, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_is_even_q(int *out,
    const lmmc_decimal_t *a, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_trailing_zeros_q(size_t *out,
    const lmmc_decimal_t *a, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
