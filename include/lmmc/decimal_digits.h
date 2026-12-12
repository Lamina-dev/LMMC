#ifndef LMMC_DECIMAL_DIGITS_H
#define LMMC_DECIMAL_DIGITS_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* logb returns the adjusted exponent, rounded in ctx. Either infinity gives
 * +Infinity; either zero gives -Infinity and DIVISION_BY_ZERO. scaleb adds the
 * signed count to the quantum and finalizes once. Its count must be finite,
 * have exponent exactly zero, and satisfy abs(count) <= 2*(emax+precision).
 * Ordinary NaN propagation applies to both operations. */
LMMC_DECIMAL_API int lmmc_decimal_logb_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_scaleb_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *count,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Context-bounded coefficient shift preserves sign and quantum, discards
 * excess leading digits without flags, and never finalizes. Positive counts
 * move left. A special operand is handled before the count range check;
 * finite operands require a count in [-precision, precision]. */
LMMC_DECIMAL_API int lmmc_decimal_shift_n_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, int64_t count,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Controlled equivalents of qshiftl/qshiftr: finite a required, sign/quantum
 * unchanged, no context bounds or rounding. Specials give INVALID_OPERATION.
 * Right shift also publishes the upstream rounding indicator: first discarded
 * digit, incremented when it is 0 or 5 and a later discarded digit is nonzero.
 * No discarded digits gives 0. On allocation failure both outputs are unchanged.
 * round_digit is required. */
LMMC_DECIMAL_API int lmmc_decimal_shift_left_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, uint64_t count, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_shift_right_q(lmmc_decimal_t *out,
    int *round_digit, const lmmc_decimal_t *a, uint64_t count, uint32_t *status);

/* Allocation-free in-place right shift. No storage is allocated, released or
 * resized; ownership, sign and exponent are retained, including when the
 * coefficient becomes zero. All uint64 counts are accepted; work is bounded by
 * the stored digit count. The rounding indicator matches shift_right_q.
 * Finite values return 1. Specials return 0/INVALID_OPERATION and leave both
 * outputs unchanged (no sNaN quieting). This is not an unconditional no-fail
 * operation: the finite-domain requirement is checked rather than asserted. */
LMMC_DECIMAL_API int lmmc_decimal_shift_right_inplace_q(lmmc_decimal_t *value,
    int *round_digit, uint64_t count, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
