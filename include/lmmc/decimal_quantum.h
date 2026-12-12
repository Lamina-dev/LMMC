#ifndef LMMC_DECIMAL_QUANTUM_H
#define LMMC_DECIMAL_QUANTUM_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Quantize preserves b's exponent (except IEEE clamping), rejecting a result
 * exceeding precision instead of rounding to a different exponent. It never
 * reports UNDERFLOW, including an inexact subnormal result. */
LMMC_DECIMAL_API int lmmc_decimal_quantize_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Rescale uses rounding but ignores context precision and exponent bounds.
 * The target must be in [MIN_ETINY, MAX_EMAX+1]; coefficient expansion may
 * produce at most MAX_PRECISION+1 digits. Specials, including sNaNs and their
 * payloads, are copied unchanged. SUBNORMAL still uses context emin. */
LMMC_DECIMAL_API int lmmc_decimal_rescale_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, int64_t exponent,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* All NaNs have the same quantum; all infinities have the same quantum.
 * This predicate does not signal, even for signaling NaNs. */
LMMC_DECIMAL_API int lmmc_decimal_same_quantum(
    const lmmc_decimal_t *a, const lmmc_decimal_t *b);
LMMC_DECIMAL_API int lmmc_decimal_reduce_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Integral operations ignore precision and exponent bounds. intx reports
 * ROUNDED/INEXACT; int does not. Both accept infinity and propagate NaNs.
 * floor, ceil and trunc reject every special operand with INVALID_OPERATION. */
LMMC_DECIMAL_API int lmmc_decimal_round_to_intx_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_round_to_int_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_floor_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_ceil_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_trunc_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Next-minus/plus suppress ordinary rounding and range conditions. Next-toward
 * reports overflow or tiny-result conditions; equal operands copy a with b's
 * sign without rounding or changing quantum. */
LMMC_DECIMAL_API int lmmc_decimal_next_minus_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_next_plus_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_next_toward_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
