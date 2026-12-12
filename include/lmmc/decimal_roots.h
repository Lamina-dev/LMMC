#ifndef LMMC_DECIMAL_ROOTS_H
#define LMMC_DECIMAL_ROOTS_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Square root is correctly rounded with HALF_EVEN, independently of ctx->round.
 * Exact roots prefer floor(input exponent / 2), including signed zero.
 * Reciprocal square root uses ctx->round for final rounding, matching the 4.0.1
 * C implementation (its manual instead specifies HALF_EVEN). This implementation
 * strengthens its error bound to correct rounding in every mode. Every positive
 * finite invroot reports Rounded|Inexact, even when its value is exact. Exact
 * reciprocal roots remove trailing zeros up to -floor(input exponent / 2).
 * Both operations follow decimal.h's aliasing and allocation-failure contract.
 */
LMMC_DECIMAL_API int lmmc_decimal_sqrt_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_invroot_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
