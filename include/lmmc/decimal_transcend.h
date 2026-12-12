#ifndef LMMC_DECIMAL_TRANSCEND_H
#define LMMC_DECIMAL_TRANSCEND_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* exp, ln and log10 use HALF_EVEN, independently of ctx->round, as in
 * libmpdec 4.0.1. Results are correctly rounded here.
 * Their nonidentity finite results raise INEXACT | ROUNDED. ln(0) and
 * log10(0) are -Infinity without DivisionByZero. Exact identities retain
 * the upstream quantum rules. All other status/ownership rules are in decimal.h.
 *
 * pow uses ctx->round. Integer powers are exact when the finite result fits
 * precision. Otherwise its error is < 0.5 ULP + t for nearest rounding and
 * < 1 ULP + t for directed rounding, with t <= 0.01 ULP. pow is not
 * promised correctly rounded. Nonintegral exponents raise INEXACT | ROUNDED
 * even when the mathematical result is representable. */
LMMC_DECIMAL_API int lmmc_decimal_exp_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_ln_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_log10_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_pow_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *base, const lmmc_decimal_t *exponent,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Context-free ln(10), correctly rounded HALF_EVEN to precision digits,
 * strengthening the upstream helper's error guarantee. Invalid precision
 * publishes qNaN/INVALID_CONTEXT. Always raises INEXACT | ROUNDED on success.
 */
LMMC_DECIMAL_API int lmmc_decimal_ln10_q(lmmc_decimal_t *out,
    int64_t precision, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
