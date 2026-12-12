#ifndef LMMC_DECIMAL_QUANTUM_INTERNAL_H
#define LMMC_DECIMAL_QUANTUM_INTERNAL_H

#include "decimal_internal.h"

/* Formatting only: exponent is in [MIN_ETINY-MAX_PRECISION, MAX_EMAX+1].
 * This is an int64_t domain, not a native int formatting width. Otherwise
 * follows rescale, including unchanged specials and MAX_PRECISION+1 expansion.
 * The result may be outside the ordinary Decimal representation domain and
 * must never be published as an arithmetic value or passed to arithmetic.
 * The formatter owns the temporary and consumes it only for text output. */
int dec_rescale_fmt(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                    int64_t exponent, const lmmc_decimal_context_t *ctx,
                    uint32_t *status);

#endif
