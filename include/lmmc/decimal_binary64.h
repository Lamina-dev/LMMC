#ifndef LMMC_DECIMAL_BINARY64_H
#define LMMC_DECIMAL_BINARY64_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LSR-003 finite-real boundary. Import preserves the exact represented value
 * and signed zero; working-precision metadata belongs to the CAS caller.
 * Export rounds to binary64 nearest, ties-even. Non-finite input adds
 * INVALID_OPERATION; overflow or nonzero rounding to zero adds OVERFLOW or
 * UNDERFLOW with INEXACT|ROUNDED. These failures and allocation failure return
 * 0 and preserve the output. Success returns 1; inexact finite conversion adds
 * INEXACT|ROUNDED, and subnormal output adds SUBNORMAL (also UNDERFLOW when
 * inexact). Neither operation changes a Decimal context or invokes traps. */
LMMC_DECIMAL_API int lmmc_decimal_import_binary64_q(lmmc_decimal_t *out,
    double value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_export_binary64_q(const lmmc_decimal_t *value,
    double *out, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
