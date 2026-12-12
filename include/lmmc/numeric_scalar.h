#ifndef LMMC_NUMERIC_SCALAR_H
#define LMMC_NUMERIC_SCALAR_H

#include <lmmc/numeric.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The argument preserves its stored payload, including guarded node digits.
 * The context specifies the public working precision for callback arithmetic.
 * Argument, output, context and status are borrowed for this invocation.
 * Write a finite real value into output using the supplied Decimal context.
 * Accumulate quiet Decimal conditions in *status, initially zero. Returning
 * an error stops the algorithm; callbacks retain ownership of their user data.
 * The engine poisons output before each call and validates the returned value. */
typedef lmmc_numeric_code_t (*lmmc_numeric_scalar_callback_t)(
    const lmmc_decimal_t *argument, lmmc_decimal_t *output, void *user,
    const lmmc_numeric_context_t *context, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
