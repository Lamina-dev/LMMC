#ifndef LMMC_DECIMAL_INTEGER_H
#define LMMC_DECIMAL_INTEGER_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact, allocation-free primality for the full unsigned 64-bit range. */
LMMC_DECIMAL_API int lmmc_decimal_is_prime_u64(uint64_t value);

/* Integer quotient truncates toward zero. Ordinary remainder retains the
 * dividend's sign; remainder_near uses a nearest-even quotient. Exact zero
 * remainders retain the dividend's sign. A quotient exceeding precision produces
 * DivisionImpossible. divmod requires
 * distinct outputs, permits either output to alias either input, and publishes
 * both outputs together. Allocation failure preserves both outputs. */
LMMC_DECIMAL_API int lmmc_decimal_divint_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_remainder_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_remainder_near_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_divmod_q(lmmc_decimal_t *q, lmmc_decimal_t *r,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Exact modular power: finite integer operands, nonnegative exponent, nonzero
 * modulus with at most precision integer digits. 0**0 is invalid. The sign is
 * negative exactly when the base is negative and the exponent is odd; modulus
 * sign is ignored. The result has exponent zero and is not context-rounded. */
LMMC_DECIMAL_API int lmmc_decimal_powmod_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *base, const lmmc_decimal_t *exponent,
    const lmmc_decimal_t *modulus, const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Exact setters are context-free, with exponent zero. Checked getters return
 * 1 only on conversion success; 0 preserves *out and adds INVALID_OPERATION
 * for nonfinite, noninteger or out-of-range input, or MALLOC_ERROR on allocation
 * failure. No rounding flags are raised for integral trailing fractional zeros.
 * Negative zero converts to zero, including unsigned destinations. */
LMMC_DECIMAL_API int lmmc_decimal_set_i64_exact_q(lmmc_decimal_t *out,
    int64_t value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_set_u64_exact_q(lmmc_decimal_t *out,
    uint64_t value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_get_i64_q(int64_t *out,
    const lmmc_decimal_t *value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_get_u64_q(uint64_t *out,
    const lmmc_decimal_t *value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_get_i32_q(int32_t *out,
    const lmmc_decimal_t *value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_get_u32_q(uint32_t *out,
    const lmmc_decimal_t *value, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_get_ssize_q(ptrdiff_t *out,
    const lmmc_decimal_t *value, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
