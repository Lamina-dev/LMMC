#ifndef LMMC_DECIMAL_INTEGER_H
#define LMMC_DECIMAL_INTEGER_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact, allocation-free primality for the full unsigned 64-bit range. */
LMMC_DECIMAL_API int lmmc_decimal_is_prime_u64(uint64_t value);

/** Unsigned greatest common divisor, including gcd(0,0) = 0. */
LMMC_DECIMAL_API uint64_t lmmc_decimal_gcd_u64(uint64_t a, uint64_t b);

/** Binary length and trailing zero bits; both counts are zero for zero. */
LMMC_DECIMAL_API size_t lmmc_decimal_bits_u64(uint64_t value);
LMMC_DECIMAL_API size_t lmmc_decimal_ctz_u64(uint64_t value);
/** Floor of the unsigned square root. */
LMMC_DECIMAL_API uint64_t lmmc_decimal_isqrt_u64(uint64_t value);

/** Count trailing zero bits in the coefficient (zero for zero).
 * The sign and decimal exponent are ignored. Infinity is invalid. */
LMMC_DECIMAL_API int lmmc_decimal_coefficient_ctz_q(size_t *out,
    const lmmc_decimal_t *value, uint32_t *status);

/* The next three operations require finite operands of exponent zero.
 * Outputs may alias inputs. On failure return 0 without publishing outputs:
 * INVALID_OPERATION for domain errors, DIVISION_IMPOSSIBLE for size limits,
 * MALLOC_ERROR for storage failure. If the optional charge callback returns
 * zero, stop without changing status. */
/** Shift the magnitude by count bits, preserving the sign. Right shifts
 * truncate toward zero. */
LMMC_DECIMAL_API int lmmc_decimal_shift_bits_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, size_t count, int left, uint32_t *status);
/** Floor square root of a nonnegative integer. Set *exact iff it is a square. */
LMMC_DECIMAL_API int lmmc_decimal_isqrt_q(lmmc_decimal_t *out, int *exact,
    const lmmc_decimal_t *value, int (*charge)(void *, size_t), void *user,
    uint32_t *status);
/** Raise base to a nonnegative exponent; reject 0^0. A non-NULL positive
 * modulus selects the least nonnegative residue, unlike Decimal powmod.
 * The magnitude of the result must fit max_bits. */
LMMC_DECIMAL_API int lmmc_decimal_integer_power_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *base, const lmmc_decimal_t *exponent,
    const lmmc_decimal_t *modulus, size_t max_bits,
    int (*charge)(void *, size_t), void *user, uint32_t *status);

/** Exact nonnegative GCD of finite integers; the result has exponent zero.
 * Each integer must fit ctx->precision digits after removing fractional
 * zeros, or the result is NaN with DIVISION_IMPOSSIBLE. Either input may
 * alias out. Optional charge receives work increments; returning zero stops
 * the operation with return value 0 and leaves both out and status unchanged.
 * Storage failure returns 0, preserves out and adds MALLOC_ERROR. */
LMMC_DECIMAL_API int lmmc_decimal_gcd_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
    int (*charge)(void *user, size_t steps), void *user, uint32_t *status);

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
