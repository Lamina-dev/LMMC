#ifndef LMMC_DECIMAL_CONVERT_H
#define LMMC_DECIMAL_CONVERT_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* kind uses the four decimal kinds; invalid kind/sign combinations are syntax
 * errors. The coefficient is unsigned hi*2^64+lo, including all of UINT128_MAX.
 * The manual guarantees 38 digits, but 4.0.1 accepts representable 39-digit
 * coefficients too. Infinity requires hi==lo==exponent==0; NaNs require
 * exponent==0, with zero coefficient denoting no payload.
 * Finite nonzero values require MIN_ETINY <= exponent and
 * exponent+digits(coefficient)-1 <= MAX_EMAX. Zero requires
 * MIN_ETINY <= exponent <= MAX_EMAX. Subnormal imports add no condition.
 */
typedef struct lmmc_decimal_triple {
    lmmc_decimal_kind_t kind;
    int sign;
    uint64_t hi;
    uint64_t lo;
    int64_t exponent;
} lmmc_decimal_triple_t;

/* Import publishes qNaN/CONVERSION_SYNTAX for invalid combinations. Export
 * returns 0/INVALID_OPERATION for coefficients above UINT128_MAX, leaving the
 * triple unchanged. Neither operation rounds or signals signaling NaNs. */
LMMC_DECIMAL_API int lmmc_decimal_from_triple_q(lmmc_decimal_t *out,
    const lmmc_decimal_triple_t *triple, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_to_triple_q(lmmc_decimal_triple_t *out,
    const lmmc_decimal_t *value, uint32_t *status);

/* Little-endian digits: sum(data[i]*base^i). Bases are 2..65536 for u16,
 * 2..UINT32_MAX for u32. Imports require count>0, sign 0 or 1, and digits<base;
 * invalid input publishes qNaN/INVALID_OPERATION. Imported quantum starts at
 * zero, then context rounding applies. Input storage is borrowed for the call.
 */
LMMC_DECIMAL_API int lmmc_decimal_import_u16_q(lmmc_decimal_t *out,
    const uint16_t *data, size_t count, int sign, uint32_t base,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_import_u32_q(lmmc_decimal_t *out,
    const uint32_t *data, size_t count, int sign, uint32_t base,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Exports return the exact digit count, or SIZE_MAX on error. They export the
 * magnitude of integral finite values (including negative integers); zero is
 * one zero digit. Fractional/special values or invalid bases add
 * INVALID_OPERATION. Quantum is not exported. Pointer, capacity and all old
 * contents survive every failure. *data is NULL with capacity 0, or owns
 * *capacity elements allocated with this allocator (never borrowed storage).
 * Growth frees the old block only after conversion succeeds. New buffers are
 * released with buffer_free and the same allocator. Buffers need not use the
 * value's allocator. Required output pointers must be distinct.
 */
LMMC_DECIMAL_API size_t lmmc_decimal_export_u16_q(uint16_t **data,
    size_t *capacity, uint32_t base, const lmmc_decimal_t *value,
    const lmmc_decimal_allocator_t *allocator, uint32_t *status);
LMMC_DECIMAL_API size_t lmmc_decimal_export_u32_q(uint32_t **data,
    size_t *capacity, uint32_t base, const lmmc_decimal_t *value,
    const lmmc_decimal_allocator_t *allocator, uint32_t *status);
/* Exact magnitude length in base 2..UINT32_MAX, with the same integer/error
 * rules as export. Scratch storage uses the supplied allocator. */
LMMC_DECIMAL_API size_t lmmc_decimal_size_in_base_q(const lmmc_decimal_t *value,
    uint32_t base, const lmmc_decimal_allocator_t *allocator, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
