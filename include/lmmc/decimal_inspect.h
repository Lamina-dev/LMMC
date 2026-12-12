#ifndef LMMC_DECIMAL_INSPECT_H
#define LMMC_DECIMAL_INSPECT_H

#include <lmmc/decimal_compare.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independent implementation identity, not an LMMC release version. No release
 * version has been assigned. The reference identifies behavioral contracts,
 * not implementation provenance or binary compatibility with libmpdec.
 * Upstream's fatal macro prints and aborts; its warn macro prints to stderr.
 * Calls instead report recoverable status conditions; diagnostics belong
 * to the caller.
 * These inspection helpers never signal or print diagnostics. */
#define LMMC_DECIMAL_IMPLEMENTATION "LMMC Decimal"
#define LMMC_DECIMAL_REFERENCE_CONTRACT "libmpdec 4.0.1"
LMMC_DECIMAL_API const char *lmmc_decimal_implementation(void);
LMMC_DECIMAL_API const char *lmmc_decimal_reference_contract(void);

/* Numeric decimal words, not the private binary-limb layout or storage sizes. */
#define LMMC_DECIMAL_WORD_BASE UINT64_C(10000000000000000000)
#define LMMC_DECIMAL_WORD_DIGITS 19

typedef struct lmmc_decimal_word_info {
    unsigned digits;
    unsigned msd;
    unsigned lsd;
    int odd;
} lmmc_decimal_word_info_t;

/* Accepts every uint64 value, including values above WORD_BASE. Zero has one
 * digit. msd/lsd are decimal digits and odd is word parity, not value parity. */
LMMC_DECIMAL_API lmmc_decimal_word_info_t lmmc_decimal_word_info(uint64_t word);
/* Decimal digits of the exponent magnitude, including INT64_MIN; zero gives 1. */
LMMC_DECIMAL_API unsigned lmmc_decimal_exponent_digits(int64_t exponent);
/* ceil(digits/19), with 0 mapping to 0, without addition overflow. This is a
 * numeric radix-word count, never an allocation size for the opaque value. */
LMMC_DECIMAL_API size_t lmmc_decimal_digits_to_size(size_t digits);

typedef struct lmmc_decimal_coefficient_info {
    size_t words;
    uint64_t msword;
    unsigned msd;
    unsigned lsd;
    int odd;
    int zero;
    size_t trailing_zeros;
} lmmc_decimal_coefficient_info_t;

/* Inspect finite coefficients or NaN payloads without rounding or quieting.
 * Infinity returns 0/INVALID_OPERATION. Finite zero has one word; an empty NaN
 * payload has zero words. Both have zero msword/msd/lsd and zero==1. Nonzero
 * words are base 10^19, and word_info(msword) supplies its decimal width.
 * Sign and stored exponent do not affect coefficient parity or digits.
 * trailing_zeros counts coefficient zeros, including NaN payload zeros; a zero
 * coefficient or empty payload has zero trailing zeros.
 * Scratch uses value's allocator. Return 1 on success; any failure preserves
 * *out, with MALLOC_ERROR for allocation failure. No raw storage is exposed.
 * Existing digits/exponent/sign queries report stored metadata; is_zero is a
 * finite-value predicate. Existing trailing_zeros_q counts finite coefficient
 * zeros and returns 0 for zero and specials; is_odd_q tests integral VALUE
 * parity instead of coefficient parity. */
LMMC_DECIMAL_API int lmmc_decimal_coefficient_info_q(
    lmmc_decimal_coefficient_info_t *out, const lmmc_decimal_t *value,
    uint32_t *status);

/* Finite-only exponent+digits-1 (also for zero). No rounding or allocation.
 * Return 0/INVALID_OPERATION for specials or an unrepresentable int64 result,
 * preserving *out. Unlike logb, this does not turn zero into -Infinity. */
LMMC_DECIMAL_API int lmmc_decimal_adjusted_exponent_q(int64_t *out,
    const lmmc_decimal_t *value, uint32_t *status);

/* Allocation-free hash of stored class, sign, exponent and coefficient.
 * Uses FNV-1a over little-endian 64-bit fields, including coefficient length.
 * Quantum and NaN payloads participate. Normalize first when a caller's
 * equality identifies different numeric cohorts; confirm equality on collisions. */
LMMC_DECIMAL_API uint64_t lmmc_decimal_hash_representation(const lmmc_decimal_t *value);
/* Compares the same stored fields as hash_representation without allocation. */
LMMC_DECIMAL_API int lmmc_decimal_same_representation(const lmmc_decimal_t *left,
                                                     const lmmc_decimal_t *right);
/* Exact binary length of the coefficient (zero has length zero), independent
 * of its decimal exponent. Finite values and NaN payloads are accepted.
 * Allocation-free; failure preserves *out and adds INVALID_OPERATION. */
LMMC_DECIMAL_API int lmmc_decimal_coefficient_bits_q(size_t *out,
    const lmmc_decimal_t *value, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
