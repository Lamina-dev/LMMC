#ifndef LMMC_DECIMAL_INTERNAL_H
#define LMMC_DECIMAL_INTERNAL_H

#include <lmmc/decimal.h>
#include "natural.h"

struct lmmc_decimal {
    dec_nat coefficient;
    dec_allocator allocator;
    int64_t exponent;
    size_t digits;
    lmmc_decimal_kind_t kind;
    int negative;
};

/* Stack values use the destination's allocator. Moving transfers coefficient
 * ownership between values with the same allocator and leaves the source +0. */
void dec_value_init(lmmc_decimal_t *value, const dec_allocator *allocator);
void dec_value_clear(lmmc_decimal_t *value);
int dec_value_copy(lmmc_decimal_t *out, const lmmc_decimal_t *value, uint32_t *status);
void dec_value_move(lmmc_decimal_t *out, lmmc_decimal_t *value);
void dec_special(lmmc_decimal_t *out, lmmc_decimal_kind_t kind, int negative,
                 uint32_t flags, uint32_t *status);

static inline int check_context(lmmc_decimal_t *out, const lmmc_decimal_context_t *ctx,
                                uint32_t *status) {
    if (lmmc_decimal_context_valid(ctx)) return 1;
    dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
    return 0;
}

/* These coefficient helpers return 0 on allocation/count overflow, preserving
 * outputs. Digits(0) is 1. Division returns floor(a / 10^power), whether the
 * remainder is nonzero, and its comparison (-1,0,1) with half the divisor.
 * Power may exceed native allocation bounds: such division is resolved from
 * the existing coefficient's digit count without materializing the divisor. */
extern const uint64_t dec_powers10[20];
unsigned dec_word_digits(uint64_t value);
int dec_nat_decimal_digits(const dec_nat *a, size_t *digits, const dec_allocator *allocator);
int dec_nat_mul_pow10(dec_nat *out, const dec_nat *a, uint64_t power,
                     const dec_allocator *allocator);
int dec_nat_pow_u32(dec_nat *out, uint32_t base, uint64_t power,
                    const dec_allocator *allocator);
/* A negative return indicates cancellation. */
int dec_nat_pow(dec_nat *out, const dec_nat *base, uint64_t power,
                int (*charge)(void *, size_t), void *user, const dec_allocator *allocator);

static inline size_t dec_product_work(size_t a, size_t b) {
    return a && b > SIZE_MAX / a ? SIZE_MAX : a * b;
}
/* Coefficient zero reports zero trailing places. */
int dec_nat_trailing_zeros(const dec_nat *a, size_t *zeros,
                           const dec_allocator *allocator);
int dec_nat_div_pow10(dec_nat *out, const dec_nat *a, uint64_t power,
                     int *remainder_nonzero, int *half_comparison,
                     const dec_allocator *allocator);
int dec_nat_compare_scaled(const dec_nat *a, int64_t a_exponent,
                           const dec_nat *b, int64_t b_exponent,
                           int *order, const dec_allocator *allocator);

/* 1 integer, 0 mathematical error, -1 allocation failure. */
int dec_integer_magnitude(dec_nat *out, const lmmc_decimal_t *value,
                          const dec_allocator *allocator);
int dec_is_integer(int *out, const lmmc_decimal_t *value,
                   const dec_allocator *allocator, uint32_t *status);

/* Shared final rounding for an owned temporary. Recomputes digits. sticky
 * denotes a positive discarded magnitude smaller than one coefficient unit;
 * callers retain at least one guard digit when supplying it. The temporary
 * may change on allocation failure; public callers publish it only on success.
 * Handles all rounding modes, overflow, etiny, clamp and special payloads. */
int dec_finish(lmmc_decimal_t *value, int sticky,
               const lmmc_decimal_context_t *ctx, uint32_t *status);
int dec_round_increment(const lmmc_decimal_t *value, int nonzero, int half,
                         int round);

/* First signaling NaN wins, otherwise first quiet NaN; b/c may be NULL.
 * Return 0 for no NaN, 1 for a published NaN, -1 for allocation failure.
 * Signaling NaNs become quiet and add INVALID_OPERATION. */
int dec_propagate_nan(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                      const lmmc_decimal_t *b, const lmmc_decimal_t *c,
                      const lmmc_decimal_context_t *ctx, uint32_t *status);

#endif
