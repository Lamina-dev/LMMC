#ifndef LMMC_DECIMAL_NATURAL_H
#define LMMC_DECIMAL_NATURAL_H

#include <stddef.h>
#include <stdint.h>
#include <lmmp/lmmp.h>
#include <lmmc/decimal_memory.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef lmmc_decimal_allocator_t dec_allocator;

typedef struct dec_nat {
    mp_limb_t *limbs;
    size_t len;
    size_t cap;
    mp_limb_t small[2];
} dec_nat;

/* Owned, normalized little-endian limbs; len == 0 is zero. Do not copy the
 * descriptor by assignment. All objects must be initialized before use.
 * An object's allocations must use the same allocator until it is freed.
 * Operands may alias by object identity, but never by shared limb storage.
 * Fallible operations return 1 on success, 0 on allocation/count overflow
 * (or invalid digit input), and leave output values unchanged on failure.
 */
void dec_nat_init(dec_nat *a);
void dec_nat_free(dec_nat *a, const dec_allocator *alloc);
int dec_nat_reserve(dec_nat *a, size_t count, const dec_allocator *alloc);
int dec_nat_set_u64(dec_nat *a, uint64_t value);
int dec_nat_copy(dec_nat *dst, const dec_nat *src, const dec_allocator *alloc);
void dec_nat_move(dec_nat *dst, dec_nat *src, const dec_allocator *alloc);
int dec_nat_bits(const dec_nat *a, size_t *length);
/* In place: a = a * base + digit (return carry), or a /= base (return remainder).
 * Require base >= 2 and digit < base. Append a nonzero carry before using a. */
mp_limb_t dec_nat_mul_add_word(dec_nat *a, mp_limb_t base, mp_limb_t digit);
mp_limb_t dec_nat_div_word(dec_nat *a, mp_limb_t base);
int dec_nat_shl(dec_nat *out, const dec_nat *a, size_t shift, const dec_allocator *alloc);
int dec_nat_cmp(const dec_nat *a, const dec_nat *b);
int dec_nat_add(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc);
/* Precondition: a >= b. */
int dec_nat_sub(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc);
int dec_nat_mul(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc);
int dec_nat_square(dec_nat *dst, const dec_nat *a, const dec_allocator *alloc);
/* Preconditions: b != 0, q != r. Either output may alias either input. */
int dec_nat_divmod(dec_nat *q, dec_nat *r, const dec_nat *a, const dec_nat *b,
                   const dec_allocator *alloc);
/* Nonempty ASCII digits in ordinary most-significant-first order. No sign,
 * whitespace or exponent. The text must not overlap dst's limb storage. */
int dec_nat_from_digits(dec_nat *dst, const char *text, size_t len,
                        const dec_allocator *alloc);
/* Allocates a new NUL-terminated string (zero is "0"). On success the caller
 * owns *text and releases it with alloc->deallocate; any previous *text remains
 * caller-owned. Both outputs are unchanged on failure. len excludes the NUL. */
int dec_nat_to_digits(const dec_nat *a, char **text, size_t *len,
                      const dec_allocator *alloc);

#ifdef __cplusplus
}
#endif

#endif
