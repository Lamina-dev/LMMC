#include <lmmc/decimal_convert.h>
#include "decimal_internal.h"
#include <lmmp/lmmpn.h>

#include <string.h>

static uint32_t divide_word(dec_nat *a, uint32_t base) {
    uint32_t rem;
    if (!a->len) return 0;
    rem = (uint32_t)lmmp_div_1_(a->limbs, a->limbs, (mp_size_t)a->len, base);
    while (a->len && !a->limbs[a->len - 1]) --a->len;
    return rem;
}

static int multiply_add(dec_nat *a, uint32_t base, uint32_t digit,
                         const dec_allocator *alloc) {
    mp_limb_t carry;
    if (!a->len) return dec_nat_set_u64(a, digit);
    carry = lmmp_mul_1_(a->limbs, a->limbs, (mp_size_t)a->len, base);
    carry += lmmp_add_1_(a->limbs, a->limbs, (mp_size_t)a->len, digit);
    if (carry) {
        if (a->len == SIZE_MAX || !dec_nat_reserve(a, a->len + 1, alloc)) return 0;
        a->limbs[a->len++] = carry;
    }
    return 1;
}

int lmmc_decimal_from_triple_q(lmmc_decimal_t *out,
                               const lmmc_decimal_triple_t *triple,
                               uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat count;
    if ((triple->sign != 0 && triple->sign != 1) ||
        triple->kind < LMMC_DECIMAL_FINITE ||
        triple->kind > LMMC_DECIMAL_SIGNALING_NAN) goto invalid;
    if (triple->kind != LMMC_DECIMAL_FINITE && triple->exponent != 0) goto invalid;
    if (triple->kind == LMMC_DECIMAL_INFINITY && (triple->hi || triple->lo)) goto invalid;
    dec_value_init(&tmp, &out->allocator);
    tmp.coefficient.limbs[0] = triple->lo;
    tmp.coefficient.limbs[1] = triple->hi;
    tmp.coefficient.len = triple->hi ? 2 : triple->lo ? 1 : 0;
    tmp.kind = triple->kind;
    tmp.negative = triple->sign;
    tmp.exponent = triple->exponent;
    dec_nat_init(&count);
    /* Two inline limbs suffice, so this copy cannot allocate. */
    dec_nat_copy(&count, &tmp.coefficient, &tmp.allocator);
    tmp.digits = 0;
    while (count.len) {
        divide_word(&count, 10);
        ++tmp.digits;
    }
    if (tmp.kind == LMMC_DECIMAL_FINITE) {
        if (!tmp.digits) tmp.digits = 1;
        if (tmp.exponent < LMMC_DECIMAL_MIN_ETINY ||
            tmp.exponent > LMMC_DECIMAL_MAX_EMAX - (int64_t)tmp.digits + 1) {
            dec_value_clear(&tmp);
            goto invalid;
        }
    }
    dec_value_move(out, &tmp);
    dec_value_clear(&tmp);
    return 1;
invalid:
    dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_CONVERSION_SYNTAX, status);
    return 1;
}

int lmmc_decimal_to_triple_q(lmmc_decimal_triple_t *out,
                             const lmmc_decimal_t *value, uint32_t *status) {
    lmmc_decimal_triple_t tmp;
    if (value->coefficient.len > 2) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    tmp.kind = value->kind;
    tmp.sign = value->negative;
    tmp.lo = value->coefficient.len ? value->coefficient.limbs[0] : 0;
    tmp.hi = value->coefficient.len > 1 ? value->coefficient.limbs[1] : 0;
    tmp.exponent = value->kind == LMMC_DECIMAL_FINITE ? value->exponent : 0;
    *out = tmp;
    return 1;
}

static uint32_t array_digit(const void *data, size_t i, int wide) {
    return wide ? ((const uint32_t *)data)[i] : ((const uint16_t *)data)[i];
}

static int import_array(lmmc_decimal_t *out, const void *data, size_t count,
                         int sign, uint32_t base, int wide,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    size_t i;
    uint32_t flags = 0;
    int ret = 0;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    if (base < 2 || (!wide && base > 65536) || !count || (sign != 0 && sign != 1)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        return 1;
    }
    if (count > SIZE_MAX / (wide ? sizeof(uint32_t) : sizeof(uint16_t))) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    for (i = 0; i < count; ++i) {
        if (array_digit(data, i, wide) >= base) {
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
            return 1;
        }
    }
    dec_value_init(&tmp, &out->allocator);
    tmp.negative = sign;
    while (count && !array_digit(data, count - 1, wide)) --count;
    for (i = count; i; --i) {
        if (!multiply_add(&tmp.coefficient, base, array_digit(data, i - 1, wide),
                          &tmp.allocator)) goto done;
    }
    if (!dec_finish(&tmp, 0, ctx, &flags)) goto done;
    dec_value_move(out, &tmp);
    ret = 1;
done:
    dec_value_clear(&tmp);
    *status |= ret ? flags : LMMC_DECIMAL_MALLOC_ERROR;
    return ret;
}

/* 1 integer, 0 mathematical error, -1 allocation failure. */
static int integer_magnitude(dec_nat *out, const lmmc_decimal_t *value,
                              const dec_allocator *alloc) {
    int nonzero, half;
    if (value->kind != LMMC_DECIMAL_FINITE) return 0;
    if (!value->coefficient.len) return 1;
    if (value->exponent >= 0)
        return dec_nat_mul_pow10(out, &value->coefficient, (uint64_t)value->exponent, alloc) ? 1 : -1;
    if ((uint64_t)(-value->exponent) >= (uint64_t)value->digits) return 0;
    if (!dec_nat_div_pow10(out, &value->coefficient, (uint64_t)(-value->exponent),
                           &nonzero, &half, alloc)) return -1;
    return !nonzero;
}

static size_t export_array(void **data, size_t *capacity, uint32_t base,
                            const lmmc_decimal_t *value, int wide,
                            const dec_allocator *alloc, uint32_t *status) {
    union { uint16_t u16[64]; uint32_t u32[64]; } small;
    void *digits = wide ? (void *)small.u32 : (void *)small.u16;
    size_t cap = 64, count = 0, item = wide ? sizeof(uint32_t) : sizeof(uint16_t);
    int heap = 0, integer;
    dec_nat magnitude;
    dec_nat_init(&magnitude);
    if (base < 2 || (!wide && base > 65536)) goto invalid;
    if (*capacity > SIZE_MAX / item) goto malloc_error;
    integer = integer_magnitude(&magnitude, value, alloc);
    if (integer < 0) goto malloc_error;
    if (!integer) goto invalid;
    do {
        uint32_t digit;
        if (count == cap) {
            size_t next;
            if (cap > SIZE_MAX / 2) goto malloc_error;
            next = cap * 2;
            if (!heap) {
                void *p = lmmc_decimal_buffer_allocate(next, item, 0, alloc, status);
                if (!p) goto malloc_error;
                memcpy(p, digits, count * item);
                digits = p;
                cap = next;
                heap = 1;
            } else if (!lmmc_decimal_buffer_resize(&digits, &cap, next, item, 0,
                                                    alloc, status)) goto malloc_error;
        }
        digit = divide_word(&magnitude, base);
        if (wide) ((uint32_t *)digits)[count] = digit;
        else ((uint16_t *)digits)[count] = (uint16_t)digit;
        ++count;
    } while (magnitude.len);
    if (count > *capacity) {
        void *next = digits;
        size_t next_cap = cap;
        if (!heap) {
            next = lmmc_decimal_buffer_allocate(count, item, 0, alloc, status);
            if (!next) goto malloc_error;
            memcpy(next, digits, count * item);
            next_cap = count;
        }
        lmmc_decimal_buffer_free(*data, alloc);
        *data = next;
        *capacity = next_cap;
        heap = 0;
    } else memcpy(*data, digits, count * item);
    goto done;
invalid:
    *status |= LMMC_DECIMAL_INVALID_OPERATION;
    count = SIZE_MAX;
    goto done;
malloc_error:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    count = SIZE_MAX;
done:
    if (heap) lmmc_decimal_buffer_free(digits, alloc);
    dec_nat_free(&magnitude, alloc);
    return count;
}

size_t lmmc_decimal_size_in_base_q(const lmmc_decimal_t *value, uint32_t base,
                                   const lmmc_decimal_allocator_t *allocator,
                                   uint32_t *status) {
    dec_allocator alloc = allocator ? *allocator : lmmc_decimal_allocator_default();
    dec_nat magnitude;
    size_t count = 0;
    int integer;
    if (base < 2) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return SIZE_MAX;
    }
    dec_nat_init(&magnitude);
    integer = integer_magnitude(&magnitude, value, &alloc);
    if (integer <= 0) {
        *status |= integer < 0 ? LMMC_DECIMAL_MALLOC_ERROR : LMMC_DECIMAL_INVALID_OPERATION;
        count = SIZE_MAX;
    } else do {
        if (count == SIZE_MAX - 1) {
            *status |= LMMC_DECIMAL_MALLOC_ERROR;
            count = SIZE_MAX;
            break;
        }
        ++count;
        divide_word(&magnitude, base);
    } while (magnitude.len);
    dec_nat_free(&magnitude, &alloc);
    return count;
}

#define ARRAY_INTERFACE(bits, wide) \
int lmmc_decimal_import_u##bits##_q(lmmc_decimal_t *out, const uint##bits##_t *data, \
    size_t count, int sign, uint32_t base, const lmmc_decimal_context_t *ctx, uint32_t *status) { \
    return import_array(out, data, count, sign, base, wide, ctx, status); \
} \
size_t lmmc_decimal_export_u##bits##_q(uint##bits##_t **data, size_t *capacity, \
    uint32_t base, const lmmc_decimal_t *value, \
    const lmmc_decimal_allocator_t *allocator, uint32_t *status) { \
    dec_allocator alloc = allocator ? *allocator : lmmc_decimal_allocator_default(); \
    void *block = *data; \
    size_t count = export_array(&block, capacity, base, value, wide, &alloc, status); \
    if (count != SIZE_MAX) *data = block; \
    return count; \
}
ARRAY_INTERFACE(16, 0)
ARRAY_INTERFACE(32, 1)
#undef ARRAY_INTERFACE
