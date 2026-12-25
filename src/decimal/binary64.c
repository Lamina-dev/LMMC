#include <lmmc/decimal_binary64.h>
#include "decimal_internal.h"

#include <float.h>
#include <lmmp/lmmpn.h>
#include <string.h>

_Static_assert(sizeof(double) == sizeof(uint64_t) && FLT_RADIX == 2 &&
               DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021,
               "The native real ABI requires IEEE 754 binary64");

int lmmc_decimal_import_binary64_q(lmmc_decimal_t *out, double value,
                                   uint32_t *status) {
    uint64_t bits, mantissa;
    unsigned encoded_exponent;
    int exponent, ok = 0;
    lmmc_decimal_t tmp;
    dec_nat power;
    memcpy(&bits, &value, sizeof(bits));
    encoded_exponent = (unsigned)((bits >> 52) & UINT64_C(0x7ff));
    if (encoded_exponent == 0x7ff) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    dec_value_init(&tmp, &out->allocator);
    dec_nat_init(&power);
    tmp.negative = (int)(bits >> 63);
    mantissa = bits & UINT64_C(0x000fffffffffffff);
    exponent = -1074;
    if (encoded_exponent) {
        mantissa |= UINT64_C(1) << 52;
        exponent = (int)encoded_exponent - 1023 - 52;
    }
    if (mantissa) {
        unsigned zeros = (unsigned)lmmp_tailing_zeros_(mantissa);
        mantissa >>= zeros;
        exponent += (int)zeros;
        dec_nat_set_u64(&tmp.coefficient, mantissa);
        if (exponent >= 0) {
            if (!dec_nat_shl(&tmp.coefficient, &tmp.coefficient,
                            (unsigned)exponent, &tmp.allocator)) goto done;
        } else {
            if (!dec_nat_pow_u32(&power, 5, (unsigned)-exponent, &tmp.allocator) ||
                !dec_nat_mul(&tmp.coefficient, &tmp.coefficient, &power,
                             &tmp.allocator)) goto done;
            tmp.exponent = exponent;
        }
        if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits,
                                    &tmp.allocator)) goto done;
    }
    dec_value_move(out, &tmp);
    ok = 1;
done:
    dec_nat_free(&power, &tmp.allocator);
    dec_value_clear(&tmp);
    if (!ok) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return ok;
}

/* Compare exponent + digits - 1 without overflowing signed exponent storage. */
static int adjusted_compare(const lmmc_decimal_t *value, int64_t bound) {
    uint64_t distance;
    size_t tail = value->digits - 1;
    if (value->exponent > bound) return 1;
    distance = (uint64_t)bound - (uint64_t)value->exponent;
    if (tail > distance) return 1;
    return tail < distance ? -1 : 0;
}

int lmmc_decimal_export_binary64_q(const lmmc_decimal_t *value, double *out,
                                   uint32_t *status) {
    const dec_allocator *allocator = &value->allocator;
    dec_nat n, d, scaled, quotient, remainder;
    size_t nbits, dbits, distance;
    uint64_t bits, significand;
    uint32_t flags = 0;
    int exponent, scale, comparison, ok = 0;
    if (value->kind != LMMC_DECIMAL_FINITE) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    bits = (uint64_t)value->negative << 63;
    if (!value->coefficient.len) {
        memcpy(out, &bits, sizeof(bits));
        return 1;
    }
    if (adjusted_compare(value, 308) > 0) {
        *status |= LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
        return 0;
    }
    if (adjusted_compare(value, -324) < 0) {
        *status |= LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
        return 0;
    }
    dec_nat_init(&n);
    dec_nat_init(&d);
    dec_nat_init(&scaled);
    dec_nat_init(&quotient);
    dec_nat_init(&remainder);
    dec_nat_set_u64(&d, 1);
    if (value->exponent >= 0) {
        if (!dec_nat_mul_pow10(&n, &value->coefficient, (uint64_t)value->exponent,
                               allocator)) goto allocation_failure;
    } else {
        if (!dec_nat_copy(&n, &value->coefficient, allocator) ||
            !dec_nat_mul_pow10(&d, &d, UINT64_C(0) - (uint64_t)value->exponent,
                               allocator)) goto allocation_failure;
    }
    if (!dec_nat_bits(&n, &nbits) || !dec_nat_bits(&d, &dbits)) goto allocation_failure;
    if (nbits >= dbits) {
        distance = nbits - dbits;
        if (distance > 1025) goto overflow;
        exponent = (int)distance;
        if (!dec_nat_shl(&scaled, &d, (unsigned)exponent, allocator)) goto allocation_failure;
        comparison = dec_nat_cmp(&n, &scaled);
    } else {
        distance = dbits - nbits;
        if (distance > 1076) goto underflow;
        exponent = -(int)distance;
        if (!dec_nat_shl(&scaled, &n, (unsigned)-exponent, allocator)) goto allocation_failure;
        comparison = dec_nat_cmp(&scaled, &d);
    }
    if (comparison < 0) --exponent;
    scale = exponent < -1022 ? 1074 : 52 - exponent;
    if (scale >= 0) {
        if (!dec_nat_shl(&n, &n, (unsigned)scale, allocator)) goto allocation_failure;
    } else if (!dec_nat_shl(&d, &d, (unsigned)-scale, allocator)) goto allocation_failure;
    if (!dec_nat_divmod(&quotient, &remainder, &n, &d, allocator)) goto allocation_failure;
    significand = quotient.len ? quotient.limbs[0] : 0;
    if (remainder.len) {
        flags |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
        if (!dec_nat_add(&scaled, &remainder, &remainder, allocator)) goto allocation_failure;
        comparison = dec_nat_cmp(&scaled, &d);
        if (comparison > 0 || (comparison == 0 && (significand & 1))) ++significand;
    }
    if (!significand) goto underflow;
    if (exponent < -1022) {
        if (significand < (UINT64_C(1) << 52)) {
            flags |= LMMC_DECIMAL_SUBNORMAL;
            if (flags & LMMC_DECIMAL_INEXACT) flags |= LMMC_DECIMAL_UNDERFLOW;
            bits |= significand;
        } else bits |= UINT64_C(1) << 52;
    } else {
        if (significand == (UINT64_C(1) << 53)) {
            significand >>= 1;
            ++exponent;
        }
        if (exponent > 1023) goto overflow;
        bits |= (uint64_t)(exponent + 1023) << 52;
        bits |= significand & UINT64_C(0x000fffffffffffff);
    }
    memcpy(out, &bits, sizeof(bits));
    ok = 1;
    goto done;
overflow:
    flags = LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
    goto done;
underflow:
    flags = LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
    goto done;
allocation_failure:
    flags = LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_nat_free(&n, allocator);
    dec_nat_free(&d, allocator);
    dec_nat_free(&scaled, allocator);
    dec_nat_free(&quotient, allocator);
    dec_nat_free(&remainder, allocator);
    *status |= flags;
    return ok;
}
