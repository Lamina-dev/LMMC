#include <lmmc/decimal_inspect.h>
#include <lmmc/decimal_digits.h>
#include "decimal_internal.h"

#include <lmmp/lmmpn.h>

const char *lmmc_decimal_implementation(void) {
    return LMMC_DECIMAL_IMPLEMENTATION;
}

const char *lmmc_decimal_reference_contract(void) {
    return LMMC_DECIMAL_REFERENCE_CONTRACT;
}

static uint64_t hash_word(uint64_t hash, uint64_t word) {
    unsigned i;
    for (i = 0; i < 8; ++i) {
        hash = (hash ^ (word & UINT64_C(255))) * UINT64_C(1099511628211);
        word >>= 8;
    }
    return hash;
}

uint64_t lmmc_decimal_hash_representation(const lmmc_decimal_t *value) {
    uint64_t hash = UINT64_C(14695981039346656037);
    size_t i;
    hash = hash_word(hash, (uint64_t)value->kind);
    hash = hash_word(hash, (uint64_t)value->negative);
    hash = hash_word(hash, (uint64_t)value->exponent);
    hash = hash_word(hash, (uint64_t)value->coefficient.len);
    for (i = 0; i < value->coefficient.len; ++i)
        hash = hash_word(hash, value->coefficient.limbs[i]);
    return hash;
}

int lmmc_decimal_same_representation(const lmmc_decimal_t *left,
                                     const lmmc_decimal_t *right) {
    return left == right ||
        (left->kind == right->kind && left->negative == right->negative &&
         left->exponent == right->exponent &&
         dec_nat_cmp(&left->coefficient, &right->coefficient) == 0);
}

int lmmc_decimal_coefficient_bits_q(size_t *out, const lmmc_decimal_t *value,
                                    uint32_t *status) {
    if (value->kind != LMMC_DECIMAL_INFINITY && dec_nat_bits(&value->coefficient, out))
        return 1;
    *status |= LMMC_DECIMAL_INVALID_OPERATION;
    return 0;
}

lmmc_decimal_word_info_t lmmc_decimal_word_info(uint64_t word) {
    lmmc_decimal_word_info_t info;
    info.digits = dec_word_digits(word);
    info.lsd = (unsigned)(word % 10);
    info.odd = (int)(word & 1);
    info.msd = (unsigned)(word / dec_powers10[info.digits - 1]);
    return info;
}

unsigned lmmc_decimal_exponent_digits(int64_t exponent) {
    uint64_t magnitude = exponent < 0 ? UINT64_C(0) - (uint64_t)exponent : (uint64_t)exponent;
    return dec_word_digits(magnitude);
}

size_t lmmc_decimal_digits_to_size(size_t digits) {
    return digits / LMMC_DECIMAL_WORD_DIGITS + (digits % LMMC_DECIMAL_WORD_DIGITS != 0);
}

int lmmc_decimal_coefficient_info_q(lmmc_decimal_coefficient_info_t *out,
                                    const lmmc_decimal_t *value, uint32_t *status) {
    lmmc_decimal_coefficient_info_t info = {0, 0, 0, 0, 0, 1, 0};
    lmmc_decimal_t tmp;
    int ret, discarded;
    if (value->kind == LMMC_DECIMAL_INFINITY) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    info.words = lmmc_decimal_digits_to_size(value->digits);
    if (value->coefficient.len) {
        if (!dec_nat_trailing_zeros(&value->coefficient, &info.trailing_zeros,
                                    &value->allocator)) {
            *status |= LMMC_DECIMAL_MALLOC_ERROR;
            return 0;
        }
        info.zero = 0;
        info.odd = (int)(value->coefficient.limbs[0] & 1);
        info.lsd = (unsigned)lmmp_mod_1_(value->coefficient.limbs,
                                        (mp_size_t)value->coefficient.len, 10);
        if (value->digits <= LMMC_DECIMAL_WORD_DIGITS) {
            info.msword = value->coefficient.limbs[0];
        } else {
            dec_value_init(&tmp, &value->allocator);
            ret = dec_value_copy(&tmp, value, status);
            if (ret) {
                /* A NaN payload is an unsigned coefficient, not NaN arithmetic. */
                tmp.kind = LMMC_DECIMAL_FINITE;
                ret = lmmc_decimal_shift_right_inplace_q(&tmp, &discarded,
                    (uint64_t)((info.words - 1) * LMMC_DECIMAL_WORD_DIGITS), status);
                if (ret) info.msword = tmp.coefficient.limbs[0];
            }
            dec_value_clear(&tmp);
            if (!ret) return 0;
        }
        info.msd = lmmc_decimal_word_info(info.msword).msd;
    }
    *out = info;
    return 1;
}

int lmmc_decimal_adjusted_exponent_q(int64_t *out, const lmmc_decimal_t *value,
                                     uint32_t *status) {
    uint64_t extra, magnitude;
    int64_t exponent;
    if (value->kind != LMMC_DECIMAL_FINITE) goto invalid;
    extra = (uint64_t)(value->digits - 1);
    if (value->exponent >= 0) {
        if (extra > (uint64_t)(INT64_MAX - value->exponent)) goto invalid;
        exponent = value->exponent + (int64_t)extra;
    } else {
        magnitude = UINT64_C(0) - (uint64_t)value->exponent;
        if (extra >= magnitude) {
            extra -= magnitude;
            if (extra > (uint64_t)INT64_MAX) goto invalid;
            exponent = (int64_t)extra;
        } else {
            magnitude -= extra;
            exponent = -(int64_t)(magnitude - 1) - 1;
        }
    }
    *out = exponent;
    return 1;
invalid:
    *status |= LMMC_DECIMAL_INVALID_OPERATION;
    return 0;
}
