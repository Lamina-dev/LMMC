#include <lmmc/decimal_digits.h>
#include "decimal_internal.h"
#include <lmmp/lmmpn.h>

#include <limits.h>

static int invalid(lmmc_decimal_t *out, uint32_t *status) {
    dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
    return 1;
}

/* These operations require exponent zero, not merely a numerical integer. */
static int get_count(const lmmc_decimal_t *a, uint64_t limit, int64_t *count) {
    uint64_t n;
    if (a->kind != LMMC_DECIMAL_FINITE || a->exponent != 0 ||
        a->coefficient.len > 1) return 0;
    n = a->coefficient.len ? a->coefficient.limbs[0] : 0;
    if (n > limit) return 0;
    *count = a->negative ? -(int64_t)n : (int64_t)n;
    return 1;
}

int lmmc_decimal_logb_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat exponent, extra;
    uint64_t magnitude;
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        dec_special(out, LMMC_DECIMAL_INFINITY, 0, 0, status);
        return 1;
    }
    if (!a->coefficient.len) {
        dec_special(out, LMMC_DECIMAL_INFINITY, 1, LMMC_DECIMAL_DIVISION_BY_ZERO, status);
        return 1;
    }
    dec_value_init(&tmp, &out->allocator);
    dec_nat_init(&exponent);
    dec_nat_init(&extra);
    magnitude = a->exponent < 0 ? UINT64_C(0) - (uint64_t)a->exponent : (uint64_t)a->exponent;
    dec_nat_set_u64(&exponent, magnitude);
    dec_nat_set_u64(&extra, (uint64_t)(a->digits - 1));
    if (a->exponent >= 0) {
        ret = dec_nat_add(&tmp.coefficient, &exponent, &extra, &tmp.allocator);
    } else if (dec_nat_cmp(&exponent, &extra) > 0) {
        tmp.negative = 1;
        ret = dec_nat_sub(&tmp.coefficient, &exponent, &extra, &tmp.allocator);
    } else {
        ret = dec_nat_sub(&tmp.coefficient, &extra, &exponent, &tmp.allocator);
    }
    if (ret) ret = dec_finish(&tmp, 0, ctx, status);
    if (ret) dec_value_move(out, &tmp);
    else *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_scaleb_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                          const lmmc_decimal_t *count,
                          const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    int64_t n;
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, count, NULL, ctx, status);
    if (ret) return ret > 0;
    if (!get_count(count, 2 * (uint64_t)(ctx->emax + ctx->precision), &n))
        return invalid(out, status);
    if (a->kind == LMMC_DECIMAL_INFINITY) return dec_value_copy(out, a, status);
    dec_value_init(&tmp, &out->allocator);
    ret = dec_value_copy(&tmp, a, status);
    if (ret) {
        if (n > 0 && a->exponent > INT64_MAX - n) tmp.exponent = INT64_MAX;
        else if (n < 0 && a->exponent < INT64_MIN - n) tmp.exponent = INT64_MIN;
        else tmp.exponent = a->exponent + n;
        ret = dec_finish(&tmp, 0, ctx, status);
        if (ret) dec_value_move(out, &tmp);
    }
    dec_value_clear(&tmp);
    return ret;
}

static int cap(dec_nat *out, const dec_nat *a, size_t digits, uint64_t precision,
               const dec_allocator *alloc) {
    dec_nat power, quotient, remainder;
    int ret;
    if (!precision || !a->len) return dec_nat_set_u64(out, 0);
    if ((uint64_t)digits <= precision) return dec_nat_copy(out, a, alloc);
    dec_nat_init(&power);
    dec_nat_init(&quotient);
    dec_nat_init(&remainder);
    ret = dec_nat_pow_u32(&power, 10, precision, alloc) &&
        dec_nat_divmod(&quotient, &remainder, a, &power, alloc);
    if (ret) dec_nat_move(out, &remainder, alloc);
    dec_nat_free(&power, alloc);
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&remainder, alloc);
    return ret;
}

static int shift(lmmc_decimal_t *out, const lmmc_decimal_t *a, int64_t n,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat field;
    uint64_t precision = (uint64_t)ctx->precision;
    int discarded, half, ret = 0;
    if (!a->coefficient.len) return dec_value_copy(out, a, status);
    dec_value_init(&tmp, &out->allocator);
    dec_nat_init(&field);
    tmp.negative = a->negative;
    tmp.exponent = a->exponent;
    if (n >= 0) {
        if (!cap(&tmp.coefficient, &a->coefficient, a->digits,
                 precision - (uint64_t)n, &tmp.allocator) ||
            !dec_nat_mul_pow10(&tmp.coefficient, &tmp.coefficient, (uint64_t)n,
                              &tmp.allocator)) goto done;
    } else {
        if (!cap(&field, &a->coefficient, a->digits, precision, &tmp.allocator) ||
            !dec_nat_div_pow10(&tmp.coefficient, &field, (uint64_t)-n,
                              &discarded, &half, &tmp.allocator)) goto done;
    }
    if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, &tmp.allocator)) goto done;
    dec_value_move(out, &tmp);
    ret = 1;
done:
    dec_nat_free(&field, &tmp.allocator);
    dec_value_clear(&tmp);
    if (!ret) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return ret;
}

int lmmc_decimal_shift_n_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           int64_t count, const lmmc_decimal_context_t *ctx,
                           uint32_t *status) {
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY) return dec_value_copy(out, a, status);
    if (count > ctx->precision || count < -ctx->precision) return invalid(out, status);
    return shift(out, a, count, ctx, status);
}

int lmmc_decimal_shift_left_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                              uint64_t count, uint32_t *status) {
    lmmc_decimal_t tmp;
    int ret;
    if (a->kind != LMMC_DECIMAL_FINITE) return invalid(out, status);
    if (!a->coefficient.len || !count) return dec_value_copy(out, a, status);
    if (count > SIZE_MAX - a->digits) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    dec_value_init(&tmp, &out->allocator);
    tmp.negative = a->negative;
    tmp.exponent = a->exponent;
    tmp.digits = a->digits + (size_t)count;
    ret = dec_nat_mul_pow10(&tmp.coefficient, &a->coefficient, count, &tmp.allocator);
    if (ret) dec_value_move(out, &tmp);
    else *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_shift_right_inplace_q(lmmc_decimal_t *value, int *round_digit,
                                       uint64_t count, uint32_t *status) {
    dec_nat *a = &value->coefficient;
    uint64_t left = count, divisor, remainder = 0;
    int sticky = 0, rnd = 0;
    if (value->kind != LMMC_DECIMAL_FINITE) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    if (!a->len || !count) {
        *round_digit = 0;
        return 1;
    }
    if (count > (uint64_t)value->digits) {
        a->len = 0;
        value->digits = 1;
        *round_digit = 1;
        return 1;
    }
    while (left) {
        unsigned chunk = left > 19 ? 19 : (unsigned)left;
        divisor = UINT64_C(10000000000000000000);
        if (chunk != 19) {
            divisor = 1;
            for (unsigned i = 0; i < chunk; ++i) divisor *= 10;
        }
        remainder = lmmp_div_1_(a->limbs, a->limbs, (mp_size_t)a->len, divisor);
        while (a->len && !a->limbs[a->len - 1]) --a->len;
        left -= chunk;
        if (left) sticky |= remainder != 0;
    }
    divisor /= 10;
    rnd = (int)(remainder / divisor);
    sticky |= remainder % divisor != 0;
    if ((rnd == 0 || rnd == 5) && sticky) ++rnd;
    value->digits = count < (uint64_t)value->digits ? value->digits - (size_t)count : 1;
    *round_digit = rnd;
    return 1;
}

int lmmc_decimal_shift_right_q(lmmc_decimal_t *out, int *round_digit,
                               const lmmc_decimal_t *a, uint64_t count,
                               uint32_t *status) {
    lmmc_decimal_t tmp;
    int ret, rnd;
    if (a->kind != LMMC_DECIMAL_FINITE) {
        *round_digit = 0;
        return invalid(out, status);
    }
    if (out == a)
        return lmmc_decimal_shift_right_inplace_q(out, round_digit, count, status);
    if (!a->coefficient.len || !count) {
        ret = dec_value_copy(out, a, status);
        if (ret) *round_digit = 0;
        return ret;
    }
    if (count > (uint64_t)a->digits) {
        dec_value_init(&tmp, &out->allocator);
        tmp.negative = a->negative;
        tmp.exponent = a->exponent;
        dec_value_move(out, &tmp);
        *round_digit = 1;
        return 1;
    }
    dec_value_init(&tmp, &out->allocator);
    ret = dec_value_copy(&tmp, a, status);
    if (ret) {
        ret = lmmc_decimal_shift_right_inplace_q(&tmp, &rnd, count, status);
        if (ret) {
            dec_value_move(out, &tmp);
            *round_digit = rnd;
        }
    }
    dec_value_clear(&tmp);
    return ret;
}

