#include "decimal_internal.h"

static int64_t adjusted_exponent(const lmmc_decimal_t *value) {
    uint64_t extra = (uint64_t)(value->digits - 1);
    if (extra > (uint64_t)INT64_MAX) return INT64_MAX;
    if (value->exponent > INT64_MAX - (int64_t)extra) return INT64_MAX;
    return value->exponent + (int64_t)extra;
}

int dec_round_increment(const lmmc_decimal_t *value, int nonzero, int half,
                         int round) {
    size_t i;
    unsigned last = 0;
    if (!nonzero) return 0;
    switch (round) {
    case LMMC_DECIMAL_ROUND_UP:
        return 1;
    case LMMC_DECIMAL_ROUND_CEILING:
        return !value->negative;
    case LMMC_DECIMAL_ROUND_FLOOR:
        return value->negative;
    case LMMC_DECIMAL_ROUND_HALF_UP:
        return half >= 0;
    case LMMC_DECIMAL_ROUND_HALF_DOWN:
        return half > 0;
    case LMMC_DECIMAL_ROUND_HALF_EVEN:
        return half > 0 || (half == 0 && value->coefficient.len &&
                            (value->coefficient.limbs[0] & 1));
    case LMMC_DECIMAL_ROUND_05UP:
        /* The coefficient uses binary limbs: 2^64 == 6 (mod 10). */
        for (i = value->coefficient.len; i; --i)
            last = (last * 6 + (unsigned)(value->coefficient.limbs[i - 1] % 10)) % 10;
        return last == 0 || last == 5;
    default:
        return 0;
    }
}

static int overflow(lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx,
                     uint32_t *flags) {
    int finite = ctx->round == LMMC_DECIMAL_ROUND_DOWN ||
        ctx->round == LMMC_DECIMAL_ROUND_05UP ||
        (ctx->round == LMMC_DECIMAL_ROUND_CEILING && value->negative) ||
        (ctx->round == LMMC_DECIMAL_ROUND_FLOOR && !value->negative);
    if (finite) {
        dec_nat one;
        dec_nat_init(&one);
        dec_nat_set_u64(&one, 1);
        if (!dec_nat_mul_pow10(&value->coefficient, &one, (uint64_t)ctx->precision,
                               &value->allocator) ||
            !dec_nat_sub(&value->coefficient, &value->coefficient, &one,
                          &value->allocator)) return 0;
        value->digits = (size_t)ctx->precision;
        value->exponent = ctx->emax - ctx->precision + 1;
    } else {
        dec_special(value, LMMC_DECIMAL_INFINITY, value->negative, 0, flags);
    }
    *flags |= LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
    return 1;
}

static int finish_nan(lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx) {
    uint64_t precision = (uint64_t)(ctx->precision - ctx->clamp);
    dec_nat divisor, quotient, remainder;
    int ok;
    if (!value->coefficient.len) {
        value->digits = 0;
        return 1;
    }
    if (!dec_nat_decimal_digits(&value->coefficient, &value->digits, &value->allocator)) return 0;
    if ((uint64_t)value->digits <= precision) return 1;
    if (!precision) {
        dec_nat_free(&value->coefficient, &value->allocator);
        value->digits = 0;
        return 1;
    }
    dec_nat_init(&divisor);
    dec_nat_init(&quotient);
    dec_nat_init(&remainder);
    dec_nat_set_u64(&divisor, 1);
    ok = dec_nat_mul_pow10(&divisor, &divisor, precision, &value->allocator) &&
        dec_nat_divmod(&quotient, &remainder, &value->coefficient, &divisor, &value->allocator);
    if (ok) {
        dec_nat_move(&value->coefficient, &remainder, &value->allocator);
        ok = dec_nat_decimal_digits(&value->coefficient, &value->digits, &value->allocator);
        if (!value->coefficient.len) value->digits = 0;
    }
    dec_nat_free(&divisor, &value->allocator);
    dec_nat_free(&quotient, &value->allocator);
    dec_nat_free(&remainder, &value->allocator);
    return ok;
}

int dec_finish(lmmc_decimal_t *value, int sticky,
               const lmmc_decimal_context_t *ctx, uint32_t *status) {
    uint32_t flags = 0;
    uint64_t shift = 0, tiny_shift = 0;
    int64_t adjusted, etiny, etop;
    int nonzero = 0, half = -1, subnormal;
    dec_nat one;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(value, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    if (value->kind != LMMC_DECIMAL_FINITE) {
        if (value->kind != LMMC_DECIMAL_INFINITY && !finish_nan(value, ctx)) goto malloc_error;
        return 1;
    }
    if (!dec_nat_decimal_digits(&value->coefficient, &value->digits, &value->allocator)) goto malloc_error;
    etiny = ctx->emin - ctx->precision + 1;
    etop = ctx->emax - ctx->precision + 1;
    if (!value->coefficient.len && !sticky) {
        int64_t top = ctx->clamp ? etop : ctx->emax;
        if (value->exponent < etiny) {
            value->exponent = etiny;
            flags |= LMMC_DECIMAL_CLAMPED;
        } else if (value->exponent > top) {
            value->exponent = top;
            flags |= LMMC_DECIMAL_CLAMPED;
        }
        *status |= flags;
        return 1;
    }
    adjusted = adjusted_exponent(value);
    if (adjusted > ctx->emax) {
        if (!overflow(value, ctx, &flags)) goto malloc_error;
        *status |= flags;
        return 1;
    }
    subnormal = adjusted < ctx->emin;
    if (subnormal) flags |= LMMC_DECIMAL_SUBNORMAL;
    if ((uint64_t)value->digits > (uint64_t)ctx->precision)
        shift = (uint64_t)value->digits - (uint64_t)ctx->precision;
    if (value->exponent < etiny) {
        tiny_shift = (uint64_t)etiny - (uint64_t)value->exponent;
        if (tiny_shift > shift) shift = tiny_shift;
    }
    if (shift) {
        if (!dec_nat_div_pow10(&value->coefficient, &value->coefficient, shift,
                               &nonzero, &half, &value->allocator)) goto malloc_error;
        if (shift == tiny_shift) value->exponent = etiny;
        else value->exponent += (int64_t)shift;
        flags |= LMMC_DECIMAL_ROUNDED;
    }
    if (sticky) {
        nonzero = 1;
        if (half == 0) half = 1;
        flags |= LMMC_DECIMAL_ROUNDED;
    }
    if (nonzero) {
        flags |= LMMC_DECIMAL_INEXACT;
        if (subnormal) flags |= LMMC_DECIMAL_UNDERFLOW;
    }
    if (dec_round_increment(value, nonzero, half, ctx->round)) {
        dec_nat_init(&one);
        dec_nat_set_u64(&one, 1);
        if (!dec_nat_add(&value->coefficient, &value->coefficient, &one, &value->allocator)) goto malloc_error;
    }
    if (shift || nonzero) {
        if (!dec_nat_decimal_digits(&value->coefficient, &value->digits, &value->allocator)) goto malloc_error;
        if ((uint64_t)value->digits > (uint64_t)ctx->precision) {
            if (!dec_nat_div_pow10(&value->coefficient, &value->coefficient, 1,
                                   &nonzero, &half, &value->allocator)) goto malloc_error;
            ++value->exponent;
            --value->digits;
        }
    }
    if (adjusted_exponent(value) > ctx->emax) {
        if (!overflow(value, ctx, &flags)) goto malloc_error;
    } else if (!value->coefficient.len) {
        if (flags & LMMC_DECIMAL_INEXACT) flags |= LMMC_DECIMAL_CLAMPED;
    } else if (ctx->clamp && value->exponent > etop) {
        shift = (uint64_t)(value->exponent - etop);
        if (!dec_nat_mul_pow10(&value->coefficient, &value->coefficient, shift,
                               &value->allocator)) goto malloc_error;
        value->digits += (size_t)shift;
        value->exponent = etop;
        flags |= LMMC_DECIMAL_CLAMPED;
    }
    *status |= flags;
    return 1;
malloc_error:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return 0;
}
