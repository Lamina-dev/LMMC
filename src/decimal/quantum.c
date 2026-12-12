#include <lmmc/decimal_quantum.h>
#include <lmmc/decimal_compare.h>
#include "quantum_internal.h"

static int invalid(lmmc_decimal_t *out, uint32_t *status) {
    dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
    return 1;
}

static int64_t adjusted(const lmmc_decimal_t *a) {
    uint64_t extra = (uint64_t)(a->digits - 1);
    if (extra > (uint64_t)INT64_MAX ||
        a->exponent > INT64_MAX - (int64_t)extra) return INT64_MAX;
    return a->exponent + (int64_t)extra;
}

/* Owned temporary, finite input. Unlike significant-digit rounding, a carry
 * stays at the requested exponent; quantize subsequently checks its size. */
static int fixed_exponent(lmmc_decimal_t *tmp, const lmmc_decimal_t *a,
                           int64_t exponent, int round, uint32_t *flags) {
    int nonzero = 0, half = -1;
    dec_nat one;
    tmp->negative = a->negative;
    tmp->exponent = exponent;
    if (!a->coefficient.len) return 1;
    if (a->exponent >= exponent) {
        if (!dec_nat_mul_pow10(&tmp->coefficient, &a->coefficient,
                               (uint64_t)a->exponent - (uint64_t)exponent,
                               &tmp->allocator)) return 0;
    } else {
        if (!dec_nat_div_pow10(&tmp->coefficient, &a->coefficient,
                               (uint64_t)exponent - (uint64_t)a->exponent,
                               &nonzero, &half, &tmp->allocator)) return 0;
        *flags |= LMMC_DECIMAL_ROUNDED;
        if (nonzero) *flags |= LMMC_DECIMAL_INEXACT;
        if (dec_round_increment(tmp, nonzero, half, round)) {
            dec_nat_init(&one);
            dec_nat_set_u64(&one, 1);
            if (!dec_nat_add(&tmp->coefficient, &tmp->coefficient, &one,
                             &tmp->allocator)) return 0;
        }
    }
    return dec_nat_decimal_digits(&tmp->coefficient, &tmp->digits, &tmp->allocator);
}

static int fits_exponent(const lmmc_decimal_t *a, int64_t exponent, uint64_t limit) {
    uint64_t digits = (uint64_t)a->digits, shift;
    if (!a->coefficient.len) return 1;
    if (a->exponent >= exponent) {
        shift = (uint64_t)a->exponent - (uint64_t)exponent;
        return digits <= limit && shift <= limit - digits;
    }
    shift = (uint64_t)exponent - (uint64_t)a->exponent;
    return shift >= digits || digits - shift <= limit;
}

int lmmc_decimal_quantize_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                            const lmmc_decimal_t *b,
                            const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int ret;
    int64_t exponent = b->exponent, etiny;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY) {
        if (a->kind == b->kind) return dec_value_copy(out, a, status);
        return invalid(out, status);
    }
    etiny = ctx->emin - ctx->precision + 1;
    if (exponent < etiny || exponent > ctx->emax ||
        !fits_exponent(a, exponent, (uint64_t)ctx->precision)) return invalid(out, status);
    dec_value_init(&tmp, &out->allocator);
    ret = fixed_exponent(&tmp, a, exponent, ctx->round, &flags);
    if (!ret) goto done;
    if ((uint64_t)tmp.digits > (uint64_t)ctx->precision || adjusted(&tmp) > ctx->emax) {
        dec_value_clear(&tmp);
        return invalid(out, status);
    }
    /* The fixed exponent is already >= etiny. Finalization can mark an exact
     * subnormal or clamp, but must not inherit the fixed rounding's inexactness. */
    ret = dec_finish(&tmp, 0, ctx, &flags);
    if (ret) {
        dec_value_move(out, &tmp);
        *status |= flags & ~LMMC_DECIMAL_UNDERFLOW;
    }
done:
    dec_value_clear(&tmp);
    if (!ret) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return ret;
}

static int rescale(lmmc_decimal_t *out, const lmmc_decimal_t *a, int64_t exponent,
                    int formatting, const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int ret;
    int64_t minimum = LMMC_DECIMAL_MIN_ETINY;
    if (!check_context(out, ctx, status)) return 1;
    if (formatting) minimum -= LMMC_DECIMAL_MAX_PRECISION;
    if (exponent < minimum || exponent > LMMC_DECIMAL_MAX_EMAX + 1)
        return invalid(out, status);
    if (a->kind != LMMC_DECIMAL_FINITE) return dec_value_copy(out, a, status);
    if (a->exponent >= exponent &&
        !fits_exponent(a, exponent, (uint64_t)LMMC_DECIMAL_MAX_PRECISION + 1))
        return invalid(out, status);
    dec_value_init(&tmp, &out->allocator);
    ret = fixed_exponent(&tmp, a, exponent, ctx->round, &flags);
    if (ret) {
        if (tmp.coefficient.len && adjusted(&tmp) < ctx->emin)
            flags |= LMMC_DECIMAL_SUBNORMAL;
        dec_value_move(out, &tmp);
        *status |= flags;
    } else {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
    }
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_rescale_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           int64_t exponent, const lmmc_decimal_context_t *ctx,
                           uint32_t *status) {
    return rescale(out, a, exponent, 0, ctx, status);
}

int dec_rescale_fmt(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                    int64_t exponent, const lmmc_decimal_context_t *ctx,
                    uint32_t *status) {
    return rescale(out, a, exponent, 1, ctx, status);
}

int lmmc_decimal_same_quantum(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    if (a->kind != LMMC_DECIMAL_FINITE || b->kind != LMMC_DECIMAL_FINITE)
        return (a->kind >= LMMC_DECIMAL_QUIET_NAN && b->kind >= LMMC_DECIMAL_QUIET_NAN) ||
            (a->kind == LMMC_DECIMAL_INFINITY && b->kind == LMMC_DECIMAL_INFINITY);
    return a->exponent == b->exponent;
}

int lmmc_decimal_reduce_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                          const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    size_t zeros;
    uint64_t shift;
    int nonzero, half, ret;
    int64_t maximum;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    dec_value_init(&tmp, &out->allocator);
    if (!dec_value_copy(&tmp, a, &flags) || !dec_finish(&tmp, 0, ctx, &flags)) goto fail;
    if (tmp.kind == LMMC_DECIMAL_FINITE) {
        if (!tmp.coefficient.len) {
            tmp.exponent = 0;
        } else {
            maximum = ctx->clamp ? ctx->emax - ctx->precision + 1 : ctx->emax;
            if (!dec_nat_trailing_zeros(&tmp.coefficient, &zeros, &tmp.allocator)) goto fail;
            shift = (uint64_t)(maximum - tmp.exponent);
            if (shift > (uint64_t)zeros) shift = (uint64_t)zeros;
            if (shift) {
                if (!dec_nat_div_pow10(&tmp.coefficient, &tmp.coefficient, shift,
                                       &nonzero, &half, &tmp.allocator)) goto fail;
                tmp.exponent += (int64_t)shift;
                tmp.digits -= (size_t)shift;
            }
        }
    }
    dec_value_move(out, &tmp);
    *status |= flags;
    return 1;
fail:
    dec_value_clear(&tmp);
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return 0;
}

enum { INT_EXACT, INT_SILENT, INT_FLOOR, INT_CEIL, INT_TRUNC };

static int integral(lmmc_decimal_t *out, const lmmc_decimal_t *a, int action,
                     const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int ret, round = ctx->round;
    if (!check_context(out, ctx, status)) return 1;
    if (action >= INT_FLOOR && a->kind != LMMC_DECIMAL_FINITE) return invalid(out, status);
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY || a->exponent >= 0)
        return dec_value_copy(out, a, status);
    if (action == INT_FLOOR) round = LMMC_DECIMAL_ROUND_FLOOR;
    else if (action == INT_CEIL) round = LMMC_DECIMAL_ROUND_CEILING;
    else if (action == INT_TRUNC) round = LMMC_DECIMAL_ROUND_DOWN;
    dec_value_init(&tmp, &out->allocator);
    ret = fixed_exponent(&tmp, a, 0, round, &flags);
    if (ret) {
        dec_value_move(out, &tmp);
        if (action == INT_EXACT) *status |= flags;
    } else {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
    }
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_round_to_intx_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return integral(out, a, INT_EXACT, ctx, status);
}
int lmmc_decimal_round_to_int_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                                const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return integral(out, a, INT_SILENT, ctx, status);
}
int lmmc_decimal_floor_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return integral(out, a, INT_FLOOR, ctx, status);
}
int lmmc_decimal_ceil_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return integral(out, a, INT_CEIL, ctx, status);
}
int lmmc_decimal_trunc_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return integral(out, a, INT_TRUNC, ctx, status);
}

static int next(lmmc_decimal_t *out, const lmmc_decimal_t *a, int direction,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_context_t work = *ctx;
    lmmc_decimal_t tmp, tiny;
    uint32_t flags = 0;
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    dec_value_init(&tmp, &out->allocator);
    dec_value_init(&tiny, &out->allocator);
    dec_nat_set_u64(&tiny.coefficient, 1);
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        if (a->negative == (direction < 0)) {
            ret = dec_value_copy(&tmp, a, &flags);
        } else {
            dec_nat_set_u64(&tmp.coefficient, 1);
            ret = dec_nat_mul_pow10(&tmp.coefficient, &tmp.coefficient,
                                    (uint64_t)ctx->precision, &tmp.allocator) &&
                dec_nat_sub(&tmp.coefficient, &tmp.coefficient, &tiny.coefficient,
                             &tmp.allocator);
            tmp.digits = (size_t)ctx->precision;
            tmp.exponent = ctx->emax - ctx->precision + 1;
            tmp.negative = a->negative;
        }
    } else {
        work.round = direction < 0 ? LMMC_DECIMAL_ROUND_FLOOR : LMMC_DECIMAL_ROUND_CEILING;
        ret = dec_value_copy(&tmp, a, &flags) && dec_finish(&tmp, 0, &work, &flags);
        if (ret && !(flags & (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ERRORS))) {
            flags = 0;
            tiny.exponent = ctx->emin - ctx->precision;
            tiny.negative = direction < 0;
            ret = lmmc_decimal_add_q(&tmp, a, &tiny, &work, &flags);
        }
    }
    if (ret) {
        dec_value_move(out, &tmp);
        *status |= flags & LMMC_DECIMAL_ERRORS;
    } else {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
    }
    dec_value_clear(&tmp);
    dec_value_clear(&tiny);
    return ret;
}

int lmmc_decimal_next_minus_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                              const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return next(out, a, -1, ctx, status);
}
int lmmc_decimal_next_plus_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                             const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return next(out, a, 1, ctx, status);
}

int lmmc_decimal_next_toward_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                               const lmmc_decimal_t *b,
                               const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int ret, order;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) return ret > 0;
    if (!lmmc_decimal_order_q(&order, a, b, status)) return 0;
    dec_value_init(&tmp, &out->allocator);
    if (!order) {
        ret = dec_value_copy(&tmp, a, &flags);
        tmp.negative = b->negative;
    } else {
        ret = next(&tmp, a, order < 0 ? 1 : -1, ctx, &flags);
        if (ret && tmp.kind == LMMC_DECIMAL_INFINITY) {
            flags |= LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT;
        } else if (ret && tmp.kind == LMMC_DECIMAL_FINITE && adjusted(&tmp) < ctx->emin) {
            flags |= LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_SUBNORMAL |
                LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT;
            if (!tmp.coefficient.len) flags |= LMMC_DECIMAL_CLAMPED;
        }
    }
    if (ret) dec_value_move(out, &tmp);
    *status |= flags;
    dec_value_clear(&tmp);
    return ret;
}
