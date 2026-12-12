#include <lmmc/decimal_arithmetic.h>
#include "decimal_internal.h"

#include <limits.h>

/* Intermediate exponents can exceed int64_t before fused cancellation. */
typedef struct dec_exp {
    int high;
    uint64_t low;
} dec_exp;

static dec_exp exp_i64(int64_t n) {
    dec_exp e = {n < 0 ? -1 : 0, (uint64_t)n};
    return e;
}

static dec_exp exp_add(dec_exp a, dec_exp b) {
    dec_exp e;
    e.low = a.low + b.low;
    e.high = a.high + b.high + (e.low < a.low);
    return e;
}

static dec_exp exp_neg(dec_exp a) {
    dec_exp e = {-a.high - (a.low != 0), UINT64_C(0) - a.low};
    return e;
}

static dec_exp exp_sub(dec_exp a, dec_exp b) {
    return exp_add(a, exp_neg(b));
}

static dec_exp exp_size(size_t n) {
    dec_exp e = {0, (uint64_t)n};
    return e;
}

static int exp_cmp(dec_exp a, dec_exp b) {
    if (a.high != b.high) return a.high < b.high ? -1 : 1;
    return (a.low > b.low) - (a.low < b.low);
}

static dec_exp exp_min(dec_exp a, dec_exp b) {
    return exp_cmp(a, b) < 0 ? a : b;
}

static int64_t exp_narrow(dec_exp e) {
    if (e.high == 0) return (int64_t)e.low;
    return INT64_MIN + (int64_t)(e.low - (UINT64_C(1) << 63));
}

static int scale_up(dec_nat *out, const dec_nat *a, dec_exp power,
                    const dec_allocator *alloc) {
    if (!a->len) return dec_nat_set_u64(out, 0);
    if (power.high != 0) return 0;
    return dec_nat_mul_pow10(out, a, power.low, alloc);
}

static int scale_down(dec_nat *out, const dec_nat *a, dec_exp power,
                      int *sticky, const dec_allocator *alloc) {
    int half;
    if (power.high != 0) {
        *sticky = a->len != 0;
        return dec_nat_set_u64(out, 0);
    }
    return dec_nat_div_pow10(out, a, power.low, sticky, &half, alloc);
}

static int finish(lmmc_decimal_t *out, lmmc_decimal_t *tmp, dec_exp exponent,
                  int sticky, const lmmc_decimal_context_t *ctx, uint32_t *status) {
    if (exp_cmp(exponent, exp_i64(INT64_MAX)) > 0) {
        tmp->exponent = INT64_MAX;
    } else if (exp_cmp(exponent, exp_i64(INT64_MIN)) < 0) {
        int discarded;
        int64_t guard = ctx->emin - ctx->precision;
        if (!scale_down(&tmp->coefficient, &tmp->coefficient,
                        exp_sub(exp_i64(guard), exponent), &discarded, &tmp->allocator))
            goto fail;
        sticky |= discarded;
        tmp->exponent = guard;
        if (!tmp->coefficient.len && sticky) {
            dec_nat_set_u64(&tmp->coefficient, 1);
            --tmp->exponent;
        }
    } else {
        tmp->exponent = exp_narrow(exponent);
    }
    if (!dec_finish(tmp, sticky, ctx, status)) goto fail;
    dec_value_move(out, tmp);
    return 1;
fail:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return 0;
}

static int unary(lmmc_decimal_t *out, const lmmc_decimal_t *a, int operation,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
    if (ret) return ret > 0;
    dec_value_init(&tmp, &out->allocator);
    ret = dec_value_copy(&tmp, a, status);
    if (ret) {
        if (operation == 2) tmp.negative = 0;
        else if (a->kind == LMMC_DECIMAL_FINITE && !a->coefficient.len &&
                 ctx->round != LMMC_DECIMAL_ROUND_FLOOR) tmp.negative = 0;
        else if (operation == 1) tmp.negative ^= 1;
        ret = finish(out, &tmp, exp_i64(a->exponent), 0, ctx, status);
    }
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_plus_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return unary(out, a, 0, ctx, status);
}

int lmmc_decimal_minus_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return unary(out, a, 1, ctx, status);
}

int lmmc_decimal_abs_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return unary(out, a, 2, ctx, status);
}

static int add_finite(lmmc_decimal_t *out,
                      const lmmc_decimal_t *a, dec_exp ae, int an,
                      const lmmc_decimal_t *b, dec_exp be, int bn,
                      const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat x, y, one;
    dec_exp aa = exp_add(ae, exp_size(a->digits - 1));
    dec_exp ba = exp_add(be, exp_size(b->digits - 1));
    dec_exp e = exp_min(ae, be);
    int sticky = 0, order, ret = 0;
    dec_value_init(&tmp, &out->allocator);
    dec_nat_init(&x);
    dec_nat_init(&y);
    dec_nat_init(&one);
    if (!a->coefficient.len && !b->coefficient.len) {
        tmp.negative = an == bn ? an : ctx->round == LMMC_DECIMAL_ROUND_FLOOR;
        ret = finish(out, &tmp, e, 0, ctx, status);
        goto done;
    }
    if (!a->coefficient.len || (b->coefficient.len && exp_cmp(aa, ba) < 0)) {
        const lmmc_decimal_t *v = a;
        dec_exp t = ae;
        int n = an;
        a = b; b = v;
        ae = be; be = t;
        an = bn; bn = n;
        t = aa; aa = ba; ba = t;
    }
    /* A gap of at least two adjusted digits loses at most one leading digit
     * on subtraction. Keep the dominant operand exact and two extra guards;
     * only the smaller operand can then have a discarded fractional tail. */
    if (!b->coefficient.len || exp_cmp(exp_sub(aa, ba), exp_i64(2)) >= 0) {
        dec_exp cutoff = exp_sub(aa, exp_i64(ctx->precision + 2));
        cutoff = exp_min(cutoff, ae);
        if (exp_cmp(cutoff, e) > 0) e = cutoff;
    }
    if (!scale_up(&x, &a->coefficient, exp_sub(ae, e), &tmp.allocator)) goto fail;
    if (exp_cmp(be, e) < 0) {
        if (!scale_down(&y, &b->coefficient, exp_sub(e, be), &sticky, &tmp.allocator))
            goto fail;
    } else if (!scale_up(&y, &b->coefficient, exp_sub(be, e), &tmp.allocator)) {
        goto fail;
    }
    tmp.negative = an;
    if (an == bn) {
        if (!dec_nat_add(&tmp.coefficient, &x, &y, &tmp.allocator)) goto fail;
    } else {
        order = dec_nat_cmp(&x, &y);
        if (order >= 0) {
            if (!dec_nat_sub(&tmp.coefficient, &x, &y, &tmp.allocator)) goto fail;
            if (sticky) {
                /* x - (y + fraction) = (x-y-1) + (1-fraction). */
                dec_nat_set_u64(&one, 1);
                if (!dec_nat_sub(&tmp.coefficient, &tmp.coefficient, &one, &tmp.allocator))
                    goto fail;
            }
        } else {
            if (!dec_nat_sub(&tmp.coefficient, &y, &x, &tmp.allocator)) goto fail;
            tmp.negative = bn;
        }
        if (!tmp.coefficient.len && !sticky)
            tmp.negative = ctx->round == LMMC_DECIMAL_ROUND_FLOOR;
    }
    ret = finish(out, &tmp, e, sticky, ctx, status);
    goto done;
fail:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_nat_free(&one, &tmp.allocator);
    dec_nat_free(&y, &tmp.allocator);
    dec_nat_free(&x, &tmp.allocator);
    dec_value_clear(&tmp);
    return ret;
}

static int add(lmmc_decimal_t *out, const lmmc_decimal_t *a,
               const lmmc_decimal_t *b, int subtract,
               const lmmc_decimal_context_t *ctx, uint32_t *status) {
    int ret, bn = b->negative ^ subtract;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY) {
        if (a->kind == b->kind && a->negative != bn)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        else
            dec_special(out, LMMC_DECIMAL_INFINITY,
                        a->kind == LMMC_DECIMAL_INFINITY ? a->negative : bn, 0, status);
        return 1;
    }
    return add_finite(out, a, exp_i64(a->exponent), a->negative,
                      b, exp_i64(b->exponent), bn, ctx, status);
}

int lmmc_decimal_add_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return add(out, a, b, 0, ctx, status);
}

int lmmc_decimal_subtract_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                            const lmmc_decimal_t *b,
                            const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return add(out, a, b, 1, ctx, status);
}

static int invalid_product(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    return (a->kind == LMMC_DECIMAL_INFINITY &&
            b->kind == LMMC_DECIMAL_FINITE && !b->coefficient.len) ||
           (b->kind == LMMC_DECIMAL_INFINITY &&
            a->kind == LMMC_DECIMAL_FINITE && !a->coefficient.len);
}

int lmmc_decimal_multiply_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                            const lmmc_decimal_t *b,
                            const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    int ret;
    dec_exp e;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) return ret > 0;
    if (invalid_product(a, b)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        return 1;
    }
    if (a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY) {
        dec_special(out, LMMC_DECIMAL_INFINITY, a->negative ^ b->negative, 0, status);
        return 1;
    }
    dec_value_init(&tmp, &out->allocator);
    tmp.negative = a->negative ^ b->negative;
    e = exp_add(exp_i64(a->exponent), exp_i64(b->exponent));
    ret = a == b ? dec_nat_square(&tmp.coefficient, &a->coefficient, &tmp.allocator)
                 : dec_nat_mul(&tmp.coefficient, &a->coefficient, &b->coefficient, &tmp.allocator);
    if (ret) ret = finish(out, &tmp, e, 0, ctx, status);
    else *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_fma_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b, const lmmc_decimal_t *c,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t product;
    dec_exp e;
    int ret;
    if (!check_context(out, ctx, status)) return 1;
    /* libmpdec gives an invalid multiplication precedence over the addend. */
    if (a->kind == LMMC_DECIMAL_SIGNALING_NAN || b->kind == LMMC_DECIMAL_SIGNALING_NAN)
        return dec_propagate_nan(out, a, b, NULL, ctx, status) > 0;
    if (invalid_product(a, b)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        return 1;
    }
    ret = dec_propagate_nan(out, a, b, c, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY) {
        int negative = a->negative ^ b->negative;
        if (c->kind == LMMC_DECIMAL_INFINITY && c->negative != negative)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        else dec_special(out, LMMC_DECIMAL_INFINITY, negative, 0, status);
        return 1;
    }
    if (c->kind == LMMC_DECIMAL_INFINITY) {
        dec_special(out, LMMC_DECIMAL_INFINITY, c->negative, 0, status);
        return 1;
    }
    dec_value_init(&product, &out->allocator);
    product.negative = a->negative ^ b->negative;
    e = exp_add(exp_i64(a->exponent), exp_i64(b->exponent));
    ret = a == b ? dec_nat_square(&product.coefficient, &a->coefficient, &product.allocator)
                 : dec_nat_mul(&product.coefficient, &a->coefficient, &b->coefficient, &product.allocator);
    if (ret) ret = dec_nat_decimal_digits(&product.coefficient, &product.digits, &product.allocator);
    if (ret) ret = add_finite(out, &product, e, product.negative,
                              c, exp_i64(c->exponent), c->negative, ctx, status);
    else *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&product);
    return ret;
}

int lmmc_decimal_sum_products_q(lmmc_decimal_t *out,
                                const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                                const lmmc_decimal_t *c, const lmmc_decimal_t *d,
                                int subtract_second,
                                const lmmc_decimal_context_t *ctx, uint32_t *status) {
    const lmmc_decimal_t *operands[] = {a, b, c, d};
    lmmc_decimal_t left, right;
    dec_exp ae, be;
    int i, ai, bi, an, bn, ret = 0;
    if (!check_context(out, ctx, status)) return 1;
    for (i = 0; i < 4; ++i) {
        if (operands[i]->kind == LMMC_DECIMAL_SIGNALING_NAN)
            return dec_propagate_nan(out, operands[i], NULL, NULL, ctx, status) > 0;
    }
    if (invalid_product(a, b) || invalid_product(c, d)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        return 1;
    }
    for (i = 0; i < 4; ++i) {
        if (operands[i]->kind == LMMC_DECIMAL_QUIET_NAN)
            return dec_propagate_nan(out, operands[i], NULL, NULL, ctx, status) > 0;
    }
    an = a->negative ^ b->negative;
    bn = c->negative ^ d->negative ^ (subtract_second != 0);
    ai = a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY;
    bi = c->kind == LMMC_DECIMAL_INFINITY || d->kind == LMMC_DECIMAL_INFINITY;
    if (ai || bi) {
        if (ai && bi && an != bn)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        else dec_special(out, LMMC_DECIMAL_INFINITY, ai ? an : bn, 0, status);
        return 1;
    }
    dec_value_init(&left, &out->allocator);
    dec_value_init(&right, &out->allocator);
    ae = exp_add(exp_i64(a->exponent), exp_i64(b->exponent));
    be = exp_add(exp_i64(c->exponent), exp_i64(d->exponent));
    if (!(a == b ? dec_nat_square(&left.coefficient, &a->coefficient, &left.allocator)
                 : dec_nat_mul(&left.coefficient, &a->coefficient, &b->coefficient, &left.allocator)) ||
        !dec_nat_decimal_digits(&left.coefficient, &left.digits, &left.allocator) ||
        !(c == d ? dec_nat_square(&right.coefficient, &c->coefficient, &right.allocator)
                 : dec_nat_mul(&right.coefficient, &c->coefficient, &d->coefficient, &right.allocator)) ||
        !dec_nat_decimal_digits(&right.coefficient, &right.digits, &right.allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
    } else {
        ret = add_finite(out, &left, ae, an, &right, be, bn, ctx, status);
    }
    dec_value_clear(&right);
    dec_value_clear(&left);
    return ret;
}

int lmmc_decimal_divide_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                          const lmmc_decimal_t *b,
                          const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat remainder, scaled, digit, next;
    dec_exp ideal, e;
    size_t digits;
    uint64_t generated = 0, goal;
    int ret, discarded, half;
    if (!check_context(out, ctx, status)) return 1;
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) return ret > 0;
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        if (b->kind == LMMC_DECIMAL_INFINITY)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        else dec_special(out, LMMC_DECIMAL_INFINITY, a->negative ^ b->negative, 0, status);
        return 1;
    }
    if (b->kind == LMMC_DECIMAL_FINITE && !b->coefficient.len) {
        if (!a->coefficient.len)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_DIVISION_UNDEFINED, status);
        else dec_special(out, LMMC_DECIMAL_INFINITY, a->negative ^ b->negative,
                         LMMC_DECIMAL_DIVISION_BY_ZERO, status);
        return 1;
    }
    dec_value_init(&tmp, &out->allocator);
    tmp.negative = a->negative ^ b->negative;
    ideal = exp_sub(exp_i64(a->exponent), exp_i64(b->exponent));
    e = ideal;
    if (b->kind == LMMC_DECIMAL_INFINITY) {
        e = exp_i64(ctx->emin - ctx->precision + 1);
        *status |= LMMC_DECIMAL_CLAMPED;
    }
    if (!a->coefficient.len || b->kind == LMMC_DECIMAL_INFINITY) {
        ret = finish(out, &tmp, e, 0, ctx, status);
        dec_value_clear(&tmp);
        return ret;
    }
    dec_nat_init(&remainder);
    dec_nat_init(&scaled);
    dec_nat_init(&digit);
    dec_nat_init(&next);
    ret = 0;
    if (!dec_nat_divmod(&tmp.coefficient, &remainder, &a->coefficient,
                        &b->coefficient, &tmp.allocator)) goto fail;
    if (!tmp.coefficient.len && remainder.len && b->digits > a->digits) {
        generated = (uint64_t)(b->digits - a->digits);
        if (!dec_nat_mul_pow10(&scaled, &remainder, generated, &tmp.allocator) ||
            !dec_nat_divmod(&tmp.coefficient, &remainder, &scaled,
                            &b->coefficient, &tmp.allocator)) goto fail;
        e = exp_sub(e, exp_size((size_t)generated));
    }
    if (!dec_nat_decimal_digits(&tmp.coefficient, &digits, &tmp.allocator)) goto fail;
    goal = (uint64_t)ctx->precision + 1;
    while (remainder.len && (!tmp.coefficient.len || (uint64_t)digits < goal)) {
        uint64_t n = tmp.coefficient.len ? goal - (uint64_t)digits : 1;
        if (n > 19) n = 19;
        if (!dec_nat_mul_pow10(&scaled, &remainder, n, &tmp.allocator) ||
            !dec_nat_divmod(&digit, &next, &scaled, &b->coefficient, &tmp.allocator) ||
            !dec_nat_mul_pow10(&tmp.coefficient, &tmp.coefficient, n, &tmp.allocator) ||
            !dec_nat_add(&tmp.coefficient, &tmp.coefficient, &digit, &tmp.allocator)) goto fail;
        dec_nat_move(&remainder, &next, &tmp.allocator);
        e = exp_sub(e, exp_size((size_t)n));
        if (generated > UINT64_MAX - n) goto fail;
        generated += n;
        if (!dec_nat_decimal_digits(&tmp.coefficient, &digits, &tmp.allocator)) goto fail;
    }
    if (!remainder.len) {
        while (generated) {
            if (!dec_nat_div_pow10(&next, &tmp.coefficient, 1, &discarded, &half, &tmp.allocator))
                goto fail;
            if (discarded) break;
            dec_nat_move(&tmp.coefficient, &next, &tmp.allocator);
            e = exp_add(e, exp_i64(1));
            --generated;
        }
    }
    ret = finish(out, &tmp, e, remainder.len != 0, ctx, status);
    goto done;
fail:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_nat_free(&next, &tmp.allocator);
    dec_nat_free(&digit, &tmp.allocator);
    dec_nat_free(&scaled, &tmp.allocator);
    dec_nat_free(&remainder, &tmp.allocator);
    dec_value_clear(&tmp);
    return ret;
}

