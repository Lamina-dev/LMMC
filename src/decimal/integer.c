#include <lmmc/decimal_integer.h>
#include <lmmp/numth.h>
#include "decimal_internal.h"

#include <assert.h>
#include <limits.h>

int lmmc_decimal_is_prime_u64(uint64_t value) {
    return lmmp_is_prime_ulong_(value);
}

/* Public finite values have at most MAX_PRECISION digits and exponents between
 * MIN_ETINY and MAX_EMAX, so these adjusted exponents and differences fit i64. */
static int64_t adjusted(const lmmc_decimal_t *a) {
    return a->exponent + (int64_t)a->digits - 1;
}

static int finite_divmod(lmmc_decimal_t *q, lmmc_decimal_t *r,
                         const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                         int want_remainder, int near,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    dec_nat x, y, twice, one;
    const dec_allocator *alloc = &q->allocator;
    int order, ret = 0;
    int64_t e = a->exponent < b->exponent ? a->exponent : b->exponent;
    dec_nat_init(&x);
    dec_nat_init(&y);
    dec_nat_init(&twice);
    dec_nat_init(&one);
    q->negative = a->negative ^ b->negative;
    r->negative = a->negative;
    r->exponent = e;
    if (!a->coefficient.len) goto success;
    if (adjusted(a) - adjusted(b) > ctx->precision) goto impossible;
    if (!dec_nat_compare_scaled(&a->coefficient, a->exponent,
                                &b->coefficient, b->exponent, &order, alloc)) goto done;
    if (order < 0) {
        if (!want_remainder) goto success;
        if (!dec_nat_mul_pow10(&r->coefficient, &a->coefficient,
                               (uint64_t)(a->exponent - e), alloc)) goto done;
    } else {
        if (!dec_nat_mul_pow10(&x, &a->coefficient,
                               (uint64_t)(a->exponent - e), alloc) ||
            !dec_nat_mul_pow10(&y, &b->coefficient,
                               (uint64_t)(b->exponent - e), alloc) ||
            !dec_nat_divmod(&q->coefficient, &r->coefficient, &x, &y, alloc) ||
            !dec_nat_decimal_digits(&q->coefficient, &q->digits, alloc)) goto done;
        if ((uint64_t)q->digits > (uint64_t)ctx->precision) goto impossible;
    }
    if (near && r->coefficient.len) {
        if (!dec_nat_add(&twice, &r->coefficient, &r->coefficient, alloc) ||
            !dec_nat_compare_scaled(&twice, e, &b->coefficient, b->exponent,
                                    &order, alloc)) goto done;
        if (order > 0 || (order == 0 && q->coefficient.len &&
                          (q->coefficient.limbs[0] & 1))) {
            dec_nat_set_u64(&one, 1);
            if (!dec_nat_add(&q->coefficient, &q->coefficient, &one, alloc) ||
                !dec_nat_decimal_digits(&q->coefficient, &q->digits, alloc)) goto done;
            if ((uint64_t)q->digits > (uint64_t)ctx->precision) goto impossible;
            if (!y.len && !dec_nat_mul_pow10(&y, &b->coefficient,
                                             (uint64_t)(b->exponent - e), alloc)) goto done;
            if (!dec_nat_sub(&r->coefficient, &y, &r->coefficient, alloc)) goto done;
            r->negative ^= 1;
        }
    }
success:
    ret = 1;
    goto done;
impossible:
    dec_special(q, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_DIVISION_IMPOSSIBLE, status);
    dec_special(r, LMMC_DECIMAL_QUIET_NAN, 0, 0, status);
    ret = 1;
done:
    dec_nat_free(&one, alloc);
    dec_nat_free(&twice, alloc);
    dec_nat_free(&y, alloc);
    dec_nat_free(&x, alloc);
    return ret;
}

/* operation: 0 quotient, 1 remainder, 2 nearest remainder, 3 pair. */
static int divide_integer(lmmc_decimal_t *out, lmmc_decimal_t *rem,
                           const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                           int operation, const lmmc_decimal_context_t *ctx,
                           uint32_t *status) {
    lmmc_decimal_t q, r, staged;
    uint32_t flags = 0;
    int ret = 0, nan;
    int want_q = operation == 0 || operation == 3;
    int want_r = operation != 0;
    dec_value_init(&q, &out->allocator);
    dec_value_init(&r, &out->allocator);
    dec_value_init(&staged, rem ? &rem->allocator : &out->allocator);
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(&q, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, &flags);
        dec_special(&r, LMMC_DECIMAL_QUIET_NAN, 0, 0, &flags);
        goto publish;
    }
    nan = dec_propagate_nan(&q, a, b, NULL, ctx, status);
    if (nan < 0) goto done;
    if (nan) {
        if (want_r && !dec_value_copy(&r, &q, &flags)) goto done;
        goto publish;
    }
    q.negative = a->negative ^ b->negative;
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        if (b->kind == LMMC_DECIMAL_INFINITY)
            dec_special(&q, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
        else dec_special(&q, LMMC_DECIMAL_INFINITY, q.negative, 0, &flags);
        if (want_r)
            dec_special(&r, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
        goto publish;
    }
    if (b->kind == LMMC_DECIMAL_INFINITY) {
        if (want_r && (!dec_value_copy(&r, a, &flags) || !dec_finish(&r, 0, ctx, &flags))) goto done;
        goto publish;
    }
    if (!b->coefficient.len) {
        if (!a->coefficient.len) {
            dec_special(&q, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_DIVISION_UNDEFINED, &flags);
            dec_special(&r, LMMC_DECIMAL_QUIET_NAN, 0, 0, &flags);
        } else {
            dec_special(&q, LMMC_DECIMAL_INFINITY, q.negative, 0, &flags);
            if (want_q) flags |= LMMC_DECIMAL_DIVISION_BY_ZERO;
            if (want_r)
                dec_special(&r, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
        }
        goto publish;
    }
    if (!finite_divmod(&q, &r, a, b, want_r, operation == 2, ctx, &flags)) goto done;
    if (want_q && !dec_finish(&q, 0, ctx, &flags)) goto done;
    if (want_r && !dec_finish(&r, 0, ctx, &flags)) goto done;
publish:
    if (rem) {
        int same_allocator = out->allocator.user == rem->allocator.user &&
                             out->allocator.allocate == rem->allocator.allocate &&
                             out->allocator.deallocate == rem->allocator.deallocate;
        if (!same_allocator && !dec_value_copy(&staged, &r, &flags)) goto done;
        dec_value_move(out, &q);
        dec_value_move(rem, same_allocator ? &r : &staged);
    } else {
        dec_value_move(out, want_q ? &q : &r);
    }
    ret = 1;
done:
    *status |= ret ? flags : LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&staged);
    dec_value_clear(&r);
    dec_value_clear(&q);
    return ret;
}

int lmmc_decimal_divint_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                          const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                          uint32_t *status) {
    return divide_integer(out, NULL, a, b, 0, ctx, status);
}

int lmmc_decimal_remainder_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                             const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                             uint32_t *status) {
    return divide_integer(out, NULL, a, b, 1, ctx, status);
}

int lmmc_decimal_remainder_near_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                                  const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                                  uint32_t *status) {
    return divide_integer(out, NULL, a, b, 2, ctx, status);
}

int lmmc_decimal_divmod_q(lmmc_decimal_t *q, lmmc_decimal_t *r,
                          const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                          const lmmc_decimal_context_t *ctx, uint32_t *status) {
    assert(q != r);
    return divide_integer(q, r, a, b, 3, ctx, status);
}


/* Remove fractional places without expanding positive decimal exponents. */
static int integer_coefficient(dec_nat *out, const lmmc_decimal_t *a,
                                const dec_allocator *alloc) {
    int nonzero, half;
    if (a->exponent >= 0) return dec_nat_copy(out, &a->coefficient, alloc);
    return dec_nat_div_pow10(out, &a->coefficient, (uint64_t)(-a->exponent),
                             &nonzero, &half, alloc);
}

static int mod_multiply(dec_nat *out, const dec_nat *a, const dec_nat *b,
                         const dec_nat *mod, const dec_allocator *alloc) {
    dec_nat product, quotient;
    int ret;
    dec_nat_init(&product);
    dec_nat_init(&quotient);
    ret = dec_nat_mul(&product, a, b, alloc) &&
          dec_nat_divmod(&quotient, out, &product, mod, alloc);
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&product, alloc);
    return ret;
}

static int mod_power(dec_nat *out, const dec_nat *base, const dec_nat *exp,
                      const dec_nat *mod, const dec_allocator *alloc) {
    dec_nat result, x, quotient;
    size_t i;
    int bit, ret = 0;
    dec_nat_init(&result);
    dec_nat_init(&x);
    dec_nat_init(&quotient);
    dec_nat_set_u64(&result, 1);
    if (!dec_nat_divmod(&quotient, &result, &result, mod, alloc) ||
        !dec_nat_divmod(&quotient, &x, base, mod, alloc)) goto done;
    for (i = 0; i < exp->len; ++i) {
        mp_limb_t word = exp->limbs[i];
        for (bit = 0; bit < 64; ++bit) {
            if ((word & 1) && !mod_multiply(&result, &result, &x, mod, alloc)) goto done;
            word >>= 1;
            if (i == exp->len - 1 && !word) break;
            if (!mod_multiply(&x, &x, &x, mod, alloc)) goto done;
        }
    }
    dec_nat_move(out, &result, alloc);
    ret = 1;
done:
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&x, alloc);
    dec_nat_free(&result, alloc);
    return ret;
}

int lmmc_decimal_powmod_q(lmmc_decimal_t *out, const lmmc_decimal_t *base,
                          const lmmc_decimal_t *exponent, const lmmc_decimal_t *modulus,
                          const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_nat b, e, m, ten, power, factor, next, checkpoint;
    const dec_allocator *alloc = &out->allocator;
    const lmmc_decimal_t *args[3] = {base, exponent, modulus};
    uint32_t flags = 0;
    int ret = 0, n, i;
    uint64_t remaining, span = 1, period = 0;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    n = dec_propagate_nan(out, base, exponent, modulus, ctx, status);
    if (n) return n > 0;
    dec_value_init(&tmp, alloc);
    dec_nat_init(&b);
    dec_nat_init(&e);
    dec_nat_init(&m);
    dec_nat_init(&ten);
    dec_nat_init(&power);
    dec_nat_init(&factor);
    dec_nat_init(&next);
    dec_nat_init(&checkpoint);
    for (i = 0; i < 3; ++i) {
        if (args[i]->kind != LMMC_DECIMAL_FINITE) goto invalid;
        if (!dec_is_integer(&n, args[i], alloc, &flags)) goto done;
        if (!n) goto invalid;
    }
    if (!modulus->coefficient.len || adjusted(modulus) >= ctx->precision ||
        (exponent->negative && exponent->coefficient.len) ||
        (!base->coefficient.len && !exponent->coefficient.len)) goto invalid;
    if (!integer_coefficient(&e, exponent, alloc)) goto done;
    tmp.negative = base->negative && exponent->exponent <= 0 && e.len && (e.limbs[0] & 1);
    if (!e.len) {
        int order;
        dec_nat_set_u64(&factor, 1);
        if (!dec_nat_compare_scaled(&modulus->coefficient, modulus->exponent,
                                    &factor, 0, &order, alloc)) goto done;
        dec_nat_set_u64(&tmp.coefficient, order != 0);
        goto publish;
    }
    if (!base->coefficient.len) goto publish;
    if (!integer_coefficient(&m, modulus, alloc)) goto done;
    if (modulus->exponent > 0 &&
        !dec_nat_mul_pow10(&m, &m, (uint64_t)modulus->exponent, alloc)) goto done;
    if (m.len == 1 && m.limbs[0] == 1) goto publish;
    if (!integer_coefficient(&b, base, alloc)) goto done;
    dec_nat_set_u64(&ten, 10);
    if (base->exponent > 0) {
        dec_nat_set_u64(&power, (uint64_t)base->exponent);
        if (!mod_power(&factor, &ten, &power, &m, alloc) ||
            !mod_multiply(&b, &b, &factor, &m, alloc)) goto done;
    }
    if (!mod_power(&tmp.coefficient, &b, &e, &m, alloc)) goto done;
    remaining = exponent->exponent > 0 ? (uint64_t)exponent->exponent : 0;
    if (remaining && !dec_nat_copy(&checkpoint, &tmp.coefficient, alloc)) goto done;
    while (remaining) {
        if (!mod_power(&next, &tmp.coefficient, &ten, &m, alloc)) goto done;
        dec_nat_move(&tmp.coefficient, &next, alloc);
        --remaining;
        ++period;
        /* Brent's cycle detection skips repeated residues without expanding
         * 10**exponent or keeping a table proportional to the modulus. */
        if (dec_nat_cmp(&checkpoint, &tmp.coefficient) == 0) {
            remaining %= period;
            period = 0;
            span = 1;
        } else if (period == span) {
            if (!dec_nat_copy(&checkpoint, &tmp.coefficient, alloc)) goto done;
            span *= 2;
            period = 0;
        }
    }
publish:
    if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, alloc)) goto done;
    dec_value_move(out, &tmp);
    ret = 1;
    goto done;
invalid:
    dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
    ret = 1;
done:
    *status |= ret ? flags : LMMC_DECIMAL_MALLOC_ERROR;
    dec_nat_free(&checkpoint, alloc);
    dec_nat_free(&next, alloc);
    dec_nat_free(&factor, alloc);
    dec_nat_free(&power, alloc);
    dec_nat_free(&ten, alloc);
    dec_nat_free(&m, alloc);
    dec_nat_free(&e, alloc);
    dec_nat_free(&b, alloc);
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_set_i64_exact_q(lmmc_decimal_t *out, int64_t value, uint32_t *status) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_max(&ctx);
    return lmmc_decimal_set_i64_q(out, value, &ctx, status);
}

int lmmc_decimal_set_u64_exact_q(lmmc_decimal_t *out, uint64_t value, uint32_t *status) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_max(&ctx);
    return lmmc_decimal_set_u64_q(out, value, &ctx, status);
}

static int get_magnitude(uint64_t *out, const lmmc_decimal_t *a, uint64_t positive,
                          uint64_t negative, uint32_t *status) {
    dec_nat limit, value;
    const dec_allocator *alloc = &a->allocator;
    int order, integral, ret = 0;
    if (a->kind != LMMC_DECIMAL_FINITE) goto invalid;
    if (!a->coefficient.len) {
        *out = 0;
        return 1;
    }
    dec_nat_init(&limit);
    dec_nat_init(&value);
    dec_nat_set_u64(&limit, a->negative ? negative : positive);
    if (!dec_nat_compare_scaled(&a->coefficient, a->exponent, &limit, 0, &order, alloc))
        goto malloc_error;
    if (order > 0) goto invalid_value;
    if (!dec_is_integer(&integral, a, alloc, status)) goto malloc_error;
    if (!integral) goto invalid_value;
    if (!integer_coefficient(&value, a, alloc) ||
        (a->exponent > 0 && !dec_nat_mul_pow10(&value, &value, (uint64_t)a->exponent, alloc)))
        goto malloc_error;
    *out = value.len ? value.limbs[0] : 0;
    ret = 1;
    goto done;
invalid_value:
    *status |= LMMC_DECIMAL_INVALID_OPERATION;
    goto done;
malloc_error:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_nat_free(&value, alloc);
    dec_nat_free(&limit, alloc);
    return ret;
invalid:
    *status |= LMMC_DECIMAL_INVALID_OPERATION;
    return 0;
}

int lmmc_decimal_get_i64_q(int64_t *out, const lmmc_decimal_t *a, uint32_t *status) {
    uint64_t magnitude;
    if (!get_magnitude(&magnitude, a, INT64_MAX, UINT64_C(1) << 63, status)) return 0;
    *out = a->negative ? (magnitude == (UINT64_C(1) << 63) ? INT64_MIN : -(int64_t)magnitude)
                       : (int64_t)magnitude;
    return 1;
}

int lmmc_decimal_get_u64_q(uint64_t *out, const lmmc_decimal_t *a, uint32_t *status) {
    return get_magnitude(out, a, UINT64_MAX, 0, status);
}

int lmmc_decimal_get_i32_q(int32_t *out, const lmmc_decimal_t *a, uint32_t *status) {
    uint64_t magnitude;
    if (!get_magnitude(&magnitude, a, INT32_MAX, UINT64_C(1) << 31, status)) return 0;
    *out = (int32_t)(a->negative ? -(int64_t)magnitude : (int64_t)magnitude);
    return 1;
}

int lmmc_decimal_get_u32_q(uint32_t *out, const lmmc_decimal_t *a, uint32_t *status) {
    uint64_t magnitude;
    if (!get_magnitude(&magnitude, a, UINT32_MAX, 0, status)) return 0;
    *out = (uint32_t)magnitude;
    return 1;
}

int lmmc_decimal_get_ssize_q(ptrdiff_t *out, const lmmc_decimal_t *a, uint32_t *status) {
    uint64_t magnitude;
    if (!get_magnitude(&magnitude, a, PTRDIFF_MAX, (uint64_t)PTRDIFF_MAX + 1, status)) return 0;
    *out = a->negative ? (magnitude == (uint64_t)PTRDIFF_MAX + 1 ? PTRDIFF_MIN : -(ptrdiff_t)magnitude)
                       : (ptrdiff_t)magnitude;
    return 1;
}
