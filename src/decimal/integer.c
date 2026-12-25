#include <lmmc/decimal_integer.h>
#include <lmmp/lmmpn.h>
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

uint64_t lmmc_decimal_gcd_u64(uint64_t a, uint64_t b) {
    if (!a || !b) return a | b;
    return lmmp_gcd_11_(a, b);
}

size_t lmmc_decimal_bits_u64(uint64_t value) {
    return (size_t)lmmp_limb_bits_(value);
}

size_t lmmc_decimal_ctz_u64(uint64_t value) {
    return value ? (size_t)lmmp_tailing_zeros_(value) : 0;
}

int lmmc_decimal_coefficient_ctz_q(size_t *out, const lmmc_decimal_t *value,
                                   uint32_t *status) {
    const dec_nat *a = &value->coefficient;
    size_t i = 0;
    if (value->kind == LMMC_DECIMAL_INFINITY) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    while (i < a->len && !a->limbs[i]) ++i;
    if (i > SIZE_MAX / LIMB_BITS) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    *out = a->len ? i * LIMB_BITS + lmmc_decimal_ctz_u64(a->limbs[i]) : 0;
    return 1;
}

static int unscaled(const lmmc_decimal_t *x) {
    return x->kind == LMMC_DECIMAL_FINITE && !x->exponent;
}

int lmmc_decimal_shift_bits_q(lmmc_decimal_t *out, const lmmc_decimal_t *value,
                              size_t count, int left, uint32_t *status) {
    lmmc_decimal_t tmp;
    const dec_nat *a = &value->coefficient;
    size_t words = count / LIMB_BITS;
    int ok = 0;
    if (!unscaled(value)) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    dec_value_init(&tmp, &out->allocator);
    tmp.negative = value->negative;
    if (left) {
        if (a->len && count / 4 >= LMMC_DECIMAL_MAX_PRECISION) goto impossible;
        if (!dec_nat_shl(&tmp.coefficient, a, count, &tmp.allocator)) goto failed;
    } else if (words < a->len) {
        size_t n = a->len - words;
        if (!dec_nat_reserve(&tmp.coefficient, n, &tmp.allocator)) goto failed;
        lmmp_shr_(tmp.coefficient.limbs, a->limbs + words, n, count % LIMB_BITS);
        tmp.coefficient.len = n - !tmp.coefficient.limbs[n - 1];
    }
    if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, &tmp.allocator)) goto failed;
    if (tmp.digits > LMMC_DECIMAL_MAX_PRECISION) goto impossible;
    dec_value_move(out, &tmp);
    ok = 1;
    goto done;
impossible:
    *status |= LMMC_DECIMAL_DIVISION_IMPOSSIBLE;
    goto done;
failed:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_value_clear(&tmp);
    return ok;
}

int lmmc_decimal_gcd_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                       int (*charge)(void *, size_t), void *user, uint32_t *status) {
    const dec_allocator *alloc = &out->allocator;
    const lmmc_decimal_t *args[] = {a, b};
    const dec_nat *v[] = {&a->coefficient, &b->coefficient};
    dec_nat owned[2], quotient;
    lmmc_decimal_t tmp;
    int i, ret = 0, nan;
    if (!check_context(out, ctx, status)) return 1;
    nan = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (nan) return nan > 0;
    dec_value_init(&tmp, alloc);
    dec_nat_init(&owned[0]);
    dec_nat_init(&owned[1]);
    dec_nat_init(&quotient);
    for (i = 0; i < 2; ++i) {
        const lmmc_decimal_t *arg = args[i];
        int integer;
        if (arg->kind != LMMC_DECIMAL_FINITE) goto invalid;
        if (!v[i]->len) continue;
        if (adjusted(arg) >= ctx->precision) {
            dec_special(&tmp, LMMC_DECIMAL_QUIET_NAN, 0,
                        LMMC_DECIMAL_DIVISION_IMPOSSIBLE, status);
            goto publish;
        }
        if (!arg->exponent) continue;
        if (charge) {
            size_t width = arg->digits;
            if (arg->exponent > 0) width += (size_t)arg->exponent;
            if (!charge(user, dec_product_work(width, width / 19 + 1))) goto done;
        }
        integer = dec_integer_magnitude(&owned[i], arg, alloc);
        if (integer < 0) goto malloc_error;
        if (!integer) goto invalid;
        v[i] = &owned[i];
    }
    /* LMMP's one- and two-limb tails need no private heap, even with an
     * arbitrarily large dividend. Reduce larger pairs in caller-owned
     * storage so cancellation and allocation errors stay recoverable. */
    i = dec_nat_cmp(v[0], v[1]) < 0;
    while (v[1 - i]->len) {
        const dec_nat *x = v[i], *y = v[1 - i];
        if (charge) {
            size_t n = x->len - y->len + 1;
            size_t cost = n > (SIZE_MAX - x->len) / y->len ? SIZE_MAX : x->len + n * y->len;
            if (!charge(user, cost)) goto done;
        }
        if (y->len <= 2) {
            tmp.coefficient.len = (size_t)lmmp_gcd_(tmp.coefficient.limbs,
                x->limbs, x->len, y->limbs, y->len);
            goto finish;
        }
        if (x->len == y->len && (x->limbs[x->len - 1] >> 1) < y->limbs[y->len - 1]) {
            if (!dec_nat_sub(&owned[i], x, y, alloc)) goto malloc_error;
        } else if (!dec_nat_divmod(&quotient, &owned[i], x, y, alloc)) goto malloc_error;
        v[i] = &owned[i];
        i = 1 - i;
    }
    if (v[i] == &owned[i]) dec_nat_move(&tmp.coefficient, &owned[i], alloc);
    else if (!dec_nat_copy(&tmp.coefficient, v[i], alloc)) goto malloc_error;
finish:
    if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, alloc)) goto malloc_error;
    if (charge && !charge(user, 0)) goto done;
publish:
    dec_value_move(out, &tmp);
    ret = 1;
    goto done;
invalid:
    dec_special(&tmp, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
    goto publish;
malloc_error:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&owned[0], alloc);
    dec_nat_free(&owned[1], alloc);
    dec_value_clear(&tmp);
    return ret;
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
                         const dec_nat *mod, dec_nat *product, dec_nat *quotient,
                         const dec_allocator *alloc) {
    if (mod->len == 1 && dec_nat_cmp(a, mod) < 0 && dec_nat_cmp(b, mod) < 0) {
        mp_limb_t q;
        if (!a->len || !b->len) return dec_nat_set_u64(out, 0);
        return dec_nat_set_u64(out, lmmp_mulmod_ulong_(a->limbs[0], b->limbs[0], mod->limbs[0], &q));
    }
    return dec_nat_mul(product, a, b, alloc) && dec_nat_divmod(quotient, out, product, mod, alloc);
}

/* Negative return denotes cancellation. Both integer and Decimal powers
 * reduce unsigned magnitudes here; their residue signs differ. */
static int mod_power(dec_nat *out, const dec_nat *base, const dec_nat *exp,
                     const dec_nat *mod, int (*charge)(void *, size_t), void *user,
                     const dec_allocator *alloc) {
    dec_nat result, reduced, quotient, product;
    size_t bits, cost;
    int ret = 0;
    if (mod->len == 1 && mod->limbs[0] == 1) return dec_nat_set_u64(out, 0);
    if (!exp->len) return dec_nat_set_u64(out, 1);
    if (!dec_nat_bits(exp, &bits)) return 0;
    if (charge && !charge(user, dec_product_work(base->len, mod->len))) return -1;
    if (mod->len == 1 && (mod->limbs[0] & 1) && exp->len == 1) {
        mp_limb_t m = mod->limbs[0];
        mp_limb_t b = base->len ? lmmp_mod_1_(base->limbs, base->len, m) : 0;
        if (charge && !charge(user, bits)) return -1;
        return dec_nat_set_u64(out, lmmp_powmod_ulong_odd_(b, exp->limbs[0], m));
    }
    dec_nat_init(&result);
    dec_nat_init(&reduced);
    dec_nat_init(&quotient);
    dec_nat_init(&product);
    if (dec_nat_cmp(base, mod) >= 0) {
        if (!dec_nat_divmod(&quotient, &reduced, base, mod, alloc)) goto done;
        base = &reduced;
    }
    if (!dec_nat_copy(&result, base, alloc)) goto done;
    cost = dec_product_work(mod->len, mod->len);
    while (bits > 1 && result.len && !(base->len == 1 && base->limbs[0] == 1)) {
        size_t bit = bits - 2;
        int multiply = (int)((exp->limbs[bit / LIMB_BITS] >> (bit % LIMB_BITS)) & 1);
        --bits;
        if (charge && !charge(user, dec_product_work(cost, multiply ? 4 : 2))) {
            ret = -1;
            goto done;
        }
        if (!mod_multiply(&result, &result, &result, mod, &product, &quotient, alloc)) goto done;
        if (multiply && !mod_multiply(&result, &result, base, mod, &product, &quotient, alloc))
            goto done;
    }
    dec_nat_move(out, &result, alloc);
    ret = 1;
done:
    dec_nat_free(&product, alloc);
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&reduced, alloc);
    dec_nat_free(&result, alloc);
    return ret;
}

int lmmc_decimal_integer_power_q(lmmc_decimal_t *out, const lmmc_decimal_t *base,
                                 const lmmc_decimal_t *exponent, const lmmc_decimal_t *modulus,
                                 size_t max_bits, int (*charge)(void *, size_t), void *user,
                                 uint32_t *status) {
    const dec_nat *b = &base->coefficient, *e = &exponent->coefficient;
    const dec_allocator *alloc = &out->allocator;
    lmmc_decimal_t tmp;
    size_t bits;
    int ok, negative;
    if (!unscaled(base) || !unscaled(exponent) || (exponent->negative && e->len) ||
        (!b->len && !e->len) ||
        (modulus && (!unscaled(modulus) || modulus->negative || !modulus->coefficient.len))) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    if (charge && !charge(user, b->len)) return 0;
    dec_value_init(&tmp, alloc);
    negative = base->negative && e->len && (e->limbs[0] & 1);
    if (modulus) {
        const dec_nat *m = &modulus->coefficient;
        ok = mod_power(&tmp.coefficient, b, e, m, charge, user, alloc);
        if (ok > 0 && negative && tmp.coefficient.len)
            ok = dec_nat_sub(&tmp.coefficient, m, &tmp.coefficient, alloc);
    } else {
        if (!dec_nat_bits(b, &bits)) goto impossible;
        /* For |base| >= 2 the result needs at least 1 + e*(bits-1) bits. */
        if (bits > 1 && e->len && (e->len > 1 || !max_bits ||
            e->limbs[0] > (max_bits - 1) / (bits - 1) ||
            e->limbs[0] > UINT64_C(4) * LMMC_DECIMAL_MAX_PRECISION / (bits - 1)))
            goto impossible;
        if (e->len > 1) ok = dec_nat_copy(&tmp.coefficient, b, alloc);
        else ok = dec_nat_pow(&tmp.coefficient, b, e->len ? e->limbs[0] : 0, charge, user, alloc);
        tmp.negative = negative;
    }
    if (ok < 0) goto done;
    if (!ok) goto failed;
    if (!dec_nat_bits(&tmp.coefficient, &bits) || bits > max_bits) goto impossible;
    if (!dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, alloc)) goto failed;
    if (tmp.digits > LMMC_DECIMAL_MAX_PRECISION) goto impossible;
    if (charge && !charge(user, 0)) goto done;
    dec_value_move(out, &tmp);
    dec_value_clear(&tmp);
    return 1;
impossible:
    *status |= LMMC_DECIMAL_DIVISION_IMPOSSIBLE;
    goto done;
failed:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
done:
    dec_value_clear(&tmp);
    return 0;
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
        if (!mod_power(&factor, &ten, &power, &m, NULL, NULL, alloc) ||
            !mod_multiply(&b, &b, &factor, &m, &next, &checkpoint, alloc)) goto done;
    }
    if (!mod_power(&tmp.coefficient, &b, &e, &m, NULL, NULL, alloc)) goto done;
    remaining = exponent->exponent > 0 ? (uint64_t)exponent->exponent : 0;
    if (remaining && !dec_nat_copy(&checkpoint, &tmp.coefficient, alloc)) goto done;
    while (remaining) {
        if (!mod_power(&next, &tmp.coefficient, &ten, &m, NULL, NULL, alloc)) goto done;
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
    integral = dec_integer_magnitude(&value, a, alloc);
    if (integral < 0) goto malloc_error;
    if (!integral) goto invalid_value;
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
