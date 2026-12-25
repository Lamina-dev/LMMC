#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_roots.h>
#include "decimal_internal.h"
#include <lmmp/lmmpn.h>
#include <lmmp/numth.h>

static int64_t floor_half(int64_t e) {
    return e / 2 - (e < 0 && e % 2 != 0);
}

/* LMMP's four-limb sqrtrem is allocation-free. For a larger leading
 * block use its normalized divide-and-conquer kernel with caller scratch.
 * At 16 root limbs the recursive quotients and squares use at most eight
 * limbs, below every supported LMMP heap-workspace threshold. */
static int floor_root(dec_nat *out, const dec_nat *n, int *sticky, const dec_allocator *alloc,
                      int (*charge)(void *, size_t), void *user) {
    mp_limb_t block[32], scratch[25];
    size_t size = (n->len + 1) / 2;
    size_t skip = size > 16 ? size - 16 : 0;
    size_t top = n->len - 2 * skip, width = size - skip;
    unsigned shift;
    mp_ptr root;
    mp_limb_t low;
    dec_nat q, r;
    int ok = 0;
    if (charge && !charge(user, dec_product_work(width, width))) return -1;
    if (!size) {
        *sticky = 0;
        return dec_nat_set_u64(out, 0);
    }
    if (n->len <= 4) {
        lmmp_sqrt_(block, scratch, n->limbs, (mp_size_t)n->len, 0);
        out->limbs[0] = block[0];
        if (size == 2) out->limbs[1] = block[1];
        out->len = size;
        *sticky = !lmmp_zero_q_(scratch, (mp_size_t)(n->len / 2 + 1));
        return 1;
    }
    if (!dec_nat_reserve(out, size + (skip != 0), alloc)) return 0;
    root = out->limbs + skip;
    shift = (unsigned)lmmp_leading_zeros_(n->limbs[n->len - 1]) / 2;
    block[0] = 0;
    lmmp_shl_(block + (top & 1), n->limbs + 2 * skip, top, 2 * shift);
    shift += (unsigned)(top & 1) * (LIMB_BITS / 2);
    lmmp_sqrt_divide_(root, block, width, scratch, 1);
    low = lmmp_shr_(root, root, width, shift);
    out->len = size;
    if (!skip) {
        *sticky = low || !lmmp_zero_q_(block, width + 1);
        return 1;
    }
    /* (floor(sqrt(top))+1)*B^skip strictly bounds the full root.
     * Refine with checked Decimal storage. At termination N is a square
     * exactly when both the quotient equals the root and the residue is 0. */
    lmmp_zero(out->limbs, skip);
    out->limbs[size] = lmmp_add_1_(root, root, width, 1);
    out->len += out->limbs[size] != 0;
    dec_nat_init(&q);
    dec_nat_init(&r);
    for (;;) {
        int order;
        if (charge && !charge(user, dec_product_work(n->len - out->len + 1, out->len))) {
            ok = -1;
            break;
        }
        if (!dec_nat_divmod(&q, &r, n, out, alloc)) break;
        order = dec_nat_cmp(out, &q);
        if (order <= 0) {
            *sticky = order != 0 || r.len != 0;
            ok = 1;
            break;
        }
        if (!dec_nat_add(out, out, &q, alloc)) break;
        lmmp_shr_(out->limbs, out->limbs, out->len, 1);
        out->len -= out->limbs[out->len - 1] == 0;
    }
    dec_nat_free(&r, alloc);
    dec_nat_free(&q, alloc);
    return ok;
}

uint64_t lmmc_decimal_isqrt_u64(uint64_t value) {
    return lmmp_sqrt_ulong_(value);
}

int lmmc_decimal_isqrt_q(lmmc_decimal_t *out, int *exact, const lmmc_decimal_t *value,
                         int (*charge)(void *, size_t), void *user, uint32_t *status) {
    lmmc_decimal_t tmp;
    int sticky, ok;
    if (value->kind != LMMC_DECIMAL_FINITE || value->exponent ||
        (value->negative && value->coefficient.len)) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return 0;
    }
    dec_value_init(&tmp, &out->allocator);
    ok = floor_root(&tmp.coefficient, &value->coefficient, &sticky, &tmp.allocator, charge, user);
    if (ok > 0) ok = dec_nat_decimal_digits(&tmp.coefficient, &tmp.digits, &tmp.allocator);
    if (ok > 0 && charge && !charge(user, 0)) ok = -1;
    if (ok > 0) {
        dec_value_move(out, &tmp);
        *exact = !sticky;
    } else if (!ok) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ok > 0;
}

/* Compute floor(root(a) / 10^exponent) and whether its residual is positive.
 * floor(sqrt(N/D)) == floor(sqrt(floor(N/D))). Division remainder and the
 * integer square residual therefore give an exact sticky bit. With at least
 * one guard digit, every rounding midpoint is an integer in these units:
 * the guard coefficient and sticky distinguish below, equal and above it.
 * This also holds when a has arbitrarily more digits than the destination. */
static int scaled_root(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                        int reciprocal, int64_t exponent, int *sticky) {
    const dec_allocator *alloc = &out->allocator;
    dec_nat n, r;
    int nonzero = 0, half, ret = 0;
    int64_t shift = reciprocal ? -a->exponent - 2 * exponent : a->exponent - 2 * exponent;
    dec_nat_init(&n);
    dec_nat_init(&r);
    if (reciprocal) {
        dec_nat_set_u64(&n, 1);
        if (!dec_nat_mul_pow10(&n, &n, (uint64_t)shift, alloc) ||
            !dec_nat_divmod(&n, &r, &n, &a->coefficient, alloc)) goto done;
        nonzero = r.len != 0;
    } else if (shift >= 0) {
        if (!dec_nat_mul_pow10(&n, &a->coefficient, (uint64_t)shift, alloc)) goto done;
    } else {
        if (!dec_nat_div_pow10(&n, &a->coefficient, (uint64_t)(-shift),
                               &nonzero, &half, alloc)) goto done;
    }
    if (!floor_root(&out->coefficient, &n, sticky, alloc, NULL, NULL)) goto done;
    *sticky |= nonzero;
    out->exponent = exponent;
    ret = 1;
done:
    dec_nat_free(&r, alloc);
    dec_nat_free(&n, alloc);
    return ret;
}

static int root(lmmc_decimal_t *out, const lmmc_decimal_t *a, int reciprocal,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    lmmc_decimal_context_t work = *ctx;
    uint32_t flags = 0;
    int ret = 0, nan, sticky = 0, nonzero, half;
    int64_t ideal, adj, upper, exponent, trial, etiny;
    size_t zeros;
    dec_value_init(&tmp, &out->allocator);
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(&tmp, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, &flags);
        goto publish;
    }
    nan = dec_propagate_nan(&tmp, a, NULL, NULL, ctx, status);
    if (nan < 0) goto done;
    if (nan) goto publish;
    if (!reciprocal) work.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    etiny = ctx->emin - ctx->precision + 1;
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        if (a->negative) goto invalid;
        if (reciprocal) {
            tmp.exponent = etiny;
            flags |= LMMC_DECIMAL_CLAMPED;
        } else dec_special(&tmp, LMMC_DECIMAL_INFINITY, 0, 0, &flags);
        goto publish;
    }
    ideal = floor_half(a->exponent);
    if (!a->coefficient.len) {
        if (reciprocal) {
            dec_special(&tmp, LMMC_DECIMAL_INFINITY, a->negative,
                         LMMC_DECIMAL_DIVISION_BY_ZERO, &flags);
            goto publish;
        }
        tmp.negative = a->negative;
        tmp.exponent = ideal;
        goto finish;
    }
    if (a->negative) goto invalid;
    adj = a->exponent + (int64_t)a->digits - 1;
    upper = reciprocal ? -floor_half(adj) : floor_half(adj);
    if (reciprocal) {
        ideal = -ideal;
        /* 4.0.1 deliberately reports these even for invroot(1) and invroot(4). */
        flags |= LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT;
    }
    /* The reciprocal adjusted exponent is upper or upper-1. Range proofs
     * avoid allocating powers proportional to the absolute input exponent. */
    if (upper > ctx->emax + reciprocal) {
        dec_nat_set_u64(&tmp.coefficient, 1);
        tmp.exponent = ctx->emax + 1;
        goto finish;
    }
    if (upper < etiny - 1) {
        dec_nat_set_u64(&tmp.coefficient, 1);
        tmp.exponent = etiny - 2;
        sticky = 1;
        goto finish;
    }
    exponent = upper - ctx->precision - reciprocal;
    if (exponent < etiny - 1) exponent = etiny - 1;
    if (!reciprocal && ideal > exponent) {
        /* Detect a short exact root before expanding to the context precision.
         * In particular sqrt(4) remains allocation-bounded at MAX_PRECISION. */
        if (!scaled_root(&tmp, a, 0, ideal, &sticky)) goto done;
        if (!sticky) goto finish;
    }
    if (reciprocal) {
        /* A terminating reciprocal root has at most twice the input's digits:
         * its denominator before inversion contains only powers of 2 and 5.
         * Try that bound first when the requested precision is larger. */
        trial = upper - 2 * (int64_t)a->digits - 1;
        if (trial > exponent) {
            if (!scaled_root(&tmp, a, 1, trial, &sticky)) goto done;
            if (!sticky) goto exact;
        }
    }
    if (!scaled_root(&tmp, a, reciprocal, exponent, &sticky)) goto done;
exact:
    if (!sticky) {
        if (reciprocal && ideal > tmp.exponent) {
            if (!dec_nat_trailing_zeros(&tmp.coefficient, &zeros, &tmp.allocator)) goto done;
            if ((uint64_t)zeros > (uint64_t)(ideal - tmp.exponent))
                zeros = (size_t)(ideal - tmp.exponent);
            if (zeros) {
                if (!dec_nat_div_pow10(&tmp.coefficient, &tmp.coefficient, (uint64_t)zeros,
                                       &nonzero, &half, &tmp.allocator)) goto done;
                tmp.exponent += (int64_t)zeros;
            }
        } else if (!reciprocal && ideal < tmp.exponent) {
            /* Restoring zeros to the preferred exponent only to discard them
             * again has the same quantum and Rounded flag, without storage. */
            flags |= LMMC_DECIMAL_ROUNDED;
        }
    }
finish:
    if (!dec_finish(&tmp, sticky, &work, &flags)) goto done;
publish:
    dec_value_move(out, &tmp);
    ret = 1;
    goto done;
invalid:
    dec_special(&tmp, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
    goto publish;
done:
    *status |= ret ? flags : LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_sqrt_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return root(out, a, 0, ctx, status);
}

int lmmc_decimal_invroot_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return root(out, a, 1, ctx, status);
}
