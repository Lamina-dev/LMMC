#include <lmmc/decimal_compare.h>
#include "decimal_internal.h"

static int is_nan(const lmmc_decimal_t *a) {
    return a->kind == LMMC_DECIMAL_QUIET_NAN || a->kind == LMMC_DECIMAL_SIGNALING_NAN;
}

int lmmc_decimal_copy_abs_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           uint32_t *status) {
    if (!dec_value_copy(out, a, status)) return 0;
    out->negative = 0;
    return 1;
}

int lmmc_decimal_copy_negate_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                              uint32_t *status) {
    if (!dec_value_copy(out, a, status)) return 0;
    out->negative ^= 1;
    return 1;
}

int lmmc_decimal_copy_sign_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                            const lmmc_decimal_t *b, uint32_t *status) {
    int negative = b->negative;
    if (!dec_value_copy(out, a, status)) return 0;
    out->negative = negative;
    return 1;
}

/* NaN-free magnitude comparison. Cached digit counts avoid allocating for
 * different adjusted exponents, including arbitrarily large exponent gaps. */
static int magnitude(int *order, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                      const dec_allocator *alloc) {
    uint64_t gap;
    size_t ad, bd;
    int cmp, sign = 1;
    dec_nat scaled;
    if (a->kind == LMMC_DECIMAL_INFINITY || b->kind == LMMC_DECIMAL_INFINITY) {
        *order = (a->kind == LMMC_DECIMAL_INFINITY) - (b->kind == LMMC_DECIMAL_INFINITY);
        return 1;
    }
    if (!a->coefficient.len || !b->coefficient.len || a->exponent == b->exponent) {
        cmp = dec_nat_cmp(&a->coefficient, &b->coefficient);
        *order = (cmp > 0) - (cmp < 0);
        return 1;
    }
    if (a->exponent < b->exponent) {
        const lmmc_decimal_t *t = a;
        a = b;
        b = t;
        sign = -1;
    }
    ad = a->digits;
    bd = b->digits;
    gap = (uint64_t)a->exponent - (uint64_t)b->exponent;
    if (ad >= bd || gap > bd - ad) cmp = 1;
    else if (gap < bd - ad) cmp = -1;
    else {
        dec_nat_init(&scaled);
        if (!dec_nat_mul_pow10(&scaled, &a->coefficient, gap, alloc)) return 0;
        cmp = dec_nat_cmp(&scaled, &b->coefficient);
        dec_nat_free(&scaled, alloc);
    }
    *order = sign * ((cmp > 0) - (cmp < 0));
    return 1;
}

static int numeric(int *order, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                    const dec_allocator *alloc) {
    int cmp;
    if (a->negative != b->negative) {
        *order = lmmc_decimal_is_zero(a) && lmmc_decimal_is_zero(b)
               ? 0 : b->negative - a->negative;
        return 1;
    }
    if (!magnitude(&cmp, a, b, alloc)) return 0;
    *order = a->negative ? -cmp : cmp;
    return 1;
}

int lmmc_decimal_order_q(int *order, const lmmc_decimal_t *a,
                         const lmmc_decimal_t *b, uint32_t *status) {
    if (is_nan(a) || is_nan(b)) {
        *status |= LMMC_DECIMAL_INVALID_OPERATION;
        *order = 2;
        return 1;
    }
    if (!numeric(order, a, b, &a->allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    return 1;
}

static int total(int *order, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                  int absolute, uint32_t *status) {
    int cmp;
    if (!absolute && a->negative != b->negative) {
        *order = b->negative - a->negative;
        return 1;
    }
    if (is_nan(a) || is_nan(b)) {
        if (!is_nan(a) || !is_nan(b)) cmp = is_nan(a) ? 1 : -1;
        else if (a->kind != b->kind) cmp = a->kind == LMMC_DECIMAL_QUIET_NAN ? 1 : -1;
        else cmp = dec_nat_cmp(&a->coefficient, &b->coefficient);
    } else {
        if (!magnitude(&cmp, a, b, &a->allocator)) {
            *status |= LMMC_DECIMAL_MALLOC_ERROR;
            return 0;
        }
        if (!cmp) cmp = (a->exponent > b->exponent) - (a->exponent < b->exponent);
    }
    cmp = (cmp > 0) - (cmp < 0);
    *order = !absolute && a->negative ? -cmp : cmp;
    return 1;
}

int lmmc_decimal_compare_total_q(int *order, const lmmc_decimal_t *a,
                                 const lmmc_decimal_t *b, uint32_t *status) {
    return total(order, a, b, 0, status);
}

int lmmc_decimal_compare_total_mag_q(int *order, const lmmc_decimal_t *a,
                                     const lmmc_decimal_t *b, uint32_t *status) {
    return total(order, a, b, 1, status);
}

static int compare(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                    const lmmc_decimal_t *b, int signal,
                    const lmmc_decimal_context_t *ctx, uint32_t *status) {
    int cmp, ret;
    lmmc_decimal_t tmp;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (ret) {
        if (signal) *status |= LMMC_DECIMAL_INVALID_OPERATION;
        return ret > 0;
    }
    if (!numeric(&cmp, a, b, &out->allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    dec_value_init(&tmp, &out->allocator);
    dec_nat_set_u64(&tmp.coefficient, cmp != 0);
    tmp.negative = cmp < 0;
    dec_value_move(out, &tmp);
    return 1;
}

int lmmc_decimal_compare_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           const lmmc_decimal_t *b,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return compare(out, a, b, 0, ctx, status);
}

int lmmc_decimal_compare_signal_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                                  const lmmc_decimal_t *b,
                                  const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return compare(out, a, b, 1, ctx, status);
}

static int extremum(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                     const lmmc_decimal_t *b, int maximum, int absolute,
                     const lmmc_decimal_context_t *ctx, uint32_t *status) {
    const lmmc_decimal_t *selected;
    lmmc_decimal_t tmp;
    int cmp, ret;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    if (a->kind == LMMC_DECIMAL_QUIET_NAN && !is_nan(b)) selected = b;
    else if (b->kind == LMMC_DECIMAL_QUIET_NAN && !is_nan(a)) selected = a;
    else {
        ret = dec_propagate_nan(out, a, b, NULL, ctx, status);
        if (ret) return ret > 0;
        ret = absolute ? magnitude(&cmp, a, b, &out->allocator)
                       : numeric(&cmp, a, b, &out->allocator);
        if (!ret) {
            *status |= LMMC_DECIMAL_MALLOC_ERROR;
            return 0;
        }
        if (!cmp) {
            if (a->negative != b->negative) cmp = b->negative - a->negative;
            else {
                cmp = (a->exponent > b->exponent) - (a->exponent < b->exponent);
                if (a->negative) cmp = -cmp;
            }
        }
        selected = maximum ? (cmp < 0 ? b : a) : (cmp < 0 ? a : b);
    }
    dec_value_init(&tmp, &out->allocator);
    ret = dec_value_copy(&tmp, selected, status);
    if (ret) ret = dec_finish(&tmp, 0, ctx, status);
    if (ret) dec_value_move(out, &tmp);
    else *status |= LMMC_DECIMAL_MALLOC_ERROR;
    dec_value_clear(&tmp);
    return ret;
}

int lmmc_decimal_min_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return extremum(out, a, b, 0, 0, ctx, status);
}

int lmmc_decimal_max_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return extremum(out, a, b, 1, 0, ctx, status);
}

int lmmc_decimal_min_mag_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           const lmmc_decimal_t *b,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return extremum(out, a, b, 0, 1, ctx, status);
}

int lmmc_decimal_max_mag_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                           const lmmc_decimal_t *b,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return extremum(out, a, b, 1, 1, ctx, status);
}

static int subnormal(const lmmc_decimal_t *a, const lmmc_decimal_context_t *ctx) {
    if (a->exponent >= ctx->emin) return 0;
    return a->digits - 1 < (uint64_t)ctx->emin - (uint64_t)a->exponent;
}

int lmmc_decimal_class_q(const char **out, const lmmc_decimal_t *a,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    const char *name;
    if (!lmmc_decimal_context_valid(ctx)) {
        *status |= LMMC_DECIMAL_INVALID_CONTEXT;
        name = "NaN";
    } else if (a->kind == LMMC_DECIMAL_QUIET_NAN) name = "NaN";
    else if (a->kind == LMMC_DECIMAL_SIGNALING_NAN) name = "sNaN";
    else if (a->kind == LMMC_DECIMAL_INFINITY) name = a->negative ? "-Infinity" : "+Infinity";
    else if (!a->coefficient.len) name = a->negative ? "-Zero" : "+Zero";
    else if (subnormal(a, ctx)) name = a->negative ? "-Subnormal" : "+Subnormal";
    else name = a->negative ? "-Normal" : "+Normal";
    *out = name;
    return 1;
}

static int normal_query(int *out, const lmmc_decimal_t *a, int sub,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    int result = 0;
    if (!lmmc_decimal_context_valid(ctx)) *status |= LMMC_DECIMAL_INVALID_CONTEXT;
    else if (a->kind == LMMC_DECIMAL_FINITE && a->coefficient.len)
        result = subnormal(a, ctx) == sub;
    *out = result;
    return 1;
}

int lmmc_decimal_is_normal_q(int *out, const lmmc_decimal_t *a,
                             const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return normal_query(out, a, 0, ctx, status);
}

int lmmc_decimal_is_subnormal_q(int *out, const lmmc_decimal_t *a,
                                const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return normal_query(out, a, 1, ctx, status);
}

int lmmc_decimal_trailing_zeros_q(size_t *out, const lmmc_decimal_t *a,
                                  uint32_t *status) {
    if (a->kind != LMMC_DECIMAL_FINITE) {
        *out = 0;
        return 1;
    }
    if (!dec_nat_trailing_zeros(&a->coefficient, out, &a->allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    return 1;
}

int dec_is_integer(int *out, const lmmc_decimal_t *a,
                   const dec_allocator *alloc, uint32_t *status) {
    size_t zeros;
    uint64_t places;
    if (a->kind != LMMC_DECIMAL_FINITE) *out = 0;
    else if (!a->coefficient.len || a->exponent >= 0) *out = 1;
    else {
        places = UINT64_C(0) - (uint64_t)a->exponent;
        if (places >= a->digits || (a->coefficient.limbs[0] & 1)) *out = 0;
        else {
            if (!dec_nat_trailing_zeros(&a->coefficient, &zeros, alloc)) {
                *status |= LMMC_DECIMAL_MALLOC_ERROR;
                return 0;
            }
            *out = places <= zeros;
        }
    }
    return 1;
}

int lmmc_decimal_is_integer_q(int *out, const lmmc_decimal_t *a, uint32_t *status) {
    return dec_is_integer(out, a, &a->allocator, status);
}

static int parity(int *out, const lmmc_decimal_t *a, int odd, uint32_t *status) {
    dec_nat quotient;
    uint64_t places;
    int remainder, half, result;
    if (a->kind != LMMC_DECIMAL_FINITE) result = 0;
    else if (!a->coefficient.len || a->exponent > 0) result = !odd;
    else if (!a->exponent) result = (int)(a->coefficient.limbs[0] & 1) == odd;
    else {
        places = UINT64_C(0) - (uint64_t)a->exponent;
        if (places >= a->digits || (a->coefficient.limbs[0] & 1)) result = 0;
        else {
            dec_nat_init(&quotient);
            if (!dec_nat_div_pow10(&quotient, &a->coefficient, places,
                                   &remainder, &half, &a->allocator)) {
                *status |= LMMC_DECIMAL_MALLOC_ERROR;
                return 0;
            }
            result = !remainder && (int)(quotient.limbs[0] & 1) == odd;
            dec_nat_free(&quotient, &a->allocator);
        }
    }
    *out = result;
    return 1;
}

int lmmc_decimal_is_odd_q(int *out, const lmmc_decimal_t *a, uint32_t *status) {
    return parity(out, a, 1, status);
}

int lmmc_decimal_is_even_q(int *out, const lmmc_decimal_t *a, uint32_t *status) {
    return parity(out, a, 0, status);
}

