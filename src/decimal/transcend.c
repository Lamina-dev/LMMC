#include <lmmc/decimal_transcend.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>
#include "decimal_internal.h"

#define RI (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT)
#define RANGE (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW | \
               LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_CLAMPED)
#define TRY(expr) do { if (!(expr)) goto done; } while (0)

typedef struct interval {
    lmmc_decimal_t lo, hi;
} interval;

static void iv_init(interval *v, const dec_allocator *alloc) {
    dec_value_init(&v->lo, alloc);
    dec_value_init(&v->hi, alloc);
}

static void iv_clear(interval *v) {
    dec_value_clear(&v->lo);
    dec_value_clear(&v->hi);
}

static int number(lmmc_decimal_t *v, int64_t n) {
    uint32_t flags = 0;
    return lmmc_decimal_set_i64_exact_q(v, n, &flags);
}

static int iv_number(interval *v, int64_t n) {
    return number(&v->lo, n) && number(&v->hi, n);
}

static int iv_point(interval *v, const lmmc_decimal_t *a) {
    uint32_t flags = 0;
    return dec_value_copy(&v->lo, a, &flags) && dec_value_copy(&v->hi, a, &flags);
}

static int order(const lmmc_decimal_t *a, const lmmc_decimal_t *b, int *cmp) {
    uint32_t flags = 0;
    return lmmc_decimal_order_q(cmp, a, b, &flags);
}

static void iv_negate(interval *v) {
    lmmc_decimal_t tmp;
    dec_value_init(&tmp, &v->lo.allocator);
    dec_value_move(&tmp, &v->lo);
    dec_value_move(&v->lo, &v->hi);
    dec_value_move(&v->hi, &tmp);
    v->lo.negative ^= 1;
    v->hi.negative ^= 1;
    dec_value_clear(&tmp);
}

/* Normalize products and quotients before rounding and restore their scale
 * afterwards. This keeps intermediate exp squarings outside the public range
 * without asking public arithmetic to accept an invalid context. */
static int product(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                   const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int64_t scale = a->exponent + b->exponent +
        (int64_t)a->digits + (int64_t)b->digits - 1;
    int ok = 0;
    dec_value_init(&tmp, &out->allocator);
    TRY(dec_nat_mul(&tmp.coefficient, &a->coefficient, &b->coefficient, &out->allocator));
    tmp.exponent = 1 - (int64_t)a->digits - (int64_t)b->digits;
    tmp.negative = a->negative ^ b->negative;
    TRY(dec_finish(&tmp, 0, ctx, &flags));
    tmp.exponent += scale;
    dec_value_move(out, &tmp);
    ok = 1;
done:
    dec_value_clear(&tmp);
    return ok;
}

static int quotient(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                    const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx) {
    lmmc_decimal_t tmp;
    dec_nat numerator, denominator, remainder;
    uint32_t flags = 0;
    int64_t shift = ctx->precision + 2 + (int64_t)b->digits - (int64_t)a->digits;
    int64_t scale = a->exponent - b->exponent - shift + ctx->precision + 2;
    int ok = 0;
    dec_value_init(&tmp, &out->allocator);
    dec_nat_init(&numerator); dec_nat_init(&denominator); dec_nat_init(&remainder);
    TRY(dec_nat_mul_pow10(&numerator, &a->coefficient,
                          shift > 0 ? (uint64_t)shift : 0, &out->allocator));
    TRY(dec_nat_mul_pow10(&denominator, &b->coefficient,
                          shift < 0 ? (uint64_t)-shift : 0, &out->allocator));
    TRY(dec_nat_divmod(&tmp.coefficient, &remainder, &numerator, &denominator, &out->allocator));
    tmp.exponent = -ctx->precision - 2;
    tmp.negative = a->negative ^ b->negative;
    TRY(dec_finish(&tmp, remainder.len != 0, ctx, &flags));
    tmp.exponent += scale;
    dec_value_move(out, &tmp);
    ok = 1;
done:
    dec_nat_free(&numerator, &out->allocator);
    dec_nat_free(&denominator, &out->allocator);
    dec_nat_free(&remainder, &out->allocator);
    dec_value_clear(&tmp);
    return ok;
}

static int iv_add(interval *out, const interval *a, const interval *b,
                  const lmmc_decimal_context_t *ctx) {
    interval tmp;
    lmmc_decimal_context_t work = *ctx;
    uint32_t flags = 0;
    int ok = 0;
    iv_init(&tmp, &out->lo.allocator);
    work.round = LMMC_DECIMAL_ROUND_FLOOR;
    TRY(lmmc_decimal_add_q(&tmp.lo, &a->lo, &b->lo, &work, &flags));
    work.round = LMMC_DECIMAL_ROUND_CEILING;
    TRY(lmmc_decimal_add_q(&tmp.hi, &a->hi, &b->hi, &work, &flags));
    dec_value_move(&out->lo, &tmp.lo);
    dec_value_move(&out->hi, &tmp.hi);
    ok = 1;
done:
    iv_clear(&tmp);
    return ok;
}

/* A bilinear function takes its extrema on a rectangle at its corners.
 * Division has the same property when the denominator does not cross zero.
 * All callers establish that precondition before constructing the quotient. */
static int iv_binary(interval *out, const interval *a, const interval *b,
                     int divide, const lmmc_decimal_context_t *ctx) {
    interval tmp;
    lmmc_decimal_t v;
    const lmmc_decimal_t *x[2] = {&a->lo, &a->hi};
    const lmmc_decimal_t *y[2] = {&b->lo, &b->hi};
    lmmc_decimal_context_t work = *ctx;
    int i, j, k, cmp, ok = 0;
    uint32_t flags = 0;
    iv_init(&tmp, &out->lo.allocator);
    dec_value_init(&v, &out->lo.allocator);
    for (k = 0; k < 2; ++k) {
        lmmc_decimal_t *bound = k ? &tmp.hi : &tmp.lo;
        work.round = k ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
        if ((!a->lo.negative || !a->lo.coefficient.len) &&
            (!b->lo.negative || !b->lo.coefficient.len)) {
            TRY(divide ? quotient(bound, x[k], y[1-k], &work) :
                         product(bound, x[k], y[k], &work));
            continue;
        }
        for (i = 0; i < 2; ++i) for (j = 0; j < 2; ++j) {
            TRY(divide ? quotient(&v, x[i], y[j], &work) : product(&v, x[i], y[j], &work));
            if (!i && !j) TRY(dec_value_copy(bound, &v, &flags));
            else {
                TRY(order(&v, bound, &cmp));
                if ((k && cmp > 0) || (!k && cmp < 0)) dec_value_move(bound, &v);
            }
        }
    }
    dec_value_move(&out->lo, &tmp.lo);
    dec_value_move(&out->hi, &tmp.hi);
    ok = 1;
done:
    dec_value_clear(&v);
    iv_clear(&tmp);
    return ok;
}

static int iv_scale(interval *out, const interval *a, int64_t n,
                    int divide, const lmmc_decimal_context_t *ctx) {
    interval b;
    int ok;
    iv_init(&b, &out->lo.allocator);
    ok = iv_number(&b, n) && iv_binary(out, a, &b, divide, ctx);
    iv_clear(&b);
    return ok;
}

/* ln(a/b) = 2 sum(z^(2k+1)/(2k+1)), z=(a-b)/(a+b).
 * Here 1/2 <= a/b <= 2. Form a-b from the original operand, not a
 * precision-rounded copy: cancellation near one must retain every input bit.
 * After n terms the omitted magnitude is at most
 * 2 |z|^(2n+1)/((2n+1)(1-z*z)) <= 3 |z|^(2n+1).
 * Terms are positive after taking |a-b|, so directed arithmetic and this
 * geometric majorant enclose the infinite sum without a heuristic cutoff. */
static int log_ratio(interval *out, const lmmc_decimal_t *a, int64_t b,
                     const lmmc_decimal_context_t *ctx) {
    interval z, square, power, sum, term, denominator, numerator, unit;
    lmmc_decimal_t epsilon;
    lmmc_decimal_context_t work = *ctx;
    uint32_t flags = 0;
    int cmp, negative, ok = 0;
    int64_t n = 1;
    iv_init(&z, &out->lo.allocator);
    iv_init(&square, &out->lo.allocator);
    iv_init(&power, &out->lo.allocator);
    iv_init(&sum, &out->lo.allocator);
    iv_init(&term, &out->lo.allocator);
    iv_init(&denominator, &out->lo.allocator);
    iv_init(&numerator, &out->lo.allocator);
    iv_init(&unit, &out->lo.allocator);
    dec_value_init(&epsilon, &out->lo.allocator);
    TRY(iv_number(&unit, b));
    TRY(order(a, &unit.lo, &cmp));
    negative = cmp < 0;
    work.round = LMMC_DECIMAL_ROUND_FLOOR;
    TRY(lmmc_decimal_subtract_q(&numerator.lo, negative ? &unit.lo : a,
                                negative ? a : &unit.lo, &work, &flags));
    TRY(lmmc_decimal_add_q(&denominator.lo, a, &unit.lo, &work, &flags));
    work.round = LMMC_DECIMAL_ROUND_CEILING;
    TRY(lmmc_decimal_subtract_q(&numerator.hi, negative ? &unit.hi : a,
                                negative ? a : &unit.hi, &work, &flags));
    TRY(lmmc_decimal_add_q(&denominator.hi, a, &unit.hi, &work, &flags));
    TRY(iv_binary(&z, &numerator, &denominator, 1, ctx));
    TRY(iv_binary(&square, &z, &z, 0, ctx));
    TRY(iv_point(&power, &z.lo));
    TRY(dec_value_copy(&power.hi, &z.hi, &flags));
    TRY(iv_number(&sum, 0));
    TRY(number(&epsilon, 1));
    epsilon.exponent = z.hi.exponent + (int64_t)z.hi.digits - ctx->precision - 2;
    for (;;) {
        TRY(iv_scale(&term, &power, n, 1, ctx));
        TRY(iv_add(&sum, &sum, &term, ctx));
        TRY(iv_binary(&power, &power, &square, 0, ctx));
        TRY(order(&power.hi, &epsilon, &cmp));
        if (cmp <= 0) break;
        n += 2;
    }
    TRY(iv_scale(&sum, &sum, 2, 0, ctx));
    TRY(iv_scale(&power, &power, 3, 0, ctx));
    work.round = LMMC_DECIMAL_ROUND_CEILING;
    TRY(lmmc_decimal_add_q(&sum.hi, &sum.hi, &power.hi, &work, &flags));
    if (negative) iv_negate(&sum);
    dec_value_move(&out->lo, &sum.lo);
    dec_value_move(&out->hi, &sum.hi);
    ok = 1;
done:
    iv_clear(&z); iv_clear(&square); iv_clear(&power); iv_clear(&sum);
    iv_clear(&term); iv_clear(&denominator); iv_clear(&numerator); iv_clear(&unit);
    dec_value_clear(&epsilon);
    return ok;
}

static int log_ten(interval *out, const lmmc_decimal_context_t *ctx) {
    interval two, tail;
    lmmc_decimal_t a;
    int ok = 0;
    iv_init(&two, &out->lo.allocator);
    iv_init(&tail, &out->lo.allocator);
    dec_value_init(&a, &out->lo.allocator);
    TRY(number(&a, 2));
    TRY(log_ratio(&two, &a, 1, ctx));
    TRY(number(&a, 10));
    TRY(log_ratio(&tail, &a, 8, ctx));
    TRY(iv_scale(&two, &two, 3, 0, ctx));
    TRY(iv_add(out, &two, &tail, ctx));
    ok = 1;
done:
    iv_clear(&two); iv_clear(&tail); dec_value_clear(&a);
    return ok;
}

static int logarithm(interval *out, const lmmc_decimal_t *a,
                     const lmmc_decimal_context_t *ctx, const interval *ln10) {
    interval main, two, ten;
    lmmc_decimal_t m, limit;
    uint32_t flags = 0;
    int cmp, k, ok = 0;
    int64_t adjusted = a->exponent + (int64_t)a->digits - 1;
    iv_init(&main, &out->lo.allocator);
    iv_init(&two, &out->lo.allocator);
    iv_init(&ten, &out->lo.allocator);
    dec_value_init(&m, &out->lo.allocator);
    dec_value_init(&limit, &out->lo.allocator);
    /* Keep [0.5,2] unreduced: ln(0.999...999) must not subtract ln(10)
     * from an almost equal constant and lose the input's small difference. */
    TRY(number(&limit, 5)); limit.exponent = -1;
    TRY(order(a, &limit, &cmp));
    if (cmp >= 0) {
        TRY(number(&limit, 2));
        TRY(order(a, &limit, &cmp));
        if (cmp <= 0) { TRY(log_ratio(out, a, 1, ctx)); ok = 1; goto done; }
    }
    TRY(dec_value_copy(&m, a, &flags));
    m.exponent = 1 - (int64_t)m.digits;
    k = 0;
    for (;;) {
        TRY(number(&limit, INT64_C(2) << k));
        TRY(order(&m, &limit, &cmp));
        if (cmp <= 0) break;
        ++k;
    }
    TRY(log_ratio(&main, &m, INT64_C(1) << k, ctx));
    if (k) {
        TRY(number(&limit, 2));
        TRY(log_ratio(&two, &limit, 1, ctx));
        TRY(iv_scale(&two, &two, k, 0, ctx));
        TRY(iv_add(&main, &main, &two, ctx));
    }
    if (adjusted) {
        if (ln10) TRY(iv_scale(&ten, ln10, adjusted, 0, ctx));
        else {
            TRY(log_ten(&ten, ctx));
            TRY(iv_scale(&ten, &ten, adjusted, 0, ctx));
        }
        TRY(iv_add(&main, &main, &ten, ctx));
    }
    dec_value_move(&out->lo, &main.lo);
    dec_value_move(&out->hi, &main.hi);
    ok = 1;
done:
    iv_clear(&main); iv_clear(&two); iv_clear(&ten);
    dec_value_clear(&m); dec_value_clear(&limit);
    return ok;
}

/* exp(|x|/2^k), with |x|/2^k <= 1/8. The ratio of successive
 * Taylor terms is <= 1/8, so the tail after a term is < 2*next_term.
 * Positive squaring is monotone; reciprocal reverses positive bounds.
 * Every truncation and every reduction is rounded outwards. */
static int exponential(interval *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_context_t *ctx) {
    interval r, term, sum, one;
    lmmc_decimal_t limit, epsilon;
    lmmc_decimal_context_t work = *ctx;
    uint32_t flags = 0;
    int cmp, k = 0, ok = 0;
    int64_t n = 1;
    iv_init(&r, &out->lo.allocator); iv_init(&term, &out->lo.allocator);
    iv_init(&sum, &out->lo.allocator); iv_init(&one, &out->lo.allocator);
    dec_value_init(&limit, &out->lo.allocator);
    dec_value_init(&epsilon, &out->lo.allocator);
    TRY(iv_point(&r, a)); r.lo.negative = r.hi.negative = 0;
    TRY(number(&limit, 125)); limit.exponent = -3;
    for (;;) {
        TRY(order(&r.hi, &limit, &cmp));
        if (cmp <= 0) break;
        TRY(iv_scale(&r, &r, 2, 1, ctx));
        ++k;
    }
    TRY(iv_number(&term, 1)); TRY(iv_number(&sum, 1)); TRY(iv_number(&one, 1));
    TRY(number(&epsilon, 1)); epsilon.exponent = -ctx->precision - 2;
    for (;;) {
        TRY(iv_binary(&term, &term, &r, 0, ctx));
        TRY(iv_scale(&term, &term, n, 1, ctx));
        TRY(order(&term.hi, &epsilon, &cmp));
        if (cmp <= 0) break;
        TRY(iv_add(&sum, &sum, &term, ctx));
        ++n;
    }
    TRY(iv_scale(&term, &term, 2, 0, ctx));
    work.round = LMMC_DECIMAL_ROUND_CEILING;
    TRY(lmmc_decimal_add_q(&sum.hi, &sum.hi, &term.hi, &work, &flags));
    while (k--) TRY(iv_binary(&sum, &sum, &sum, 0, ctx));
    if (a->negative) TRY(iv_binary(&sum, &one, &sum, 1, ctx));
    dec_value_move(&out->lo, &sum.lo);
    dec_value_move(&out->hi, &sum.hi);
    ok = 1;
done:
    iv_clear(&r); iv_clear(&term); iv_clear(&sum); iv_clear(&one);
    dec_value_clear(&limit); dec_value_clear(&epsilon);
    return ok;
}

/* Far range decisions use 2 < ln(10) < 3. The witnesses are beyond
 * all rounding breakpoints, including gradual underflow and 05UP. */
static int range_bound(const interval *x, const lmmc_decimal_context_t *ctx,
                       int *which) {
    lmmc_decimal_t bound;
    int cmp, ok = 0;
    dec_value_init(&bound, &x->lo.allocator);
    *which = 0;
    TRY(number(&bound, 3 * (ctx->emax + 1)));
    TRY(order(&x->lo, &bound, &cmp));
    if (cmp > 0) { *which = 1; ok = 1; goto done; }
    TRY(number(&bound, -3 * (-(ctx->emin - ctx->precision + 1) + 1)));
    TRY(order(&x->hi, &bound, &cmp));
    if (cmp < 0) *which = -1;
    ok = 1;
done:
    dec_value_clear(&bound);
    return ok;
}

static int range_result(lmmc_decimal_t *out, int which, int negative,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    int ok = 0;
    dec_value_init(&tmp, &out->allocator);
    TRY(number(&tmp, 1));
    tmp.negative = negative;
    tmp.exponent = which > 0 ? ctx->emax + 1 : ctx->emin - ctx->precision - 2;
    TRY(dec_finish(&tmp, 0, ctx, &flags));
    dec_value_move(out, &tmp);
    *status |= flags | RI;
    ok = 1;
done:
    dec_value_clear(&tmp);
    return ok;
}

static int strip_trailing_zeros(lmmc_decimal_t *a) {
    size_t zeros;
    int remainder, half;
    if (!a->coefficient.len) return 1;
    if (!dec_nat_trailing_zeros(&a->coefficient, &zeros, &a->allocator)) return 0;
    if (!zeros) return 1;
    if (!dec_nat_div_pow10(&a->coefficient, &a->coefficient, (uint64_t)zeros,
                           &remainder, &half, &a->allocator)) return 0;
    a->exponent += (int64_t)zeros;
    a->digits -= zeros;
    return 1;
}

/* CR paths require equality of the rounded endpoints AND all range flags.
 * No iteration limit relaxes that condition. Nonidentity exp/ln results
 * are irrational; non-power-of-ten log10 inputs have irrational results too,
 * so they cannot be exact decimal rounding breakpoints.
 *
 * Pow may be exactly at a breakpoint (including a noninteger power). Its
 * permitted fallback uses an enclosure of width < 0.001 ULP, where ULP is
 * the smaller endpoint decade's spacing, floored at etiny. Forming the
 * midpoint at p+12 or more digits adds < 0.001 ULP of error. Final rounding
 * therefore has error < 0.5 ULP + 0.002 ULP for nearest, or < 1 ULP +
 * 0.002 ULP otherwise. This avoids an unprovable Ziv exit on rational powers
 * while strengthening the documented 0.1 ULP allowance. */
static int rounded_interval(lmmc_decimal_t *out, const interval *v,
                            int approximate, int reciprocal, int force_inexact,
                            const lmmc_decimal_context_t *ctx,
                            const lmmc_decimal_context_t *work, uint32_t *status) {
    lmmc_decimal_t lo, hi, width, ulp, midpoint, two;
    lmmc_decimal_context_t up = *work;
    uint32_t lf = 0, hf = 0, scratch = 0;
    int cmp, exact, ready = 0, ret = -1;
    int64_t le, he, exponent;
    dec_value_init(&lo, &out->allocator); dec_value_init(&hi, &out->allocator);
    dec_value_init(&width, &out->allocator); dec_value_init(&ulp, &out->allocator);
    dec_value_init(&midpoint, &out->allocator); dec_value_init(&two, &out->allocator);
    TRY(order(&v->lo, &v->hi, &cmp));
    exact = cmp == 0;
    TRY(dec_value_copy(&lo, &v->lo, &scratch));
    TRY(dec_value_copy(&hi, &v->hi, &scratch));
    if (reciprocal && exact) {
        TRY(strip_trailing_zeros(&lo)); TRY(strip_trailing_zeros(&hi));
    }
    TRY(dec_finish(&lo, 0, ctx, &lf));
    TRY(dec_finish(&hi, 0, ctx, &hf));
    if (force_inexact || !exact) {
        lf |= RI; hf |= RI;
        if (lf & LMMC_DECIMAL_SUBNORMAL) lf |= LMMC_DECIMAL_UNDERFLOW;
        if (hf & LMMC_DECIMAL_SUBNORMAL) hf |= LMMC_DECIMAL_UNDERFLOW;
    }
    TRY(order(&lo, &hi, &cmp));
    ready = cmp == 0 && (lf & RANGE) == (hf & RANGE);
    if (!ready && approximate) {
        /* Subtract after rescaling both exponents by the same offset.
         * Large exp outputs can lie outside the public intermediate range. */
        le = v->lo.exponent + (int64_t)v->lo.digits - 1;
        he = v->hi.exponent + (int64_t)v->hi.digits - 1;
        exponent = le < he ? le : he;
        TRY(dec_value_copy(&midpoint, &v->lo, &scratch));
        TRY(dec_value_copy(&width, &v->hi, &scratch));
        midpoint.exponent -= exponent;
        width.exponent -= exponent;
        up.round = LMMC_DECIMAL_ROUND_CEILING;
        TRY(lmmc_decimal_subtract_q(&width, &width, &midpoint, &up, &scratch));
        TRY(number(&ulp, 1));
        ulp.exponent = 1 - ctx->precision;
        if (ctx->emin - ctx->precision + 1 - exponent > ulp.exponent)
            ulp.exponent = ctx->emin - ctx->precision + 1 - exponent;
        ulp.exponent -= 3;
        TRY(order(&width, &ulp, &cmp));
        if (cmp < 0) {
            /* Midpoint, not an endpoint, avoids systematic downward bias. */
            TRY(number(&two, 2));
            TRY(quotient(&width, &width, &two, &up));
            TRY(lmmc_decimal_add_q(&midpoint, &midpoint, &width, &up, &scratch));
            midpoint.exponent += exponent;
            lf = 0;
            TRY(dec_finish(&midpoint, 0, ctx, &lf));
            lf |= RI;
            if (lf & LMMC_DECIMAL_SUBNORMAL) lf |= LMMC_DECIMAL_UNDERFLOW;
            dec_value_move(&lo, &midpoint);
            ready = 1;
        }
    }
    if (ready) {
        if ((lf & LMMC_DECIMAL_INEXACT) && lo.kind == LMMC_DECIMAL_FINITE &&
            lo.coefficient.len && lo.digits < (uint64_t)ctx->precision) {
            int64_t places = ctx->precision - (int64_t)lo.digits;
            int64_t available = lo.exponent - (ctx->emin - ctx->precision + 1);
            if (places > available) places = available;
            if (places > 0) {
                TRY(dec_nat_mul_pow10(&lo.coefficient, &lo.coefficient,
                                      (uint64_t)places, &out->allocator));
                lo.exponent -= places;
                lo.digits += (size_t)places;
            }
        }
        dec_value_move(out, &lo);
        *status |= lf;
        ret = 1;
    } else ret = 0;
done:
    dec_value_clear(&lo); dec_value_clear(&hi); dec_value_clear(&width);
    dec_value_clear(&ulp); dec_value_clear(&midpoint); dec_value_clear(&two);
    return ret;
}

static int more_precision(lmmc_decimal_context_t *ctx) {
    /* Exhausting the representable workspace is a storage failure, not a
     * numerical shortcut or an arbitrary convergence/iteration limit. */
    if (ctx->precision > LMMC_DECIMAL_MAX_PRECISION / 2) return 0;
    ctx->precision *= 2;
    return 1;
}

enum { OP_EXP, OP_LN, OP_LOG10, OP_LN10 };

static int transcend(lmmc_decimal_t *out, const lmmc_decimal_t *a, int op,
                     const lmmc_decimal_context_t *ctx, uint32_t *status) {
    interval v, ten;
    lmmc_decimal_t one;
    lmmc_decimal_context_t target = *ctx, work;
    uint32_t flags = 0;
    size_t zeros;
    int cmp, range, result, ok = 0;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    target.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    if (a) {
        result = dec_propagate_nan(out, a, NULL, NULL, ctx, status);
        if (result) return result > 0;
        if (a->kind == LMMC_DECIMAL_INFINITY) {
            if (op == OP_EXP && a->negative) {
                dec_special(out, LMMC_DECIMAL_FINITE, 0, 0, status);
            } else if (op != OP_EXP && a->negative) {
                dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
            } else dec_special(out, LMMC_DECIMAL_INFINITY, 0, 0, status);
            return 1;
        }
        if (op != OP_EXP && !a->coefficient.len) {
            dec_special(out, LMMC_DECIMAL_INFINITY, 1, 0, status);
            return 1;
        }
        if (op != OP_EXP && a->negative) {
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
            return 1;
        }
    }
    iv_init(&v, &out->allocator); iv_init(&ten, &out->allocator);
    dec_value_init(&one, &out->allocator);
    TRY(number(&one, 1));
    if (a) {
        TRY(order(a, &one, &cmp));
        if (op == OP_EXP && !a->coefficient.len) {
            dec_value_move(out, &one); ok = 1; goto done;
        }
        if (op == OP_LN && cmp == 0) {
            dec_special(out, LMMC_DECIMAL_FINITE, 0, 0, status);
            ok = 1; goto done;
        }
        if (op == OP_LOG10) {
            TRY(dec_nat_trailing_zeros(&a->coefficient, &zeros, &out->allocator));
            if (zeros == a->digits - 1) {
                dec_nat leading;
                int remainder, half, is_power;
                dec_nat_init(&leading);
                result = dec_nat_div_pow10(&leading, &a->coefficient, zeros,
                                           &remainder, &half, &out->allocator);
                is_power = result && leading.len == 1 && leading.limbs[0] == 1;
                dec_nat_free(&leading, &out->allocator);
                TRY(result);
                if (is_power) {
                    TRY(number(&one, a->exponent + (int64_t)zeros));
                    TRY(dec_finish(&one, 0, &target, &flags));
                    dec_value_move(out, &one);
                    *status |= flags; ok = 1; goto done;
                }
            }
        }
        if (op == OP_EXP) {
            TRY(iv_point(&v, a));
            TRY(range_bound(&v, &target, &range));
            if (range) {
                TRY(range_result(out, range, 0, &target, status));
                ok = 1; goto done;
            }
        }
    }
    lmmc_decimal_context_default(&work);
    if (ctx->precision > LMMC_DECIMAL_MAX_PRECISION - 12) goto done;
    work.precision = ctx->precision + 12;
    for (;;) {
        if (op == OP_EXP) TRY(exponential(&v, a, &work));
        else if (op == OP_LN10) TRY(log_ten(&v, &work));
        else {
            if (op == OP_LOG10) TRY(log_ten(&ten, &work));
            TRY(logarithm(&v, a, &work, op == OP_LOG10 ? &ten : NULL));
            if (op == OP_LOG10) {
                TRY(iv_binary(&v, &v, &ten, 1, &work));
            }
        }
        result = rounded_interval(out, &v, 0, 0, 1, &target, &work, status);
        if (result < 0) goto done;
        if (result) { ok = 1; break; }
        TRY(more_precision(&work));
    }
done:
    iv_clear(&v); iv_clear(&ten); dec_value_clear(&one);
    if (!ok) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return ok;
}

int lmmc_decimal_exp_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return transcend(out, a, OP_EXP, ctx, status);
}

int lmmc_decimal_ln_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                      const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return transcend(out, a, OP_LN, ctx, status);
}

int lmmc_decimal_log10_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                         const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return transcend(out, a, OP_LOG10, ctx, status);
}

int lmmc_decimal_ln10_q(lmmc_decimal_t *out, int64_t precision, uint32_t *status) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_default(&ctx);
    ctx.precision = precision;
    return transcend(out, NULL, OP_LN10, &ctx, status);
}

static int integer_power(interval *out, const lmmc_decimal_t *a, uint64_t n,
                         int reciprocal, const lmmc_decimal_context_t *ctx) {
    interval factor, result, one;
    int ok = 0;
    iv_init(&factor, &out->lo.allocator);
    iv_init(&result, &out->lo.allocator);
    iv_init(&one, &out->lo.allocator);
    TRY(iv_point(&factor, a)); TRY(iv_number(&result, 1));
    while (n) {
        if (n & 1) TRY(iv_binary(&result, &result, &factor, 0, ctx));
        n >>= 1;
        if (n) TRY(iv_binary(&factor, &factor, &factor, 0, ctx));
    }
    if (reciprocal) {
        TRY(iv_number(&one, 1));
        TRY(iv_binary(&result, &one, &result, 1, ctx));
    }
    dec_value_move(&out->lo, &result.lo);
    dec_value_move(&out->hi, &result.hi);
    ok = 1;
done:
    iv_clear(&factor); iv_clear(&result); iv_clear(&one);
    return ok;
}

static int padded_one(lmmc_decimal_t *out, int negative, int64_t places) {
    lmmc_decimal_t tmp;
    int ok = 0;
    dec_value_init(&tmp, &out->allocator);
    TRY(number(&tmp, 1));
    TRY(dec_nat_mul_pow10(&tmp.coefficient, &tmp.coefficient,
                          (uint64_t)places, &out->allocator));
    tmp.exponent = -places;
    tmp.negative = negative;
    /* Like exp(0) and ln(1), upstream power-of-one shortcuts do not clamp. */
    tmp.digits = (size_t)places + 1;
    dec_value_move(out, &tmp);
    ok = 1;
done:
    dec_value_clear(&tmp);
    return ok;
}

/* Powers of ten with arbitrary-size integer exponents do not need a series.
 * The decimal product computes the resulting exponent before any coefficient
 * expansion. This also covers exponents too large for the native getters. */
static int power_ten(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                     const lmmc_decimal_t *b, int negative,
                     const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t exponent, factor, bound, tmp;
    lmmc_decimal_context_t work;
    uint32_t flags = 0;
    int cmp, ok = 0;
    int64_t e, ideal, places;
    dec_value_init(&exponent, &out->allocator); dec_value_init(&factor, &out->allocator);
    dec_value_init(&bound, &out->allocator); dec_value_init(&tmp, &out->allocator);
    lmmc_decimal_context_default(&work);
    if (b->digits > (size_t)(LMMC_DECIMAL_MAX_PRECISION - 20)) goto done;
    work.precision = (int64_t)b->digits + 20;
    TRY(number(&factor, a->exponent + (int64_t)a->digits - 1));
    TRY(lmmc_decimal_multiply_q(&exponent, &factor, b, &work, &flags));
    TRY(number(&bound, ctx->emax + 1));
    TRY(order(&exponent, &bound, &cmp));
    if (cmp >= 0) {
        TRY(range_result(out, 1, negative, ctx, status)); ok = 1; goto done;
    }
    TRY(number(&bound, ctx->emin - ctx->precision - 1));
    TRY(order(&exponent, &bound, &cmp));
    if (cmp <= 0) {
        TRY(range_result(out, -1, negative, ctx, status)); ok = 1; goto done;
    }
    flags = 0;
    TRY(lmmc_decimal_get_i64_q(&e, &exponent, &flags));
    places = 0;
    if (!b->negative && a->digits > 1) {
        TRY(number(&factor, (int64_t)a->digits - 1));
        TRY(lmmc_decimal_multiply_q(&exponent, &factor, b, &work, &flags));
        TRY(number(&bound, ctx->precision - 1));
        TRY(order(&exponent, &bound, &cmp));
        if (cmp > 0) {
            places = ctx->precision - 1;
            flags = LMMC_DECIMAL_ROUNDED;
        } else {
            flags = 0;
            TRY(lmmc_decimal_get_i64_q(&places, &exponent, &flags));
        }
    } else flags = 0;
    ideal = e - places;
    TRY(number(&tmp, 1));
    TRY(dec_nat_mul_pow10(&tmp.coefficient, &tmp.coefficient,
                          (uint64_t)places, &out->allocator));
    tmp.exponent = ideal; tmp.negative = negative;
    TRY(dec_finish(&tmp, 0, ctx, &flags));
    dec_value_move(out, &tmp); *status |= flags; ok = 1;
done:
    dec_value_clear(&exponent); dec_value_clear(&factor);
    dec_value_clear(&bound); dec_value_clear(&tmp);
    return ok;
}

int lmmc_decimal_pow_q(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                       const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                       uint32_t *status) {
    lmmc_decimal_t base, exponent, one;
    interval v, x, y, lower, upper;
    lmmc_decimal_context_t work;
    uint32_t flags = 0;
    uint64_t n = 0, places;
    size_t zeros;
    int integer, odd, negative, cmp, native = 0, range, result, ok = 0;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    result = dec_propagate_nan(out, a, b, NULL, ctx, status);
    if (result) return result > 0;
    dec_value_init(&base, &out->allocator); dec_value_init(&exponent, &out->allocator);
    dec_value_init(&one, &out->allocator);
    iv_init(&v, &out->allocator); iv_init(&x, &out->allocator); iv_init(&y, &out->allocator);
    iv_init(&lower, &out->allocator); iv_init(&upper, &out->allocator);
    TRY(dec_value_copy(&base, a, &flags)); base.negative = 0;
    TRY(dec_value_copy(&exponent, b, &flags));
    TRY(lmmc_decimal_is_integer_q(&integer, &exponent, &flags));
    TRY(lmmc_decimal_is_odd_q(&odd, &exponent, &flags));
    negative = a->negative && odd;
    TRY(number(&one, 1));
    if (a->kind == LMMC_DECIMAL_FINITE && !a->coefficient.len) {
        if (b->kind == LMMC_DECIMAL_FINITE && !b->coefficient.len)
            dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        else dec_special(out, b->negative ? LMMC_DECIMAL_INFINITY : LMMC_DECIMAL_FINITE,
                          negative, 0, status);
        ok = 1; goto done;
    }
    if (a->negative && !integer) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, status);
        ok = 1; goto done;
    }
    TRY(order(&base, &one, &cmp));
    if (b->kind == LMMC_DECIMAL_INFINITY) {
        if (!cmp) {
            TRY(padded_one(out, 0, ctx->precision - 1));
            *status |= RI;
        } else {
            dec_special(out, (cmp > 0) != b->negative ? LMMC_DECIMAL_INFINITY :
                          LMMC_DECIMAL_FINITE, 0, 0, status);
        }
        ok = 1; goto done;
    }
    if (a->kind == LMMC_DECIMAL_INFINITY) {
        if (!b->coefficient.len) dec_value_move(out, &one);
        else dec_special(out, b->negative ? LMMC_DECIMAL_FINITE : LMMC_DECIMAL_INFINITY,
                          negative, 0, status);
        ok = 1; goto done;
    }
    if (!b->coefficient.len) {
        dec_value_move(out, &one); ok = 1; goto done;
    }
    if (integer) {
        exponent.negative = 0;
        flags = 0;
        native = lmmc_decimal_get_u64_q(&n, &exponent, &flags);
        if (!native && (flags & LMMC_DECIMAL_MALLOC_ERROR)) goto done;
        flags = 0;
        exponent.negative = b->negative;
    }
    if (!cmp) {
        places = 0;
        if (!integer) { places = (uint64_t)ctx->precision - 1; flags = RI; }
        else if (!b->negative && a->exponent < 0) {
            if (!native || n > (uint64_t)(ctx->precision - 1) / (uint64_t)-a->exponent) {
                places = (uint64_t)ctx->precision - 1;
                flags = LMMC_DECIMAL_ROUNDED;
            } else places = n * (uint64_t)-a->exponent;
        }
        TRY(padded_one(out, negative, (int64_t)places));
        *status |= flags; ok = 1; goto done;
    }
    if (integer) {
        TRY(dec_nat_trailing_zeros(&base.coefficient, &zeros, &out->allocator));
        if (zeros == base.digits - 1) {
            dec_nat leading;
            int remainder, half, is_power;
            dec_nat_init(&leading);
            result = dec_nat_div_pow10(&leading, &base.coefficient, zeros,
                                       &remainder, &half, &out->allocator);
            is_power = result && leading.len == 1 && leading.limbs[0] == 1;
            dec_nat_free(&leading, &out->allocator);
            TRY(result);
            if (is_power) {
                TRY(power_ten(out, &base, b, negative, ctx, status)); ok = 1; goto done;
            }
        }
    }
    lmmc_decimal_context_default(&work);
    if (ctx->precision > LMMC_DECIMAL_MAX_PRECISION - 12) goto done;
    work.precision = ctx->precision + 12;
    TRY(iv_point(&y, b));
    for (;;) {
        int64_t adjusted = base.exponent + (int64_t)base.digits - 1;
        uint64_t magnitude = (uint64_t)(adjusted < 0 ? -adjusted : adjusted) + 1;
        /* |log10(base)| < |adjusted|+1 bounds every binary-power
         * intermediate. Most integer powers need no logarithms at all. */
        if (integer && native &&
            n <= (uint64_t)(3 * LMMC_DECIMAL_MAX_EMAX) / magnitude) {
            TRY(integer_power(&v, &base, n, b->negative, &work));
            goto round_power;
        }
        TRY(logarithm(&x, &base, &work, NULL));
        TRY(iv_binary(&x, &x, &y, 0, &work));
        TRY(range_bound(&x, ctx, &range));
        if (range) {
            TRY(range_result(out, range, negative, ctx, status)); ok = 1; break;
        }
        /* An uncertain enclosure may extend beyond the far-range witnesses.
         * Refine it before exponentiation rather than computing a gigantic
         * irrelevant upper endpoint. */
        TRY(iv_point(&v, &x.lo));
        TRY(range_bound(&v, ctx, &range));
        if (!range) {
            TRY(iv_point(&v, &x.hi));
            TRY(range_bound(&v, ctx, &range));
        }
        if (range) { TRY(more_precision(&work)); continue; }
        if (integer && native) TRY(integer_power(&v, &base, n, b->negative, &work));
        else {
            TRY(exponential(&lower, &x.lo, &work));
            TRY(exponential(&upper, &x.hi, &work));
            TRY(dec_value_copy(&v.lo, &lower.lo, &flags));
            TRY(dec_value_copy(&v.hi, &upper.hi, &flags));
        }
round_power:
        if (negative) iv_negate(&v);
        result = rounded_interval(out, &v, 1, integer && b->negative,
                                   !integer, ctx, &work, status);
        if (result < 0) goto done;
        if (result) {
            if (integer && native && !exponent.negative && base.exponent < 0 &&
                out->kind == LMMC_DECIMAL_FINITE) {
                uint64_t e = (uint64_t)-base.exponent;
                if (n > (uint64_t)INT64_MAX / e ||
                    out->exponent > -(int64_t)(n * e)) *status |= LMMC_DECIMAL_ROUNDED;
            }
            ok = 1; break;
        }
        TRY(more_precision(&work));
    }
done:
    dec_value_clear(&base); dec_value_clear(&exponent); dec_value_clear(&one);
    iv_clear(&v); iv_clear(&x); iv_clear(&y); iv_clear(&lower); iv_clear(&upper);
    if (!ok) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return ok;
}
