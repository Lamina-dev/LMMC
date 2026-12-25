#include "natural.h"

#include <lmmc/decimal_inspect.h>
#include <lmmp/lmmpn.h>
#include <string.h>

static int dec_nat_count(size_t n) {
    if (n > SIZE_MAX / sizeof(mp_limb_t)) return 0;
#if SIZE_MAX > UINT64_MAX
    if (n > UINT64_MAX) return 0;
#endif
    return 1;
}

static int dec_nat_sum_count(size_t a, size_t b, size_t *n) {
    if (a > SIZE_MAX - b) return 0;
    *n = a + b;
    return dec_nat_count(*n);
}

static void dec_nat_normalize(dec_nat *a) {
    while (a->len && a->limbs[a->len - 1] == 0) --a->len;
}

void dec_nat_init(dec_nat *a) {
    a->limbs = a->small;
    a->len = 0;
    a->cap = 2;
    a->small[0] = 0;
    a->small[1] = 0;
}

void dec_nat_free(dec_nat *a, const dec_allocator *alloc) {
    if (a->limbs != a->small) alloc->deallocate(alloc->user, a->limbs);
    dec_nat_init(a);
}

static int dec_nat_storage(dec_nat *a, size_t count, int keep,
                           const dec_allocator *alloc) {
    mp_limb_t *p;
    if (!dec_nat_count(count)) return 0;
    if (count <= a->cap) return 1;
    p = alloc->allocate(alloc->user, count * sizeof(*p));
    if (!p) return 0;
    if (keep && a->len) memcpy(p, a->limbs, a->len * sizeof(*p));
    if (a->limbs != a->small) alloc->deallocate(alloc->user, a->limbs);
    a->limbs = p;
    a->cap = count;
    return 1;
}

int dec_nat_reserve(dec_nat *a, size_t count, const dec_allocator *alloc) {
    return dec_nat_storage(a, count, 1, alloc);
}

int dec_nat_set_u64(dec_nat *a, uint64_t value) {
    a->limbs[0] = value;
    a->len = value != 0;
    return 1;
}

int dec_nat_copy(dec_nat *dst, const dec_nat *src, const dec_allocator *alloc) {
    if (dst == src) return 1;
    if (!dec_nat_storage(dst, src->len, 0, alloc)) return 0;
    if (src->len) memcpy(dst->limbs, src->limbs, src->len * sizeof(*src->limbs));
    dst->len = src->len;
    return 1;
}

void dec_nat_move(dec_nat *dst, dec_nat *src, const dec_allocator *alloc) {
    if (dst == src) return;
    dec_nat_free(dst, alloc);
    if (src->limbs == src->small) {
        if (src->len) memcpy(dst->small, src->small, src->len * sizeof(*src->small));
    } else {
        dst->limbs = src->limbs;
        dst->cap = src->cap;
    }
    dst->len = src->len;
    dec_nat_init(src);
}

int dec_nat_bits(const dec_nat *a, size_t *length) {
    size_t low, high;
    if (!a->len) {
        *length = 0;
        return 1;
    }
    low = a->len - 1;
    high = (size_t)lmmp_limb_bits_(a->limbs[low]);
    if (low > (SIZE_MAX - high) / LIMB_BITS) return 0;
    *length = low * LIMB_BITS + high;
    return 1;
}

mp_limb_t dec_nat_mul_add_word(dec_nat *a, mp_limb_t base, mp_limb_t digit) {
    mp_limb_t carry;
    if (!a->len) {
        dec_nat_set_u64(a, digit);
        return 0;
    }
    carry = lmmp_mul_1_(a->limbs, a->limbs, (mp_size_t)a->len, base);
    if (digit) carry += lmmp_add_1_(a->limbs, a->limbs, (mp_size_t)a->len, digit);
    return carry;
}

mp_limb_t dec_nat_div_word(dec_nat *a, mp_limb_t base) {
    mp_limb_t remainder;
    if (!a->len) return 0;
    remainder = lmmp_div_1_(a->limbs, a->limbs, (mp_size_t)a->len, base);
    dec_nat_normalize(a);
    return remainder;
}

int dec_nat_shl(dec_nat *out, const dec_nat *a, size_t shift, const dec_allocator *alloc) {
    size_t n = a->len, words = shift / LIMB_BITS, count;
    unsigned bits = (unsigned)(shift % LIMB_BITS);
    mp_limb_t carry;
    if (!n) return dec_nat_set_u64(out, 0);
    if (!shift) return dec_nat_copy(out, a, alloc);
    if (!dec_nat_sum_count(n, words + (bits != 0), &count) ||
        !dec_nat_storage(out, count, out == a, alloc)) return 0;
    if (out == a && words) lmmp_copy(out->limbs + words, a->limbs, n);
    carry = lmmp_shl_(out->limbs + words, out == a ? out->limbs + words : a->limbs, n, bits);
    if (bits) out->limbs[n + words] = carry;
    if (words) lmmp_zero(out->limbs, words);
    out->len = n + words + (carry != 0);
    return 1;
}

int dec_nat_cmp(const dec_nat *a, const dec_nat *b) {
    if (a->len != b->len) return a->len > b->len ? 1 : -1;
    if (!a->len) return 0;
    return lmmp_cmp_(a->limbs, b->limbs, (mp_size_t)a->len);
}

int dec_nat_add(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc) {
    size_t n, na;
    mp_limb_t carry;
    if (a->len < b->len) {
        const dec_nat *t = a;
        a = b;
        b = t;
    }
    if (!b->len) return dec_nat_copy(dst, a, alloc);
    na = a->len;
    if (!dec_nat_sum_count(na, 1, &n) ||
        !dec_nat_storage(dst, n, dst == a || dst == b, alloc)) return 0;
    carry = lmmp_add_(dst->limbs, a->limbs, (mp_size_t)na,
                      b->limbs, (mp_size_t)b->len);
    dst->limbs[na] = carry;
    dst->len = na + (carry != 0);
    return 1;
}

int dec_nat_sub(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc) {
    size_t n = a->len;
    if (!b->len) return dec_nat_copy(dst, a, alloc);
    if (!dec_nat_storage(dst, n, dst == a || dst == b, alloc)) return 0;
    lmmp_sub_(dst->limbs, a->limbs, (mp_size_t)n, b->limbs, (mp_size_t)b->len);
    dst->len = n;
    dec_nat_normalize(dst);
    return 1;
}

/* Keep scratch under the Decimal allocator. LMMP's general product and
 * division dispatchers can abort on scratch exhaustion; the base cases
 * below operate entirely on the supplied buffers. */
int dec_nat_mul(dec_nat *dst, const dec_nat *a, const dec_nat *b,
                const dec_allocator *alloc) {
    dec_nat tmp;
    dec_nat *out = dst;
    size_t n, na;
    if (a->len < b->len) {
        const dec_nat *t = a;
        a = b;
        b = t;
    }
    if (!b->len) return dec_nat_set_u64(dst, 0);
    if (b->len == 1) {
        mp_limb_t x = b->limbs[0], carry;
        if (x == 1) return dec_nat_copy(dst, a, alloc);
        na = a->len;
        if (!dec_nat_sum_count(na, 1, &n) ||
            !dec_nat_storage(dst, n, dst == a, alloc)) return 0;
        carry = lmmp_mul_1_(dst->limbs, a->limbs, (mp_size_t)na, x);
        dst->limbs[na] = carry;
        dst->len = na + (carry != 0);
        return 1;
    }
    if (!dec_nat_sum_count(a->len, b->len, &n)) return 0;
    dec_nat_init(&tmp);
    if (dst == a || dst == b) out = &tmp;
    if (!dec_nat_storage(out, n, 0, alloc)) return 0;
    if (a == b) lmmp_sqr_basecase_(out->limbs, a->limbs, (mp_size_t)a->len);
    else lmmp_mul_basecase_(out->limbs, a->limbs, (mp_size_t)a->len,
                            b->limbs, (mp_size_t)b->len);
    out->len = n;
    dec_nat_normalize(out);
    if (out == &tmp) dec_nat_move(dst, &tmp, alloc);
    return 1;
}

int dec_nat_square(dec_nat *dst, const dec_nat *a, const dec_allocator *alloc) {
    return dec_nat_mul(dst, a, a, alloc);
}

int dec_nat_divmod(dec_nat *q, dec_nat *r, const dec_nat *a, const dec_nat *b,
                   const dec_allocator *alloc) {
    size_t na = a->len, nb = b->len, nn, nq;
    mp_limb_t rem, divisor[2];
    dec_nat num, den, quot;
    dec_nat *out;
    mp_srcptr dp;
    unsigned shift = 0;
    if (dec_nat_cmp(a, b) < 0) {
        if (!dec_nat_copy(r, a, alloc)) return 0;
        return dec_nat_set_u64(q, 0);
    }
    if (nb <= 2) {
        divisor[0] = b->limbs[0];
        if (nb == 2) divisor[1] = b->limbs[1];
        nq = na - nb + 1;
        if (!dec_nat_storage(q, nq, q == a, alloc)) return 0;
        if (nb == 1) {
            rem = lmmp_div_1_(q->limbs, a->limbs, (mp_size_t)na, divisor[0]);
            dec_nat_set_u64(r, rem);
        } else {
            lmmp_div_2_(q->limbs, a->limbs, (mp_size_t)na, divisor);
            r->limbs[0] = divisor[0];
            r->limbs[1] = divisor[1];
            r->len = 2;
            dec_nat_normalize(r);
        }
        q->len = nq;
        dec_nat_normalize(q);
        return 1;
    }
    dec_nat_init(&num);
    dec_nat_init(&den);
    dec_nat_init(&quot);
    shift = (unsigned)lmmp_leading_zeros_(b->limbs[nb - 1]);
    /* The numerator is also the eventual remainder buffer. The quotient uses
     * existing output storage when possible; nothing is published before all
     * allocations succeed. Copy the divisor if quotient writes could alias it. */
    if (!dec_nat_sum_count(na, shift != 0, &nn) ||
        !dec_nat_reserve(&num, nn, alloc)) goto fail;
    if (shift || q == b) {
        if (!dec_nat_reserve(&den, nb, alloc)) goto fail;
        if (shift) lmmp_shl_(den.limbs, b->limbs, (mp_size_t)nb, shift);
        else memcpy(den.limbs, b->limbs, nb * sizeof(*den.limbs));
        dp = den.limbs;
    } else dp = b->limbs;
    if (shift) {
        rem = lmmp_shl_(num.limbs, a->limbs, (mp_size_t)na, shift);
        num.limbs[na] = rem;
        nn = na + (rem != 0);
    } else memcpy(num.limbs, a->limbs, na * sizeof(*num.limbs));
    nq = nn - nb + 1;
    out = q->cap >= nq ? q : &quot;
    if (!dec_nat_reserve(out, nq, alloc)) goto fail;
    rem = lmmp_inv_2_1_(dp[nb - 1], dp[nb - 2]);
    out->limbs[nq - 1] = lmmp_div_basecase_(out->limbs, num.limbs,
        (mp_size_t)nn, dp, (mp_size_t)nb, rem);
    out->len = nq;
    dec_nat_normalize(out);
    if (shift) lmmp_shr_(num.limbs, num.limbs, (mp_size_t)nb, shift);
    num.len = nb;
    dec_nat_normalize(&num);
    if (r->cap >= num.len) {
        if (num.len) memcpy(r->limbs, num.limbs, num.len * sizeof(*num.limbs));
        r->len = num.len;
    } else dec_nat_move(r, &num, alloc);
    if (out == &quot) dec_nat_move(q, &quot, alloc);
    dec_nat_free(&num, alloc);
    dec_nat_free(&den, alloc);
    return 1;
fail:
    dec_nat_free(&num, alloc);
    dec_nat_free(&den, alloc);
    dec_nat_free(&quot, alloc);
    return 0;
}

int dec_nat_from_digits(dec_nat *dst, const char *text, size_t len,
                        const dec_allocator *alloc) {
    char reversed[99 * 19];
    size_t i, pos, chunk, count;
    if (!len) return 0;
    for (i = 0; i < len; ++i) {
        if (text[i] < '0' || text[i] > '9') return 0;
    }
    while (len && *text == '0') {
        ++text;
        --len;
    }
    if (!len) return dec_nat_set_u64(dst, 0);
    count = (size_t)lmmp_from_decimal_len_(NULL, (mp_size_t)len);
    if (!dec_nat_storage(dst, count, 0, alloc)) return 0;
    /* LMMP digits are least significant first. Keep each call in the
     * stack-only conversion range; larger inputs must not grow LMMP's
     * process-wide powers table or allocate unreportable scratch. */
    chunk = len <= sizeof(reversed) ? len : sizeof(reversed) - 19 + len % 19;
    for (i = 0; i < chunk; ++i) reversed[i] = text[chunk - 1 - i];
    dst->len = (size_t)lmmp_from_decimal_(dst->limbs, reversed, (mp_size_t)chunk);
    for (pos = chunk; pos < len; pos += 19) {
        mp_limb_t value = 0, carry;
        for (i = 0; i < 19; ++i) reversed[i] = text[pos + 18 - i];
        lmmp_from_decimal_(&value, reversed, 19);
        carry = dec_nat_mul_add_word(dst, LMMC_DECIMAL_WORD_BASE, value);
        if (carry) dst->limbs[dst->len++] = carry;
    }
    return 1;
}

int dec_nat_to_digits(const dec_nat *a, char **text, size_t *len,
                      const dec_allocator *alloc) {
    dec_nat tmp;
    char *buf;
    size_t cap, n = 0, i;
    mp_limb_t chunk;
    /* LMMP's decimal powers table is used starting at 30 limbs. */
    enum { stack_limbs = 29 };
    if (a->len > (SIZE_MAX - 1) / 20 || a->len > UINT64_MAX / LIMB_BITS) return 0;
    cap = (size_t)lmmp_to_decimal_len_(a->limbs, (mp_size_t)a->len) + 1;
    dec_nat_init(&tmp);
    if (a->len > stack_limbs) {
        if (!dec_nat_copy(&tmp, a, alloc)) return 0;
        a = &tmp;
    }
    buf = alloc->allocate(alloc->user, cap);
    if (!buf) {
        dec_nat_free(&tmp, alloc);
        return 0;
    }
    while (a->len > stack_limbs) {
        chunk = dec_nat_div_word(&tmp, LMMC_DECIMAL_WORD_BASE);
        i = (size_t)lmmp_to_decimal_(buf + n, &chunk, 1);
        memset(buf + n + i, '0', 19 - i);
        n += 19;
    }
    if (a->len) n += (size_t)lmmp_to_decimal_(buf + n, a->limbs, (mp_size_t)a->len);
    else buf[n++] = '0';
    for (i = 0; i < n / 2; ++i) {
        char c = buf[i];
        buf[i] = buf[n - 1 - i];
        buf[n - 1 - i] = c;
    }
    buf[n] = '\0';
    dec_nat_free(&tmp, alloc);
    *text = buf;
    *len = n;
    return 1;
}
