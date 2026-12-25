#include "decimal_internal.h"
#include <lmmp/lmmpn.h>
#include <lmmp/numth.h>

const uint64_t dec_powers10[20] = {
    UINT64_C(1), UINT64_C(10), UINT64_C(100), UINT64_C(1000),
    UINT64_C(10000), UINT64_C(100000), UINT64_C(1000000),
    UINT64_C(10000000), UINT64_C(100000000), UINT64_C(1000000000),
    UINT64_C(10000000000), UINT64_C(100000000000),
    UINT64_C(1000000000000), UINT64_C(10000000000000),
    UINT64_C(100000000000000), UINT64_C(1000000000000000),
    UINT64_C(10000000000000000), UINT64_C(100000000000000000),
    UINT64_C(1000000000000000000), UINT64_C(10000000000000000000)
};

unsigned dec_word_digits(uint64_t value) {
    unsigned upper = (unsigned)lmmp_to_decimal_len_(&value, 1);
    return upper - (upper > 1 && value < dec_powers10[upper - 1]);
}

int dec_nat_pow_u32(dec_nat *out, uint32_t value, uint64_t power,
                    const dec_allocator *alloc) {
    dec_nat base;
    dec_nat_init(&base);
    dec_nat_set_u64(&base, value);
    return dec_nat_pow(out, &base, power, NULL, NULL, alloc);
}

int dec_nat_pow(dec_nat *out, const dec_nat *base, uint64_t power,
                int (*charge)(void *, size_t), void *user, const dec_allocator *alloc) {
    dec_nat result[2];
    uint64_t head = power;
    unsigned shift = 0, i = 0;
    int ok = 0;
    if (!power) return dec_nat_set_u64(out, 1);
    if (!base->len) return dec_nat_set_u64(out, 0);
    if (power == 1) return dec_nat_copy(out, base, alloc);
    if (base->len == 1) {
        mp_limb_t value = base->limbs[0];
        unsigned width = (unsigned)lmmp_limb_bits_(value) - 1;
        if (!width) return dec_nat_set_u64(out, 1);
        if (power > UINT64_MAX / width) return 0;
        if (!(value & (value - 1))) {
            uint64_t bits = power * width;
            mp_size_t count = bits / LIMB_BITS + 1;
            if (count > SIZE_MAX) return 0;
            if (charge && !charge(user, (size_t)count)) return -1;
            if (!dec_nat_reserve(out, (size_t)count, alloc)) return 0;
            out->len = (size_t)lmmp_pow_1_(out->limbs, count, 2, bits);
            return 1;
        }
        if (value == 10 && power <= 19) return dec_nat_set_u64(out, dec_powers10[power]);
    }
    /* lmmp_pow_ uses no private scratch for a one-limb base and exponent
     * <= 16. Continue the prefix with allocator-owned squares and products. */
    while (head > (base->len == 1 ? 16u : 1u)) {
        head >>= 1;
        ++shift;
    }
    dec_nat_init(&result[0]);
    dec_nat_init(&result[1]);
    if (base->len == 1) {
        mp_limb_t seed[19];
        if (charge && !charge(user, (size_t)head - 1)) goto interrupted;
        mp_size_t count = lmmp_pow_1_size_(base->limbs[0], head);
        count = lmmp_pow_(seed, count, base->limbs, 1, head);
        if (!dec_nat_reserve(&result[0], (size_t)count, alloc)) goto done;
        lmmp_copy(result[0].limbs, seed, count);
        result[0].len = (size_t)count;
    }
    while (shift) {
        const dec_nat *x = result[i].len ? &result[i] : base;
        if (charge && !charge(user, dec_product_work(x->len, x->len))) goto interrupted;
        if (!dec_nat_square(&result[1 - i], x, alloc)) goto done;
        i = 1 - i;
        if ((power >> --shift) & 1) {
            if (charge && !charge(user, dec_product_work(result[i].len, base->len))) goto interrupted;
            if (base->len > 1) {
                if (!dec_nat_mul(&result[1 - i], &result[i], base, alloc)) goto done;
                i = 1 - i;
            } else if (!dec_nat_mul(&result[i], &result[i], base, alloc)) goto done;
        }
    }
    dec_nat_move(out, &result[i], alloc);
    ok = 1;
    goto done;
interrupted:
    ok = -1;
done:
    dec_nat_free(&result[0], alloc);
    dec_nat_free(&result[1], alloc);
    return ok;
}

int dec_nat_decimal_digits(const dec_nat *a, size_t *digits, const dec_allocator *alloc) {
    /* c = floor(log10(2) * 2^64). The estimate is a lower bound;
     * exact powers correct both its truncation and the unknown low bits. */
    const uint64_t c = UINT64_C(0x4d104d427de7fbcc);
    const uint64_t fraction = UINT64_C(0x4413509f79fef300);
    uint64_t top, low, tail, extra;
    size_t n, d;
    unsigned bits;
    dec_nat threshold, ten;
    int ok = 0;
    if (a->len <= 1) {
        *digits = dec_word_digits(a->len ? a->limbs[0] : 0);
        return 1;
    }
    top = a->limbs[a->len - 1];
    bits = (unsigned)lmmp_limb_bits_(top) - 1;
    n = a->len - 1;
    if (n > SIZE_MAX / 19) return 0;
    d = n * 19;
    low = (uint64_t)n * fraction;
    tail = (uint64_t)bits * c;
    extra = lmmp_mulh_((uint64_t)n, fraction) + lmmp_mulh_(bits, c);
    if (low + tail < low) ++extra;
    if (extra >= SIZE_MAX - d) return 0;
    d += (size_t)extra + 1;
    /* For k = 64*n + bits, 2^k <= a < 2^(k+1). In fixed-point
     * units (k+1)*log10(2) is below k*c + c + k+1. If even this
     * upper bound stays in the same decade, no power of ten is needed. */
    if (n < (UINT64_MAX - c) / 64 &&
        low + tail <= UINT64_MAX - c - 64 * ((uint64_t)n + 1)) {
        *digits = d;
        return 1;
    }
    dec_nat_init(&threshold);
    dec_nat_init(&ten);
    dec_nat_set_u64(&ten, 10);
    if (!dec_nat_pow_u32(&threshold, 10, (uint64_t)d, alloc)) goto done;
    while (dec_nat_cmp(a, &threshold) >= 0) {
        if (d == SIZE_MAX) goto done;
        ++d;
        if (!dec_nat_mul(&threshold, &threshold, &ten, alloc)) goto done;
    }
    *digits = d;
    ok = 1;
done:
    dec_nat_free(&threshold, alloc);
    dec_nat_free(&ten, alloc);
    return ok;
}

int dec_nat_mul_pow10(dec_nat *out, const dec_nat *a, uint64_t power,
                     const dec_allocator *alloc) {
    dec_nat factor;
    int ok;
    if (!a->len) return dec_nat_set_u64(out, 0);
    if (!power) return dec_nat_copy(out, a, alloc);
    /* 10^p >= 2^(3p). Reject only counts that cannot fit native storage. */
    if (3 * (power / 64) + 3 * (power % 64) / 64 >
        SIZE_MAX / sizeof(mp_limb_t) - a->len) return 0;
    dec_nat_init(&factor);
    if (!dec_nat_pow_u32(&factor, 10, power, alloc)) return 0;
    ok = dec_nat_mul(out, a, &factor, alloc);
    dec_nat_free(&factor, alloc);
    return ok;
}

int dec_nat_div_pow10(dec_nat *out, const dec_nat *a, uint64_t power,
                     int *remainder_nonzero, int *half_comparison,
                     const dec_allocator *alloc) {
    dec_nat divisor, quotient, remainder;
    size_t digits;
    int nonzero, half, ok = 0;
    if (!power) {
        if (!dec_nat_copy(out, a, alloc)) return 0;
        *remainder_nonzero = 0;
        *half_comparison = -1;
        return 1;
    }
    if (!a->len) {
        dec_nat_set_u64(out, 0);
        *remainder_nonzero = 0;
        *half_comparison = -1;
        return 1;
    }
    if (power >= sizeof(dec_powers10) / sizeof(*dec_powers10)) {
        if (!dec_nat_decimal_digits(a, &digits, alloc)) return 0;
        if (power > digits) {
            dec_nat_set_u64(out, 0);
            *remainder_nonzero = 1;
            *half_comparison = -1;
            return 1;
        }
    }
    dec_nat_init(&divisor);
    dec_nat_init(&quotient);
    dec_nat_init(&remainder);
    if (!dec_nat_pow_u32(&divisor, 10, power, alloc)) goto done;
    if (!dec_nat_divmod(&quotient, &remainder, a, &divisor, alloc)) goto done;
    nonzero = remainder.len != 0;
    if (divisor.len == 1) {
        uint64_t r = nonzero ? remainder.limbs[0] : 0;
        uint64_t midpoint = divisor.limbs[0] / 2;
        half = (r > midpoint) - (r < midpoint);
    } else {
        if (!dec_nat_add(&remainder, &remainder, &remainder, alloc)) goto done;
        half = dec_nat_cmp(&remainder, &divisor);
        half = (half > 0) - (half < 0);
    }
    dec_nat_move(out, &quotient, alloc);
    *remainder_nonzero = nonzero;
    *half_comparison = half;
    ok = 1;
done:
    dec_nat_free(&divisor, alloc);
    dec_nat_free(&quotient, alloc);
    dec_nat_free(&remainder, alloc);
    return ok;
}

int dec_nat_compare_scaled(const dec_nat *a, int64_t a_exponent,
                           const dec_nat *b, int64_t b_exponent,
                           int *order, const dec_allocator *alloc) {
    size_t ad, bd;
    uint64_t gap;
    int cmp, sign = 1;
    dec_nat scaled;
    if (!a->len || !b->len || a_exponent == b_exponent) {
        cmp = dec_nat_cmp(a, b);
        *order = (cmp > 0) - (cmp < 0);
        return 1;
    }
    if (a == b) {
        *order = (a_exponent > b_exponent) - (a_exponent < b_exponent);
        return 1;
    }
    if (!dec_nat_decimal_digits(a, &ad, alloc) ||
        !dec_nat_decimal_digits(b, &bd, alloc)) return 0;
    if (a_exponent < b_exponent) {
        const dec_nat *t = a;
        size_t d = ad;
        int64_t e = a_exponent;
        a = b;
        b = t;
        ad = bd;
        bd = d;
        a_exponent = b_exponent;
        b_exponent = e;
        sign = -1;
    }
    /* Unsigned subtraction also covers INT64_MAX - INT64_MIN. Compare
     * adjusted exponents as differences, never as overflowing signed sums. */
    gap = (uint64_t)a_exponent - (uint64_t)b_exponent;
    if (ad >= bd || gap > bd - ad) cmp = 1;
    else if (gap < bd - ad) cmp = -1;
    else {
        dec_nat_init(&scaled);
        if (!dec_nat_mul_pow10(&scaled, a, gap, alloc)) return 0;
        cmp = dec_nat_cmp(&scaled, b);
        dec_nat_free(&scaled, alloc);
    }
    *order = sign * ((cmp > 0) - (cmp < 0));
    return 1;
}

int dec_nat_trailing_zeros(const dec_nat *a, size_t *zeros,
                           const dec_allocator *alloc) {
    dec_nat tmp;
    mp_limb_t remainder;
    size_t count = 0;
    if (!a->len) {
        *zeros = 0;
        return 1;
    }
    remainder = lmmp_mod_1_(a->limbs, (mp_size_t)a->len, dec_powers10[19]);
    if (!remainder) {
        dec_nat_init(&tmp);
        if (!dec_nat_copy(&tmp, a, alloc)) return 0;
        do {
            remainder = dec_nat_div_word(&tmp, dec_powers10[19]);
            if (remainder) break;
            if (count > SIZE_MAX - 19) {
                dec_nat_free(&tmp, alloc);
                return 0;
            }
            count += 19;
        } while (tmp.len);
        dec_nat_free(&tmp, alloc);
    }
    while (remainder && remainder % 10 == 0) {
        if (count == SIZE_MAX) return 0;
        ++count;
        remainder /= 10;
    }
    *zeros = count;
    return 1;
}
