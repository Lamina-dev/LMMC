#include "decimal_internal.h"

#include <string.h>

void dec_value_init(lmmc_decimal_t *value, const dec_allocator *allocator) {
    dec_nat_init(&value->coefficient);
    value->allocator = *allocator;
    value->exponent = 0;
    value->digits = 1;
    value->kind = LMMC_DECIMAL_FINITE;
    value->negative = 0;
}

void dec_value_clear(lmmc_decimal_t *value) {
    dec_nat_free(&value->coefficient, &value->allocator);
    value->exponent = 0;
    value->digits = 1;
    value->kind = LMMC_DECIMAL_FINITE;
    value->negative = 0;
}

int dec_value_copy(lmmc_decimal_t *out, const lmmc_decimal_t *value, uint32_t *status) {
    if (out == value) return 1;
    if (!dec_nat_copy(&out->coefficient, &value->coefficient, &out->allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    out->exponent = value->exponent;
    out->digits = value->digits;
    out->kind = value->kind;
    out->negative = value->negative;
    return 1;
}

void dec_value_move(lmmc_decimal_t *out, lmmc_decimal_t *value) {
    if (out == value) return;
    dec_nat_move(&out->coefficient, &value->coefficient, &out->allocator);
    out->exponent = value->exponent;
    out->digits = value->digits;
    out->kind = value->kind;
    out->negative = value->negative;
    value->exponent = 0;
    value->digits = 1;
    value->kind = LMMC_DECIMAL_FINITE;
    value->negative = 0;
}

void dec_special(lmmc_decimal_t *out, lmmc_decimal_kind_t kind, int negative,
                 uint32_t flags, uint32_t *status) {
    dec_value_clear(out);
    out->kind = kind;
    out->negative = negative != 0;
    out->digits = kind == LMMC_DECIMAL_FINITE ? 1 : 0;
    *status |= flags;
}

int dec_propagate_nan(lmmc_decimal_t *out, const lmmc_decimal_t *a,
                      const lmmc_decimal_t *b, const lmmc_decimal_t *c,
                      const lmmc_decimal_context_t *ctx, uint32_t *status) {
    const lmmc_decimal_t *args[3] = {a, b, c};
    const lmmc_decimal_t *nan = NULL;
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    size_t i;
    for (i = 0; i < 3; ++i) {
        if (!args[i]) continue;
        if (args[i]->kind == LMMC_DECIMAL_SIGNALING_NAN) {
            nan = args[i];
            flags = LMMC_DECIMAL_INVALID_OPERATION;
            break;
        }
        if (!nan && args[i]->kind == LMMC_DECIMAL_QUIET_NAN) nan = args[i];
    }
    if (!nan) return 0;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    *status |= flags;
    dec_value_init(&tmp, &out->allocator);
    if (!dec_value_copy(&tmp, nan, status)) return -1;
    tmp.kind = LMMC_DECIMAL_QUIET_NAN;
    if (!dec_finish(&tmp, 0, ctx, &flags)) {
        dec_value_clear(&tmp);
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return -1;
    }
    dec_value_move(out, &tmp);
    *status |= flags;
    return 1;
}

lmmc_decimal_t *lmmc_decimal_new(const lmmc_decimal_allocator_t *allocator,
                                uint32_t *status) {
    dec_allocator alloc = allocator ? *allocator : lmmc_decimal_allocator_default();
    lmmc_decimal_t *value = alloc.allocate(alloc.user, sizeof(*value));
    if (!value) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return NULL;
    }
    dec_value_init(value, &alloc);
    return value;
}

void lmmc_decimal_delete(lmmc_decimal_t *value) {
    dec_allocator alloc;
    if (!value) return;
    alloc = value->allocator;
    dec_value_clear(value);
    alloc.deallocate(alloc.user, value);
}

int lmmc_decimal_copy_q(lmmc_decimal_t *out, const lmmc_decimal_t *value,
                        uint32_t *status) {
    return dec_value_copy(out, value, status);
}

int lmmc_decimal_finalize_q(lmmc_decimal_t *out, const lmmc_decimal_t *value,
                            const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    int ret;
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    dec_value_init(&tmp, &out->allocator);
    ret = dec_value_copy(&tmp, value, status) && dec_finish(&tmp, 0, ctx, status);
    if (ret) dec_value_move(out, &tmp);
    dec_value_clear(&tmp);
    return ret;
}


lmmc_decimal_nan_result_t lmmc_decimal_check_nan_q(
    lmmc_decimal_t *out, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return (lmmc_decimal_nan_result_t)dec_propagate_nan(out, a, b, NULL, ctx, status);
}


lmmc_decimal_kind_t lmmc_decimal_kind(const lmmc_decimal_t *value) {
    return value->kind;
}

int lmmc_decimal_sign(const lmmc_decimal_t *value) {
    return value->negative;
}

int64_t lmmc_decimal_exponent(const lmmc_decimal_t *value) {
    return value->exponent;
}

size_t lmmc_decimal_digits(const lmmc_decimal_t *value) {
    return value->digits;
}

int lmmc_decimal_is_zero(const lmmc_decimal_t *value) {
    return value->kind == LMMC_DECIMAL_FINITE && !value->coefficient.len;
}

static int ascii_equal(const char *text, size_t length, const char *word) {
    size_t i;
    for (i = 0; i < length; ++i) {
        char c = text[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
        if (c != word[i]) return 0;
    }
    return 1;
}

static int ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

/* The exponent scan saturates, but still validates the entire input span. */
static int parse_text(lmmc_decimal_t *value, const char *text, size_t length,
                      const lmmc_decimal_context_t *ctx, uint32_t *status) {
    size_t i = 0, start, end, point = SIZE_MAX, first = SIZE_MAX, count = 0;
    size_t fractional = 0, digits, j;
    uint64_t exp = 0;
    int exp_negative = 0;
    char small[128], *joined;
    if (i < length && (text[i] == '+' || text[i] == '-')) {
        value->negative = text[i] == '-';
        ++i;
    }
    if ((length - i == 3 && ascii_equal(text + i, 3, "inf")) ||
        (length - i == 8 && ascii_equal(text + i, 8, "infinity"))) {
        value->kind = LMMC_DECIMAL_INFINITY;
        value->digits = 0;
        return 1;
    }
    if (length - i >= 3 && ascii_equal(text + i, 3, "nan")) {
        value->kind = LMMC_DECIMAL_QUIET_NAN;
        i += 3;
    } else if (length - i >= 4 && ascii_equal(text + i, 4, "snan")) {
        value->kind = LMMC_DECIMAL_SIGNALING_NAN;
        i += 4;
    }
    if (value->kind != LMMC_DECIMAL_FINITE) {
        while (i < length && text[i] == '0') ++i;
        start = i;
        for (; i < length; ++i) if (!ascii_digit(text[i])) goto syntax;
        digits = length - start;
        if ((uint64_t)digits > (uint64_t)(ctx->precision - ctx->clamp)) goto syntax;
        value->digits = digits;
        if (digits && !dec_nat_from_digits(&value->coefficient, text + start,
                                           digits, &value->allocator)) goto malloc_error;
        return 1;
    }
    while (i < length && text[i] != 'e' && text[i] != 'E') {
        if (text[i] == '.') {
            if (point != SIZE_MAX) goto syntax;
            point = i;
        } else {
            if (!ascii_digit(text[i])) goto syntax;
            ++count;
            if (first == SIZE_MAX && text[i] != '0') first = i;
        }
        ++i;
    }
    end = i;
    if (!count) goto syntax;
    if (point != SIZE_MAX) fractional = end - point - 1;
    if ((uint64_t)fractional > (uint64_t)LMMC_DECIMAL_MAX_PRECISION) goto syntax;
    if (i < length) {
        ++i;
        if (i < length && (text[i] == '+' || text[i] == '-')) {
            exp_negative = text[i] == '-';
            ++i;
        }
        if (i == length) goto syntax;
        for (; i < length; ++i) {
            unsigned digit;
            if (!ascii_digit(text[i])) goto syntax;
            digit = (unsigned)(text[i] - '0');
            if (exp > ((uint64_t)INT64_MAX - digit) / 10) exp = (uint64_t)INT64_MAX;
            else exp = exp * 10 + digit;
        }
    }
    value->exponent = exp_negative ? -(int64_t)exp : (int64_t)exp;
    if (value->exponent < INT64_MIN + 1 + (int64_t)fractional)
        value->exponent = INT64_MIN + 1;
    else value->exponent -= (int64_t)fractional;
    if (first == SIZE_MAX) return 1;
    start = first;
    digits = end - start - (point > start && point < end);
    if ((uint64_t)digits > (uint64_t)LMMC_DECIMAL_MAX_PRECISION) goto syntax;
    value->digits = digits;
    if (point < start || point == SIZE_MAX || point == end - 1) {
        if (!dec_nat_from_digits(&value->coefficient, text + start, digits,
                                 &value->allocator)) goto malloc_error;
        return 1;
    }
    joined = digits <= sizeof(small) ? small : value->allocator.allocate(value->allocator.user, digits);
    if (!joined) goto malloc_error;
    j = point - start;
    memcpy(joined, text + start, j);
    memcpy(joined + j, text + point + 1, end - point - 1);
    i = (size_t)dec_nat_from_digits(&value->coefficient, joined, digits, &value->allocator);
    if (joined != small) value->allocator.deallocate(value->allocator.user, joined);
    if (!i) goto malloc_error;
    return 1;
syntax:
    dec_special(value, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_CONVERSION_SYNTAX, status);
    return 1;
malloc_error:
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return 0;
}

int lmmc_decimal_set_text_q(lmmc_decimal_t *out, const char *text, size_t length,
                            const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    dec_value_init(&tmp, &out->allocator);
    if (!lmmc_decimal_context_valid(ctx)) {
        dec_special(out, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_CONTEXT, status);
        return 1;
    }
    if (!parse_text(&tmp, text, length, ctx, &flags) || !dec_finish(&tmp, 0, ctx, &flags)) {
        dec_value_clear(&tmp);
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    dec_value_move(out, &tmp);
    *status |= flags;
    return 1;
}

int lmmc_decimal_set_text_exact_q(lmmc_decimal_t *out, const char *text,
                                  size_t length, uint32_t *status) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t tmp;
    uint32_t flags = 0;
    lmmc_decimal_context_max(&ctx);
    dec_value_init(&tmp, &out->allocator);
    if (!parse_text(&tmp, text, length, &ctx, &flags) || !dec_finish(&tmp, 0, &ctx, &flags)) {
        dec_value_clear(&tmp);
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    if (flags & (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_CLAMPED))
        dec_special(&tmp, LMMC_DECIMAL_QUIET_NAN, 0, LMMC_DECIMAL_INVALID_OPERATION, &flags);
    dec_value_move(out, &tmp);
    *status |= flags & LMMC_DECIMAL_ERRORS;
    return 1;
}


static int set_integer(lmmc_decimal_t *out, uint64_t magnitude, int negative,
                        const lmmc_decimal_context_t *ctx, uint32_t *status) {
    lmmc_decimal_t tmp;
    dec_value_init(&tmp, &out->allocator);
    dec_nat_set_u64(&tmp.coefficient, magnitude);
    tmp.negative = negative;
    if (!dec_finish(&tmp, 0, ctx, status)) {
        dec_value_clear(&tmp);
        return 0;
    }
    dec_value_move(out, &tmp);
    return 1;
}

int lmmc_decimal_set_i64_q(lmmc_decimal_t *out, int64_t value,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    uint64_t magnitude = value < 0 ? UINT64_C(0) - (uint64_t)value : (uint64_t)value;
    return set_integer(out, magnitude, value < 0, ctx, status);
}

int lmmc_decimal_set_u64_q(lmmc_decimal_t *out, uint64_t value,
                           const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return set_integer(out, value, 0, ctx, status);
}

static int add_size(size_t *n, size_t extra) {
    if (extra > SIZE_MAX - *n) return 0;
    *n += extra;
    return 1;
}

char *lmmc_decimal_to_scientific(const lmmc_decimal_t *value, int capitals,
                                 const lmmc_decimal_allocator_t *allocator,
                                 uint32_t *status) {
    dec_allocator storage = allocator ? *allocator : lmmc_decimal_allocator_default();
    const dec_allocator *alloc = &storage;
    char *digits = NULL, *text, *p, exptext[20];
    const char *special = NULL;
    size_t n = 0, len = 0, expdigits = 0, special_len = 0;
    int64_t left = 0, exponent = 0, place = 1;
    uint64_t magnitude;
    int show_exp = 0;
    char prefix = value->negative ? '-' : '\0';
    if (value->kind == LMMC_DECIMAL_INFINITY) { special = "Infinity"; special_len = 8; }
    else if (value->kind == LMMC_DECIMAL_QUIET_NAN) { special = "NaN"; special_len = 3; }
    else if (value->kind == LMMC_DECIMAL_SIGNALING_NAN) { special = "sNaN"; special_len = 4; }
    if (!special || value->coefficient.len) {
        if (!dec_nat_to_digits(&value->coefficient, &digits, &n, alloc)) goto malloc_error;
    }
    if (special) {
        len = special_len;
        if (!add_size(&len, n)) goto malloc_error;
    } else {
        left = value->exponent + (int64_t)n;
        if (value->exponent <= 0 && left > -6) place = left;
        exponent = left - place;
        show_exp = exponent != 0;
        if (place <= 0) {
            if ((uint64_t)(-place) > SIZE_MAX) goto malloc_error;
            len = (size_t)(-place);
            if (!add_size(&len, n) || !add_size(&len, 2)) goto malloc_error;
        } else if ((uint64_t)place >= n) {
            if ((uint64_t)place > SIZE_MAX) goto malloc_error;
            len = (size_t)place;
        } else {
            len = n;
            if (!add_size(&len, 1)) goto malloc_error;
        }
        if (show_exp) {
            magnitude = exponent < 0 ? UINT64_C(0) - (uint64_t)exponent : (uint64_t)exponent;
            do {
                exptext[expdigits++] = (char)('0' + magnitude % 10);
                magnitude /= 10;
            } while (magnitude);
            if (!add_size(&len, expdigits + 2)) goto malloc_error;
        }
        if (!prefix && !show_exp && place == (int64_t)n) {
            return digits;
        }
    }
    if (!add_size(&len, (size_t)(prefix != '\0')) || len == SIZE_MAX)
        goto malloc_error;
    text = alloc->allocate(alloc->user, len + 1);
    if (!text) goto malloc_error;
    p = text;
    if (prefix) *p++ = prefix;
    if (special) {
        memcpy(p, special, special_len); p += special_len;
        if (n) { memcpy(p, digits, n); p += n; }
    } else {
        if (place <= 0) {
            *p++ = '0'; *p++ = '.';
            memset(p, '0', (size_t)(-place)); p += (size_t)(-place);
            memcpy(p, digits, n); p += n;
        } else if ((uint64_t)place >= n) {
            memcpy(p, digits, n); p += n;
            memset(p, '0', (size_t)place - n); p += (size_t)place - n;
        } else {
            memcpy(p, digits, (size_t)place); p += (size_t)place;
            *p++ = '.';
            memcpy(p, digits + place, n - (size_t)place); p += n - (size_t)place;
        }
        if (show_exp) {
            *p++ = capitals ? 'E' : 'e';
            *p++ = exponent < 0 ? '-' : '+';
            while (expdigits) *p++ = exptext[--expdigits];
        }
    }
    *p = '\0';
    if (digits) alloc->deallocate(alloc->user, digits);
    return text;
malloc_error:
    if (digits) alloc->deallocate(alloc->user, digits);
    *status |= LMMC_DECIMAL_MALLOC_ERROR;
    return NULL;
}
