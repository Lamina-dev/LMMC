#include <lmmc/decimal_convert.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

static int set(lmmc_decimal_t *a, const char *text) {
    uint32_t status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(a, text, strlen(text), &status));
    CHECK(status == 0);
    return 1;
}

static int equals(const lmmc_decimal_t *a, const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    char *actual, *expected;
    int match;
    CHECK(b && set(b, text));
    actual = lmmc_decimal_to_scientific(a, 1, NULL, &status);
    expected = lmmc_decimal_to_scientific(b, 1, NULL, &status);
    CHECK(actual && expected && status == 0);
    match = strcmp(actual, expected) == 0;
    if (!match) fprintf(stderr, "expected %s, got %s\n", expected, actual);
    lmmc_decimal_buffer_free(actual, NULL);
    lmmc_decimal_buffer_free(expected, NULL);
    lmmc_decimal_delete(b);
    CHECK(match);
    return 1;
}

static int same_triple(const lmmc_decimal_triple_t *a, const lmmc_decimal_triple_t *b) {
    return a->kind == b->kind && a->sign == b->sign && a->hi == b->hi &&
           a->lo == b->lo && a->exponent == b->exponent;
}

static int triples(void) {
    lmmc_decimal_triple_t t = {LMMC_DECIMAL_FINITE, 0, 0, 0, 0}, got, before;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    const uint64_t coefficients[][2] = {
        {0, 0}, {0, 1}, {0, UINT64_MAX}, {1, 0}, {UINT64_MAX, UINT64_MAX}
    };
    const char *large[] = {
        "99999999999999999999999999999999999999",
        "100000000000000000000000000000000000000",
        "340282366920938463463374607431768211455"
    };
    const char *oversized[] = {
        "340282366920938463463374607431768211456",
        "-NaN340282366920938463463374607431768211456",
        "sNaN9999999999999999999999999999999999999999"
    };
    const int64_t badexp[] = {INT64_MIN, LMMC_DECIMAL_MIN_ETINY - 1,
                             LMMC_DECIMAL_MAX_EMAX + 1, INT64_MAX};
    size_t i;
    int kind, sign;
    CHECK(a);
    for (kind = LMMC_DECIMAL_FINITE; kind <= LMMC_DECIMAL_SIGNALING_NAN; ++kind) {
        for (sign = 0; sign <= 1; ++sign) {
            for (i = 0; i < sizeof(coefficients) / sizeof(*coefficients); ++i) {
                if (kind == LMMC_DECIMAL_INFINITY && i) continue;
                t.kind = (lmmc_decimal_kind_t)kind;
                t.sign = sign;
                t.hi = coefficients[i][0];
                t.lo = coefficients[i][1];
                t.exponent = kind == LMMC_DECIMAL_FINITE ? -37 : 0;
                status = LMMC_DECIMAL_CLAMPED;
                CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
                CHECK(lmmc_decimal_to_triple_q(&got, a, &status));
                CHECK(same_triple(&got, &t) && status == LMMC_DECIMAL_CLAMPED);
            }
        }
    }
    for (i = 0; i < sizeof(large) / sizeof(*large); ++i) {
        CHECK(set(a, large[i]));
        status = 0;
        CHECK(lmmc_decimal_to_triple_q(&t, a, &status));
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == 0 && equals(a, large[i]));
    }
    CHECK(t.hi == UINT64_MAX && t.lo == UINT64_MAX);
    before = t;
    for (i = 0; i < sizeof(oversized) / sizeof(*oversized); ++i) {
        CHECK(set(a, oversized[i]));
        status = 0;
        CHECK(!lmmc_decimal_to_triple_q(&t, a, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && same_triple(&t, &before));
    }
    t.kind = LMMC_DECIMAL_FINITE;
    t.sign = 1;
    for (i = 0; i < sizeof(coefficients) / sizeof(*coefficients); ++i) {
        t.hi = coefficients[i][0];
        t.lo = coefficients[i][1];
        t.exponent = LMMC_DECIMAL_MIN_ETINY;
        status = 0;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == 0 && lmmc_decimal_exponent(a) == t.exponent);
        t.exponent = LMMC_DECIMAL_MAX_EMAX - (int64_t)lmmc_decimal_digits(a) + 1;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == 0 && lmmc_decimal_kind(a) == LMMC_DECIMAL_FINITE);
        ++t.exponent;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX && equals(a, "NaN"));
    }
    for (i = 0; i < sizeof(badexp) / sizeof(*badexp); ++i) {
        t.hi = t.lo = 0;
        t.exponent = badexp[i];
        status = 0;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX && equals(a, "NaN"));
    }
    for (kind = LMMC_DECIMAL_FINITE; kind <= LMMC_DECIMAL_SIGNALING_NAN; ++kind) {
        t.kind = (lmmc_decimal_kind_t)kind;
        t.exponent = 0;
        t.sign = 2;
        status = 0;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
        t.sign = -1;
        status = 0;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
        if (kind == LMMC_DECIMAL_FINITE) continue;
        t.sign = 0;
        t.exponent = 1;
        status = 0;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
    }
    t.kind = LMMC_DECIMAL_INFINITY;
    t.exponent = 0;
    t.lo = 1;
    status = 0;
    CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
    CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
    t.lo = 0;
    t.hi = 1;
    status = 0;
    CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
    CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
    t.kind = (lmmc_decimal_kind_t)99;
    status = 0;
    CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
    CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX);
    lmmc_decimal_delete(a);
    return 1;
}

static int arrays(void) {
    uint32_t status = 0, *u32 = NULL;
    uint16_t *u16 = NULL;
    size_t cap16 = 0, cap32 = 0, n, i, p;
    const int64_t precisions[] = {15, 100, 200};
    const uint16_t binary[] = {1, 0, 1, 1};
    const uint16_t decimal[] = {5, 4, 3, 2, 1, 0, 0};
    const uint16_t max16[] = {2, 0, 0, 0, 1};
    const uint32_t max32[] = {3, 2, 1};
    const uint32_t carry32[] = {1, 4, 6, 4, 1};
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    CHECK(a);
    for (p = 0; p < sizeof(precisions) / sizeof(*precisions); ++p) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[p]));
        CHECK(lmmc_decimal_import_u16_q(a, binary, 4, 1, 2, &ctx, &status));
        CHECK(equals(a, "-13") && status == 0);
        CHECK(lmmc_decimal_export_u16_q(&u16, &cap16, 2, a, NULL, &status) == 4);
        CHECK(memcmp(u16, binary, sizeof(binary)) == 0);
        CHECK(lmmc_decimal_import_u16_q(a, decimal, 7, 0, 10, &ctx, &status));
        CHECK(equals(a, "12345"));
        CHECK(lmmc_decimal_export_u32_q(&u32, &cap32, 10, a, NULL, &status) == 5);
        for (i = 0; i < 5; ++i) CHECK(u32[i] == decimal[i]);
    }
    CHECK(lmmc_decimal_context_init(&ctx, 100));
    CHECK(lmmc_decimal_import_u16_q(a, max16, 5, 0, 65536, &ctx, &status));
    CHECK(equals(a, "18446744073709551618"));
    CHECK(lmmc_decimal_export_u32_q(&u32, &cap32, UINT32_MAX, a, NULL, &status) == 3);
    CHECK(memcmp(u32, max32, sizeof(max32)) == 0);
    CHECK(lmmc_decimal_import_u32_q(a, u32, 3, 1, UINT32_MAX, &ctx, &status));
    CHECK(equals(a, "-18446744073709551618"));
    CHECK(lmmc_decimal_import_u32_q(a, carry32, 5, 0, UINT32_MAX, &ctx, &status));
    CHECK(equals(a, "340282366920938463463374607431768211456"));
    CHECK(lmmc_decimal_size_in_base_q(a, 2, NULL, &status) == 129);
    CHECK(lmmc_decimal_size_in_base_q(a, 4, NULL, &status) == 65);
    CHECK(lmmc_decimal_size_in_base_q(a, 65536, NULL, &status) == 9);
    CHECK(lmmc_decimal_size_in_base_q(a, 10, NULL, &status) == 39);
    CHECK(lmmc_decimal_export_u32_q(&u32, &cap32, UINT32_MAX, a, NULL, &status) == 5);
    CHECK(memcmp(u32, carry32, sizeof(carry32)) == 0);
    CHECK(set(a, "-18446744073709551618.00"));
    CHECK(lmmc_decimal_export_u16_q(&u16, &cap16, 65536, a, NULL, &status) == 5);
    CHECK(memcmp(u16, max16, sizeof(max16)) == 0);
    CHECK(lmmc_decimal_export_u32_q(&u32, &cap32, 2, a, NULL, &status) == 65);
    for (i = 0; i < 65; ++i) CHECK(u32[i] == (uint32_t)(i == 1 || i == 64));
    CHECK(lmmc_decimal_size_in_base_q(a, 2, NULL, &status) == 65);
    CHECK(lmmc_decimal_size_in_base_q(a, 65536, NULL, &status) == 5);
    CHECK(lmmc_decimal_size_in_base_q(a, 10, NULL, &status) == 20);
    CHECK(lmmc_decimal_import_u32_q(a, u32, 65, 1, 2, &ctx, &status));
    CHECK(equals(a, "-18446744073709551618"));
    CHECK(set(a, "-0e-100000"));
    CHECK(lmmc_decimal_size_in_base_q(a, 10, NULL, &status) == 1);
    CHECK(lmmc_decimal_export_u16_q(&u16, &cap16, 10, a, NULL, &status) == 1);
    CHECK(u16[0] == 0);
    CHECK(lmmc_decimal_import_u16_q(a, u16, 1, 1, 10, &ctx, &status));
    CHECK(equals(a, "-0"));
    CHECK(lmmc_decimal_size_in_base_q(a, 2, NULL, &status) == 1);
    CHECK(set(a, "1e1000000000"));
    CHECK(lmmc_decimal_size_in_base_q(a, 10, NULL, &status) == 1000000001);
    CHECK(set(a, "1e20"));
    n = lmmc_decimal_export_u32_q(&u32, &cap32, 10, a, NULL, &status);
    CHECK(n == 21 && u32[20] == 1);
    for (i = 0; i < 20; ++i) CHECK(u32[i] == 0);
    CHECK(status == 0);
    lmmc_decimal_buffer_free(u32, NULL);
    lmmc_decimal_buffer_free(u16, NULL);
    lmmc_decimal_delete(a);
    return 1;
}

static int division_boundaries(void) {
    const uint32_t bases[] = {2, 3, 10, 255, 65535, 65536, 65537, UINT32_MAX};
    const char *large[] = {"340282366920938463463374607431768211455",
        "340282366920938463463374607431768211456",
        "340282366920938463463374607431768211457"};
    uint32_t status = 0, expected[64], *digits = NULL;
    size_t capacity = 0, b, i, count;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    CHECK(a);
    for (b = 0; b < sizeof(bases) / sizeof(*bases); ++b) {
        const uint64_t values[] = {0, 1, bases[b] - 1, bases[b],
            (uint64_t)bases[b] + 1, UINT32_MAX, UINT64_C(1) << 32,
            (UINT64_C(1) << 63) - 1, UINT64_C(1) << 63, UINT64_MAX};
        for (i = 0; i < sizeof(values) / sizeof(*values); ++i) {
            uint64_t remaining = values[i];
            count = 0;
            do {
                expected[count++] = (uint32_t)(remaining % bases[b]);
                remaining /= bases[b];
            } while (remaining);
            CHECK(lmmc_decimal_set_u64_exact_q(a, values[i], &status));
            CHECK(lmmc_decimal_export_u32_q(&digits, &capacity, bases[b], a, NULL, &status) == count);
            CHECK(memcmp(digits, expected, count * sizeof(*digits)) == 0);
            CHECK(lmmc_decimal_size_in_base_q(a, bases[b], NULL, &status) == count);
        }
    }
    for (i = 0; i < sizeof(large) / sizeof(*large); ++i) {
        const uint32_t want[] = {(uint32_t)i, 4, 6, 4, 1};
        CHECK(set(a, large[i]));
        CHECK(lmmc_decimal_export_u32_q(&digits, &capacity, UINT32_MAX, a, NULL, &status) == 5);
        CHECK(memcmp(digits, want, sizeof(want)) == 0);
    }
    CHECK(status == 0);
    lmmc_decimal_buffer_free(digits, NULL);
    lmmc_decimal_delete(a);
    return 1;
}

static int import_properties(void) {
    const uint32_t bases[] = {2, 3, 10, 65535, 65536, 65537, UINT32_MAX};
    uint64_t state = 42;
    uint32_t status = 0, digits[16];
    size_t b, n, pattern, i;
    int order;
    lmmc_decimal_context_t context;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *expected = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *radix = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *digit = lmmc_decimal_new(NULL, &status);
    CHECK(a && expected && radix && digit && lmmc_decimal_context_init(&context, 200));
    for (b = 0; b < sizeof(bases) / sizeof(*bases); ++b) {
        CHECK(lmmc_decimal_set_u64_exact_q(radix, bases[b], &status));
        for (n = 1; n <= 16; n *= 2) for (pattern = 0; pattern < 4; ++pattern) {
            const int sign = (int)(pattern & 1);
            for (i = 0; i < n; ++i) {
                state = state * UINT64_C(6364136223846793005) + 1;
                digits[i] = pattern == 0 ? 0 : pattern == 1 ? bases[b] - 1 :
                    pattern == 2 ? (uint32_t)(state % bases[b]) : (i & 1) ? bases[b] - 1 : 0;
            }
            CHECK(lmmc_decimal_set_u64_exact_q(expected, 0, &status));
            for (i = n; i; --i) {
                CHECK(lmmc_decimal_set_u64_exact_q(digit, digits[i - 1], &status));
                CHECK(lmmc_decimal_multiply_q(expected, expected, radix, &context, &status));
                CHECK(lmmc_decimal_add_q(expected, expected, digit, &context, &status));
            }
            if (sign) CHECK(lmmc_decimal_copy_negate_q(expected, expected, &status));
            CHECK(lmmc_decimal_import_u32_q(a, digits, n, sign, bases[b], &context, &status));
            CHECK(lmmc_decimal_order_q(&order, a, expected, &status) && order == 0);
            CHECK(lmmc_decimal_sign(a) == sign && status == 0);
        }
    }
    lmmc_decimal_delete(a); lmmc_decimal_delete(expected);
    lmmc_decimal_delete(radix); lmmc_decimal_delete(digit);
    return 1;
}


static int errors_and_rounding(void) {
    const char *invalid[] = {"1.1", "-0.01", "Infinity", "-Infinity", "NaN7", "-sNaN8"};
    uint16_t digits[200], *out16 = NULL;
    uint32_t words[200], *out32 = NULL, status = 0;
    size_t cap16 = 0, cap32 = 0, i, p, n;
    const int64_t precisions[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    CHECK(a && lmmc_decimal_context_init(&ctx, 200));
    for (i = 0; i < 200; ++i) digits[i] = (uint16_t)(words[i] = 9);
    for (p = 0; p < sizeof(precisions) / sizeof(*precisions); ++p) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[p]));
        status = 0;
        CHECK(lmmc_decimal_import_u16_q(a, digits, 200, 0, 10, &ctx, &status));
        CHECK(lmmc_decimal_digits(a) == (size_t)precisions[p]);
        CHECK(status == (p == 2 ? 0 : LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
        if (p < 2) {
            CHECK(lmmc_decimal_exponent(a) == 201 - precisions[p]);
            status = 0;
            n = lmmc_decimal_export_u32_q(&out32, &cap32, 10, a, NULL, &status);
            CHECK(n == 201 && out32[200] == 1);
            for (i = 0; i < 200; ++i) CHECK(out32[i] == 0);
        }
        status = 0;
        CHECK(lmmc_decimal_import_u32_q(a, words, 200, 1, 10, &ctx, &status));
        CHECK(lmmc_decimal_sign(a) == 1);
        CHECK(status == (p == 2 ? 0 : LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
    }
    CHECK(set(a, "7"));
    status = 0;
    CHECK(lmmc_decimal_export_u16_q(&out16, &cap16, 10, a, NULL, &status) == 1);
    for (i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
        uint16_t *old = out16;
        size_t oldcap = cap16;
        CHECK(set(a, invalid[i]));
        status = 0;
        CHECK(lmmc_decimal_export_u16_q(&out16, &cap16, 10, a, NULL, &status) == SIZE_MAX);
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
        CHECK(out16 == old && cap16 == oldcap && out16[0] == 7);
        status = 0;
        CHECK(lmmc_decimal_size_in_base_q(a, 10, NULL, &status) == SIZE_MAX);
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    }
    for (i = 0; i < 3; ++i) {
        uint32_t base = i == 2 ? 65537 : (uint32_t)i;
        status = 0;
        CHECK(lmmc_decimal_import_u16_q(a, digits, 1, 0, base, &ctx, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && equals(a, "NaN"));
        CHECK(set(a, "7"));
        status = 0;
        CHECK(lmmc_decimal_export_u16_q(&out16, &cap16, base, a, NULL, &status) == SIZE_MAX);
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && out16[0] == 7);
    }
    for (i = 0; i < 2; ++i) {
        status = 0;
        CHECK(lmmc_decimal_import_u32_q(a, words, 1, 0, (uint32_t)i, &ctx, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
        CHECK(set(a, "7"));
        status = 0;
        CHECK(lmmc_decimal_export_u32_q(&out32, &cap32, (uint32_t)i, a, NULL, &status) == SIZE_MAX);
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    }
    words[0] = UINT32_MAX;
    status = 0;
    CHECK(lmmc_decimal_import_u32_q(a, words, 1, 0, UINT32_MAX, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    status = 0;
    CHECK(lmmc_decimal_import_u16_q(a, digits, 1, 0, 9, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    status = 0;
    CHECK(lmmc_decimal_import_u16_q(a, NULL, 0, 0, 10, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    status = 0;
    CHECK(lmmc_decimal_import_u32_q(a, words, 1, 2, 10, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    CHECK(set(a, "7"));
    status = 0;
    CHECK(!lmmc_decimal_import_u32_q(a, words, SIZE_MAX, 0, 10, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && equals(a, "7"));
    ctx.precision = 0;
    status = 0;
    CHECK(lmmc_decimal_import_u16_q(a, digits, 1, 0, 10, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT);
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    status = 0;
    CHECK(lmmc_decimal_import_u16_q(a, digits, 200, 0, 10, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
    CHECK(set(a, "1.5"));
    status = 0;
    CHECK(lmmc_decimal_export_u16_q(&out16, &cap16, 10, a, NULL, &status) == SIZE_MAX);
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    status = 0;
    words[0] = 8;
    CHECK(lmmc_decimal_import_u32_q(a, words, 1, 0, 10, &ctx, &status));
    CHECK(lmmc_decimal_export_u32_q(&out32, &cap32, 10, a, NULL, &status) == 1);
    CHECK(status == 0 && out32[0] == 8);
    lmmc_decimal_buffer_free(out32, NULL);
    lmmc_decimal_buffer_free(out16, NULL);
    lmmc_decimal_delete(a);
    return 1;
}

typedef struct test_heap { size_t calls, fail_at, live; } test_heap;
static void *allocate(void *user, size_t bytes) {
    test_heap *h = user;
    void *p;
    if (++h->calls == h->fail_at) return NULL;
    p = malloc(bytes);
    if (p) ++h->live;
    return p;
}
static void deallocate(void *user, void *p) {
    test_heap *h = user;
    if (p) { --h->live; free(p); }
}

static int failures(void) {
    size_t fail, i;
    int op;
    for (op = 0; op < 7; ++op) {
        int success = 0;
        for (fail = 1; !success; ++fail) {
            test_heap heap = {0, 0, 0};
            lmmc_decimal_allocator_t alloc = {&heap, allocate, deallocate};
            uint32_t status = 0, input32[200], *data32 = NULL, *old32;
            uint16_t input16[200], *data16 = NULL, *old16;
            size_t cap = 0, oldcap, live, n = 0;
            int ret = 0;
            lmmc_decimal_context_t ctx;
            lmmc_decimal_t *a = lmmc_decimal_new(op < 2 ? &alloc : NULL, &status);
            CHECK(a && lmmc_decimal_context_init(&ctx, 200));
            CHECK(set(a, op < 2 ? "-7.00" : "12345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890"));
            if (op == 6) CHECK(set(a, "-123456789e100"));
            for (i = 0; i < 200; ++i) input16[i] = (uint16_t)(input32[i] = 9);
            if (op == 3 || op == 5) {
                cap = 2;
                if (op == 3) {
                    data16 = lmmc_decimal_buffer_allocate(cap, sizeof(*data16), 0, &alloc, &status);
                    CHECK(data16); data16[0] = 123; data16[1] = 456;
                } else {
                    data32 = lmmc_decimal_buffer_allocate(cap, sizeof(*data32), 0, &alloc, &status);
                    CHECK(data32); data32[0] = 123; data32[1] = 456;
                }
            }
            old16 = data16; old32 = data32; oldcap = cap; live = heap.live;
            heap.calls = 0; heap.fail_at = fail;
            if (op == 0) ret = lmmc_decimal_import_u16_q(a, input16, 200, 1, 10, &ctx, &status);
            else if (op == 1) ret = lmmc_decimal_import_u32_q(a, input32, 200, 1, 10, &ctx, &status);
            else if (op < 4) n = lmmc_decimal_export_u16_q(&data16, &cap, 2, a, &alloc, &status);
            else if (op < 6) n = lmmc_decimal_export_u32_q(&data32, &cap, 2, a, &alloc, &status);
            else n = lmmc_decimal_size_in_base_q(a, 2, &alloc, &status);
            heap.fail_at = 0;
            success = op < 2 ? ret : n != SIZE_MAX;
            if (success) {
                CHECK(status == 0 && heap.calls < fail);
                if (op == 6) CHECK(n == 360);
            }
            else {
                CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == live);
                if (op < 2) CHECK(equals(a, "-7.00"));
                else {
                    CHECK(data16 == old16 && data32 == old32 && cap == oldcap);
                    if (old16) CHECK(old16[0] == 123 && old16[1] == 456);
                    if (old32) CHECK(old32[0] == 123 && old32[1] == 456);
                }
            }
            lmmc_decimal_buffer_free(data16, &alloc);
            lmmc_decimal_buffer_free(data32, &alloc);
            lmmc_decimal_delete(a);
            CHECK(heap.live == 0);
        }
    }
    return 1;
}

int main(void) {
    return triples() && arrays() && division_boundaries() && import_properties() &&
        errors_and_rounding() && failures() ? 0 : 1;
}
