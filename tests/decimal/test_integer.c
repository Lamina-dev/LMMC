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

#define INVALID LMMC_DECIMAL_INVALID_OPERATION
#define IMPOSSIBLE LMMC_DECIMAL_DIVISION_IMPOSSIBLE
#define UNDEFINED LMMC_DECIMAL_DIVISION_UNDEFINED
#define DIVZERO LMMC_DECIMAL_DIVISION_BY_ZERO
#define RI (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT)

typedef int (*binary_q)(lmmc_decimal_t *, const lmmc_decimal_t *,
                        const lmmc_decimal_t *, const lmmc_decimal_context_t *, uint32_t *);

typedef struct test_heap {
    size_t calls;
    size_t fail_at;
    size_t live;
    size_t bound;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
    if (heap->calls == heap->fail_at || bytes > heap->bound) return NULL;
    p = malloc(bytes);
    if (p) ++heap->live;
    return p;
}

static void test_deallocate(void *user, void *p) {
    test_heap *heap = user;
    if (p) {
        --heap->live;
        free(p);
    }
}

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

static int binary_case(binary_q op, const char *left, const char *right,
                        const char *expected, uint32_t flags,
                        const lmmc_decimal_context_t *ctx) {
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    int alias;
    CHECK(a && b && out);
    for (alias = 0; alias < 3; ++alias) {
        lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : out;
        CHECK(set(a, left) && set(b, right));
        status = 0;
        CHECK(op(dst, a, b, ctx, &status));
        CHECK(status == flags && equals(dst, expected));
    }
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int gcd_q(lmmc_decimal_t *out, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    return lmmc_decimal_gcd_q(out, a, b, ctx, NULL, NULL, status);
}

static int stop_second(void *user, size_t steps) {
    return !steps || ++*(unsigned *)user < 2;
}

static int gcd_cases(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = LMMC_DECIMAL_CLAMPED;
    unsigned calls = 0;
    const char *large = "718281828459045235360287471352662497757247093699959574966967627";
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    CHECK(a && b && lmmc_decimal_context_init(&ctx, 100));
    CHECK(lmmc_decimal_gcd_u64(0, 0) == 0);
    CHECK(lmmc_decimal_gcd_u64(0, UINT64_MAX) == UINT64_MAX);
    CHECK(lmmc_decimal_gcd_u64(UINT64_MAX, UINT64_C(4294967295)) == UINT64_C(4294967295));
    CHECK(binary_case(gcd_q, "-0.00", "0e999999999999999999", "0", 0, &ctx));
    CHECK(binary_case(gcd_q, "-1.2000e3", "-3.60e2", "120", 0, &ctx));
    CHECK(binary_case(gcd_q, "-1e40", "75.0000", "25", 0, &ctx));
    CHECK(binary_case(gcd_q, "-9223372036854775808", "-0", "9223372036854775808", 0, &ctx));
    CHECK(binary_case(gcd_q, "1.25", "5", "NaN", INVALID, &ctx));
    CHECK(binary_case(gcd_q, "Infinity", "0", "NaN", INVALID, &ctx));
    CHECK(binary_case(gcd_q, "-sNaN45", "5", "-NaN45", INVALID, &ctx));
    CHECK(binary_case(gcd_q, "1e999999999999999999", "2", "NaN", IMPOSSIBLE, &ctx));
    CHECK(set(a, large) && set(b, "314159265358979323846264338327950288419716939937510582097494459"));
    CHECK(!lmmc_decimal_gcd_q(a, a, b, &ctx, stop_second, &calls, &status));
    CHECK(calls == 2 && status == LMMC_DECIMAL_CLAMPED && equals(a, large));
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int exact_integers(void) {
    const char *wide = "18446744073709551617";
    uint32_t status = 0;
    unsigned calls = 0;
    int exact = -1;
    size_t zeros = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *e = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *m = lmmc_decimal_new(NULL, &status);
    CHECK(a && e && m);
    CHECK(!lmmc_decimal_bits_u64(0) && !lmmc_decimal_ctz_u64(0));
    CHECK(lmmc_decimal_bits_u64(UINT64_MAX) == 64);
    CHECK(lmmc_decimal_ctz_u64(UINT64_C(1) << 63) == 63);
    CHECK(lmmc_decimal_isqrt_u64(UINT64_MAX) == UINT32_MAX);
    CHECK(set(a, "-3") && set(e, "5") && set(m, "10"));
    CHECK(lmmc_decimal_integer_power_q(m, a, e, m, 3, NULL, NULL, &status));
    CHECK(!status && equals(m, "7"));
    CHECK(!lmmc_decimal_integer_power_q(a, a, e, NULL, 7, NULL, NULL, &status));
    CHECK(status == IMPOSSIBLE && equals(a, "-3"));
    status = 0;
    CHECK(lmmc_decimal_integer_power_q(e, a, e, NULL, 8, NULL, NULL, &status));
    CHECK(!status && equals(e, "-243"));
    CHECK(!lmmc_decimal_isqrt_q(a, &exact, a, NULL, NULL, &status));
    CHECK(status == INVALID && exact == -1 && equals(a, "-3"));
    status = 0;
    CHECK(lmmc_decimal_shift_bits_q(a, a, 130, 1, &status));
    CHECK(lmmc_decimal_coefficient_ctz_q(&zeros, a, &status) && zeros == 130);
    CHECK(lmmc_decimal_shift_bits_q(a, a, 131, 0, &status) && equals(a, "-1"));
    CHECK(lmmc_decimal_shift_bits_q(a, a, SIZE_MAX, 0, &status) && equals(a, "-0"));
    CHECK(lmmc_decimal_isqrt_q(a, &exact, a, NULL, NULL, &status));
    CHECK(!status && exact == 1 && equals(a, "0"));
    CHECK(set(a, "2.0") && set(e, "10"));
    CHECK(!lmmc_decimal_shift_bits_q(a, a, 1, 1, &status));
    CHECK(status == INVALID && equals(a, "2.0"));
    status = 0;
    CHECK(!lmmc_decimal_integer_power_q(a, a, e, NULL, SIZE_MAX, NULL, NULL, &status));
    CHECK(status == INVALID && equals(a, "2.0"));
    CHECK(set(a, wide) && set(e, "31"));
    status = LMMC_DECIMAL_CLAMPED;
    CHECK(!lmmc_decimal_integer_power_q(a, a, e, NULL, SIZE_MAX, stop_second, &calls, &status));
    CHECK(calls == 2 && status == LMMC_DECIMAL_CLAMPED && equals(a, wide));
    calls = 0;
    CHECK(!lmmc_decimal_integer_power_q(a, a, e, m, SIZE_MAX, stop_second, &calls, &status));
    CHECK(calls == 2 && status == LMMC_DECIMAL_CLAMPED && equals(a, wide));
    {
        char large[702];
        memset(large, '9', sizeof(large) - 1);
        large[sizeof(large) - 1] = '\0';
        CHECK(set(a, large));
        calls = 0;
        exact = -1;
        CHECK(!lmmc_decimal_isqrt_q(a, &exact, a, stop_second, &calls, &status));
        CHECK(calls == 2 && status == LMMC_DECIMAL_CLAMPED && exact == -1 && equals(a, large));
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(e);
    lmmc_decimal_delete(m);
    return 1;
}

static int pair_case(const char *left, const char *right, const char *quotient,
                      const char *remainder, uint32_t flags,
                      const lmmc_decimal_context_t *ctx) {
    uint32_t status = 0;
    lmmc_decimal_t *v[4];
    int qi, ri, i;
    for (i = 0; i < 4; ++i) {
        v[i] = lmmc_decimal_new(NULL, &status);
        CHECK(v[i]);
    }
    for (qi = 0; qi < 4; ++qi) {
        for (ri = 0; ri < 4; ++ri) {
            if (qi == ri) continue;
            CHECK(set(v[0], left) && set(v[1], right));
            status = 0;
            CHECK(lmmc_decimal_divmod_q(v[qi], v[ri], v[0], v[1], ctx, &status));
            CHECK(status == flags);
            CHECK(equals(v[qi], quotient) && equals(v[ri], remainder));
        }
    }
    for (i = 0; i < 4; ++i) lmmc_decimal_delete(v[i]);
    return 1;
}

static int identity(void) {
    uint32_t status = 0;
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *q = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *r = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *sum = lmmc_decimal_new(NULL, &status);
    int i, j;
    int64_t quotient, remainder, total;
    CHECK(a && b && q && r && sum);
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    for (i = -25; i <= 25; ++i) {
        for (j = -7; j <= 7; ++j) {
            if (!j) continue;
            CHECK(lmmc_decimal_set_i64_exact_q(a, i, &status));
            CHECK(lmmc_decimal_set_i64_exact_q(b, j, &status));
            CHECK(lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status));
            CHECK(lmmc_decimal_get_i64_q(&quotient, q, &status));
            CHECK(lmmc_decimal_get_i64_q(&remainder, r, &status));
            CHECK(quotient == i / j && remainder == i % j);
            CHECK(lmmc_decimal_sign(r) == (i < 0));
            CHECK(lmmc_decimal_fma_q(sum, q, b, r, &ctx, &status));
            CHECK(lmmc_decimal_get_i64_q(&total, sum, &status));
            CHECK(total == i && status == 0);
        }
    }
    lmmc_decimal_delete(sum);
    lmmc_decimal_delete(r);
    lmmc_decimal_delete(q);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int finite(void) {
    static const struct {
        const char *a, *b, *q, *r, *near;
    } cases[] = {
        {"7", "3", "2", "1", "1"},
        {"-7", "3", "-2", "-1", "-1"},
        {"7", "-3", "-2", "1", "1"},
        {"-7", "-3", "2", "-1", "-1"},
        {"5", "2", "2", "1", "1"},
        {"7", "2", "3", "1", "-1"},
        {"-7", "2", "-3", "-1", "1"},
        {"-5", "-2", "2", "-1", "-1"},
        {"8", "3", "2", "2", "-1"},
        {"-8", "-3", "2", "-2", "1"},
        {"-6.00", "3", "-2", "-0.00", "-0.00"},
        {"-0.00", "-3e2", "0", "-0.00", "-0.00"},
        {"0e5", "-0.001", "-0", "0.000", "0.000"},
        {"2", "4.00", "0", "2.00", "2.00"},
        {"3", "4.00", "0", "3.00", "-1.00"},
        {"0.00001", "3e10", "0", "0.00001", "0.00001"},
        {"1000", "0.3", "3333", "0.1", "0.1"},
        {"123.45", "10", "12", "3.45", "3.45"}
    };
    const int64_t precisions[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    size_t i, p;
    int round;
    for (p = 0; p < sizeof(precisions) / sizeof(*precisions); ++p) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[p]));
        for (round = LMMC_DECIMAL_ROUND_UP; round <= LMMC_DECIMAL_ROUND_TRUNC; ++round) {
            CHECK(lmmc_decimal_context_set_round(&ctx, round));
            for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
                CHECK(binary_case(lmmc_decimal_divint_q, cases[i].a, cases[i].b, cases[i].q, 0, &ctx));
                CHECK(binary_case(lmmc_decimal_remainder_q, cases[i].a, cases[i].b, cases[i].r, 0, &ctx));
                CHECK(binary_case(lmmc_decimal_remainder_near_q, cases[i].a, cases[i].b, cases[i].near, 0, &ctx));
                CHECK(pair_case(cases[i].a, cases[i].b, cases[i].q, cases[i].r, 0, &ctx));
            }
        }
    }
    CHECK(lmmc_decimal_context_init(&ctx, 2));
    CHECK(pair_case("999", "10", "99", "9", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_remainder_near_q, "999", "10", "NaN", IMPOSSIBLE, &ctx));
    CHECK(pair_case("1000", "10", "NaN", "NaN", IMPOSSIBLE, &ctx));
    CHECK(binary_case(lmmc_decimal_divint_q, "999", "1", "NaN", IMPOSSIBLE, &ctx));
    CHECK(binary_case(lmmc_decimal_remainder_q, "999", "1", "NaN", IMPOSSIBLE, &ctx));
    CHECK(binary_case(lmmc_decimal_remainder_near_q, "99.5", "1", "NaN", IMPOSSIBLE, &ctx));
    CHECK(binary_case(lmmc_decimal_remainder_near_q, "98.5", "1", "0.5", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_remainder_q, "1.2345", "100", "1.2", RI, &ctx));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 1));
    CHECK(lmmc_decimal_context_set_emin(&ctx, -1));
    CHECK(binary_case(lmmc_decimal_remainder_q, "0.001", "1", "0.00",
                      RI | LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(lmmc_decimal_context_set_clamp(&ctx, 1));
    CHECK(pair_case("0e9", "1e9", "0", "0", LMMC_DECIMAL_CLAMPED, &ctx));
    return 1;
}

static int specials(void) {
    const char *values[] = {"0", "-0", "1", "-1", "Infinity", "-Infinity", "NaN123", "-sNaN45"};
    lmmc_decimal_context_t ctx;
    size_t i, j;
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    for (i = 0; i < 8; ++i) {
        for (j = 0; j < 8; ++j) {
            const char *q, *r;
            uint32_t qflags = 0, rflags = 0;
            int negative = ((i & 1) != 0) ^ ((j & 1) != 0);
            if (i >= 6 || j >= 6) {
                q = r = i == 7 || j == 7 ? "-NaN45" : "NaN123";
                qflags = rflags = i == 7 || j == 7 ? INVALID : 0;
            } else if (i >= 4) {
                q = j >= 4 ? "NaN" : negative ? "-Infinity" : "Infinity";
                qflags = j >= 4 ? INVALID : 0;
                r = "NaN";
                rflags = INVALID;
            } else if (j >= 4) {
                q = negative ? "-0" : "0";
                r = values[i];
            } else if (j < 2) {
                q = i < 2 ? "NaN" : negative ? "-Infinity" : "Infinity";
                r = "NaN";
                qflags = i < 2 ? UNDEFINED : DIVZERO;
                rflags = i < 2 ? UNDEFINED : INVALID;
            } else {
                q = i < 2 ? (negative ? "-0" : "0") : (negative ? "-1" : "1");
                r = i & 1 ? "-0" : "0";
            }
            CHECK(binary_case(lmmc_decimal_divint_q, values[i], values[j], q, qflags, &ctx));
            CHECK(binary_case(lmmc_decimal_remainder_q, values[i], values[j], r, rflags, &ctx));
            CHECK(binary_case(lmmc_decimal_remainder_near_q, values[i], values[j], r, rflags, &ctx));
            CHECK(pair_case(values[i], values[j], q, r, qflags | rflags, &ctx));
        }
    }
    CHECK(lmmc_decimal_context_set_precision(&ctx, 2));
    CHECK(binary_case(lmmc_decimal_remainder_q, "NaN12345", "sNaN678", "NaN78", INVALID, &ctx));
    CHECK(pair_case("NaN12345", "1", "NaN45", "NaN45", 0, &ctx));
    ctx.precision = 0;
    CHECK(pair_case("1", "2", "NaN", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    return 1;
}

static int power_case(const char *base, const char *exp, const char *mod,
                       const char *expected, uint32_t flags,
                       const lmmc_decimal_context_t *ctx) {
    uint32_t status = 0;
    lmmc_decimal_t *v[4];
    int i, alias;
    for (i = 0; i < 4; ++i) {
        v[i] = lmmc_decimal_new(NULL, &status);
        CHECK(v[i]);
    }
    for (alias = 0; alias < 4; ++alias) {
        CHECK(set(v[0], base) && set(v[1], exp) && set(v[2], mod));
        status = 0;
        CHECK(lmmc_decimal_powmod_q(v[alias], v[0], v[1], v[2], ctx, &status));
        CHECK(status == flags && equals(v[alias], expected));
        if (!flags) CHECK(lmmc_decimal_exponent(v[alias]) == 0);
    }
    for (i = 0; i < 4; ++i) lmmc_decimal_delete(v[i]);
    return 1;
}

static int powers(void) {
    const int64_t precisions[] = {15, 100, 200};
    static const struct { const char *a, *e, *m, *r; uint32_t flags; } cases[] = {
        {"2", "10", "1000", "24", 0},
        {"-2", "5", "13", "-6", 0},
        {"-2", "6", "-13", "12", 0},
        {"-2", "5", "2", "-0", 0},
        {"-0", "3", "13", "-0", 0},
        {"-0", "2", "13", "0", 0},
        {"9", "-0.00", "13", "1", 0},
        {"9", "0", "-1.00", "0", 0},
        {"0", "0", "1", "NaN", INVALID},
        {"0", "-1", "1", "NaN", INVALID},
        {"2", "-1", "13", "NaN", INVALID},
        {"2.5", "3", "13", "NaN", INVALID},
        {"2", "0.5", "13", "NaN", INVALID},
        {"2", "3", "1.3", "NaN", INVALID},
        {"2", "3", "-0", "NaN", INVALID},
        {"2.00", "10.0", "1000.000", "24", 0},
        {"2", "1e2", "5", "1", 0},
        {"-2", "3e1", "5", "4", 0},
        {"2", "18446744073709551616", "3", "1", 0},
        {"-2", "18446744073709551617", "3", "-2", 0},
        {"1234567890123456789012345678901234567890", "2", "10", "0", 0},
        {"Infinity", "1", "2", "NaN", INVALID},
        {"2", "Infinity", "2", "NaN", INVALID},
        {"2", "1", "Infinity", "NaN", INVALID},
        {"NaN123", "sNaN456", "sNaN789", "NaN456", INVALID},
        {"2", "NaN123", "2", "NaN123", 0},
        {"1e999999999999999999", "2", "7", "1", 0},
        {"2", "1e999999999999999999", "3", "1", 0},
        {"2", "1e999999999999999999", "23", "12", 0},
        {"-0e-999999999999999999", "3", "13", "-0", 0},
        {"2e-999999999999999999", "3", "13", "NaN", INVALID}
    };
    lmmc_decimal_context_t ctx;
    size_t i, p;
    for (p = 0; p < sizeof(precisions) / sizeof(*precisions); ++p) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[p]));
        {
            char nines[201], modulus[201], power[40];
            size_t digits = (size_t)precisions[p];
            memset(nines, '9', digits);
            nines[digits] = '\0';
            memcpy(modulus, nines, digits + 1);
            modulus[digits - 1] = '7';
            snprintf(power, sizeof(power), "1e%d", (int)precisions[p]);
            CHECK(pair_case(nines, "1", nines, "0", 0, &ctx));
            CHECK(pair_case(power, "1", "NaN", "NaN", IMPOSSIBLE, &ctx));
            CHECK(power_case(nines, "2", modulus, "4", 0, &ctx));
            CHECK(power_case("2", "3", power, "NaN", INVALID, &ctx));
        }
        for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i)
            CHECK(power_case(cases[i].a, cases[i].e, cases[i].m, cases[i].r, cases[i].flags, &ctx));
    }
    CHECK(lmmc_decimal_context_init(&ctx, 2));
    CHECK(power_case("2", "3", "1e2", "NaN", INVALID, &ctx));
    CHECK(power_case("2", "3", "99.00", "8", 0, &ctx));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 0));
    CHECK(power_case("2", "6", "99", "64", 0, &ctx));
    ctx.precision = 0;
    CHECK(power_case("2", "3", "5", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    return 1;
}

static int conversions(void) {
    static const struct { const char *text; int valid; int64_t value; } signed_cases[] = {
        {"9223372036854775807", 1, INT64_MAX},
        {"-9223372036854775808", 1, INT64_MIN},
        {"9223372036854775808", 0, 0},
        {"-9223372036854775809", 0, 0},
        {"-9223372036854775808.000", 1, INT64_MIN},
        {"92233720368547758070e-1", 1, INT64_MAX},
        {"9223372036854775807.1", 0, 0},
        {"-0e999999999999999999", 1, 0},
        {"-0e-999999999999999999", 1, 0},
        {"1e999999999999999999", 0, 0},
        {"1e-999999999999999999", 0, 0},
        {"1000.000", 1, 1000},
        {"1.001", 0, 0},
        {"Infinity", 0, 0},
        {"NaN12", 0, 0},
        {"sNaN34", 0, 0}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    int64_t s;
    uint64_t u;
    int32_t s32;
    uint32_t u32;
    ptrdiff_t size;
    size_t i;
    CHECK(a);
    CHECK(lmmc_decimal_set_i64_exact_q(a, INT64_MIN, &status));
    CHECK(status == 0 && equals(a, "-9223372036854775808"));
    CHECK(lmmc_decimal_set_u64_exact_q(a, UINT64_MAX, &status));
    CHECK(status == 0 && equals(a, "18446744073709551615"));
    CHECK(lmmc_decimal_get_u64_q(&u, a, &status) && u == UINT64_MAX && status == 0);
    CHECK(set(a, "18446744073709551615.000"));
    CHECK(lmmc_decimal_get_u64_q(&u, a, &status) && u == UINT64_MAX && status == 0);
    CHECK(set(a, "18446744073709551616"));
    u = 42;
    CHECK(!lmmc_decimal_get_u64_q(&u, a, &status) && u == 42 && status == INVALID);
    CHECK(set(a, "-1"));
    status = 0;
    CHECK(!lmmc_decimal_get_u64_q(&u, a, &status) && u == 42 && status == INVALID);
    CHECK(set(a, "-0.000"));
    status = 0;
    CHECK(lmmc_decimal_get_u64_q(&u, a, &status) && u == 0 && status == 0);
    for (i = 0; i < sizeof(signed_cases) / sizeof(*signed_cases); ++i) {
        CHECK(set(a, signed_cases[i].text));
        status = LMMC_DECIMAL_CLAMPED;
        s = 42;
        CHECK(lmmc_decimal_get_i64_q(&s, a, &status) == signed_cases[i].valid);
        CHECK(s == (signed_cases[i].valid ? signed_cases[i].value : 42));
        CHECK(status == (LMMC_DECIMAL_CLAMPED | (signed_cases[i].valid ? 0 : INVALID)));
    }
    status = 0;
    CHECK(set(a, "-2147483648.0"));
    CHECK(lmmc_decimal_get_i32_q(&s32, a, &status) && s32 == INT32_MIN && status == 0);
    CHECK(set(a, "2147483647"));
    CHECK(lmmc_decimal_get_i32_q(&s32, a, &status) && s32 == INT32_MAX && status == 0);
    CHECK(set(a, "2147483648"));
    CHECK(!lmmc_decimal_get_i32_q(&s32, a, &status) && s32 == INT32_MAX && status == INVALID);
    status = 0;
    CHECK(set(a, "4294967295.00"));
    CHECK(lmmc_decimal_get_u32_q(&u32, a, &status) && u32 == UINT32_MAX && status == 0);
    CHECK(set(a, "4294967296"));
    CHECK(!lmmc_decimal_get_u32_q(&u32, a, &status) && u32 == UINT32_MAX && status == INVALID);
    status = 0;
    CHECK(lmmc_decimal_set_i64_exact_q(a, PTRDIFF_MIN, &status));
    CHECK(lmmc_decimal_get_ssize_q(&size, a, &status) && size == PTRDIFF_MIN && status == 0);
    CHECK(lmmc_decimal_set_u64_exact_q(a, (uint64_t)PTRDIFF_MAX + 1, &status));
    CHECK(!lmmc_decimal_get_ssize_q(&size, a, &status) && size == PTRDIFF_MIN && status == INVALID);
    lmmc_decimal_delete(a);
    return 1;
}

static int extremes(void) {
    test_heap heap = {0, 0, 0, 4096};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *q = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *r = lmmc_decimal_new(&alloc, &status);
    CHECK(a && b && q && r);
    CHECK(lmmc_decimal_context_init(&ctx, 200));
    CHECK(set(a, "1e999999999999999999") && set(b, "1e-999999999999999999"));
    CHECK(lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status));
    CHECK(status == IMPOSSIBLE && equals(q, "NaN") && equals(r, "NaN"));
    status = 0;
    CHECK(lmmc_decimal_divmod_q(q, r, b, a, &ctx, &status));
    CHECK(status == 0 && equals(q, "0") && equals(r, "1e-999999999999999999"));
    CHECK(lmmc_decimal_remainder_near_q(r, b, a, &ctx, &status));
    CHECK(status == 0 && equals(r, "1e-999999999999999999"));
    CHECK(lmmc_decimal_divmod_q(q, r, a, a, &ctx, &status));
    CHECK(status == 0 && equals(q, "1") && equals(r, "0e999999999999999999"));
    lmmc_decimal_delete(r);
    lmmc_decimal_delete(q);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    CHECK(heap.live == 0);
    return 1;
}

static int exact_op(int op, lmmc_decimal_t *out, const lmmc_decimal_t *a,
                    const lmmc_decimal_t *e, const lmmc_decimal_t *m,
                    int *exact, uint32_t *status) {
    if (op == 0) return lmmc_decimal_isqrt_q(out, exact, a, NULL, NULL, status);
    if (op == 1) return lmmc_decimal_shift_bits_q(out, a, 65, 1, status);
    return lmmc_decimal_integer_power_q(out, a, e, op == 2 ? NULL : m, SIZE_MAX,
                                        NULL, NULL, status);
}

static int allocation_failures(void) {
    const char *large = "1234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890";
    const char *divisor = "100000000000000000000000000000000000000000000000000000000000000000000000000000000001";
    lmmc_decimal_context_t ctx;
    test_heap heaps[2] = {{0, 0, 0, SIZE_MAX}, {0, 0, 0, SIZE_MAX}};
    lmmc_decimal_allocator_t allocs[2] = {
        {&heaps[0], test_allocate, test_deallocate}, {&heaps[1], test_allocate, test_deallocate}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *e = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *q = lmmc_decimal_new(&allocs[0], &status);
    lmmc_decimal_t *r = lmmc_decimal_new(&allocs[1], &status);
    size_t calls, ordinal, live;
    int h, op, ok;
    CHECK(a && b && e && q && r);
    CHECK(lmmc_decimal_context_init(&ctx, 200));
    CHECK(set(a, large) && set(b, divisor) && set(e, "37"));
    for (h = 0; h < 2; ++h) {
        CHECK(set(q, "42") && set(r, "43"));
        heaps[h].calls = 0;
        status = 0;
        CHECK(lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status) && status == 0);
        calls = heaps[h].calls;
        CHECK(calls > 0);
        for (ordinal = 1; ordinal <= calls; ++ordinal) {
            CHECK(set(q, "42") && set(r, "43"));
            live = heaps[h].live;
            heaps[h].calls = 0;
            heaps[h].fail_at = ordinal;
            status = 0;
            ok = lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status);
            heaps[h].fail_at = 0;
            CHECK(!ok && status == LMMC_DECIMAL_MALLOC_ERROR && heaps[h].live == live);
            CHECK(equals(q, "42") && equals(r, "43"));
        }
    }
    /* Both output/input permutations must survive every failing allocation,
     * including the final transfer into a different allocator. */
    for (h = 0; h < 2; ++h) {
        int swap;
        for (swap = 0; swap < 2; ++swap) {
            CHECK(set(q, large) && set(r, divisor));
            heaps[h].calls = 0;
            status = 0;
            CHECK(lmmc_decimal_divmod_q(q, r, swap ? r : q, swap ? q : r, &ctx, &status));
            CHECK(status == 0);
            calls = heaps[h].calls;
            CHECK(calls > 0);
            for (ordinal = 1; ordinal <= calls; ++ordinal) {
                CHECK(set(q, large) && set(r, divisor));
                live = heaps[h].live;
                heaps[h].calls = 0;
                heaps[h].fail_at = ordinal;
                status = 0;
                ok = lmmc_decimal_divmod_q(q, r, swap ? r : q, swap ? q : r, &ctx, &status);
                heaps[h].fail_at = 0;
                CHECK(!ok && status == LMMC_DECIMAL_MALLOC_ERROR && heaps[h].live == live);
                CHECK(equals(q, large) && equals(r, divisor));
            }
        }
    }
    for (op = 0; op < 5; ++op) {
        binary_q binary = op == 0 ? lmmc_decimal_divint_q : op == 1 ? lmmc_decimal_remainder_q :
                          op == 4 ? gcd_q : lmmc_decimal_remainder_near_q;
        CHECK(set(q, "42"));
        heaps[0].calls = 0;
        status = 0;
        ok = op == 3 ? lmmc_decimal_powmod_q(q, a, e, b, &ctx, &status)
                     : binary(q, a, b, &ctx, &status);
        CHECK(ok && status == 0);
        calls = heaps[0].calls;
        CHECK(calls > 0);
        for (ordinal = 1; ordinal <= calls; ++ordinal) {
            CHECK(set(q, "42"));
            live = heaps[0].live;
            heaps[0].calls = 0;
            heaps[0].fail_at = ordinal;
            status = 0;
            ok = op == 3 ? lmmc_decimal_powmod_q(q, a, e, b, &ctx, &status)
                         : binary(q, a, b, &ctx, &status);
            heaps[0].fail_at = 0;
            CHECK(!ok && status == LMMC_DECIMAL_MALLOC_ERROR && heaps[0].live == live);
            CHECK(equals(q, "42"));
        }
    }
    for (op = 0; op < 4; ++op) {
        int exact;
        for (ordinal = 1;; ++ordinal) {
            CHECK(set(q, large));
            exact = -1;
            live = heaps[0].live;
            heaps[0].calls = 0;
            heaps[0].fail_at = ordinal;
            status = LMMC_DECIMAL_CLAMPED;
            ok = exact_op(op, q, q, e, b, &exact, &status);
            heaps[0].fail_at = 0;
            if (ok) {
                CHECK(ordinal > 1 && status == LMMC_DECIMAL_CLAMPED);
                break;
            }
            CHECK(status == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_MALLOC_ERROR));
            CHECK(exact == -1 && equals(q, large) && heaps[0].live == live);
        }
    }
    {
        char signaling[128];
        snprintf(signaling, sizeof(signaling), "sNaN%s", large);
        CHECK(set(a, signaling));
        for (op = 0; op < 4; ++op) {
            binary_q binary = op == 0 ? lmmc_decimal_divint_q : op == 1 ? lmmc_decimal_remainder_q
                                                                     : lmmc_decimal_remainder_near_q;
            for (h = 0; h < (op == 3 ? 2 : 1); ++h) {
                CHECK(set(q, "42") && set(r, "43"));
                heaps[h].calls = 0;
                status = LMMC_DECIMAL_CLAMPED;
                ok = op == 3 ? lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status)
                             : binary(q, a, b, &ctx, &status);
                CHECK(ok && status == (LMMC_DECIMAL_CLAMPED | INVALID));
                calls = heaps[h].calls;
                CHECK(calls > 0);
                for (ordinal = 1; ordinal <= calls; ++ordinal) {
                    CHECK(set(q, "42") && set(r, "43"));
                    live = heaps[h].live;
                    heaps[h].calls = 0;
                    heaps[h].fail_at = ordinal;
                    status = LMMC_DECIMAL_CLAMPED;
                    ok = op == 3 ? lmmc_decimal_divmod_q(q, r, a, b, &ctx, &status)
                                 : binary(q, a, b, &ctx, &status);
                    heaps[h].fail_at = 0;
                    CHECK(!ok && status == (LMMC_DECIMAL_CLAMPED | INVALID | LMMC_DECIMAL_MALLOC_ERROR));
                    CHECK(heaps[h].live == live && equals(q, "42") && equals(r, "43"));
                }
            }
        }
    }
    /* A large coefficient representing a small integer exercises conversion's
     * recoverable trailing-zero and exact-rescale allocations. */
    CHECK(set(q, "123" "0000000000" "0000000000" "0000000000" "0000000000"
                 "0000000000" "0000000000" "0000000000" "0000000000" "e-80"));
    heaps[0].calls = 0;
    status = 0;
    {
        int64_t value = 42;
        CHECK(lmmc_decimal_get_i64_q(&value, q, &status) && value == 123 && status == 0);
        calls = heaps[0].calls;
        CHECK(calls > 0);
        for (ordinal = 1; ordinal <= calls; ++ordinal) {
            live = heaps[0].live;
            heaps[0].calls = 0;
            heaps[0].fail_at = ordinal;
            value = 42;
            status = 0;
            ok = lmmc_decimal_get_i64_q(&value, q, &status);
            heaps[0].fail_at = 0;
            CHECK(!ok && value == 42 && status == LMMC_DECIMAL_MALLOC_ERROR && heaps[0].live == live);
        }
    }
    lmmc_decimal_delete(r);
    lmmc_decimal_delete(q);
    lmmc_decimal_delete(e);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    CHECK(heaps[0].live == 0 && heaps[1].live == 0);
    return 1;
}



int main(void) {
    return identity() && finite() && specials() && gcd_cases() && exact_integers() &&
           powers() && conversions() && extremes() &&
           allocation_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
