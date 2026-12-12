#include <lmmc/decimal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

#define RI (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT)
#define TINY (RI | LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW)

static int equals(const lmmc_decimal_t *value, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
    CHECK(text && !status);
    if (strcmp(text, expected)) fprintf(stderr, "expected %s, got %s\n", expected, text);
    CHECK(strcmp(text, expected) == 0);
    lmmc_decimal_buffer_free(text, NULL);
    return 1;
}

static int check_text(lmmc_decimal_t *value, const char *input, const char *expected,
                       const lmmc_decimal_context_t *ctx, uint32_t flags) {
    uint32_t status = 0;
    CHECK(lmmc_decimal_set_text_q(value, input, strlen(input), ctx, &status));
    if (status != flags) fprintf(stderr, "%s: expected flags %x, got %x\n", input,
                                 (unsigned)flags, (unsigned)status);
    CHECK(status == flags);
    CHECK(equals(value, expected));
    return 1;
}

static int precision(void) {
    const int sizes[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    char input[204], expected[204];
    size_t i, p;
    CHECK(value);
    for (i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, sizes[i]));
        p = (size_t)sizes[i];
        input[0] = expected[0] = '1';
        input[1] = expected[1] = '.';
        memset(input + 2, '0', p - 2);
        memset(expected + 2, '0', p - 2);
        input[p] = expected[p] = '2';
        input[p + 1] = '5';
        input[p + 2] = '\0';
        expected[p + 1] = '\0';
        CHECK(check_text(value, input, expected, &ctx, RI));
        input[p] = '3';
        expected[p] = '4';
        CHECK(check_text(value, input, expected, &ctx, RI));
        input[0] = '9';
        memset(input + 2, '9', p - 1);
        input[p + 1] = '5';
        expected[0] = '1';
        expected[1] = '0';
        expected[2] = '.';
        memset(expected + 3, '0', p - 2);
        CHECK(check_text(value, input, expected, &ctx, RI));
        CHECK(lmmc_decimal_digits(value) == p);
        CHECK(lmmc_decimal_exponent(value) == 2 - (int64_t)p);
    }
    lmmc_decimal_delete(value);
    return 1;
}

static int modes(void) {
    static const char *positive[] = {"1.3", "1.2", "1.3", "1.2", "1.3", "1.2", "1.2", "1.2", "1.2"};
    static const char *negative[] = {"-1.3", "-1.2", "-1.2", "-1.3", "-1.3", "-1.2", "-1.2", "-1.2", "-1.2"};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    int mode;
    CHECK(value && lmmc_decimal_context_init(&ctx, 2));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        ctx.round = mode;
        CHECK(check_text(value, "1.25", positive[mode], &ctx, RI));
        CHECK(check_text(value, "-1.25", negative[mode], &ctx, RI));
        CHECK(check_text(value, "1.20", "1.2", &ctx, LMMC_DECIMAL_ROUNDED));
        CHECK(check_text(value, "-0.00", "-0.00", &ctx, 0));
    }
    ctx.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    CHECK(check_text(value, "1.35", "1.4", &ctx, RI));
    CHECK(check_text(value, "-1.35", "-1.4", &ctx, RI));
    CHECK(check_text(value, "1.2499999", "1.2", &ctx, RI));
    CHECK(check_text(value, "1.2500001", "1.3", &ctx, RI));
    ctx.round = LMMC_DECIMAL_ROUND_05UP;
    CHECK(check_text(value, "1.01", "1.1", &ctx, RI));
    CHECK(check_text(value, "1.51", "1.6", &ctx, RI));
    CHECK(check_text(value, "-1.51", "-1.6", &ctx, RI));
    ctx.precision = 30;
    CHECK(check_text(value, "123456789012345678901234567890.1", "123456789012345678901234567891", &ctx, RI));
    CHECK(check_text(value, "123456789012345678901234567892.9", "123456789012345678901234567892", &ctx, RI));
    lmmc_decimal_delete(value);
    return 1;
}

static int exponent_limits(void) {
    static const struct { const char *input, *output; uint32_t flags; } cases[] = {
        {"1e-3", "0.001", LMMC_DECIMAL_SUBNORMAL},
        {"1.00e-3", "0.0010", LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_ROUNDED},
        {"1.01e-3", "0.0010", TINY},
        {"5e-5", "0.0000", TINY | LMMC_DECIMAL_CLAMPED},
        {"-5e-5", "-0.0000", TINY | LMMC_DECIMAL_CLAMPED},
        {"6e-5", "0.0001", TINY},
        {"9.99e-3", "0.0100", TINY},
        {"1.00e-2", "0.0100", 0},
        {"1.000e-2", "0.0100", LMMC_DECIMAL_ROUNDED},
        {"999.0", "999", LMMC_DECIMAL_ROUNDED},
        {"9.995e2", "Infinity", RI | LMMC_DECIMAL_OVERFLOW},
        {"0E-99", "0.0000", LMMC_DECIMAL_CLAMPED},
        {"-0E+99", "-0E+2", LMMC_DECIMAL_CLAMPED},
        {"1e999999999999999999999999999999999999999999999999", "Infinity", RI | LMMC_DECIMAL_OVERFLOW},
        {"1e-999999999999999999999999999999999999999999999999", "0.0000", TINY | LMMC_DECIMAL_CLAMPED}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    size_t i;
    int mode, sign;
    CHECK(value && lmmc_decimal_context_init(&ctx, 3));
    ctx.emax = 2;
    ctx.emin = -2;
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        CHECK(check_text(value, cases[i].input, cases[i].output, &ctx, cases[i].flags));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        ctx.round = mode;
        for (sign = 0; sign <= 1; ++sign) {
            int finite = mode == LMMC_DECIMAL_ROUND_DOWN || mode == LMMC_DECIMAL_ROUND_05UP ||
                (mode == LMMC_DECIMAL_ROUND_CEILING && sign) ||
                (mode == LMMC_DECIMAL_ROUND_FLOOR && !sign);
            const char *expected = finite ? (sign ? "-999" : "999") : (sign ? "-Infinity" : "Infinity");
            CHECK(check_text(value, sign ? "-1E+3" : "1E+3", expected, &ctx, RI | LMMC_DECIMAL_OVERFLOW));
        }
    }
    ctx.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    ctx.clamp = LMMC_DECIMAL_CLAMP_IEEE_754;
    CHECK(check_text(value, "1E+1", "10", &ctx, LMMC_DECIMAL_CLAMPED));
    CHECK(check_text(value, "1E+2", "100", &ctx, LMMC_DECIMAL_CLAMPED));
    CHECK(check_text(value, "-0E+99", "-0", &ctx, LMMC_DECIMAL_CLAMPED));
    CHECK(check_text(value, "0E-99", "0.0000", &ctx, LMMC_DECIMAL_CLAMPED));
    CHECK(check_text(value, "Infinity", "Infinity", &ctx, 0));
    ctx.precision = 15;
    ctx.emax = ctx.emin = 0;
    ctx.clamp = 0;
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(check_text(value, "1.23456789012345", "1.23456789012345", &ctx, 0));
    CHECK(check_text(value, "0.123456789012345", "0.12345678901234", &ctx, TINY));
    CHECK(check_text(value, "0.999999999999995", "1.00000000000000", &ctx, TINY));
    CHECK(check_text(value, "10", "Infinity", &ctx, RI | LMMC_DECIMAL_OVERFLOW));
    ctx.clamp = 1;
    CHECK(check_text(value, "1", "1.00000000000000", &ctx, LMMC_DECIMAL_CLAMPED));
    CHECK(check_text(value, "-0", "-0E-14", &ctx, LMMC_DECIMAL_CLAMPED));
    lmmc_decimal_delete(value);
    return 1;
}

static int nan_and_sticky(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *c = lmmc_decimal_new(NULL, &status);
    CHECK(a && b && c && !status);
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    CHECK(check_text(a, "NaN1234", "NaN", &ctx, LMMC_DECIMAL_CONVERSION_SYNTAX));
    CHECK(check_text(a, "-sNaN000123", "-sNaN123", &ctx, 0));
    CHECK(lmmc_decimal_copy_q(b, a, &status));
    CHECK(!status && equals(b, "-sNaN123"));
    CHECK(lmmc_decimal_set_text_exact_q(a, "NaN11111", 8, &status));
    CHECK(lmmc_decimal_set_text_exact_q(b, "-sNaN22222", 10, &status));
    CHECK(lmmc_decimal_set_text_exact_q(c, "sNaN33333", 9, &status));
    CHECK(lmmc_decimal_fma_q(b, a, b, c, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && equals(b, "-NaN222"));
    CHECK(equals(c, "sNaN33333"));
    status = 0;
    CHECK(lmmc_decimal_add_q(a, a, b, &ctx, &status));
    CHECK(!status && equals(a, "NaN111"));
    CHECK(lmmc_decimal_set_text_exact_q(a, "sNaN12345", 9, &status));
    ctx.clamp = 1;
    CHECK(lmmc_decimal_add_q(a, a, c, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && equals(a, "NaN45"));
    status = 0;
    CHECK(check_text(a, "NaN123", "NaN", &ctx, LMMC_DECIMAL_CONVERSION_SYNTAX));
    CHECK(lmmc_decimal_set_text_exact_q(a, "NaN1000", 7, &status));
    CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status));
    CHECK(!status && equals(a, "NaN") && !lmmc_decimal_digits(a));
    CHECK(lmmc_decimal_set_text_exact_q(a, "-NaN123", 7, &status));
    ctx.precision = 1;
    CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status));
    CHECK(!status && equals(a, "-NaN"));
    ctx.precision = 2;
    ctx.clamp = 0;
    CHECK(lmmc_decimal_set_text_exact_q(b, "1e-100", 6, &status));
    CHECK(lmmc_decimal_set_text_exact_q(a, "1.250", 5, &status));
    CHECK(lmmc_decimal_add_q(a, a, b, &ctx, &status));
    CHECK(status == RI && equals(a, "1.3"));
    status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(a, "1.249", 5, &status));
    CHECK(lmmc_decimal_add_q(a, a, b, &ctx, &status));
    CHECK(status == RI && equals(a, "1.2"));
    status = 0;
    ctx.round = LMMC_DECIMAL_ROUND_UP;
    CHECK(lmmc_decimal_set_text_exact_q(a, "1.200", 5, &status));
    CHECK(lmmc_decimal_add_q(a, a, b, &ctx, &status));
    CHECK(status == RI && equals(a, "1.3"));
    status = 0;
    ctx.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    ctx.precision = 3;
    ctx.emin = -2;
    ctx.emax = 2;
    CHECK(lmmc_decimal_set_text_exact_q(a, "0.000050", 8, &status));
    CHECK(lmmc_decimal_add_q(a, a, b, &ctx, &status));
    CHECK(status == TINY && equals(a, "0.0001"));
    status = LMMC_DECIMAL_INEXACT;
    CHECK(lmmc_decimal_set_text_exact_q(a, "0.001", 5, &status));
    CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_SUBNORMAL));
    CHECK(equals(a, "0.001"));
    status = 0;
    ctx.precision = 0;
    CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(a, "NaN"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(c);
    return 1;
}

typedef struct test_heap {
    size_t fail_after;
    size_t live;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    if (heap->fail_after != SIZE_MAX) {
        if (!heap->fail_after) return NULL;
        --heap->fail_after;
    }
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

static int allocation_failures(void) {
    static const struct {
        const char *input;
        int precision, emax, emin, round, clamp;
    } cases[] = {
        {"99999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999995", 100, 999, -999, LMMC_DECIMAL_ROUND_HALF_EVEN, 0},
        {"1E+1000", 100, 999, -999, LMMC_DECIMAL_ROUND_DOWN, 0},
        {"1E+999", 200, 999, -999, LMMC_DECIMAL_ROUND_HALF_EVEN, 1},
        {"123456789012345678901234567890123456789012345678901234567890E-120", 100, 0, 0, LMMC_DECIMAL_ROUND_HALF_EVEN, 0},
        {"-sNaN123456789012345678901234567890123456789012345678901234567890", 15, 999, -999, LMMC_DECIMAL_ROUND_HALF_EVEN, 0}
    };
    test_heap heap = {SIZE_MAX, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a, *expected;
    uint32_t status = 0, expected_status;
    size_t i, ordinal, baseline;
    int ok;
    char *text;
    a = lmmc_decimal_new(&alloc, &status);
    expected = lmmc_decimal_new(NULL, &status);
    CHECK(a && expected);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, cases[i].precision));
        ctx.emax = cases[i].emax;
        ctx.emin = cases[i].emin;
        ctx.round = cases[i].round;
        ctx.clamp = cases[i].clamp;
        expected_status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(expected, cases[i].input, strlen(cases[i].input), &expected_status));
        CHECK(!expected_status);
        CHECK(lmmc_decimal_plus_q(expected, expected, &ctx, &expected_status));
        text = lmmc_decimal_to_scientific(expected, 1, NULL, &status);
        CHECK(text);
        for (ordinal = 0;; ++ordinal) {
            status = 0;
            CHECK(lmmc_decimal_set_text_exact_q(a, cases[i].input, strlen(cases[i].input), &status));
            CHECK(!status);
            baseline = heap.live;
            heap.fail_after = ordinal;
            ok = lmmc_decimal_plus_q(a, a, &ctx, &status);
            heap.fail_after = SIZE_MAX;
            if (ok) {
                CHECK(status == expected_status && equals(a, text));
                break;
            }
            CHECK(status == (LMMC_DECIMAL_MALLOC_ERROR |
                              (expected_status & LMMC_DECIMAL_INVALID_OPERATION)) &&
                  heap.live == baseline);
            status = 0;
            CHECK(lmmc_decimal_set_text_exact_q(expected, cases[i].input, strlen(cases[i].input), &status));
            {
                char *original = lmmc_decimal_to_scientific(expected, 1, NULL, &status);
                CHECK(original && equals(a, original));
                lmmc_decimal_buffer_free(original, NULL);
            }
        }
        lmmc_decimal_buffer_free(text, NULL);
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(expected);
    CHECK(heap.live == 0);
    return 1;
}

int main(void) {
    if (!precision() || !modes() || !exponent_limits() || !nan_and_sticky() ||
        !allocation_failures()) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
