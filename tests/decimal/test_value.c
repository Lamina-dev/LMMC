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

typedef struct test_heap {
    size_t fail_after;
    size_t live;
    size_t calls;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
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

static int equals(const lmmc_decimal_t *value, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
    CHECK(text && !status);
    if (strcmp(text, expected)) fprintf(stderr, "expected %s, got %s\n", expected, text);
    CHECK(strcmp(text, expected) == 0);
    lmmc_decimal_buffer_free(text, NULL);
    return 1;
}

static int parsing(void) {
    static const struct {
        const char *input;
        const char *output;
        int64_t exponent;
        size_t digits;
        int negative;
        lmmc_decimal_kind_t kind;
    } cases[] = {
        {"1.00", "1.00", -2, 3, 0, LMMC_DECIMAL_FINITE},
        {"-0.00", "-0.00", -2, 1, 1, LMMC_DECIMAL_FINITE},
        {"+000.0100", "0.0100", -4, 3, 0, LMMC_DECIMAL_FINITE},
        {".5", "0.5", -1, 1, 0, LMMC_DECIMAL_FINITE},
        {"0001.", "1", 0, 1, 0, LMMC_DECIMAL_FINITE},
        {"0e+7", "0E+7", 7, 1, 0, LMMC_DECIMAL_FINITE},
        {"-0e-7", "-0E-7", -7, 1, 1, LMMC_DECIMAL_FINITE},
        {"12300e-10", "0.0000012300", -10, 5, 0, LMMC_DECIMAL_FINITE},
        {"12300e-11", "1.2300E-7", -11, 5, 0, LMMC_DECIMAL_FINITE},
        {"12e2", "1.2E+3", 2, 2, 0, LMMC_DECIMAL_FINITE},
        {"-iNf", "-Infinity", 0, 0, 1, LMMC_DECIMAL_INFINITY},
        {"+INFINITY", "Infinity", 0, 0, 0, LMMC_DECIMAL_INFINITY},
        {"-nAn00042", "-NaN42", 0, 2, 1, LMMC_DECIMAL_QUIET_NAN},
        {"SnAn000", "sNaN", 0, 0, 0, LMMC_DECIMAL_SIGNALING_NAN},
        {"-sNaN123", "-sNaN123", 0, 3, 1, LMMC_DECIMAL_SIGNALING_NAN}
    };
    static const char *invalid[] = {
        "", "+", "-", ".", "e2", "1e", "1e+", "1e-", "1.2.3", "1ee2",
        " 1", "1 ", "1_0", "NaN-1", "sNaN.1", "Infinity1", "infinit", "--1", "0x1"
    };
    lmmc_decimal_t *a, *b;
    uint32_t status = 0;
    size_t i;
    char *text;
    const char span[] = {'1', '.', '0', '0', 'x'};
    const char nul[] = {'1', '\0', '2'};
    a = lmmc_decimal_new(NULL, &status);
    b = lmmc_decimal_new(NULL, &status);
    CHECK(a && b && !status);
    CHECK(lmmc_decimal_is_zero(a) && !lmmc_decimal_sign(a));
    CHECK(lmmc_decimal_exponent(a) == 0 && lmmc_decimal_digits(a) == 1);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, cases[i].input, strlen(cases[i].input), &status));
        CHECK(!status && equals(a, cases[i].output));
        CHECK(lmmc_decimal_kind(a) == cases[i].kind);
        CHECK(lmmc_decimal_sign(a) == cases[i].negative);
        CHECK(lmmc_decimal_exponent(a) == cases[i].exponent);
        CHECK(lmmc_decimal_digits(a) == cases[i].digits);
        text = lmmc_decimal_to_scientific(a, 0, NULL, &status);
        CHECK(text);
        CHECK(lmmc_decimal_set_text_exact_q(b, text, strlen(text), &status));
        lmmc_decimal_buffer_free(text, NULL);
        CHECK(!status && equals(b, cases[i].output));
        CHECK(lmmc_decimal_copy_q(a, a, &status) && !status);
        CHECK(lmmc_decimal_copy_q(b, a, &status) && !status);
        CHECK(equals(b, cases[i].output));
    }
    for (i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, invalid[i], strlen(invalid[i]), &status));
        CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX && equals(a, "NaN"));
    }
    status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(a, span, 4, &status));
    CHECK(!status && equals(a, "1.00"));
    CHECK(lmmc_decimal_set_text_exact_q(a, nul, sizeof(nul), &status));
    CHECK(status == LMMC_DECIMAL_CONVERSION_SYNTAX && equals(a, "NaN"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(NULL);
    return 1;
}

static int integer_setters(void) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a;
    uint32_t status = 0;
    CHECK(lmmc_decimal_context_init(&ctx, 100));
    a = lmmc_decimal_new(NULL, &status);
    CHECK(a);
    CHECK(lmmc_decimal_set_i64_q(a, INT64_MIN, &ctx, &status));
    CHECK(!status && equals(a, "-9223372036854775808"));
    CHECK(lmmc_decimal_set_i64_q(a, INT64_MAX, &ctx, &status));
    CHECK(!status && equals(a, "9223372036854775807"));
    CHECK(lmmc_decimal_set_u64_q(a, UINT64_MAX, &ctx, &status));
    CHECK(!status && equals(a, "18446744073709551615"));
    ctx.precision = 15;
    CHECK(lmmc_decimal_set_u64_q(a, UINT64_MAX, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    CHECK(equals(a, "1.84467440737096E+19"));
    status = 0;
    CHECK(lmmc_decimal_set_i64_q(a, 0, &ctx, &status));
    CHECK(!status && equals(a, "0") && !lmmc_decimal_sign(a));
    lmmc_decimal_delete(a);
    return 1;
}



static int scientific(void) {
    static const struct { const char *input, *scientific; } cases[] = {
        {"12e6", "1.2E+7"}, {"1e5", "1E+5"},
        {"12345e-12", "1.2345E-8"},
        {"0e1", "0E+1"}, {"0e2", "0E+2"},
        {"0e3", "0E+3"}, {"-0e-7", "-0E-7"},
        {"0.000001", "0.000001"},
        {"-sNaN123", "-sNaN123"}, {"Infinity", "Infinity"}
    };
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    size_t i;
    char *text;
    CHECK(value && !status);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        CHECK(lmmc_decimal_set_text_exact_q(value, cases[i].input, strlen(cases[i].input), &status));
        text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
        CHECK(text && !strcmp(text, cases[i].scientific));
        lmmc_decimal_buffer_free(text, NULL);
        text = lmmc_decimal_to_scientific(value, 0, NULL, &status);
        CHECK(text && !strchr(text, 'E'));
        lmmc_decimal_buffer_free(text, NULL);
    }
    CHECK(!status);
    lmmc_decimal_delete(value);
    return 1;
}

static int contexts(void) {
    lmmc_decimal_context_t a, b, saved;
    lmmc_decimal_t *value;
    uint32_t status = 0;
    value = lmmc_decimal_new(NULL, &status);
    CHECK(value && lmmc_decimal_context_init(&a, 3));
    b = a;
    b.precision = 15;
    memcpy(&saved, &a, sizeof(a));
    CHECK(lmmc_decimal_set_text_q(value, "1.2345", 6, &a, &status));
    CHECK(status == (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
    CHECK(!memcmp(&a, &saved, sizeof(a)));
    CHECK(equals(value, "1.23"));
    status = 0;
    CHECK(lmmc_decimal_set_text_q(value, "1.2345", 6, &b, &status));
    CHECK(!status && equals(value, "1.2345"));
    CHECK(lmmc_decimal_set_text_q(value, "1.00", 4, &a, &status));
    CHECK(!status && equals(value, "1.00"));
    a.precision = 0;
    CHECK(lmmc_decimal_set_text_q(value, "invalid", 7, &a, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(value, "NaN"));
    lmmc_decimal_delete(value);
    return 1;
}

static int exact_bounds(void) {
    static const struct { const char *text; uint32_t flags; } cases[] = {
        {"1E+999999999999999999", 0},
        {"1E-1999999999999999997", 0},
        {"0E-1999999999999999997", 0},
        {"1E+1000000000000000000", LMMC_DECIMAL_INVALID_OPERATION},
        {"1E-1999999999999999998", LMMC_DECIMAL_INVALID_OPERATION},
        {"10E-1999999999999999998", LMMC_DECIMAL_INVALID_OPERATION},
        {"0E+1000000000000000000", LMMC_DECIMAL_INVALID_OPERATION},
        {"1E+999999999999999999999999999999999999999999999999", LMMC_DECIMAL_INVALID_OPERATION},
        {"1E-999999999999999999999999999999999999999999999999", LMMC_DECIMAL_INVALID_OPERATION},
        {"1E+999999999999999999999999999999999999999999999999x", LMMC_DECIMAL_CONVERSION_SYNTAX}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    size_t i;
    CHECK(a);
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, cases[i].text, strlen(cases[i].text), &status));
        CHECK(status == cases[i].flags);
        if (status) CHECK(equals(a, "NaN"));
        else CHECK(equals(a, cases[i].text));
    }
    lmmc_decimal_delete(a);
    return 1;
}

static int allocation_failures(void) {
    char large[260];
    test_heap heap = {SIZE_MAX, 0, 0}, output_heap = {SIZE_MAX, 0, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_allocator_t output_alloc = {&output_heap, test_allocate, test_deallocate};
    lmmc_decimal_allocator_t saved;
    lmmc_decimal_context_t ctx;
    lmmc_decimal_t *a, *source;
    uint32_t status;
    size_t ordinal, baseline, i, calls;
    int ok;
    char *text;
    for (i = 0; i < sizeof(large) - 1; ++i) large[i] = (char)('1' + i % 9);
    large[100] = '.';
    large[sizeof(large) - 1] = '\0';
    status = 0;
    heap.fail_after = 0;
    CHECK(!lmmc_decimal_new(&alloc, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == 0);
    heap.fail_after = SIZE_MAX;
    status = 0;
    saved = alloc;
    a = lmmc_decimal_new(&alloc, &status);
    CHECK(a);
    /* The owning value must not retain the caller's allocator descriptor. */
    alloc.user = &output_heap;
    source = lmmc_decimal_new(NULL, &status);
    CHECK(source && lmmc_decimal_set_text_exact_q(source, large, strlen(large), &status));
    CHECK(lmmc_decimal_context_init(&ctx, 100));
    for (ordinal = 0;; ++ordinal) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, "-7.00", 5, &status));
        baseline = heap.live;
        heap.fail_after = ordinal;
        ok = lmmc_decimal_set_text_q(a, large, strlen(large), &ctx, &status);
        heap.fail_after = SIZE_MAX;
        if (ok) {
            CHECK(status == (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
            CHECK(lmmc_decimal_digits(a) == 100);
            break;
        }
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == baseline);
        CHECK(equals(a, "-7.00"));
    }
    CHECK(ordinal > 0);
    for (ordinal = 0;; ++ordinal) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, "-7.00", 5, &status));
        baseline = heap.live;
        heap.fail_after = ordinal;
        ok = lmmc_decimal_set_text_exact_q(a, large, strlen(large), &status);
        heap.fail_after = SIZE_MAX;
        if (ok) { CHECK(!status); break; }
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == baseline);
        CHECK(equals(a, "-7.00"));
    }
    for (ordinal = 0;; ++ordinal) {
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(a, "-7.00", 5, &status));
        baseline = heap.live;
        heap.fail_after = ordinal;
        ok = lmmc_decimal_copy_q(a, source, &status);
        heap.fail_after = SIZE_MAX;
        if (ok) { CHECK(!status); break; }
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == baseline);
        CHECK(equals(a, "-7.00"));
    }
    {
        const char *inputs[] = {
            large, "-sNaN123456789012345678901234567890123456789012345678901234567890", "-0E-7"
        };
        for (i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) {
            status = 0;
            CHECK(lmmc_decimal_set_text_exact_q(a, inputs[i], strlen(inputs[i]), &status));
            calls = heap.calls;
            for (ordinal = 0;; ++ordinal) {
                status = LMMC_DECIMAL_CLAMPED;
                output_heap.fail_after = ordinal;
                text = lmmc_decimal_to_scientific(a, 1, &output_alloc, &status);
                output_heap.fail_after = SIZE_MAX;
                CHECK(heap.calls == calls);
                if (text) {
                    CHECK(status == LMMC_DECIMAL_CLAMPED && output_heap.live == 1);
                    lmmc_decimal_buffer_free(text, &output_alloc);
                    break;
                }
                CHECK(status == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_MALLOC_ERROR));
                CHECK(output_heap.live == 0);
            }
            CHECK(equals(a, inputs[i]));
        }
    }
    CHECK(output_heap.live == 0 && saved.user == &heap);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(source);
    CHECK(heap.live == 0 && output_heap.live == 0);
    lmmc_decimal_buffer_free(NULL, &saved);
    return 1;
}

int main(void) {
    if (!parsing() || !scientific() || !integer_setters() || !contexts() || !exact_bounds() ||
        !allocation_failures()) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
