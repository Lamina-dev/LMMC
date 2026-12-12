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

typedef int (*binary_q)(lmmc_decimal_t *, const lmmc_decimal_t *,
                        const lmmc_decimal_t *, const lmmc_decimal_context_t *, uint32_t *);
typedef int (*unary_q)(lmmc_decimal_t *, const lmmc_decimal_t *,
                       const lmmc_decimal_context_t *, uint32_t *);

typedef struct test_heap {
    size_t calls;
    size_t fail_at;
    size_t live;
    size_t bound;
    size_t largest;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
    if (bytes > heap->largest) heap->largest = bytes;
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

static int equals(const lmmc_decimal_t *a, const char *expected) {
    uint32_t status = 0;
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    char *actual, *wanted;
    int match;
    CHECK(b && set(b, expected));
    actual = lmmc_decimal_to_scientific(a, 1, NULL, &status);
    wanted = lmmc_decimal_to_scientific(b, 1, NULL, &status);
    CHECK(actual && wanted && status == 0);
    match = strcmp(actual, wanted) == 0;
    if (!match) fprintf(stderr, "expected %s, got %s\n", wanted, actual);
    lmmc_decimal_buffer_free(wanted, NULL);
    lmmc_decimal_buffer_free(actual, NULL);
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
    CHECK(a && b && out && status == 0);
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

static int fma_case(const char *left, const char *right, const char *third,
                     const char *expected, uint32_t flags,
                     const lmmc_decimal_context_t *ctx) {
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *c = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    int alias;
    CHECK(a && b && c && out && status == 0);
    for (alias = 0; alias < 4; ++alias) {
        lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : alias == 3 ? c : out;
        CHECK(set(a, left) && set(b, right) && set(c, third));
        status = 0;
        CHECK(lmmc_decimal_fma_q(dst, a, b, c, ctx, &status));
        CHECK(status == flags && equals(dst, expected));
    }
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(c);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int finite(void) {
    lmmc_decimal_context_t ctx;
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(binary_case(lmmc_decimal_add_q, "1.25", "2.750", "4.000", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_subtract_q, "100000000000000000000000000000001",
                      "100000000000000000000000000000000", "1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_add_q, "1e60",
                      "-99999999999999999999" "99999999999999999999" "99999999999999999999",
                      "1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_multiply_q, "1.23456789012345", "1.00000000000001",
                      "1.23456789012346", RI, &ctx));
    CHECK(fma_case("100000000000001", "99999999999999", "-10000000000000000000000000000",
                   "-1", 0, &ctx));
    CHECK(fma_case("1.00000000000001", "0.99999999999999", "-1", "-1e-28", 0, &ctx));
    CHECK(fma_case("1.00000000000001e300", "0.99999999999999e-300", "-1", "-1e-28", 0, &ctx));
    CHECK(fma_case("1.000000000000005", "1", "0.0000000000000001",
                   "1.00000000000001", RI, &ctx));
    CHECK(binary_case(lmmc_decimal_multiply_q, "1.000000000000005", "1",
                      "1.00000000000000", RI, &ctx));
    CHECK(binary_case(lmmc_decimal_add_q, "1.00000000000000", "0.0000000000000001",
                      "1.00000000000000", RI, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1.00", "2", "0.50", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1", "2.00", "0.5", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "100", "2", "50", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1", "8", "0.125", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "2", "3", "0.666666666666667", RI, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "-0.00", "2e3", "-0.00000", 0, &ctx));
    CHECK(lmmc_decimal_context_set_precision(&ctx, 2));
    CHECK(binary_case(lmmc_decimal_divide_q, "1000", "2", "5.0e2", LMMC_DECIMAL_ROUNDED, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1", "8", "0.12", RI, &ctx));
    CHECK(lmmc_decimal_context_set_precision(&ctx, 3));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 9));
    CHECK(lmmc_decimal_context_set_emin(&ctx, -9));
    CHECK(binary_case(lmmc_decimal_multiply_q, "9.99e9", "10", "Infinity",
                      RI | LMMC_DECIMAL_OVERFLOW, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1e-11", "2", "0e-11",
                      RI | LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1e-10", "2", "5e-11", LMMC_DECIMAL_SUBNORMAL, &ctx));
    CHECK(fma_case("1e9", "10", "-9999999999", "1", 0, &ctx));
    CHECK(fma_case("1e-9", "1e-9", "1", "1.00", RI, &ctx));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_DOWN));
    CHECK(binary_case(lmmc_decimal_multiply_q, "9.99e9", "10", "9.99e9",
                      RI | LMMC_DECIMAL_OVERFLOW, &ctx));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_TRUNC));
    CHECK(binary_case(lmmc_decimal_multiply_q, "9.99e9", "10", "Infinity",
                      RI | LMMC_DECIMAL_OVERFLOW, &ctx));
    CHECK(lmmc_decimal_context_set_precision(&ctx, LMMC_DECIMAL_MAX_PRECISION));
    CHECK(binary_case(lmmc_decimal_divide_q, "1", "8", "0.125", 0, &ctx));
    return 1;
}

static int rounding(void) {
    static const char *positive[] = {"1.3", "1.2", "1.3", "1.2", "1.3", "1.2", "1.2", "1.2", "1.2"};
    static const char *negative[] = {"-1.3", "-1.2", "-1.2", "-1.3", "-1.3", "-1.2", "-1.2", "-1.2", "-1.2"};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    int mode;
    CHECK(a && lmmc_decimal_context_init(&ctx, 2));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        CHECK(lmmc_decimal_context_set_round(&ctx, mode));
        CHECK(binary_case(lmmc_decimal_divide_q, "5", "4", positive[mode], RI, &ctx));
        CHECK(binary_case(lmmc_decimal_divide_q, "-5", "4", negative[mode], RI, &ctx));
        CHECK(set(a, "-1.25"));
        status = 0;
        CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status) && status == RI);
        CHECK(equals(a, negative[mode]));
        CHECK(set(a, "-1.25"));
        status = 0;
        CHECK(lmmc_decimal_minus_q(a, a, &ctx, &status) && status == RI);
        CHECK(equals(a, positive[mode]));
        CHECK(set(a, "-1.25"));
        status = 0;
        CHECK(lmmc_decimal_abs_q(a, a, &ctx, &status) && status == RI);
        CHECK(equals(a, positive[mode]));
        CHECK(binary_case(lmmc_decimal_add_q, "1", "-1",
                          mode == LMMC_DECIMAL_ROUND_FLOOR ? "-0" : "0", 0, &ctx));
        CHECK(binary_case(lmmc_decimal_add_q, "-0.00", "-0.0", "-0.00", 0, &ctx));
    }
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_05UP));
    CHECK(binary_case(lmmc_decimal_add_q, "1.0", "0.001", "1.1", RI, &ctx));
    lmmc_decimal_delete(a);
    return 1;
}

static int specials(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    CHECK(a && lmmc_decimal_context_init(&ctx, 15));
    CHECK(binary_case(lmmc_decimal_add_q, "NaN12", "-sNaN34", "-NaN34", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_subtract_q, "1", "-NaN12", "-NaN12", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_add_q, "Infinity", "-Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_subtract_q, "Infinity", "Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_multiply_q, "-0", "Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_multiply_q, "-Infinity", "-2", "Infinity", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "0", "-0", "NaN", LMMC_DECIMAL_DIVISION_UNDEFINED, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "1", "-0", "-Infinity", LMMC_DECIMAL_DIVISION_BY_ZERO, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "Infinity", "0", "Infinity", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "Infinity", "Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_divide_q, "-1", "Infinity", "-0e-1000000000000000013", LMMC_DECIMAL_CLAMPED, &ctx));
    /* 4.0.1 mpd_qfma: _mpd_qmul precedes mpd_qadd, and its invalid
     * operation stops the add. https://sources.debian.org/data/main/m/
     * mpdecimal/4.0.1-6/libmpdec/mpdecimal.c */
    CHECK(fma_case("0", "Infinity", "sNaN77", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("Infinity", "0", "NaN77", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("sNaN11", "NaN22", "sNaN33", "NaN11", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("NaN11", "sNaN22", "sNaN33", "NaN22", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("NaN11", "2", "sNaN33", "NaN33", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("2", "NaN22", "sNaN33", "NaN33", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(fma_case("NaN11", "NaN22", "NaN33", "NaN11", 0, &ctx));
    CHECK(fma_case("-Infinity", "2", "Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(set(a, "-NaN12"));
    status = 0;
    CHECK(lmmc_decimal_abs_q(a, a, &ctx, &status) && !status && equals(a, "-NaN12"));
    CHECK(set(a, "-0.00"));
    status = 0;
    CHECK(lmmc_decimal_plus_q(a, a, &ctx, &status) && !status && equals(a, "0.00"));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_FLOOR));
    CHECK(set(a, "0.00"));
    CHECK(lmmc_decimal_minus_q(a, a, &ctx, &status) && !status && equals(a, "-0.00"));
    ctx.precision = 0;
    CHECK(binary_case(lmmc_decimal_add_q, "sNaN1", "2", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    CHECK(fma_case("sNaN1", "2", "3", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    lmmc_decimal_delete(a);
    return 1;
}

static int extreme(void) {
    test_heap heap = {0, 0, 0, 4096, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&alloc, &status);
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "1e500000000000000000") && set(b, "1e-500000000000000000"));
    status = 0;
    CHECK(lmmc_decimal_add_q(out, a, b, &ctx, &status) && status == RI);
    CHECK(equals(out, "1.00000000000000e500000000000000000"));
    status = 0;
    CHECK(lmmc_decimal_add_q(out, b, a, &ctx, &status) && status == RI);
    CHECK(equals(out, "1.00000000000000e500000000000000000"));
    status = 0;
    CHECK(lmmc_decimal_subtract_q(out, a, b, &ctx, &status) && status == RI);
    CHECK(equals(out, "1.00000000000000e500000000000000000"));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_DOWN));
    status = 0;
    CHECK(lmmc_decimal_subtract_q(out, a, b, &ctx, &status) && status == RI);
    CHECK(equals(out, "9.99999999999999e499999999999999999"));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_UP));
    status = 0;
    CHECK(lmmc_decimal_add_q(out, a, b, &ctx, &status) && status == RI);
    CHECK(equals(out, "1.00000000000001e500000000000000000"));
    CHECK(set(b, "0e-500000000000000000"));
    status = 0;
    CHECK(lmmc_decimal_add_q(out, a, b, &ctx, &status) && status == LMMC_DECIMAL_ROUNDED);
    CHECK(equals(out, "1.00000000000000e500000000000000000"));
    CHECK(heap.largest <= heap.bound);
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    CHECK(heap.live == 0);
    return 1;
}



static int status_accumulation(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 3));
    CHECK(set(a, "1") && set(b, "3"));
    status = LMMC_DECIMAL_OVERFLOW;
    CHECK(lmmc_decimal_divide_q(out, a, b, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_OVERFLOW | RI));
    CHECK(equals(out, "0.333"));
    ctx.precision = 0;
    status = 0;
    CHECK(lmmc_decimal_plus_q(out, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(out, "NaN"));
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int allocation_failures(void) {
    static const binary_q binary[] = {lmmc_decimal_add_q, lmmc_decimal_subtract_q,
                                      lmmc_decimal_multiply_q, lmmc_decimal_divide_q};
    static const unary_q unary[] = {lmmc_decimal_plus_q, lmmc_decimal_minus_q, lmmc_decimal_abs_q};
    const char *left = "123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890";
    const char *right = "987654321098765432109876543210987654321098765432109876543210987654321098765432109876543211";
    test_heap heap = {0, 0, 0, SIZE_MAX, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *c = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&alloc, &status);
    size_t op, ordinal, allocations = 0, live;
    int alias, ret;
    CHECK(a && b && c && out && lmmc_decimal_context_init(&ctx, 75));
    for (op = 0; op < 8; ++op) {
        for (alias = 0; alias < (op == 7 ? 4 : op < 4 ? 3 : 2); ++alias) {
            lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : alias == 3 ? c : out;
            for (ordinal = 0; ordinal <= allocations + 1; ++ordinal) {
                heap.fail_at = 0;
                CHECK(set(a, left) && set(b, right) && set(c, "-1e170") && set(out, "-7.00"));
                live = heap.live;
                heap.calls = 0;
                heap.fail_at = ordinal;
                status = LMMC_DECIMAL_CLAMPED;
                if (op < 4) ret = binary[op](dst, a, b, &ctx, &status);
                else if (op < 7) ret = unary[op - 4](dst, a, &ctx, &status);
                else ret = lmmc_decimal_fma_q(dst, a, b, c, &ctx, &status);
                heap.fail_at = 0;
                if (!ordinal) {
                    CHECK(ret);
                    allocations = heap.calls;
                } else if (ordinal <= allocations) {
                    CHECK(!ret && (status & LMMC_DECIMAL_MALLOC_ERROR));
                    CHECK(status & LMMC_DECIMAL_CLAMPED);
                    CHECK(heap.live == live);
                    CHECK(equals(dst, alias == 1 ? left : alias == 2 ? right : alias == 3 ? "-1e170" : "-7.00"));
                } else {
                    CHECK(ret && !(status & LMMC_DECIMAL_MALLOC_ERROR));
                }
            }
        }
    }
    CHECK(set(a, left) && set(out, "-7.00"));
    status = LMMC_DECIMAL_INVALID_OPERATION;
    heap.calls = 0;
    heap.fail_at = 1;
    CHECK(!lmmc_decimal_plus_q(out, a, &ctx, &status));
    heap.fail_at = 0;
    CHECK(status == (LMMC_DECIMAL_INVALID_OPERATION | LMMC_DECIMAL_MALLOC_ERROR));
    CHECK(equals(out, "-7.00"));
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(c);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    CHECK(heap.live == 0);
    return 1;
}

static int identical_operands(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    CHECK(a && lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "2.0"));
    CHECK(lmmc_decimal_add_q(a, a, a, &ctx, &status) && !status && equals(a, "4.0"));
    CHECK(set(a, "2.0"));
    CHECK(lmmc_decimal_subtract_q(a, a, a, &ctx, &status) && !status && equals(a, "0.0"));
    CHECK(set(a, "2.0"));
    CHECK(lmmc_decimal_multiply_q(a, a, a, &ctx, &status) && !status && equals(a, "4.00"));
    CHECK(set(a, "2.0"));
    CHECK(lmmc_decimal_divide_q(a, a, a, &ctx, &status) && !status && equals(a, "1"));
    CHECK(set(a, "2.0"));
    CHECK(lmmc_decimal_fma_q(a, a, a, a, &ctx, &status) && !status && equals(a, "6.00"));
    lmmc_decimal_delete(a);
    return 1;
}

int main(void) {
    if (!finite() || !rounding() || !specials() || !extreme() ||
        !status_accumulation() || !allocation_failures() || !identical_operands()) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
