#include <lmmc/decimal_compare.h>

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
typedef int (*order_q)(int *, const lmmc_decimal_t *, const lmmc_decimal_t *, uint32_t *);
typedef int (*predicate_q)(int *, const lmmc_decimal_t *, uint32_t *);

typedef struct test_heap {
    size_t calls;
    size_t fail_at;
    size_t live;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    if (++heap->calls == heap->fail_at) return NULL;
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
    CHECK(!status);
    return 1;
}

static int equals(const lmmc_decimal_t *a, const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    int order = 2;
    CHECK(b && set(b, text));
    CHECK(lmmc_decimal_compare_total_q(&order, a, b, &status));
    lmmc_decimal_delete(b);
    CHECK(!status && !order);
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

static int total_orders(void) {
    static const char *const ordered[] = {
        "-NaN100", "-NaN2", "-NaN", "-sNaN100", "-sNaN2", "-sNaN",
        "-Infinity", "-2", "-1", "-1.0", "-1.00", "-0E+2", "-0", "-0.00",
        "0.00", "0", "0E+2", "1.00", "1.0", "1", "2", "Infinity",
        "sNaN", "sNaN2", "sNaN100", "NaN", "NaN2", "NaN100"
    };
    static const char *const magnitudes[] = {
        "-0.00", "0", "-0E+2", "-1.00", "1.0", "-1", "2", "-Infinity",
        "sNaN", "-sNaN2", "sNaN100", "-NaN", "NaN2", "-NaN100"
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    size_t i, j, n;
    int order, mode;
    CHECK(a && b);
    for (mode = 0; mode < 2; ++mode) {
        const char *const *values = mode ? magnitudes : ordered;
        n = mode ? sizeof(magnitudes) / sizeof(*magnitudes) : sizeof(ordered) / sizeof(*ordered);
        for (i = 0; i < n; ++i) {
            CHECK(set(a, values[i]));
            for (j = 0; j < n; ++j) {
                CHECK(set(b, values[j]));
                status = LMMC_DECIMAL_CLAMPED;
                CHECK((mode ? lmmc_decimal_compare_total_mag_q : lmmc_decimal_compare_total_q)
                      (&order, a, b, &status));
                CHECK(order == (i > j) - (i < j) && status == LMMC_DECIMAL_CLAMPED);
            }
        }
    }
    CHECK(set(a, "-NaN123") && set(b, "NaN123"));
    CHECK(lmmc_decimal_compare_total_mag_q(&order, a, b, &status) && !order);
    CHECK(set(a, "-0.00") && set(b, "0.00"));
    CHECK(lmmc_decimal_compare_total_mag_q(&order, a, b, &status) && !order);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int comparisons(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    int order;
    CHECK(a && b && lmmc_decimal_context_init(&ctx, 3));
    CHECK(binary_case(lmmc_decimal_compare_q, "-0E+99", "0.00", "0", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "1.00000000000001", "1.00", "1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "-1.00000000000001", "-1.00", "-1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "1.0", "1.00", "0", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "Infinity", "1E+999999999999999999", "1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "-Infinity", "Infinity", "-1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "1E-1999999999999999997", "1E+999999999999999999", "-1", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "-NaN12345", "2", "-NaN345", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_signal_q, "-NaN12345", "2", "-NaN345", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_q, "NaN3", "-sNaN4567", "-NaN567", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_signal_q, "sNaN12", "sNaN34", "NaN12", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    CHECK(set(a, "NaN12345") && set(b, "1"));
    CHECK(lmmc_decimal_order_q(&order, a, b, &status));
    CHECK(order == 2 && status == LMMC_DECIMAL_INVALID_OPERATION);
    CHECK(set(a, "-sNaN7"));
    status = 0;
    CHECK(lmmc_decimal_order_q(&order, a, b, &status));
    CHECK(order == 2 && status == LMMC_DECIMAL_INVALID_OPERATION);
    ctx.precision = 0;
    CHECK(binary_case(lmmc_decimal_compare_q, "1", "2", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    CHECK(binary_case(lmmc_decimal_compare_signal_q, "sNaN", "2", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int extrema(void) {
    static const binary_q ops[] = {lmmc_decimal_min_q, lmmc_decimal_max_q,
                                   lmmc_decimal_min_mag_q, lmmc_decimal_max_mag_q};
    static const int64_t precisions[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    size_t op, p;
    int round;
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    for (op = 0; op < sizeof(ops) / sizeof(*ops); ++op) {
        CHECK(binary_case(ops[op], "NaN9", "1.23456", "1.23", RI, &ctx));
        CHECK(binary_case(ops[op], "1.23456", "NaN9", "1.23", RI, &ctx));
        CHECK(binary_case(ops[op], "NaN9", "sNaN1234", "NaN234", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
        CHECK(binary_case(ops[op], "NaN9", "NaN7", "NaN9", 0, &ctx));
        CHECK(binary_case(ops[op], "-0.00", "0E+2", op % 2 ? "0E+2" : "-0.00", 0, &ctx));
        CHECK(binary_case(ops[op], "1.00", "1.0", op % 2 ? "1.0" : "1.00", 0, &ctx));
        CHECK(binary_case(ops[op], "-1.00", "-1.0", op % 2 ? "-1.00" : "-1.0", 0, &ctx));
        CHECK(binary_case(ops[op], "-2.00", "2.0", op % 2 ? "2.0" : "-2.00", 0, &ctx));
        CHECK(binary_case(ops[op], "NaN", "-Infinity", "-Infinity", 0, &ctx));
    }
    CHECK(binary_case(lmmc_decimal_min_mag_q, "-3", "2", "2", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_max_mag_q, "-3", "2", "-3", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_max_q, "-3", "2", "2", 0, &ctx));
    CHECK(binary_case(lmmc_decimal_min_q, "-3", "2", "-3", 0, &ctx));
    for (round = LMMC_DECIMAL_ROUND_UP; round <= LMMC_DECIMAL_ROUND_TRUNC; ++round) {
        const char *expected = round == LMMC_DECIMAL_ROUND_UP || round == LMMC_DECIMAL_ROUND_CEILING
                             ? "1.24" : "1.23";
        ctx.round = round;
        for (op = 0; op < sizeof(ops) / sizeof(*ops); ++op)
            CHECK(binary_case(ops[op], "1.234", "NaN", expected, RI, &ctx));
    }
    for (p = 0; p < sizeof(precisions) / sizeof(*precisions); ++p) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[p]));
        CHECK(binary_case(lmmc_decimal_min_q, "1.00000000000001", "1.00", "1.00", 0, &ctx));
        CHECK(binary_case(lmmc_decimal_max_q, "1.00000000000001", "1.00", "1.00000000000001", 0, &ctx));
    }
    ctx.precision = 0;
    for (op = 0; op < sizeof(ops) / sizeof(*ops); ++op)
        CHECK(binary_case(ops[op], "NaN", "1", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    return 1;
}


static int copies(void) {
    static const binary_q ops[] = {lmmc_decimal_compare_q, lmmc_decimal_compare_signal_q,
        lmmc_decimal_min_q, lmmc_decimal_max_q, lmmc_decimal_min_mag_q, lmmc_decimal_max_mag_q};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    size_t i;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    CHECK(a && b && lmmc_decimal_context_init(&ctx, 1));
    CHECK(set(a, "-sNaN123456789") && set(b, "0"));
    CHECK(lmmc_decimal_copy_abs_q(b, a, &status) && equals(b, "sNaN123456789"));
    CHECK(lmmc_decimal_copy_negate_q(a, a, &status) && equals(a, "sNaN123456789"));
    CHECK(set(b, "-0.00"));
    CHECK(lmmc_decimal_copy_sign_q(b, a, b, &status) && equals(b, "-sNaN123456789"));
    CHECK(lmmc_decimal_copy_q(a, b, &status) && equals(a, "-sNaN123456789"));
    CHECK(lmmc_decimal_copy_abs_q(a, a, &status) && equals(a, "sNaN123456789"));
    CHECK(lmmc_decimal_copy_negate_q(a, a, &status) && equals(a, "-sNaN123456789"));
    CHECK(set(b, "0"));
    CHECK(lmmc_decimal_copy_sign_q(a, a, b, &status) && equals(a, "sNaN123456789"));
    CHECK(!status && LMMC_DECIMAL_RADIX == 10);
    for (i = 0; i < sizeof(ops) / sizeof(*ops); ++i) {
        CHECK(set(a, "sNaN123") && set(b, "1"));
        status = 0;
        CHECK(ops[i](a, a, b, &ctx, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && equals(a, "NaN3"));
    }
    CHECK(set(a, "NaN123"));
    status = 0;
    CHECK(lmmc_decimal_compare_q(a, a, b, &ctx, &status));
    CHECK(!status);
    CHECK(lmmc_decimal_compare_signal_q(a, a, b, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION);
    CHECK(set(a, "-0E+99"));
    CHECK(lmmc_decimal_copy_abs_q(a, a, &status) && equals(a, "0E+99"));
    CHECK(lmmc_decimal_copy_negate_q(a, a, &status) && equals(a, "-0E+99"));
    CHECK(set(a, "-Infinity"));
    CHECK(lmmc_decimal_copy_abs_q(a, a, &status) && equals(a, "Infinity"));
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int queries(void) {
    static const struct {
        const char *text;
        const char *name;
        int integer, odd, even;
        size_t zeros;
    } cases[] = {
        {"NaN42", "NaN", 0, 0, 0, 0}, {"-sNaN42", "sNaN", 0, 0, 0, 0},
        {"Infinity", "+Infinity", 0, 0, 0, 0}, {"-Infinity", "-Infinity", 0, 0, 0, 0},
        {"0E-999999999999999999", "+Zero", 1, 0, 1, 0},
        {"-0.00", "-Zero", 1, 0, 1, 0},
        {"1.00000000000001", "+Normal", 0, 0, 0, 0},
        {"1.00", "+Normal", 1, 1, 0, 2},
        {"-2.00", "-Normal", 1, 0, 1, 2},
        {"1E+999999999999999999", "+Normal", 1, 0, 1, 0},
        {"1E-1999999999999999997", "+Subnormal", 0, 0, 0, 0},
        {"-1E-10", "-Subnormal", 0, 0, 0, 0},
        {"100.00E-11", "+Normal", 0, 0, 0, 4},
        {"0.2", "+Normal", 0, 0, 0, 0},
        {"123456789012345678901234567890123456789"
         "0000000000" "0000000000" "0000000000" "0000000000",
         "+Normal", 1, 0, 1, 40},
        {"123456789012345678901234567890123456789.0000000000000000000000000000000000000000",
         "+Normal", 1, 1, 0, 40}
    };
    test_heap heap = {0, 0, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&alloc, &status);
    const char *name;
    size_t i, zeros;
    int result, normal, sub;
    CHECK(a && lmmc_decimal_context_init(&ctx, 15));
    ctx.emin = -9;
    for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(set(a, cases[i].text));
        heap.calls = 0;
        CHECK(lmmc_decimal_class_q(&name, a, &ctx, &status));
        CHECK(!strcmp(name, cases[i].name));
        CHECK(lmmc_decimal_is_normal_q(&normal, a, &ctx, &status));
        CHECK(lmmc_decimal_is_subnormal_q(&sub, a, &ctx, &status));
        CHECK(normal == (strstr(name, "Normal") != NULL));
        CHECK(sub == (strstr(name, "Subnormal") != NULL));
        CHECK(heap.calls == 0);
        CHECK(lmmc_decimal_is_integer_q(&result, a, &status) && result == cases[i].integer);
        CHECK(lmmc_decimal_is_odd_q(&result, a, &status) && result == cases[i].odd);
        CHECK(lmmc_decimal_is_even_q(&result, a, &status) && result == cases[i].even);
        CHECK(lmmc_decimal_trailing_zeros_q(&zeros, a, &status) && zeros == cases[i].zeros);
        CHECK(!status);
    }
    CHECK(set(a, "1E+999999999999999999"));
    heap.calls = 0;
    CHECK(lmmc_decimal_is_integer_q(&result, a, &status) && result);
    CHECK(lmmc_decimal_is_odd_q(&result, a, &status) && !result);
    CHECK(lmmc_decimal_is_even_q(&result, a, &status) && result);
    CHECK(!heap.calls);
    ctx.precision = 0;
    CHECK(lmmc_decimal_class_q(&name, a, &ctx, &status) && !strcmp(name, "NaN"));
    CHECK(lmmc_decimal_is_normal_q(&result, a, &ctx, &status) && !result);
    CHECK(lmmc_decimal_is_subnormal_q(&result, a, &ctx, &status) && !result);
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && !heap.calls);
    lmmc_decimal_delete(a);
    CHECK(!heap.live);
    return 1;
}

static int allocation_failures(void) {
    static const binary_q binary[] = {lmmc_decimal_compare_q, lmmc_decimal_compare_signal_q,
        lmmc_decimal_min_q, lmmc_decimal_max_q, lmmc_decimal_min_mag_q, lmmc_decimal_max_mag_q};
    static const order_q orders[] = {lmmc_decimal_order_q, lmmc_decimal_compare_total_q,
                                     lmmc_decimal_compare_total_mag_q};
    static const predicate_q predicates[] = {lmmc_decimal_is_integer_q,
                                            lmmc_decimal_is_odd_q, lmmc_decimal_is_even_q};
    const char *left = "123456789012345678901234567890123456789012345678901234567890.0000000000000000000000000000000000000000";
    const char *right = "123456789012345678901234567890123456789012345678901234567890";
    const char *nan = "-sNaN123456789012345678901234567890123456789012345678901234567890";
    test_heap heap = {0, 0, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&alloc, &status);
    size_t op, ordinal, allocations = 0, live, count;
    int alias, ret, result;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 100));
    for (op = 0; op < 16; ++op) {
        const char *input = op < 10 ? left : nan;
        ctx.precision = op < 10 ? 100 : 15;
        for (alias = 0; alias < 3; ++alias) {
            lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : out;
            for (ordinal = 0; ordinal <= allocations + 1; ++ordinal) {
                heap.fail_at = 0;
                CHECK(set(a, input) && set(b, right) && set(out, "-7.00"));
                live = heap.live;
                heap.calls = 0;
                heap.fail_at = ordinal;
                status = LMMC_DECIMAL_CLAMPED;
                if (op >= 10) ret = binary[op - 10](dst, a, b, &ctx, &status);
                else if (op < 6) ret = binary[op](dst, a, b, &ctx, &status);
                else if (op == 6) ret = lmmc_decimal_copy_q(dst, a, &status);
                else if (op == 7) ret = lmmc_decimal_copy_abs_q(dst, a, &status);
                else if (op == 8) ret = lmmc_decimal_copy_negate_q(dst, a, &status);
                else ret = lmmc_decimal_copy_sign_q(dst, a, b, &status);
                heap.fail_at = 0;
                if (!ordinal) {
                    CHECK(ret);
                    allocations = heap.calls;
                } else if (ordinal <= allocations) {
                    CHECK(!ret && (status & LMMC_DECIMAL_MALLOC_ERROR));
                    CHECK(status & LMMC_DECIMAL_CLAMPED);
                    CHECK(heap.live == live);
                    CHECK(equals(dst, alias == 1 ? input : alias == 2 ? right : "-7.00"));
                } else CHECK(ret && !(status & LMMC_DECIMAL_MALLOC_ERROR));
            }
        }
    }
    CHECK(set(a, left) && set(b, right));
    for (op = 0; op < 7; ++op) {
        for (ordinal = 0; ordinal <= allocations + 1; ++ordinal) {
            live = heap.live;
            heap.calls = 0;
            heap.fail_at = ordinal;
            status = LMMC_DECIMAL_CLAMPED;
            result = 73;
            count = 73;
            if (op < 3) ret = orders[op](&result, a, b, &status);
            else if (op < 6) ret = predicates[op - 3](&result, a, &status);
            else ret = lmmc_decimal_trailing_zeros_q(&count, a, &status);
            heap.fail_at = 0;
            CHECK(heap.live == live);
            if (!ordinal) {
                CHECK(ret);
                allocations = heap.calls;
                CHECK(allocations > 0);
            } else if (ordinal <= allocations) {
                CHECK(!ret && (status & LMMC_DECIMAL_MALLOC_ERROR));
                CHECK(status & LMMC_DECIMAL_CLAMPED);
                CHECK(result == 73 && count == 73);
            } else CHECK(ret && !(status & LMMC_DECIMAL_MALLOC_ERROR));
        }
    }
    CHECK(set(a, left) && set(out, "-7.00"));
    heap.calls = 0;
    heap.fail_at = 1;
    status = LMMC_DECIMAL_INVALID_OPERATION;
    CHECK(!lmmc_decimal_copy_abs_q(out, a, &status));
    heap.fail_at = 0;
    CHECK(status == (LMMC_DECIMAL_INVALID_OPERATION | LMMC_DECIMAL_MALLOC_ERROR));
    CHECK(equals(out, "-7.00"));
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    CHECK(!heap.live);
    return 1;
}

static int high_precision(void) {
    static const int64_t precisions[] = {15, 100, 200};
    char value[213], rounded[202];
    lmmc_decimal_context_t ctx;
    size_t i, p;
    value[0] = '1';
    value[1] = '.';
    memset(value + 2, '0', 209);
    value[211] = '1';
    value[212] = '\0';
    rounded[0] = '1';
    rounded[1] = '.';
    for (i = 0; i < sizeof(precisions) / sizeof(*precisions); ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[i]));
        p = (size_t)precisions[i];
        memset(rounded + 2, '0', p - 1);
        rounded[p + 1] = '\0';
        CHECK(binary_case(lmmc_decimal_compare_q, value, "1.00", "1", 0, &ctx));
        CHECK(binary_case(lmmc_decimal_min_q, value, "1.00", "1.00", 0, &ctx));
        CHECK(binary_case(lmmc_decimal_max_q, value, "1.00", rounded, RI, &ctx));
    }
    return 1;
}

int main(void) {
    return total_orders() && comparisons() && extrema() && high_precision() &&
           copies() && queries() && allocation_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
