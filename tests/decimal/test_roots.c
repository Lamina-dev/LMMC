#include <lmmc/decimal_roots.h>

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

typedef int (*root_q)(lmmc_decimal_t *, const lmmc_decimal_t *,
                      const lmmc_decimal_context_t *, uint32_t *);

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

static int root_case(root_q op, const char *input, const char *expected,
                      uint32_t flags, const lmmc_decimal_context_t *ctx) {
    uint32_t status = 0;
    lmmc_decimal_context_t saved = *ctx;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    CHECK(a && out && set(a, input));
    CHECK(op(out, a, ctx, &status));
    if (status != flags) fprintf(stderr, "%s: flags %x, expected %x\n", input, status, flags);
    CHECK(status == flags && equals(out, expected) && equals(a, input));
    CHECK(memcmp(ctx, &saved, sizeof saved) == 0);
    status = LMMC_DECIMAL_CONVERSION_SYNTAX;
    CHECK(op(a, a, ctx, &status));
    CHECK(status == (flags | LMMC_DECIMAL_CONVERSION_SYNTAX) && equals(a, expected));
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(a);
    return 1;
}

static int identities(void) {
    const int precisions[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *c = lmmc_decimal_new(NULL, &status);
    size_t i;
    CHECK(a && b && c);
    for (i = 0; i < sizeof precisions / sizeof precisions[0]; ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[i]));
        status = 0;
        CHECK(set(a, "1.5625") && lmmc_decimal_sqrt_q(b, a, &ctx, &status));
        CHECK(lmmc_decimal_multiply_q(c, b, b, &ctx, &status));
        CHECK(status == 0 && equals(c, "1.5625"));
        CHECK(set(a, "64") && lmmc_decimal_invroot_q(b, a, &ctx, &status));
        CHECK(status == RI);
        status = 0;
        CHECK(lmmc_decimal_multiply_q(c, b, b, &ctx, &status));
        CHECK(lmmc_decimal_multiply_q(c, c, a, &ctx, &status));
        CHECK(status == 0 && equals(c, "1.000000"));
    }
    lmmc_decimal_delete(c);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(a);
    return 1;
}

static int finite(void) {
    static const int precisions[] = {15, 100, 200};
    /* Independently generated with Python decimal at 220 working digits. */
    static const char *sqrts[] = {
        "1.41421356237310",
        "1.414213562373095048801688724209698078569671875376948073176679737990732478462107038850387534327641573",
        "1.4142135623730950488016887242096980785696718753769480731766797379907324784621070388503875343276415727350138462309122970249248360558507372126441214970999358314132226659275055927557999505011527820605715"
    };
    static const char *inverses[] = {
        "0.707106781186548",
        "0.7071067811865475244008443621048490392848359376884740365883398689953662392310535194251937671638207864",
        "0.70710678118654752440084436210484903928483593768847403658833986899536623923105351942519376716382078636750692311545614851246241802792536860632206074854996791570661133296375279637789997525057639103028574"
    };
    lmmc_decimal_context_t ctx;
    size_t i;
    for (i = 0; i < sizeof precisions / sizeof precisions[0]; ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, precisions[i]));
        CHECK(root_case(lmmc_decimal_sqrt_q, "2", sqrts[i], RI, &ctx));
        CHECK(root_case(lmmc_decimal_invroot_q, "2", inverses[i], RI, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "15241578750190521", "123456789", 0, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "4.000000", "2.000", 0, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "40e9", "2.0e5", 0, &ctx));
        CHECK(root_case(lmmc_decimal_invroot_q, "1", "1", RI, &ctx));
        CHECK(root_case(lmmc_decimal_invroot_q, "4", "0.5", RI, &ctx));
        CHECK(root_case(lmmc_decimal_invroot_q, "0.04", "5", RI, &ctx));
        CHECK(root_case(lmmc_decimal_invroot_q, "1e2", "0.1", RI, &ctx));
    }
    lmmc_decimal_context_max(&ctx);
    CHECK(root_case(lmmc_decimal_sqrt_q, "4", "2", 0, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "4", "0.5", RI, &ctx));
    return 1;
}

static int midpoints(void) {
    lmmc_decimal_context_t ctx;
    int mode;
    CHECK(lmmc_decimal_context_init(&ctx, 2));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        CHECK(lmmc_decimal_context_set_round(&ctx, mode));
        CHECK(root_case(lmmc_decimal_sqrt_q, "1.5625", "1.2", RI, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "1.562499999999999999999999999999999999999999999999", "1.2", RI, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "1.562500000000000000000000000000000000000000000001", "1.3", RI, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "1.8225", "1.4", RI, &ctx));
        CHECK(root_case(lmmc_decimal_sqrt_q, "4.000000000000000000000000000000000000000000000000", "2.0", LMMC_DECIMAL_ROUNDED, &ctx));
    }
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_HALF_EVEN));
    CHECK(root_case(lmmc_decimal_invroot_q, "64", "0.12", RI, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "63.999999999999999999999999999999999999999999999999", "0.13", RI, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "64.000000000000000000000000000000000000000000000001", "0.12", RI, &ctx));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_UP));
    CHECK(root_case(lmmc_decimal_invroot_q, "64", "0.13", RI, &ctx));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_DOWN));
    CHECK(root_case(lmmc_decimal_invroot_q, "2", "0.70", RI, &ctx));
    return 1;
}

static int specials(void) {
    lmmc_decimal_context_t ctx;
    root_q ops[] = {lmmc_decimal_sqrt_q, lmmc_decimal_invroot_q};
    size_t i;
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    for (i = 0; i < sizeof ops / sizeof ops[0]; ++i) {
        CHECK(root_case(ops[i], "-NaN12345", "-NaN345", 0, &ctx));
        CHECK(root_case(ops[i], "-sNaN12345", "-NaN345", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
        CHECK(root_case(ops[i], "-Infinity", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
        CHECK(root_case(ops[i], "-1", "NaN", LMMC_DECIMAL_INVALID_OPERATION, &ctx));
    }
    CHECK(root_case(lmmc_decimal_sqrt_q, "Infinity", "Infinity", 0, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "-0e-3", "-0.00", 0, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "0e3", "0e1", 0, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "-0e-3", "-Infinity", LMMC_DECIMAL_DIVISION_BY_ZERO, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "0", "Infinity", LMMC_DECIMAL_DIVISION_BY_ZERO, &ctx));
    ctx.emin = -2;
    CHECK(root_case(lmmc_decimal_invroot_q, "Infinity", "0e-4", LMMC_DECIMAL_CLAMPED, &ctx));
    ctx.precision = 0;
    CHECK(root_case(lmmc_decimal_sqrt_q, "4", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "4", "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx));
    return 1;
}

static int extremes(void) {
    lmmc_decimal_context_t ctx;
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e999999999999999998", "1e499999999999999999", 0, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e999999999999999998", "1e-499999999999999999", RI, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e-1999999999999999996", "1e-999999999999999998", 0, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e-1999999999999999996", "1e999999999999999998", RI, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e-1999999999999999997", "3.16227766016838e-999999999999999999", RI, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e-1999999999999999997", "3.16227766016838e999999999999999998", RI, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e999999999999999999", "3.16227766016838e499999999999999999", RI, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e999999999999999999", "3.16227766016838e-500000000000000000", RI, &ctx));
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    ctx.emax = 2;
    ctx.emin = -2;
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e999999999999999998", "Infinity", RI | LMMC_DECIMAL_OVERFLOW, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e-1999999999999999996", "Infinity", RI | LMMC_DECIMAL_OVERFLOW, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e-1999999999999999996", "0e-4", TINY | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e999999999999999998", "0e-4", TINY | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e-6", "0.001", LMMC_DECIMAL_SUBNORMAL, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "2e-6", "0.0014", TINY, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e-9", "0.0000", TINY | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "9.999e-5", "0.0100", TINY, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e6", "0.001", RI | LMMC_DECIMAL_SUBNORMAL, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "4e8", "0.0000", TINY | LMMC_DECIMAL_CLAMPED, &ctx));
    ctx.clamp = 1;
    CHECK(root_case(lmmc_decimal_sqrt_q, "1e4", "100", LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(root_case(lmmc_decimal_invroot_q, "1e-4", "100", RI | LMMC_DECIMAL_CLAMPED, &ctx));
    CHECK(root_case(lmmc_decimal_sqrt_q, "-0e20", "-0", LMMC_DECIMAL_CLAMPED, &ctx));
    return 1;
}

typedef struct test_heap {
    size_t calls;
    size_t fail_at;
    size_t live;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
    if (heap->calls == heap->fail_at) return NULL;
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
    const char *inputs[] = {"2", "1.562500000000000000000000000000000000000000000001",
                            "sNaN1234567890123456789012345678901234567890123456789012345678901234567890"};
    root_q ops[] = {lmmc_decimal_sqrt_q, lmmc_decimal_invroot_q};
    test_heap heap = {0, 0, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&alloc, &status);
    size_t op, input, count, ordinal, live;
    int alias, ok;
    CHECK(a && out && lmmc_decimal_context_init(&ctx, 200));
    for (op = 0; op < sizeof ops / sizeof ops[0]; ++op) {
        for (input = 0; input < sizeof inputs / sizeof inputs[0]; ++input) {
            for (alias = 0; alias <= 1; ++alias) {
                CHECK(set(a, inputs[input]) && set(out, alias ? inputs[input] : "42"));
                heap.calls = 0;
                status = 0;
                CHECK(ops[op](out, alias ? out : a, &ctx, &status));
                count = heap.calls;
                CHECK(count > 0);
                for (ordinal = 1; ordinal <= count; ++ordinal) {
                    CHECK(set(out, alias ? inputs[input] : "42"));
                    heap.calls = 0;
                    heap.fail_at = ordinal;
                    live = heap.live;
                    status = LMMC_DECIMAL_CLAMPED;
                    ok = ops[op](out, alias ? out : a, &ctx, &status);
                    heap.fail_at = 0;
                    CHECK(!ok && status == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_MALLOC_ERROR |
                        (lmmc_decimal_kind(a) == LMMC_DECIMAL_SIGNALING_NAN ?
                         LMMC_DECIMAL_INVALID_OPERATION : 0)));
                    CHECK(heap.live == live && equals(out, alias ? inputs[input] : "42"));
                }
            }
        }
    }
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(a);
    CHECK(heap.live == 0);
    return 1;
}



int main(void) {
    return identities() && finite() && midpoints() && specials() && extremes() &&
           allocation_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
