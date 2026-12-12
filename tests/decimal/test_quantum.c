#include <lmmc/decimal_quantum.h>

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
#define INVALID LMMC_DECIMAL_INVALID_OPERATION

enum { QUANTIZE, RESCALE, REDUCE, INTX, INT, FLOOR, CEIL, TRUNC,
       NEXT_MINUS, NEXT_PLUS, NEXT_TOWARD };

static int call(int op, lmmc_decimal_t *out, const lmmc_decimal_t *a,
                 const lmmc_decimal_t *b, int64_t exponent,
                 const lmmc_decimal_context_t *ctx, uint32_t *status) {
    switch (op) {
    case QUANTIZE: return lmmc_decimal_quantize_q(out, a, b, ctx, status);
    case RESCALE: return lmmc_decimal_rescale_q(out, a, exponent, ctx, status);
    case REDUCE: return lmmc_decimal_reduce_q(out, a, ctx, status);
    case INTX: return lmmc_decimal_round_to_intx_q(out, a, ctx, status);
    case INT: return lmmc_decimal_round_to_int_q(out, a, ctx, status);
    case FLOOR: return lmmc_decimal_floor_q(out, a, ctx, status);
    case CEIL: return lmmc_decimal_ceil_q(out, a, ctx, status);
    case TRUNC: return lmmc_decimal_trunc_q(out, a, ctx, status);
    case NEXT_MINUS: return lmmc_decimal_next_minus_q(out, a, ctx, status);
    case NEXT_PLUS: return lmmc_decimal_next_plus_q(out, a, ctx, status);
    default: return lmmc_decimal_next_toward_q(out, a, b, ctx, status);
    }
}


static int set(lmmc_decimal_t *value, const char *text) {
    uint32_t status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status));
    CHECK(!status);
    return 1;
}

static int equals(const lmmc_decimal_t *value, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
    CHECK(text && !status);
    if (strcmp(text, expected)) fprintf(stderr, "expected %s, got %s\n", expected, text);
    CHECK(!strcmp(text, expected));
    lmmc_decimal_buffer_free(text, NULL);
    return 1;
}

static int cases(void) {
    static const struct {
        int op;
        const char *a, *b, *expected;
        int64_t exponent;
        uint32_t flags;
    } rows[] = {
        {QUANTIZE, "1.230", "0.01", "1.23", 0, LMMC_DECIMAL_ROUNDED},
        {QUANTIZE, "1.2", "0.01", "1.20", 0, 0},
        {QUANTIZE, "-0E+9", "0.01", "-0.00", 0, 0},
        {QUANTIZE, "9.995", "0.01", "NaN", 0, INVALID},
        {QUANTIZE, "999.9", "1", "NaN", 0, INVALID},
        {QUANTIZE, "1234", "1", "NaN", 0, INVALID},
        {QUANTIZE, "0.001", "0.0001", "0.0010", 0, LMMC_DECIMAL_SUBNORMAL},
        {QUANTIZE, "0.00101", "0.0001", "0.0010", 0, RI | LMMC_DECIMAL_SUBNORMAL},
        {QUANTIZE, "0.00005", "0.0001", "0.0000", 0, RI},
        {QUANTIZE, "-0.00005", "0.0001", "-0.0000", 0, RI},
        {QUANTIZE, "1", "0.00001", "NaN", 0, INVALID},
        {QUANTIZE, "0", "1e3", "NaN", 0, INVALID},
        {QUANTIZE, "Infinity", "-Infinity", "Infinity", 0, 0},
        {QUANTIZE, "-Infinity", "Infinity", "-Infinity", 0, 0},
        {QUANTIZE, "1", "Infinity", "NaN", 0, INVALID},
        {QUANTIZE, "Infinity", "1", "NaN", 0, INVALID},
        {QUANTIZE, "NaN12345", "-sNaN9876", "-NaN876", 0, INVALID},
        {QUANTIZE, "NaN12345", "1", "NaN345", 0, 0},
        {RESCALE, "123.4567", "1", "123.456700", -6, 0},
        {RESCALE, "1e9", "1", "1.0E+9", 8, 0},
        {RESCALE, "1e-9", "1", "1.0E-9", -10, LMMC_DECIMAL_SUBNORMAL},
        {RESCALE, "0.00001", "1", "0.0000", -4, RI},
        {RESCALE, "-0", "1", "-0E+9", 9, 0},
        {RESCALE, "sNaN12345", "1", "sNaN12345", 0, 0},
        {RESCALE, "-Infinity", "1", "-Infinity", 0, 0},
        {RESCALE, "NaN", "1", "NaN", INT64_MAX, INVALID},
        {RESCALE, "0", "1", "NaN", INT64_MIN, INVALID},
        {REDUCE, "-0.000", "1", "-0", 0, 0},
        {REDUCE, "1.2300", "1", "1.23", 0, LMMC_DECIMAL_ROUNDED},
        {REDUCE, "100.0", "1", "1E+2", 0, LMMC_DECIMAL_ROUNDED},
        {REDUCE, "0.00100", "1", "0.001", 0, LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_ROUNDED},
        {REDUCE, "-Infinity", "1", "-Infinity", 0, 0},
        {REDUCE, "-sNaN1234", "1", "-NaN234", 0, INVALID},
        {INTX, "12345.5", "1", "12346", 0, RI},
        {INTX, "12345.000", "1", "12345", 0, LMMC_DECIMAL_ROUNDED},
        {INTX, "-0.000", "1", "-0", 0, 0},
        {INTX, "-0E+8", "1", "-0E+8", 0, 0},
        {INTX, "1E+8", "1", "1E+8", 0, 0},
        {INTX, "Infinity", "1", "Infinity", 0, 0},
        {INTX, "sNaN12345", "1", "NaN345", 0, INVALID},
        {INT, "12345.5", "1", "12346", 0, 0},
        {INT, "-0.5", "1", "-0", 0, 0},
        {INT, "-Infinity", "1", "-Infinity", 0, 0},
        {FLOOR, "-12.01", "1", "-13", 0, 0},
        {FLOOR, "12.99", "1", "12", 0, 0},
        {CEIL, "-12.99", "1", "-12", 0, 0},
        {CEIL, "12.01", "1", "13", 0, 0},
        {TRUNC, "-12.99", "1", "-12", 0, 0},
        {TRUNC, "12.99", "1", "12", 0, 0},
        {FLOOR, "Infinity", "1", "NaN", 0, INVALID},
        {FLOOR, "NaN1234", "1", "NaN", 0, INVALID},
        {CEIL, "-sNaN1234", "1", "NaN", 0, INVALID},
        {TRUNC, "-Infinity", "1", "NaN", 0, INVALID},
        {NEXT_PLUS, "0", "1", "0.0001", 0, 0},
        {NEXT_MINUS, "-0", "1", "-0.0001", 0, 0},
        {NEXT_PLUS, "-0.0001", "1", "-0.0000", 0, 0},
        {NEXT_MINUS, "0.0001", "1", "0.0000", 0, 0},
        {NEXT_PLUS, "999", "1", "Infinity", 0, 0},
        {NEXT_MINUS, "-999", "1", "-Infinity", 0, 0},
        {NEXT_MINUS, "Infinity", "1", "999", 0, 0},
        {NEXT_PLUS, "-Infinity", "1", "-999", 0, 0},
        {NEXT_PLUS, "Infinity", "1", "Infinity", 0, 0},
        {NEXT_MINUS, "-Infinity", "1", "-Infinity", 0, 0},
        {NEXT_MINUS, "1.00", "1", "0.999", 0, 0},
        {NEXT_PLUS, "1.00", "1", "1.01", 0, 0},
        {NEXT_PLUS, "1.001", "1", "1.01", 0, 0},
        {NEXT_MINUS, "1.001", "1", "1.00", 0, 0},
        {NEXT_TOWARD, "0", "1", "0.0001", 0, TINY},
        {NEXT_TOWARD, "0.0001", "-1", "0.0000", 0, TINY | LMMC_DECIMAL_CLAMPED},
        {NEXT_TOWARD, "999", "Infinity", "Infinity", 0, RI | LMMC_DECIMAL_OVERFLOW},
        {NEXT_TOWARD, "Infinity", "0", "999", 0, 0},
        {NEXT_TOWARD, "-0.00", "0E+9", "0.00", 0, 0},
        {NEXT_TOWARD, "0.00", "-0E+9", "-0.00", 0, 0},
        {NEXT_TOWARD, "1.0000", "1", "1.0000", 0, 0},
        {NEXT_TOWARD, "NaN1234", "sNaN9876", "NaN876", 0, INVALID}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status), *dst;
    size_t i;
    int alias;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 3));
    ctx.emin = -2;
    ctx.emax = 2;
    for (i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        for (alias = 0; alias < 3; ++alias) {
            CHECK(set(a, rows[i].a) && set(b, rows[i].b) && set(out, "77"));
            dst = alias == 1 ? a : alias == 2 ? b : out;
            status = LMMC_DECIMAL_DIVISION_BY_ZERO;
            CHECK(call(rows[i].op, dst, a, b, rows[i].exponent, &ctx, &status));
            if (status != (rows[i].flags | LMMC_DECIMAL_DIVISION_BY_ZERO))
                fprintf(stderr, "row %zu: expected flags %x, got %x\n", i,
                        (unsigned)(rows[i].flags | LMMC_DECIMAL_DIVISION_BY_ZERO), (unsigned)status);
            CHECK(status == (rows[i].flags | LMMC_DECIMAL_DIVISION_BY_ZERO));
            CHECK(equals(dst, rows[i].expected));
        }
    }
    CHECK(set(a, "9.995"));
    status = 0;
    CHECK(lmmc_decimal_plus_q(out, a, &ctx, &status));
    CHECK(equals(out, "10.0") && status == RI);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

static int modes(void) {
    static const char *pos[] = {"1.3", "1.2", "1.3", "1.2", "1.3", "1.2", "1.2", "1.2", "1.2"};
    static const char *neg[] = {"-1.3", "-1.2", "-1.2", "-1.3", "-1.3", "-1.2", "-1.2", "-1.2", "-1.2"};
    static const char *ints[] = {"3", "2", "3", "2", "3", "2", "2", "2", "2"};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    int mode, op;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 3));
    CHECK(set(b, "0.1"));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        ctx.round = mode;
        for (op = QUANTIZE; op <= RESCALE; ++op) {
            CHECK(set(a, "1.25"));
            status = 0;
            CHECK(call(op, out, a, b, -1, &ctx, &status));
            CHECK(status == RI && equals(out, pos[mode]));
            CHECK(set(a, "-1.25"));
            status = 0;
            CHECK(call(op, out, a, b, -1, &ctx, &status));
            CHECK(status == RI && equals(out, neg[mode]));
        }
        CHECK(set(a, "2.5"));
        status = 0;
        CHECK(lmmc_decimal_round_to_intx_q(out, a, &ctx, &status));
        CHECK(status == RI && equals(out, ints[mode]));
        status = 0;
        CHECK(lmmc_decimal_round_to_int_q(out, a, &ctx, &status));
        CHECK(!status && equals(out, ints[mode]));
    }
    ctx.round = LMMC_DECIMAL_ROUND_05UP;
    CHECK(set(a, "1.01"));
    status = 0;
    CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
    CHECK(status == RI && equals(out, "1.1"));
    CHECK(set(a, "1.51"));
    status = 0;
    CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
    CHECK(status == RI && equals(out, "1.6"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

static int bounds(void) {
    const int sizes[] = {15, 100, 200};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    char input[205], expected[205], target[40];
    size_t i, p;
    int op;
    CHECK(a && b && out);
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
        snprintf(target, sizeof(target), "1e-%d", sizes[i] - 1);
        CHECK(set(a, input) && set(b, target));
        status = 0;
        CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
        CHECK(status == RI && equals(out, expected));
        input[0] = '9';
        memset(input + 2, '9', p - 1);
        CHECK(set(a, input));
        status = 0;
        CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
        CHECK(status == INVALID && equals(out, "NaN"));
        CHECK(set(a, "1"));
        expected[p] = '1';
        status = 0;
        CHECK(lmmc_decimal_next_plus_q(out, a, &ctx, &status));
        CHECK(!status && equals(out, expected));
        CHECK(set(a, "10000000000.00000000000000000000000000000000000000000"));
        status = 0;
        CHECK(lmmc_decimal_reduce_q(out, a, &ctx, &status));
        CHECK(equals(out, "1E+10"));
        CHECK(status == (sizes[i] == 15 ? LMMC_DECIMAL_ROUNDED : 0));
    }
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    ctx.emax = 0;
    ctx.emin = 0;
    CHECK(set(a, "0"));
    status = 0;
    CHECK(lmmc_decimal_next_plus_q(out, a, &ctx, &status));
    CHECK(!status && equals(out, "0.01"));
    CHECK(set(a, "9.99"));
    status = 0;
    CHECK(lmmc_decimal_next_plus_q(out, a, &ctx, &status));
    CHECK(!status && equals(out, "Infinity"));
    ctx.emax = 4;
    ctx.emin = -1;
    ctx.clamp = 1;
    CHECK(set(a, "0") && set(b, "1e4"));
    status = 0;
    CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_CLAMPED && equals(out, "0E+2"));
    CHECK(set(a, "10000"));
    status = 0;
    CHECK(lmmc_decimal_reduce_q(out, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_ROUNDED && equals(out, "1.00E+4"));
    ctx.clamp = 0;
    CHECK(set(a, "1e999999999999999999") && set(b, "1e-1999999999999999997"));
    status = 0;
    CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
    CHECK(status == INVALID);
    CHECK(set(a, "1e-1999999999999999997") && set(b, "1"));
    status = 0;
    CHECK(lmmc_decimal_quantize_q(out, a, b, &ctx, &status));
    CHECK(status == RI && equals(out, "0"));
    status = 0;
    CHECK(lmmc_decimal_rescale_q(out, a, LMMC_DECIMAL_MAX_EMAX + 1, &ctx, &status));
    CHECK(status == RI && lmmc_decimal_is_zero(out));
    CHECK(lmmc_decimal_exponent(out) == LMMC_DECIMAL_MAX_EMAX + 1);
    CHECK(set(a, "0"));
    status = 0;
    CHECK(lmmc_decimal_rescale_q(out, a, LMMC_DECIMAL_MIN_ETINY, &ctx, &status));
    CHECK(!status && lmmc_decimal_exponent(out) == LMMC_DECIMAL_MIN_ETINY);
    status = 0;
    CHECK(lmmc_decimal_rescale_q(out, a, LMMC_DECIMAL_MIN_ETINY - 1, &ctx, &status));
    CHECK(status == INVALID);
    CHECK(set(a, "1e999999999999999999"));
    status = 0;
    CHECK(lmmc_decimal_rescale_q(out, a, LMMC_DECIMAL_MIN_ETINY, &ctx, &status));
    CHECK(status == INVALID);
    lmmc_decimal_context_max(&ctx);
    CHECK(set(a, "0"));
    status = 0;
    CHECK(lmmc_decimal_next_plus_q(out, a, &ctx, &status));
    CHECK(!status && lmmc_decimal_exponent(out) == LMMC_DECIMAL_MIN_ETINY);
    CHECK(lmmc_decimal_digits(out) == 1 && !lmmc_decimal_is_zero(out));
    ctx.precision = 0;
    for (op = QUANTIZE; op <= NEXT_TOWARD; ++op) {
        status = 0;
        CHECK(call(op, out, a, b, 0, &ctx, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(out, "NaN"));
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

static int same_quantum(void) {
    static const struct { const char *a, *b; int same; } rows[] = {
        {"1.00", "-0.00", 1}, {"1.0", "1", 0}, {"NaN123", "-sNaN9999", 1},
        {"sNaN", "sNaN", 1}, {"Infinity", "-Infinity", 1}, {"NaN", "Infinity", 0},
        {"0", "NaN", 0}, {"Infinity", "0", 0}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    size_t i;
    CHECK(a && b);
    for (i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        CHECK(set(a, rows[i].a) && set(b, rows[i].b));
        CHECK(lmmc_decimal_same_quantum(a, b) == rows[i].same);
        CHECK(lmmc_decimal_same_quantum(b, a) == rows[i].same);
        CHECK(lmmc_decimal_same_quantum(a, a));
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    return 1;
}



struct fault { size_t calls, fail, live; };

static void *allocate(void *user, size_t bytes) {
    struct fault *f = user;
    void *block;
    if (++f->calls == f->fail) return NULL;
    block = malloc(bytes);
    if (block) ++f->live;
    return block;
}

static void deallocate(void *user, void *block) {
    struct fault *f = user;
    if (block) {
        --f->live;
        free(block);
    }
}

static int failures(void) {
    struct fault f = {0, 0, 0};
    lmmc_decimal_allocator_t allocator = {&f, allocate, deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&allocator, &status), *dst;
    char number[460], nan[250], exact[201];
    const char *input, *quantum;
    char *before, *expected;
    size_t n, count, live;
    uint32_t expected_flags;
    int op, alias, scenario;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 200));
    memset(number, '7', 220);
    number[220] = '.';
    memset(number + 221, '0', 220);
    number[441] = '5';
    number[442] = '\0';
    memcpy(nan, "-sNaN", 5);
    memset(nan + 5, '7', 220);
    nan[225] = '\0';
    memset(exact, '7', 180);
    memset(exact + 180, '0', 20);
    exact[200] = '\0';
    for (op = QUANTIZE; op <= NEXT_TOWARD; ++op) {
        for (scenario = 0; scenario < 3; ++scenario) {
            input = scenario == 1 ? nan : scenario == 2 ? exact : number;
            quantum = op == QUANTIZE ? "1e20" : "2";
            for (alias = 0; alias < 3; ++alias) {
                f.fail = 0;
                CHECK(set(a, input) && set(b, quantum) && set(out, "12345.00"));
                dst = alias == 1 ? a : alias == 2 ? b : out;
                f.calls = 0;
                status = 0;
                CHECK(call(op, dst, a, b, -260, &ctx, &status));
                count = f.calls;
                expected_flags = status;
                status = 0;
                expected = lmmc_decimal_to_scientific(dst, 1, NULL, &status);
                CHECK(expected && !status);
                for (n = 1; n <= count + 1; ++n) {
                    f.fail = 0;
                    CHECK(set(a, input) && set(b, quantum) && set(out, "12345.00"));
                    status = 0;
                    before = lmmc_decimal_to_scientific(dst, 1, NULL, &status);
                    CHECK(before && !status);
                    live = f.live;
                    f.calls = 0;
                    f.fail = n;
                    status = LMMC_DECIMAL_DIVISION_BY_ZERO;
                    if (n <= count) {
                        CHECK(!call(op, dst, a, b, -260, &ctx, &status));
                        CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | LMMC_DECIMAL_MALLOC_ERROR |
                                         (expected_flags & LMMC_DECIMAL_INVALID_OPERATION)));
                        CHECK(equals(dst, before) && f.live == live);
                    } else {
                        CHECK(call(op, dst, a, b, -260, &ctx, &status));
                        CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | expected_flags));
                        CHECK(equals(dst, expected));
                    }
                    lmmc_decimal_buffer_free(before, NULL);
                }
                lmmc_decimal_buffer_free(expected, NULL);
            }
        }
    }
    f.fail = 0;
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    CHECK(!f.live);
    return 1;
}

int main(void) {
    return cases() && modes() && bounds() && same_quantum() && failures()
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
