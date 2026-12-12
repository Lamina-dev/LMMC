#include <lmmc/decimal_digits.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 0; } } while (0)


static int set(lmmc_decimal_t *a, const char *text) {
    uint32_t status = 0;
    return lmmc_decimal_set_text_exact_q(a, text, strlen(text), &status) && !status;
}

static int has_text(const lmmc_decimal_t *a, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(a, 1, NULL, &status);
    int equal = text && !status && strcmp(text, expected) == 0;
    lmmc_decimal_buffer_free(text, NULL);
    return equal;
}



static int shift_cases(void) {
    static const struct {
        const char *a, *shifted;
        int64_t count;
    } cases[] = {
        {"12345", "23450", 1},
        {"12345", "1234", -1},
        {"1234567", "34567", 0},
        {"1234567", "345", -2},
        {"12", "1200", 2},
        {"12", "0", -2},
        {"-12.345", "-23.450", 1},
        {"-12.345", "-1.234", -1},
        {"-0.000", "-0.000", 5},
        {"-12345", "-0", 5},
        {"12345", "0", -5},
        {"12345", "12345", 0},
        {"-Infinity", "-Infinity", 2},
        {"NaN123456", "NaN23456", 1},
        {"1E+999999999999999999", "1.0E+1000000000000000000", 1}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_context_t ctx;
    CHECK(a && out && !status && lmmc_decimal_context_init(&ctx, 5));
    for (int round = LMMC_DECIMAL_ROUND_UP; round <= LMMC_DECIMAL_ROUND_TRUNC; ++round) {
        ctx.round = round;
        for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
            CHECK(set(a, cases[i].a));
            status = 0;
            CHECK(lmmc_decimal_shift_n_q(out, a, cases[i].count, &ctx, &status));
            CHECK(!status && has_text(out, cases[i].shifted));
            CHECK(lmmc_decimal_shift_n_q(a, a, cases[i].count, &ctx, &status));
            CHECK(!status && has_text(a, cases[i].shifted));
        }
    }
    CHECK(set(a, "Infinity"));
    CHECK(lmmc_decimal_shift_n_q(out, a, INT64_MIN, &ctx, &status));
    CHECK(!status && has_text(out, "Infinity"));
    CHECK(set(a, "12345"));
    CHECK(lmmc_decimal_shift_n_q(out, a, INT64_MIN, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN"));
    for (int p = 15; p <= 200; p = p == 15 ? 100 : p + 100) {
        char text[201];
        CHECK(lmmc_decimal_context_init(&ctx, p));
        for (int i = 0; i < p; ++i) text[i] = (char)('1' + i % 9);
        text[p] = '\0';
        CHECK(set(a, text));
        for (int sign = -1; sign <= 1; sign += 2) {
            status = 0;
            CHECK(lmmc_decimal_shift_n_q(out, a, sign * p, &ctx, &status));
            CHECK(!status && has_text(out, "0"));
            CHECK(lmmc_decimal_shift_n_q(out, a, sign * (p + 1), &ctx, &status));
            CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN"));
        }
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(out);
    return 1;
}

static int scale_cases(void) {
    static const struct {
        const char *a, *count, *expected;
        uint32_t flags;
    } cases[] = {
        {"1.23456", "2", "123.5", LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED},
        {"-0.00", "1", "-0.0", 0},
        {"-Infinity", "26", "-Infinity", 0},
        {"Infinity", "27", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "26", "Infinity", LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED},
        {"1", "-26", "0E-12", LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_CLAMPED},
        {"1", "-27", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "1.0", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "1E+1", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "1E+999999999999999999", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "1E-999999999999999999", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"1", "0E-999999999999999999", "NaN", LMMC_DECIMAL_INVALID_OPERATION},
        {"NaN123456", "1000", "NaN3456", 0},
        {"NaN12", "-sNaN345678", "-NaN5678", LMMC_DECIMAL_INVALID_OPERATION},
        {"-0E+999999999999999999", "0", "-0E+9", LMMC_DECIMAL_CLAMPED}
    };
    static const struct { const char *a, *expected; uint32_t flags; } logs[] = {
        {"-123.45", "2", 0}, {"0.00123", "-3", 0},
        {"1E-12", "-12", 0}, {"1", "0", 0},
        {"-Infinity", "Infinity", 0},
        {"0", "-Infinity", LMMC_DECIMAL_DIVISION_BY_ZERO},
        {"-0E-20", "-Infinity", LMMC_DECIMAL_DIVISION_BY_ZERO},
        {"-sNaN12345", "-NaN2345", LMMC_DECIMAL_INVALID_OPERATION}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_context_t ctx;
    CHECK(a && b && out && !status);
    CHECK(lmmc_decimal_context_init(&ctx, 4));
    ctx.emax = 9;
    ctx.emin = -9;
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(set(a, cases[i].a) && set(b, cases[i].count));
        status = 0;
        CHECK(lmmc_decimal_scaleb_q(out, a, b, &ctx, &status));
        CHECK(status == cases[i].flags && has_text(out, cases[i].expected));
        status = 0;
        CHECK(lmmc_decimal_scaleb_q(b, a, b, &ctx, &status));
        CHECK(status == cases[i].flags && has_text(b, cases[i].expected));
    }
    for (size_t i = 0; i < sizeof(logs) / sizeof(*logs); ++i) {
        CHECK(set(a, logs[i].a));
        status = 0;
        CHECK(lmmc_decimal_logb_q(a, a, &ctx, &status));
        CHECK(status == logs[i].flags && has_text(a, logs[i].expected));
    }
    CHECK(set(a, "1") && set(b, "9"));
    ctx.clamp = 1;
    status = 0;
    CHECK(lmmc_decimal_scaleb_q(a, a, b, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_CLAMPED && has_text(a, "1.000E+9"));
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "1E+999999999999999999") && set(b, "3999999999999999996"));
    CHECK(lmmc_decimal_context_init(&ctx, LMMC_DECIMAL_MAX_PRECISION));
    status = 0;
    CHECK(lmmc_decimal_scaleb_q(out, a, b, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    CHECK(has_text(out, "Infinity"));
    CHECK(set(b, "3999999999999999997"));
    status = 0;
    CHECK(lmmc_decimal_scaleb_q(out, a, b, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN"));
    for (int p = 15; p <= 200; p = p == 15 ? 100 : p + 100) {
        CHECK(lmmc_decimal_context_init(&ctx, p));
        CHECK(set(a, "1E+999999999999999999"));
        status = 0;
        CHECK(lmmc_decimal_logb_q(out, a, &ctx, &status));
        CHECK(has_text(out, p == 15 ? "1.00000000000000E+18" : "999999999999999999"));
        CHECK(status == (p == 15 ? LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED : 0));
    }
    for (int round = LMMC_DECIMAL_ROUND_UP; round <= LMMC_DECIMAL_ROUND_TRUNC; ++round) {
        for (int negative = 0; negative <= 1; ++negative) {
            int increment = round == LMMC_DECIMAL_ROUND_UP ||
                (round == LMMC_DECIMAL_ROUND_CEILING && !negative) ||
                (round == LMMC_DECIMAL_ROUND_FLOOR && negative);
            int nearest = round == LMMC_DECIMAL_ROUND_HALF_UP ||
                round == LMMC_DECIMAL_ROUND_HALF_DOWN || round == LMMC_DECIMAL_ROUND_HALF_EVEN;
            const char *expected;
            CHECK(lmmc_decimal_context_init(&ctx, 4));
            ctx.round = round;
            CHECK(set(a, negative ? "-1.23456" : "1.23456") && set(b, "2"));
            status = 0;
            CHECK(lmmc_decimal_scaleb_q(a, a, b, &ctx, &status));
            expected = negative ? (increment || nearest ? "-123.5" : "-123.4") :
                (increment || nearest ? "123.5" : "123.4");
            CHECK(status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED) && has_text(a, expected));
            CHECK(lmmc_decimal_context_init(&ctx, 2));
            ctx.round = round;
            CHECK(set(a, negative ? "1E-123" : "1E+123"));
            status = 0;
            CHECK(lmmc_decimal_logb_q(a, a, &ctx, &status));
            expected = negative ? (increment ? "-1.3E+2" : "-1.2E+2") :
                (increment ? "1.3E+2" : "1.2E+2");
            CHECK(status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED) && has_text(a, expected));
        }
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

static int coefficient_shifts(void) {
    static const struct { const char *a, *expected; uint64_t n; int digit; } cases[] = {
        {"123456", "123", 3, 4}, {"123500", "123", 3, 5},
        {"123501", "123", 3, 6}, {"123001", "123", 3, 1},
        {"123000", "123", 3, 0}, {"123900", "123", 3, 9},
        {"5001", "0", 4, 6}, {"5000", "0", 4, 5},
        {"1000", "0", 4, 1}, {"999", "0", UINT64_MAX, 1},
        {"-0.00", "-0.00", UINT64_MAX, 0}, {"-12.345", "-1.234", 1, 5},
        {"12345", "12345", 0, 0}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    int digit;
    CHECK(a && out && !status);
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(set(a, cases[i].a));
        status = 0;
        digit = -1;
        CHECK(lmmc_decimal_shift_right_q(out, &digit, a, cases[i].n, &status));
        CHECK(!status && digit == cases[i].digit && has_text(out, cases[i].expected));
        digit = -1;
        CHECK(lmmc_decimal_shift_right_q(a, &digit, a, cases[i].n, &status));
        CHECK(!status && digit == cases[i].digit && has_text(a, cases[i].expected));
        CHECK(set(a, cases[i].a));
        digit = -1;
        CHECK(lmmc_decimal_shift_right_inplace_q(a, &digit, cases[i].n, &status));
        CHECK(!status && digit == cases[i].digit && has_text(a, cases[i].expected));
    }
    CHECK(set(a, "-12.300"));
    CHECK(lmmc_decimal_shift_left_q(a, a, 3, &status));
    CHECK(!status && has_text(a, "-12300.000"));
    CHECK(lmmc_decimal_shift_right_q(a, &digit, a, 3, &status));
    CHECK(!status && digit == 0 && has_text(a, "-12.300"));
    CHECK(!lmmc_decimal_shift_left_q(a, a, UINT64_MAX, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && has_text(a, "-12.300"));
    CHECK(set(a, "-0.00"));
    status = 0;
    CHECK(lmmc_decimal_shift_left_q(out, a, UINT64_MAX, &status));
    CHECK(!status && has_text(out, "-0.00"));
    CHECK(set(a, "sNaN123"));
    CHECK(lmmc_decimal_shift_left_q(out, a, 1, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN"));
    status = 0;
    CHECK(lmmc_decimal_shift_right_q(out, &digit, a, 1, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && digit == 0 && has_text(out, "NaN"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(out);
    return 1;
}

typedef struct allocation_state { size_t calls, fail_at, live; } allocation_state;

static void *allocate(void *user, size_t bytes) {
    allocation_state *state = user;
    void *block;
    ++state->calls;
    if (state->calls == state->fail_at) return NULL;
    block = malloc(bytes);
    if (block) ++state->live;
    return block;
}

static void deallocate(void *user, void *block) {
    allocation_state *state = user;
    if (block) {
        if (!state->live) abort();
        --state->live;
        free(block);
    }
}

static int operation(int op, lmmc_decimal_t *out, int *digit,
                     const lmmc_decimal_t *a, const lmmc_decimal_t *b,
                     const lmmc_decimal_context_t *ctx, uint32_t *status) {
    switch (op) {
    case 0: return lmmc_decimal_scaleb_q(out, a, b, ctx, status);
    case 1: return lmmc_decimal_shift_n_q(out, a, -77, ctx, status);
    case 2: return lmmc_decimal_shift_left_q(out, a, 77, status);
    case 3: return lmmc_decimal_shift_right_q(out, digit, a, 77, status);
    default: return lmmc_decimal_logb_q(out, a, ctx, status);
    }
}

static int allocation_recovery(void) {
    allocation_state state = {0, 0, 0};
    lmmc_decimal_allocator_t allocator = {&state, allocate, deallocate};
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_context_t ctx;
    char text[221];
    CHECK(a && b && out && !status);
    memset(text, '1', sizeof(text) - 1);
    text[sizeof(text) - 1] = '\0';
    for (int op = 0; op <= 4; ++op) {
        const char *input = op == 4 ? "1E+2" : text;
        const char *count = "77";
        CHECK(lmmc_decimal_context_init(&ctx, 200));
        if (op == 4) { ctx.emax = 3; ctx.clamp = 1; }
        for (int alias = 0; alias < 3; ++alias) {
            lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : out;
            for (size_t ordinal = 1;; ++ordinal) {
                size_t live;
                int ok, digit = -1;
                state.fail_at = 0;
                CHECK(set(a, input) && set(b, count) && set(out, "-7.00"));
                live = state.live;
                state.calls = 0;
                state.fail_at = ordinal;
                status = LMMC_DECIMAL_DIVISION_BY_ZERO;
                ok = operation(op, dst, &digit, a, b, &ctx, &status);
                if (ok) {
                    CHECK(!(status & LMMC_DECIMAL_MALLOC_ERROR));
                    break;
                }
                CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | LMMC_DECIMAL_MALLOC_ERROR));
                CHECK(state.calls == ordinal && state.live == live);
                CHECK(digit == -1 && has_text(a, input) && has_text(b, count) && has_text(out, "-7.00"));
            }
        }
    }
    /* NaN propagation copies and truncates payloads transactionally too. */
    text[0] = 's'; text[1] = 'N'; text[2] = 'a'; text[3] = 'N';
    for (int op = 0; op <= 1; ++op) {
        CHECK(lmmc_decimal_context_init(&ctx, 100));
        for (size_t ordinal = 1;; ++ordinal) {
            size_t live;
            int ok, digit = -1;
            state.fail_at = 0;
            CHECK(set(a, text) && set(b, "1") && set(out, "-7.00"));
            live = state.live;
            state.calls = 0;
            state.fail_at = ordinal;
            status = 0;
            ok = operation(op, a, &digit, a, b, &ctx, &status);
            if (ok) { CHECK(status == LMMC_DECIMAL_INVALID_OPERATION); break; }
            CHECK(status & LMMC_DECIMAL_MALLOC_ERROR);
            CHECK(state.calls == ordinal && state.live == live && has_text(a, text));
        }
    }
    state.fail_at = 0;
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    CHECK(!state.live);
    return 1;
}


static int inplace_allocation_free(void) {
    static const unsigned counts[] = {1, 18, 19, 20, 37, 38, 39, 100, 220};
    static const char *specials[] = {"Infinity", "-Infinity", "NaN", "-sNaN12345"};
    allocation_state state = {0, 0, 0};
    lmmc_decimal_allocator_t allocator = {&state, allocate, deallocate};
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&allocator, &status);
    char text[240];
    int digit;
    size_t live;
    CHECK(a && !status);
    for (size_t k = 0; k < sizeof(counts) / sizeof(*counts); ++k) {
        unsigned n = counts[k];
        for (unsigned first = 0; first < 10; ++first) {
            for (int sticky = 0; sticky < 2; ++sticky) {
                int expected = (int)first;
                if (sticky && n == 1) continue;
                memcpy(text, "-12345", 6);
                text[6] = (char)('0' + first);
                memset(text + 7, '0', n - 1);
                if (sticky) text[5 + n] = '1';
                memcpy(text + 6 + n, "E-2", 4);
                state.fail_at = 0;
                CHECK(set(a, text));
                live = state.live;
                state.calls = 0;
                state.fail_at = 1;
                status = LMMC_DECIMAL_CLAMPED;
                digit = -1;
                CHECK(lmmc_decimal_shift_right_inplace_q(a, &digit, n, &status));
                CHECK(!state.calls && state.live == live);
                if ((first == 0 || first == 5) && sticky) ++expected;
                CHECK(digit == expected && status == LMMC_DECIMAL_CLAMPED);
                CHECK(has_text(a, "-123.45") && lmmc_decimal_digits(a) == 5);
                CHECK(lmmc_decimal_exponent(a) == -2 && lmmc_decimal_sign(a));
                CHECK(lmmc_decimal_shift_right_q(a, &digit, a, 0, &status));
                CHECK(!digit && !state.calls && state.live == live);
                CHECK(lmmc_decimal_shift_right_inplace_q(a, &digit, UINT64_MAX, &status));
                CHECK(digit == 1 && !state.calls && state.live == live);
                CHECK(has_text(a, "-0.00") && lmmc_decimal_digits(a) == 1);
                CHECK(lmmc_decimal_shift_right_inplace_q(a, &digit, UINT64_MAX, &status));
                CHECK(!digit && !state.calls && state.live == live);
            }
        }
    }
    for (int sticky = 0; sticky < 2; ++sticky) {
        memcpy(text, "-5", 2);
        memset(text + 2, '0', 219);
        if (sticky) text[220] = '1';
        memcpy(text + 221, "E-2", 4);
        state.fail_at = 0;
        CHECK(set(a, text));
        live = state.live;
        state.calls = 0;
        state.fail_at = 1;
        status = 0;
        CHECK(lmmc_decimal_shift_right_inplace_q(a, &digit, 220, &status));
        CHECK(!status && digit == 5 + sticky && !state.calls && state.live == live);
        CHECK(has_text(a, "-0.00") && lmmc_decimal_digits(a) == 1);
    }
    for (size_t i = 0; i < sizeof(specials) / sizeof(*specials); ++i) {
        state.fail_at = 0;
        CHECK(set(a, specials[i]));
        live = state.live;
        state.calls = 0;
        state.fail_at = 1;
        status = LMMC_DECIMAL_CLAMPED;
        digit = 42;
        CHECK(!lmmc_decimal_shift_right_inplace_q(a, &digit, 0, &status));
        CHECK(status == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_INVALID_OPERATION));
        CHECK(digit == 42 && !state.calls && state.live == live && has_text(a, specials[i]));
        CHECK(!lmmc_decimal_shift_right_inplace_q(a, &digit, UINT64_MAX, &status));
        CHECK(digit == 42 && !state.calls && state.live == live && has_text(a, specials[i]));
    }
    state.fail_at = 0;
    lmmc_decimal_delete(a);
    CHECK(!state.live);
    return 1;
}


static int invalid_context(void) {
    uint32_t status = 0;
    int digit;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_context_t ctx;
    CHECK(a && b && out && !status && lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "1") && set(b, "1"));
    ctx.precision = 0;
    for (int op = 0; op <= 4; ++op) {
        if (op == 2 || op == 3) continue; /* Exact coefficient APIs have no context. */
        status = 0;
        CHECK(operation(op, out, &digit, a, b, &ctx, &status));
        CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && has_text(out, "NaN"));
    }
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

int main(void) {
    return shift_cases() && scale_cases() && coefficient_shifts() &&
        allocation_recovery() && invalid_context() && inplace_allocation_free() ? 0 : 1;
}
