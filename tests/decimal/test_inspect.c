#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 0; } } while (0)

static int set(lmmc_decimal_t *value, const char *text) {
    uint32_t status = 0;
    return lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) && !status;
}

static int has_text(const lmmc_decimal_t *value, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
    int equal = text && !status && strcmp(text, expected) == 0;
    lmmc_decimal_buffer_free(text, NULL);
    return equal;
}


static int finalize_cases(void) {
    static const struct { const char *input, *expected; uint32_t flags; } cases[] = {
        {"-0.00", "-0.00", 0},
        {"-0E-100", "-0E-11", LMMC_DECIMAL_CLAMPED},
        {"-0E+100", "-0E+9", LMMC_DECIMAL_CLAMPED},
        {"-sNaN123456", "-sNaN456", 0},
        {"NaN1000", "NaN", 0},
        {"-sNaN", "-sNaN", 0},
        {"-Infinity", "-Infinity", 0},
        {"1.2345", "1.23", LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED},
        {"1.2300", "1.23", LMMC_DECIMAL_ROUNDED},
        {"1E+10", "Infinity", LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED},
        {"1E-10", "1E-10", LMMC_DECIMAL_SUBNORMAL},
        {"1.234E-11", "1E-11", LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED},
        {"-1E-100", "-0E-11", LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_CLAMPED}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_context_t ctx;
    CHECK(a && out && !status && lmmc_decimal_context_init(&ctx, 3));
    ctx.emin = -9;
    ctx.emax = 9;
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        for (int alias = 0; alias < 2; ++alias) {
            lmmc_decimal_t *dst = alias ? a : out;
            CHECK(set(a, cases[i].input) && set(out, "7"));
            status = LMMC_DECIMAL_DIVISION_BY_ZERO;
            CHECK(lmmc_decimal_finalize_q(dst, a, &ctx, &status));
            CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | cases[i].flags));
            CHECK(has_text(dst, cases[i].expected));
            if (!alias) CHECK(has_text(a, cases[i].input));
        }
    }
    ctx.clamp = 1;
    CHECK(set(a, "1E+9"));
    status = 0;
    CHECK(lmmc_decimal_finalize_q(a, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_CLAMPED && has_text(a, "1.00E+9"));
    CHECK(set(a, "-sNaN1234"));
    CHECK(lmmc_decimal_finalize_q(a, a, &ctx, &status));
    CHECK(has_text(a, "-sNaN34"));
    CHECK(lmmc_decimal_kind(a) == LMMC_DECIMAL_SIGNALING_NAN);
    ctx.precision = 1;
    CHECK(lmmc_decimal_finalize_q(a, a, &ctx, &status));
    CHECK(has_text(a, "-sNaN") && status == LMMC_DECIMAL_CLAMPED);
    ctx.precision = 3;
    CHECK(set(a, "1.2345"));
    status = 0;
    CHECK(lmmc_decimal_finalize_q(out, a, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    ctx.precision = 0;
    status = 0;
    CHECK(lmmc_decimal_finalize_q(out, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && has_text(out, "NaN"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(out);
    return 1;
}

static int nan_cases(void) {
    static const struct { const char *a, *b, *expected; uint32_t flags; } cases[] = {
        {"12", NULL, NULL, 0}, {"Infinity", "-0", NULL, 0},
        {"-NaN12345", NULL, "-NaN345", 0},
        {"-sNaN12345", NULL, "-NaN345", LMMC_DECIMAL_INVALID_OPERATION},
        {"NaN1111", "-NaN2222", "NaN111", 0},
        {"NaN1111", "-sNaN2222", "-NaN222", LMMC_DECIMAL_INVALID_OPERATION},
        {"-sNaN1111", "sNaN2222", "-NaN111", LMMC_DECIMAL_INVALID_OPERATION},
        {"-sNaN1111", "NaN2222", "-NaN111", LMMC_DECIMAL_INVALID_OPERATION},
        {"0", "-NaN2222", "-NaN222", 0},
        {"Infinity", "sNaN1000", "NaN", LMMC_DECIMAL_INVALID_OPERATION}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_context_t ctx;
    CHECK(a && b && out && !status && lmmc_decimal_context_init(&ctx, 3));
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        for (int alias = 0; alias < 3; ++alias) {
            lmmc_decimal_t *dst = alias == 1 ? a : alias == 2 ? b : out;
            const char *before = alias == 1 ? cases[i].a : alias == 2 ? "-0" : "7.00";
            CHECK(set(a, cases[i].a) && set(b, cases[i].b ? cases[i].b : "-0") && set(out, "7.00"));
            if (alias == 2 && cases[i].b) before = cases[i].b;
            status = LMMC_DECIMAL_CLAMPED;
            CHECK(lmmc_decimal_check_nan_q(dst, a, cases[i].b ? b : NULL, &ctx, &status) ==
                  (cases[i].expected ? LMMC_DECIMAL_NAN_PUBLISHED : LMMC_DECIMAL_NAN_ABSENT));
            CHECK(status == (LMMC_DECIMAL_CLAMPED | cases[i].flags));
            CHECK(has_text(dst, cases[i].expected ? cases[i].expected : before));
        }
    }
    CHECK(set(a, "sNaN12345"));
    ctx.clamp = 1;
    status = 0;
    CHECK(lmmc_decimal_check_nan_q(out, a, NULL, &ctx, &status) == LMMC_DECIMAL_NAN_PUBLISHED);
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN45"));
    status = 0;
    CHECK(lmmc_decimal_check_nan_q(out, a, NULL, &ctx, &status) == LMMC_DECIMAL_NAN_PUBLISHED);
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(out, "NaN45"));
    CHECK(set(a, "0") && set(b, "Infinity"));
    ctx.precision = 0;
    status = LMMC_DECIMAL_CLAMPED;
    CHECK(lmmc_decimal_check_nan_q(out, a, b, &ctx, &status) == LMMC_DECIMAL_NAN_ABSENT);
    CHECK(status == LMMC_DECIMAL_CLAMPED && has_text(out, "NaN45"));
    CHECK(set(a, "sNaN1"));
    status = 0;
    CHECK(lmmc_decimal_check_nan_q(out, a, NULL, &ctx, &status) == LMMC_DECIMAL_NAN_PUBLISHED);
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && has_text(out, "NaN"));
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(out);
    return 1;
}

static int word_cases(void) {
    uint64_t power = 1;
    CHECK(strcmp(lmmc_decimal_implementation(), LMMC_DECIMAL_IMPLEMENTATION) == 0);
    CHECK(strcmp(lmmc_decimal_reference_contract(), "libmpdec 4.0.1") == 0);
    CHECK(strcmp(lmmc_decimal_implementation(), lmmc_decimal_reference_contract()) != 0);
    for (unsigned n = 1; n <= 19; ++n) {
        lmmc_decimal_word_info_t info = lmmc_decimal_word_info(power);
        CHECK(info.digits == n && info.msd == 1);
        CHECK(info.lsd == (n == 1 ? 1u : 0u) && info.odd == (n == 1));
        info = lmmc_decimal_word_info(power - 1);
        CHECK(info.digits == (n == 1 ? 1u : n - 1));
        CHECK(info.msd == (n == 1 ? 0u : 9u) && info.lsd == (n == 1 ? 0u : 9u));
        CHECK(lmmc_decimal_exponent_digits((int64_t)power) == n);
        CHECK(lmmc_decimal_exponent_digits(-(int64_t)power) == n);
        power *= 10;
    }
    CHECK(power == LMMC_DECIMAL_WORD_BASE);
    CHECK(lmmc_decimal_word_info(power).digits == 20);
    CHECK(lmmc_decimal_word_info(power - 1).digits == 19);
    CHECK(lmmc_decimal_word_info(UINT64_MAX).digits == 20);
    CHECK(lmmc_decimal_word_info(UINT64_MAX).msd == 1);
    CHECK(lmmc_decimal_word_info(UINT64_MAX).lsd == 5);
    CHECK(lmmc_decimal_word_info(UINT64_MAX).odd == 1);
    CHECK(lmmc_decimal_exponent_digits(INT64_MIN) == 19);
    CHECK(lmmc_decimal_exponent_digits(INT64_MAX) == 19);
    CHECK(lmmc_decimal_exponent_digits(0) == 1);
    for (size_t n = 0; n < 200; ++n)
        CHECK(lmmc_decimal_digits_to_size(n) == (n + 18) / 19);
    CHECK(lmmc_decimal_digits_to_size(SIZE_MAX) == SIZE_MAX / 19 + (SIZE_MAX % 19 != 0));
    return 1;
}

static int coefficient_cases(void) {
    static const struct { const char *text; size_t words; uint64_t top; unsigned first, last; int odd, zero; } cases[] = {
        {"-0.00", 1, 0, 0, 0, 0, 1},
        {"NaN", 0, 0, 0, 0, 0, 1},
        {"-sNaN", 0, 0, 0, 0, 0, 1},
        {"9", 1, 9, 9, 9, 1, 0},
        {"9999999999999999999", 1, UINT64_C(9999999999999999999), 9, 9, 1, 0},
        {"10000000000000000000", 2, 1, 1, 0, 0, 0},
        {"18446744073709551615", 2, 1, 1, 5, 1, 0},
        {"12345678901234567890123456789012345678", 2, UINT64_C(1234567890123456789), 1, 8, 0, 0},
        {"100000000000000000000000000000000000000", 3, 1, 1, 0, 0, 0},
        {"-sNaN100000000000000000000000000000000000001", 3, 1, 1, 1, 1, 0},
        {"-1.2300", 1, 12300, 1, 0, 0, 0},
        {"1E+9", 1, 1, 1, 1, 1, 0}
    };
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_coefficient_info_t info;
    int64_t exponent;
    size_t zeros;
    int odd;
    CHECK(a && !status);
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(set(a, cases[i].text));
        status = LMMC_DECIMAL_CLAMPED;
        CHECK(lmmc_decimal_coefficient_info_q(&info, a, &status));
        CHECK(status == LMMC_DECIMAL_CLAMPED && has_text(a, cases[i].text));
        CHECK(info.words == cases[i].words && info.msword == cases[i].top);
        CHECK(info.msd == cases[i].first && info.lsd == cases[i].last);
        CHECK(info.odd == cases[i].odd && info.zero == cases[i].zero);
    }
    CHECK(set(a, "-1.2300"));
    status = 0;
    CHECK(lmmc_decimal_adjusted_exponent_q(&exponent, a, &status) && exponent == 0);
    CHECK(lmmc_decimal_trailing_zeros_q(&zeros, a, &status) && zeros == 2);
    CHECK(lmmc_decimal_coefficient_info_q(&info, a, &status) && info.trailing_zeros == 2);
    CHECK(lmmc_decimal_is_odd_q(&odd, a, &status) && !odd && !status);
    CHECK(set(a, "1E+9"));
    CHECK(lmmc_decimal_is_odd_q(&odd, a, &status) && !odd);
    CHECK(set(a, "-0.00"));
    CHECK(lmmc_decimal_adjusted_exponent_q(&exponent, a, &status) && exponent == -2);
    CHECK(lmmc_decimal_trailing_zeros_q(&zeros, a, &status) && zeros == 0);
    CHECK(set(a, "1E+999999999999999999"));
    CHECK(lmmc_decimal_adjusted_exponent_q(&exponent, a, &status) && exponent == LMMC_DECIMAL_MAX_EMAX);
    CHECK(set(a, "1E-1999999999999999997"));
    CHECK(lmmc_decimal_adjusted_exponent_q(&exponent, a, &status) && exponent == LMMC_DECIMAL_MIN_ETINY);
    CHECK(set(a, "sNaN12300"));
    CHECK(lmmc_decimal_trailing_zeros_q(&zeros, a, &status) && zeros == 0);
    CHECK(lmmc_decimal_coefficient_info_q(&info, a, &status) && info.trailing_zeros == 2);
    exponent = 42;
    CHECK(!lmmc_decimal_adjusted_exponent_q(&exponent, a, &status));
    CHECK(exponent == 42 && status == LMMC_DECIMAL_INVALID_OPERATION);
    CHECK(set(a, "Infinity"));
    info.words = 42;
    info.msword = 73;
    status = 0;
    CHECK(!lmmc_decimal_coefficient_info_q(&info, a, &status));
    CHECK(info.words == 42 && info.msword == 73 && status == LMMC_DECIMAL_INVALID_OPERATION);
    lmmc_decimal_delete(a);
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

static int allocation_recovery(void) {
    allocation_state state = {0, 0, 0};
    lmmc_decimal_allocator_t allocator = {&state, allocate, deallocate};
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_context_t ctx;
    char digits[221], nan[227], zero_nan[227];
    CHECK(a && out && !status);
    memset(digits, '9', sizeof(digits) - 1);
    digits[sizeof(digits) - 1] = '\0';
    memcpy(nan, "-sNaN", 5);
    memcpy(nan + 5, digits, sizeof(digits));
    memcpy(zero_nan, nan, sizeof(nan) - 1);
    zero_nan[5] = '7';
    memset(zero_nan + 6, '0', 219);
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    CHECK(set(a, digits) && set(out, "7.00"));
    state.calls = 0;
    state.fail_at = 1;
    status = LMMC_DECIMAL_CLAMPED;
    CHECK(lmmc_decimal_check_nan_q(out, a, NULL, &ctx, &status) == LMMC_DECIMAL_NAN_ABSENT);
    CHECK(!state.calls && status == LMMC_DECIMAL_CLAMPED);
    CHECK(has_text(a, digits) && has_text(out, "7.00"));
    static const int operations[] = {0, 1, 3, 5, 6, 7};
    for (size_t k = 0; k < sizeof(operations) / sizeof(*operations); ++k) {
        const int op = operations[k];
        const char *input = op == 0 || op == 5 ? digits : op == 7 ? zero_nan : nan;
        for (int alias = 0; alias < 2; ++alias) {
            lmmc_decimal_t *dst = alias ? a : out;
            for (size_t ordinal = 1;; ++ordinal) {
                lmmc_decimal_coefficient_info_t info = {42, 73, 8, 9, 1, 1, 99};
                size_t live;
                int ret;
                uint32_t flags;
                state.fail_at = 0;
                CHECK(set(a, input) && set(out, "7.00"));
                CHECK(lmmc_decimal_context_init(&ctx, 100));
                live = state.live;
                state.calls = 0;
                state.fail_at = ordinal;
                status = LMMC_DECIMAL_CLAMPED;
                if (op <= 1) ret = lmmc_decimal_finalize_q(dst, a, &ctx, &status);
                else if (op == 3) ret = (int)lmmc_decimal_check_nan_q(dst, a, NULL, &ctx, &status);
                else ret = lmmc_decimal_coefficient_info_q(&info, a, &status);
                flags = status;
                if (ret == 1) {
                    CHECK(!(flags & LMMC_DECIMAL_MALLOC_ERROR));
                    CHECK(ordinal > 1);
                    if (op >= 5) {
                        CHECK(info.words == 12 && info.msword ==
                              (op == 7 ? UINT64_C(70000000000) : UINT64_C(99999999999)));
                        CHECK(info.msd == (op == 7 ? 7u : 9u) && info.lsd == (op == 7 ? 0u : 9u));
                        CHECK(info.odd == (op != 7) && !info.zero && info.trailing_zeros == (op == 7 ? 219u : 0u));
                        CHECK(flags == LMMC_DECIMAL_CLAMPED && has_text(a, input));
                    } else if (op == 0) {
                        CHECK(flags == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT));
                    } else {
                        CHECK(lmmc_decimal_kind(dst) == (op >= 3 ? LMMC_DECIMAL_QUIET_NAN : LMMC_DECIMAL_SIGNALING_NAN));
                        CHECK(lmmc_decimal_sign(dst) && lmmc_decimal_digits(dst) == 100);
                        CHECK(flags == (LMMC_DECIMAL_CLAMPED | (op >= 3 ? LMMC_DECIMAL_INVALID_OPERATION : 0)));
                    }
                    break;
                }
                CHECK(ret == (op == 3 ? LMMC_DECIMAL_NAN_RESOURCE : 0));
                CHECK(flags == (LMMC_DECIMAL_CLAMPED | LMMC_DECIMAL_MALLOC_ERROR |
                      (op == 3 ? LMMC_DECIMAL_INVALID_OPERATION : 0)));
                CHECK(state.calls == ordinal && state.live == live);
                CHECK(has_text(a, input) && has_text(out, "7.00"));
                CHECK(info.words == 42 && info.msword == 73 && info.msd == 8 && info.lsd == 9 && info.odd && info.zero);
                CHECK(info.trailing_zeros == 99);
            }
        }
    }
    state.fail_at = 0;
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(out);
    CHECK(!state.live);
    return 1;
}

static int representation_cases(void) {
    static const struct { const char *left, *right; int equal; } cases[] = {
        {"1.00", "1.00", 1}, {"1.00", "1.0", 0},
        {"0", "-0", 0}, {"-0E-20", "-0E-20", 1},
        {"0E+999999999999999999", "0E-999999999999999999", 0},
        {"Infinity", "Infinity", 1}, {"Infinity", "-Infinity", 0},
        {"NaN123", "NaN123", 1}, {"sNaN123", "NaN123", 0},
        {"NaN123", "-NaN123", 0}, {"NaN123", "NaN124", 0},
        {"123456789012345678901234567890123456789012345678901234567890",
         "123456789012345678901234567890123456789012345678901234567890", 1},
        {"123456789012345678901234567890123456789012345678901234567890",
         "123456789012345678901234567890123456789012345678901234567891", 0}
    };
    allocation_state state = {0, 0, 0};
    lmmc_decimal_allocator_t allocator = {&state, allocate, deallocate};
    uint32_t status = 0;
    lmmc_decimal_t *left = lmmc_decimal_new(&allocator, &status);
    lmmc_decimal_t *right = lmmc_decimal_new(NULL, &status);
    CHECK(left && right && !status);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        uint64_t left_hash, right_hash;
        state.fail_at = 0;
        CHECK(set(left, cases[i].left) && set(right, cases[i].right));
        state.calls = 0;
        state.fail_at = 1;
        CHECK(lmmc_decimal_same_representation(left, right) == cases[i].equal);
        CHECK(lmmc_decimal_same_representation(right, left) == cases[i].equal);
        left_hash = lmmc_decimal_hash_representation(left);
        right_hash = lmmc_decimal_hash_representation(right);
        if (cases[i].equal) CHECK(left_hash == right_hash);
        CHECK(state.calls == 0);
    }
    {
        static const struct { const char *text; size_t bits; } bits_cases[] = {
            {"0E-100", 0}, {"1E+999999999999999999", 1}, {"255E-100", 8},
            {"256", 9}, {"18446744073709551615", 64},
            {"18446744073709551616", 65}, {"sNaN256", 9}
        };
        for (size_t i = 0; i < sizeof(bits_cases) / sizeof(bits_cases[0]); ++i) {
            size_t bits = SIZE_MAX;
            state.fail_at = 0;
            CHECK(set(left, bits_cases[i].text));
            state.calls = 0;
            state.fail_at = 1;
            CHECK(lmmc_decimal_coefficient_bits_q(&bits, left, &status));
            CHECK(bits == bits_cases[i].bits && !status && !state.calls);
        }
        state.fail_at = 0;
        CHECK(set(left, "Infinity"));
        {
            size_t bits = 42;
            CHECK(!lmmc_decimal_coefficient_bits_q(&bits, left, &status));
            CHECK(bits == 42 && status == LMMC_DECIMAL_INVALID_OPERATION);
        }
    }
    lmmc_decimal_delete(left);
    lmmc_decimal_delete(right);
    CHECK(!state.live);
    return 1;
}

int main(void) {
    return finalize_cases() && nan_cases() && word_cases() && coefficient_cases() &&
           allocation_recovery() && representation_cases() ? 0 : 1;
}
