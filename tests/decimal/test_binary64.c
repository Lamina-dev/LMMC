#include <lmmc/decimal_binary64.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return 0; } } while (0)

static uint64_t bits_of(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static double from_bits(uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int has_text(const lmmc_decimal_t *value, const char *expected) {
    uint32_t status = 0;
    char *text = lmmc_decimal_to_scientific(value, 1, NULL, &status);
    int equal = text && !status && strcmp(text, expected) == 0;
    lmmc_decimal_buffer_free(text, NULL);
    return equal;
}

static int exact_import_and_roundtrip(void) {
    uint32_t status = 0;
    uint64_t state = 42;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    CHECK(value && !status);
    CHECK(lmmc_decimal_import_binary64_q(value, from_bits(UINT64_C(0x3fb999999999999a)), &status));
    CHECK(!status && lmmc_decimal_exponent(value) == -55);
    CHECK(has_text(value, "0.1000000000000000055511151231257827021181583404541015625"));
    for (unsigned i = 0; i < 4096; ++i) {
        double result = 3;
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if (((state >> 52) & 0x7ff) == 0x7ff) continue;
        status = 0;
        CHECK(lmmc_decimal_import_binary64_q(value, from_bits(state), &status));
        CHECK(!status);
        CHECK(lmmc_decimal_export_binary64_q(value, &result, &status));
        CHECK(bits_of(result) == state);
        CHECK(!(status & ~LMMC_DECIMAL_SUBNORMAL));
    }
    const uint64_t edges[] = {
        0, UINT64_C(0x8000000000000000), 1, UINT64_C(0x8000000000000001),
        UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
        UINT64_C(0x7fefffffffffffff), UINT64_C(0xffefffffffffffff)
    };
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) {
        double result = 3;
        status = 0;
        CHECK(lmmc_decimal_import_binary64_q(value, from_bits(edges[i]), &status));
        CHECK(lmmc_decimal_export_binary64_q(value, &result, &status));
        CHECK(bits_of(result) == edges[i]);
        CHECK(!(status & ~LMMC_DECIMAL_SUBNORMAL));
    }
    status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(value, "-7.00", 5, &status));
    CHECK(!lmmc_decimal_import_binary64_q(value, from_bits(UINT64_C(0x7ff0000000000000)), &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(value, "-7.00"));
    status = 0;
    CHECK(!lmmc_decimal_import_binary64_q(value, from_bits(UINT64_C(0x7ff8000000000042)), &status));
    CHECK(status == LMMC_DECIMAL_INVALID_OPERATION && has_text(value, "-7.00"));
    lmmc_decimal_delete(value);
    return 1;
}

static int independent_rounding_cases(void) {
    static const struct {
        const char *text;
        uint64_t bits;
        uint32_t conditions;
        int success;
    } cases[] = {
        {"1.00000000000000011102230246251565404236316680908203125", UINT64_C(0x3ff0000000000000), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"1.000000000000000111022302462515654042363166809082031251", UINT64_C(0x3ff0000000000001), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"1.00000000000000033306690738754696212708950042724609375", UINT64_C(0x3ff0000000000002), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"-1.00000000000000011102230246251565404236316680908203125", UINT64_C(0xbff0000000000000), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"9007199254740993", UINT64_C(0x4340000000000000), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"9007199254740995", UINT64_C(0x4340000000000002), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"-0E+100", UINT64_C(0x8000000000000000), 0, 1},
        {"3e-324", 1, LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"8e-324", 2, LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"1.7976931348623158e308", UINT64_C(0x7fefffffffffffff), LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 1},
        {"1.7976931348623159e308", 0, LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 0},
        {"2e-324", 0, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 0},
        {"1e999999999999999999", 0, LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 0},
        {"1e-999999999999999999", 0, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED, 0},
        {"NaN42", 0, LMMC_DECIMAL_INVALID_OPERATION, 0},
        {"Infinity", 0, LMMC_DECIMAL_INVALID_OPERATION, 0}
    };
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    CHECK(value && !status);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        double result = 42;
        status = 0;
        CHECK(lmmc_decimal_set_text_exact_q(value, cases[i].text, strlen(cases[i].text), &status));
        CHECK(!status);
        CHECK(lmmc_decimal_export_binary64_q(value, &result, &status) == cases[i].success);
        CHECK(status == cases[i].conditions);
        CHECK(bits_of(result) == (cases[i].success ? cases[i].bits : bits_of(42)));
    }
    lmmc_decimal_delete(value);
    return 1;
}

typedef struct allocation_state {
    size_t calls, fail_at, live;
} allocation_state;

static void *allocate(void *user, size_t bytes) {
    allocation_state *state = user;
    void *block;
    ++state->calls;
    if (state->fail_at == state->calls) return NULL;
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
    lmmc_decimal_t *value = lmmc_decimal_new(&allocator, &status);
    CHECK(value && !status);
    CHECK(lmmc_decimal_set_text_exact_q(value, "-7.00", 5, &status));
    const size_t initial_live = state.live;
    for (size_t ordinal = 1;; ++ordinal) {
        int ok;
        state.calls = 0;
        state.fail_at = ordinal;
        status = 0;
        ok = lmmc_decimal_import_binary64_q(value, from_bits(1), &status);
        if (ok) {
            CHECK(!status);
            break;
        }
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && state.calls == ordinal);
        CHECK(state.live == initial_live && has_text(value, "-7.00"));
    }
    state.fail_at = 0;
    lmmc_decimal_delete(value);
    CHECK(!state.live);
    status = 0;
    value = lmmc_decimal_new(&allocator, &status);
    const char *exact_tenth = "0.1000000000000000055511151231257827021181583404541015625";
    CHECK(value && !status);
    CHECK(lmmc_decimal_set_text_exact_q(value, exact_tenth, strlen(exact_tenth), &status));
    const size_t input_live = state.live;
    for (size_t ordinal = 1;; ++ordinal) {
        double result = 42;
        int ok;
        state.calls = 0;
        state.fail_at = ordinal;
        status = 0;
        ok = lmmc_decimal_export_binary64_q(value, &result, &status);
        CHECK(state.live == input_live);
        if (ok) {
            CHECK(!status && bits_of(result) == UINT64_C(0x3fb999999999999a));
            break;
        }
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && state.calls == ordinal);
        CHECK(bits_of(result) == bits_of(42) && has_text(value, exact_tenth));
    }
    state.fail_at = 0;
    lmmc_decimal_delete(value);
    CHECK(!state.live);
    return 1;
}

int main(void) {
    return exact_import_and_roundtrip() && independent_rounding_cases() &&
           allocation_recovery() ? 0 : 1;
}
