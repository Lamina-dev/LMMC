#include <lmmc/numeric_random.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)
#define SEED UINT64_C(0x0123456789abcdef)
#define FIRST UINT64_C(0xa2c2a42038d4ec3d)

typedef struct reference { uint64_t s[4]; } reference;

static uint64_t rotate(uint64_t x, unsigned n) { return (x << n) | (x >> (64 - n)); }
static void reference_seed(reference *r, uint64_t seed) {
    unsigned i;
    for (i = 0; i != 4; ++i) {
        uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        r->s[i] = z ^ (z >> 31);
    }
}
static uint64_t reference_next(reference *r) {
    uint64_t result = rotate(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotate(r->s[3], 45);
    return result;
}
static uint64_t reference_bounded(reference *r, uint64_t bound) {
    uint64_t word, threshold;
    if (!bound) return reference_next(r);
    if (bound == 1) return 0;
    threshold = (UINT64_C(0) - bound) % bound;
    do { word = reference_next(r); } while (word < threshold);
    return word % bound;
}
static void reference_jump(reference *r, int large) {
    static const uint64_t polynomials[2][4] = {
        {UINT64_C(0x180ec6d33cfd0aba), UINT64_C(0xd5a61266f0c9392c),
         UINT64_C(0xa9582618e03fc9aa), UINT64_C(0x39abdc4529b1661c)},
        {UINT64_C(0x76e15d3efefdcbbf), UINT64_C(0xc5004e441c522fb3),
         UINT64_C(0x77710069854ee241), UINT64_C(0x39109bb02acbe635)}};
    reference result = {{0, 0, 0, 0}};
    unsigned i, bit, j;
    for (i = 0; i != 4; ++i) for (bit = 0; bit != 64; ++bit) {
        if (polynomials[large][i] & (UINT64_C(1) << bit))
            for (j = 0; j != 4; ++j) result.s[j] ^= r->s[j];
        (void)reference_next(r);
    }
    *r = result;
}
static int64_t signed_bits(uint64_t bits) {
    return bits <= (uint64_t)INT64_MAX ? (int64_t)bits :
        INT64_MIN + (int64_t)(bits - (UINT64_C(1) << 63));
}
static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}
static int order(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t status = 0;
    int comparison = 2;
    if (!lmmc_decimal_order_q(&comparison, a, b, &status) || status) abort();
    return comparison;
}
static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    int same = order(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return same;
}
static lmmc_numeric_real_view_t view(const lmmc_decimal_t *value) {
    lmmc_numeric_real_view_t result = {value, NULL};
    return result;
}
static int same_next(lmmc_numeric_rng_t *rng, reference *r, const lmmc_numeric_context_t *context) {
    uint64_t value = 0;
    CHECK(lmmc_numeric_rng_next_u64_q(rng, &value, context).code == LMMC_NUMERIC_OK);
    CHECK(value == reference_next(r));
    return 1;
}

static int streams_and_integers(void) {
    static const uint64_t snapshot[] = {FIRST, UINT64_C(0x05fc25d0738e7b0f),
        UINT64_C(0x625e7bff938e701e), UINT64_C(0x1ba4ddc6fe2b5726)};
    static const int64_t bounds[][2] = {
        {INT64_MIN, INT64_MAX}, {INT64_MIN, 0}, {-10, 10}, {0, INT64_MAX},
        {INT64_MIN, INT64_MIN}, {INT64_MAX, INT64_MAX}, {0, 0}, {-1, 0}};
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t created, copy;
    reference r;
    size_t i, j;
    uint64_t value;
    CHECK(lmmc_numeric_context_init(&context, 1));
    created = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(created.code == LMMC_NUMERIC_OK && created.rng && !created.status);
    for (i = 0; i != 4; ++i) {
        CHECK(lmmc_numeric_rng_next_u64_q(created.rng, &value, &context).code == LMMC_NUMERIC_OK);
        CHECK(value == snapshot[i]);
    }
    CHECK(lmmc_numeric_rng_seed_q(created.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    copy = lmmc_numeric_rng_clone_q(created.rng, &context);
    CHECK(copy.code == LMMC_NUMERIC_OK && copy.rng && copy.rng != created.rng);
    reference_seed(&r, SEED);
    for (i = 0; i != 20; ++i) CHECK(same_next(created.rng, &r, &context));
    reference_seed(&r, SEED);
    CHECK(same_next(copy.rng, &r, &context));
    for (i = 0; i != 2; ++i) {
        CHECK(lmmc_numeric_rng_seed_q(copy.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        reference_seed(&r, SEED);
        reference_jump(&r, (int)i);
        CHECK((i ? lmmc_numeric_rng_long_jump_q(copy.rng, &context) :
                   lmmc_numeric_rng_jump_q(copy.rng, &context)).code == LMMC_NUMERIC_OK);
        for (j = 0; j != 20; ++j) CHECK(same_next(copy.rng, &r, &context));
    }
    for (i = 0; i != sizeof(bounds) / sizeof(bounds[0]); ++i) {
        CHECK(lmmc_numeric_rng_seed_q(created.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        reference_seed(&r, SEED);
        for (j = 0; j != 20; ++j) {
            int64_t result = 42;
            uint64_t span = (uint64_t)bounds[i][1] - (uint64_t)bounds[i][0] + 1;
            int64_t expected = signed_bits((uint64_t)bounds[i][0] + reference_bounded(&r, span));
            CHECK(lmmc_numeric_rng_integer_q(created.rng, bounds[i][0], bounds[i][1],
                                             &result, &context).code == LMMC_NUMERIC_OK);
            CHECK(result == expected);
        }
        CHECK(same_next(created.rng, &r, &context));
    }
    lmmc_numeric_rng_delete(copy.rng);
    lmmc_numeric_rng_delete(created.rng);
    lmmc_numeric_rng_delete(NULL);
    return 1;
}

/* Independent fixed-width test workspace: every intermediate below fits in
 * 2000 decimal digits, so only the last division uses the requested policy. */
static lmmc_decimal_t *reference_uniform(reference *r, lmmc_numeric_real_view_t a,
    lmmc_numeric_real_view_t b, const lmmc_decimal_context_t *target, uint32_t *final_status) {
    lmmc_decimal_context_t exact;
    lmmc_decimal_t *v[10], *result = number("0");
    uint32_t status = 0;
    uint64_t bits = ((uint64_t)target->precision * 10 + 2) / 3, remaining;
    size_t i;
    int ok = 1;
    lmmc_decimal_context_init(&exact, 2000);
    for (i = 0; i != 10; ++i) v[i] = number(i == 1 || i == 9 ? "1" : "0");
    for (remaining = bits; remaining; ) {
        unsigned take = (unsigned)(remaining < 64 ? remaining : 64);
        uint64_t word = reference_next(r);
        if (take < 64) {
            word >>= 64 - take;
            ok &= lmmc_decimal_set_u64_exact_q(v[2], UINT64_C(1) << take, &status);
        } else ok &= lmmc_decimal_set_text_exact_q(v[2], "18446744073709551616", 20, &status);
        ok &= lmmc_decimal_set_u64_exact_q(v[3], word, &status);
        ok &= lmmc_decimal_multiply_q(v[0], v[0], v[2], &exact, &status);
        ok &= lmmc_decimal_add_q(v[0], v[0], v[3], &exact, &status);
        ok &= lmmc_decimal_multiply_q(v[1], v[1], v[2], &exact, &status);
        remaining -= take;
    }
    ok &= lmmc_decimal_subtract_q(v[4], v[1], v[0], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[5], a.numerator, b.denominator ? b.denominator : v[9], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[5], v[5], v[4], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[6], b.numerator, a.denominator ? a.denominator : v[9], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[6], v[6], v[0], &exact, &status);
    ok &= lmmc_decimal_add_q(v[7], v[5], v[6], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[8], a.denominator ? a.denominator : v[9],
                                 b.denominator ? b.denominator : v[9], &exact, &status);
    ok &= lmmc_decimal_multiply_q(v[8], v[8], v[1], &exact, &status);
    if (!ok || status) abort();
    if (!lmmc_decimal_divide_q(result, v[7], v[8], target, final_status)) abort();
    for (i = 0; i != 10; ++i) lmmc_decimal_delete(v[i]);
    return result;
}

static int affine_uniform(void) {
    static const char *cases[][4] = {
        {"0", "1", "1", "1"}, {"1", "3", "2", "3"},
        {"-100000000000000000000000000000001", "7", "100000000000000000000000000000009", "11"},
        {"100000000000000000000000000000001", "300000000000000000000000000000000", "2", "3"},
        {"1e-100", "7", "2e-100", "11"}};
    static const int64_t precisions[] = {15, 100};
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    size_t c, p;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    for (p = 0; p != 2; ++p) for (c = 0; c != sizeof(cases) / sizeof(cases[0]); ++c) {
        lmmc_decimal_t *inputs[4], *expected;
        lmmc_numeric_real_view_t a, b;
        lmmc_numeric_result_t result;
        reference r;
        uint32_t flags = 0;
        size_t i;
        for (i = 0; i != 4; ++i) inputs[i] = number(cases[c][i]);
        a.numerator = inputs[0]; a.denominator = inputs[1];
        b.numerator = inputs[2]; b.denominator = inputs[3];
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        reference_seed(&r, SEED);
        expected = reference_uniform(&r, a, b, &context.decimal, &flags);
        result = lmmc_numeric_rng_uniform_q(rng.rng, a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(order(result.value, expected) == 0 && result.status == flags);
        CHECK(same_next(rng.rng, &r, &context));
        for (i = 0; i != 4; ++i) { CHECK(equal(inputs[i], cases[c][i])); lmmc_decimal_delete(inputs[i]); }
        lmmc_decimal_delete(expected); lmmc_decimal_delete(result.value);
    }
    lmmc_numeric_rng_delete(rng.rng);
    return 1;
}

static int affine_cancellation(void) {
    static const int64_t precisions[] = {15, 100};
    lmmc_numeric_context_t context;
    lmmc_decimal_context_t exact;
    size_t p, mode;
    CHECK(lmmc_decimal_context_init(&exact, 2000));
    for (p = 0; p != 2; ++p) for (mode = 0; mode != 2; ++mode) {
        lmmc_decimal_t *m = number("0"), *grid = number("1"), *radix = number("0");
        lmmc_decimal_t *word = number("0"), *lo = number("0"), *hi = number("0");
        lmmc_numeric_rng_result_t rng;
        lmmc_numeric_result_t result;
        reference r;
        uint64_t remaining = ((uint64_t)precisions[p] * 10 + 2) / 3;
        uint32_t flags = 0;
        reference_seed(&r, SEED);
        while (remaining) {
            unsigned take = (unsigned)(remaining < 64 ? remaining : 64);
            uint64_t bits = reference_next(&r);
            if (take < 64) {
                bits >>= 64 - take;
                CHECK(lmmc_decimal_set_u64_exact_q(radix, UINT64_C(1) << take, &flags));
            } else CHECK(lmmc_decimal_set_text_exact_q(radix, "18446744073709551616", 20, &flags));
            CHECK(lmmc_decimal_set_u64_exact_q(word, bits, &flags));
            CHECK(lmmc_decimal_multiply_q(m, m, radix, &exact, &flags));
            CHECK(lmmc_decimal_add_q(m, m, word, &exact, &flags));
            CHECK(lmmc_decimal_multiply_q(grid, grid, radix, &exact, &flags));
            remaining -= take;
        }
        CHECK(lmmc_decimal_copy_negate_q(lo, m, &flags));
        CHECK(lmmc_decimal_subtract_q(hi, grid, m, &exact, &flags));
        CHECK(!flags && lmmc_numeric_context_init(&context, precisions[p]));
        if (mode) context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
        rng = lmmc_numeric_rng_create_q(SEED, &context);
        CHECK(rng.code == LMMC_NUMERIC_OK);
        result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0"));
        CHECK(!result.status && lmmc_decimal_sign(result.value) == (int)mode);
        CHECK(same_next(rng.rng, &r, &context));
        lmmc_decimal_delete(result.value); lmmc_numeric_rng_delete(rng.rng);
        lmmc_decimal_delete(m); lmmc_decimal_delete(grid); lmmc_decimal_delete(radix);
        lmmc_decimal_delete(word); lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    }
    return 1;
}

static int charge_budget(void *user, size_t steps) {
    size_t *remaining = (size_t *)user;
    if (steps > *remaining) return 0;
    *remaining -= steps;
    return 1;
}
static int rounded_support(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_numeric_result_t result;
    lmmc_decimal_t *a = number("1.234"), *b = number("1.241");
    lmmc_decimal_t *empty_a = number("1.231"), *empty_b = number("1.239");
    lmmc_decimal_t *small_a = number("0.91"), *small_b = number("1.001");
    lmmc_decimal_t *tiny_a = number("-1e-8"), *tiny_b = number("1e-8");
    reference r;
    size_t i, remaining = 10000000;
    CHECK(lmmc_numeric_context_init(&context, 3));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    for (i = 0; i != 12; ++i) {
        result = lmmc_numeric_rng_uniform_q(rng.rng, view(a), view(b), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1.24"));
        CHECK(order(result.value, a) >= 0 && order(result.value, b) < 0);
        lmmc_decimal_delete(result.value);
    }
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(empty_a), view(empty_b), &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
    reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &context));

    /* The initial 4-bit grid misses the sole FLOOR result 1. Seven bits
     * admit only M=127; the interval fallback consumes no second word. */
    CHECK(lmmc_numeric_context_init(&context, 1));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    reference_seed(&r, SEED);
    CHECK((reference_next(&r) >> 57) != 127);
    context.work_user = &remaining; context.charge = charge_budget;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(small_a), view(small_b), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1"));
    lmmc_decimal_delete(result.value);
    CHECK(same_next(rng.rng, &r, &context));

    {
        lmmc_decimal_t *lo = number("1.1"), *hi = number("3.1");
        uint64_t first_word;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        reference_seed(&r, SEED);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &first_word, &context).code == LMMC_NUMERIC_OK);
        CHECK(first_word == reference_next(&r));
        CHECK((reference_next(&r) >> 60) == 0);
        CHECK((reference_next(&r) >> 61) == 3);
        result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "2"));
        lmmc_decimal_delete(result.value);
        CHECK(same_next(rng.rng, &r, &context));
        lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    }

    CHECK(lmmc_numeric_context_init(&context, 3));
    context.decimal.emin = -2; context.decimal.emax = 2;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(tiny_a), view(tiny_b), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0"));
    CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
    lmmc_decimal_delete(result.value);
    lmmc_decimal_delete(a); lmmc_decimal_delete(b);
    lmmc_decimal_delete(empty_a); lmmc_decimal_delete(empty_b);
    lmmc_decimal_delete(small_a); lmmc_decimal_delete(small_b);
    lmmc_decimal_delete(tiny_a); lmmc_decimal_delete(tiny_b);
    lmmc_numeric_rng_delete(rng.rng);
    return 1;
}

static int permutations(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_numeric_array_result_t result;
    reference r;
    uint64_t expected[31];
    unsigned seen[31] = {0};
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 1));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    reference_seed(&r, SEED);
    for (i = 0; i != 2; ++i) {
        result = lmmc_numeric_rng_permutation_q(rng.rng, i, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.array && !result.status);
        CHECK(lmmc_numeric_array_size(result.array) == i);
        if (i) CHECK(equal(lmmc_numeric_array_get(result.array, 0), "0"));
        lmmc_numeric_array_delete(result.array);
    }
    CHECK(same_next(rng.rng, &r, &context));
    for (i = 0; i != 31; ++i) expected[i] = i;
    for (i = 31; i > 1; --i) {
        size_t j = (size_t)reference_bounded(&r, (uint64_t)i);
        uint64_t old = expected[i - 1]; expected[i - 1] = expected[j]; expected[j] = old;
    }
    result = lmmc_numeric_rng_permutation_q(rng.rng, 31, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && !result.status);
    for (i = 0; i != 31; ++i) {
        uint32_t flags = 0;
        uint64_t index = UINT64_MAX;
        CHECK(lmmc_decimal_get_u64_q(&index, lmmc_numeric_array_get(result.array, i), &flags));
        CHECK(!flags && index == expected[i] && index < 31 && !seen[index]);
        seen[index] = 1;
    }
    CHECK(same_next(rng.rng, &r, &context));
    lmmc_numeric_rng_delete(rng.rng);
    CHECK(lmmc_numeric_array_size(result.array) == 31);
    lmmc_numeric_array_delete(result.array);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *result;
    ++state->calls;
    if (state->fail_at && state->calls == state->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++state->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) {
        if (!state->live) abort();
        --state->live; free(value);
    }
}
typedef struct work { size_t calls, stop_at; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    (void)steps;
    return ++state->calls != state->stop_at;
}
typedef struct outcome { lmmc_numeric_code_t code; uint32_t status; int clean; } outcome;
static outcome perform(unsigned task, lmmc_numeric_rng_t *rng, lmmc_decimal_t *zero,
    lmmc_decimal_t *one, uint64_t *word, int64_t *integer, const lmmc_numeric_context_t *context) {
    outcome out;
    out.clean = 1;
    if (task < 2) {
        lmmc_numeric_rng_result_t r = task ? lmmc_numeric_rng_clone_q(rng, context) :
            lmmc_numeric_rng_create_q(SEED, context);
        out.code = r.code; out.status = r.status;
        out.clean = r.code == LMMC_NUMERIC_OK || !r.rng;
        lmmc_numeric_rng_delete(r.rng);
    } else if (task == 2) {
        lmmc_numeric_result_t r = lmmc_numeric_rng_uniform_q(rng, view(zero), view(one), context);
        out.code = r.code; out.status = r.status;
        out.clean = r.code == LMMC_NUMERIC_OK || !r.value;
        lmmc_decimal_delete(r.value);
    } else if (task == 3) {
        lmmc_numeric_array_result_t r = lmmc_numeric_rng_permutation_q(rng, 19, context);
        out.code = r.code; out.status = r.status;
        out.clean = r.code == LMMC_NUMERIC_OK || !r.array;
        lmmc_numeric_array_delete(r.array);
    } else {
        lmmc_numeric_rng_status_t r;
        if (task == 4) r = lmmc_numeric_rng_seed_q(rng, 42, context);
        else if (task == 5) r = lmmc_numeric_rng_next_u64_q(rng, word, context);
        else if (task == 6) r = lmmc_numeric_rng_jump_q(rng, context);
        else if (task == 7) r = lmmc_numeric_rng_long_jump_q(rng, context);
        else r = lmmc_numeric_rng_integer_q(rng, INT64_MIN, 0, integer, context);
        out.code = r.code; out.status = r.status;
    }
    return out;
}
static int failures_and_ownership(void) {
    lmmc_numeric_context_t context, normal;
    lmmc_numeric_rng_result_t rng, owned;
    lmmc_decimal_t *zero = number("0"), *one = number("1");
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    unsigned task;
    size_t count, point, allocations = 0, cancellations = 0;
    uint64_t word;
    int64_t integer;
    CHECK(lmmc_numeric_context_init(&normal, 15));
    context = normal;
    context.allocator.user = &memory;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    rng = lmmc_numeric_rng_create_q(SEED, &normal);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    for (task = 0; task != 4; ++task) {
        outcome out;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        memory.calls = 0;
        out = perform(task, rng.rng, zero, one, &word, &integer, &context);
        CHECK(out.code == LMMC_NUMERIC_OK && out.clean && memory.live == 0);
        count = memory.calls;
        CHECK(count > 0);
        for (point = 1; point <= count; ++point) {
            reference r;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            memory.calls = 0; memory.fail_at = point;
            out = perform(task, rng.rng, zero, one, &word, &integer, &context);
            CHECK(out.code == LMMC_NUMERIC_ALLOCATION_FAILURE && out.clean);
            CHECK((out.status & LMMC_DECIMAL_MALLOC_ERROR) && memory.live == 0);
            reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &normal));
            ++allocations;
        }
        memory.fail_at = 0;
    }
    context.work_user = &accounting; context.charge = charge;
    for (task = 0; task != 9; ++task) {
        outcome out;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        accounting.calls = 0;
        out = perform(task, rng.rng, zero, one, &word, &integer, &context);
        CHECK(out.code == LMMC_NUMERIC_OK && out.clean && memory.live == 0);
        count = accounting.calls;
        CHECK(count > 0);
        for (point = 1; point <= count; ++point) {
            reference r;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            accounting.calls = 0; accounting.stop_at = point;
            word = UINT64_C(123); integer = 456;
            out = perform(task, rng.rng, zero, one, &word, &integer, &context);
            CHECK(out.code == LMMC_NUMERIC_INTERRUPTED && out.clean && !out.status);
            CHECK(memory.live == 0 && word == 123 && integer == 456);
            reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &normal));
            ++cancellations;
        }
        accounting.stop_at = 0;
    }
    context.charge = NULL;
    owned = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(owned.code == LMMC_NUMERIC_OK && memory.live > 0);
    context = normal;
    CHECK(lmmc_numeric_rng_next_u64_q(owned.rng, &word, &context).code == LMMC_NUMERIC_OK && word == FIRST);
    lmmc_numeric_rng_delete(owned.rng);
    CHECK(memory.live == 0 && equal(zero, "0") && equal(one, "1"));
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
    printf("random failure checkpoints: %zu allocation, %zu cancellation\n", allocations, cancellations);
    return 1;
}

static int invalid_and_resource(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_numeric_result_t result;
    lmmc_numeric_array_result_t array;
    lmmc_decimal_t *zero = number("0"), *one = number("1"), *negative = number("-1");
    lmmc_decimal_t *fraction = number("1.5"), *infinity = number("Infinity");
    lmmc_numeric_real_view_t bad = {one, negative};
    reference r;
    uint64_t word = 123;
    int64_t integer = 456;
    size_t remaining = 0;
    CHECK(lmmc_numeric_context_init(&context, 100));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_create_q(SEED, NULL).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_clone_q(NULL, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_next_u64_q(NULL, &word, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT && word == 123);
    CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, NULL, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_integer_q(rng.rng, 1, 0, &integer, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(integer == 456);
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(one), view(zero), &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(one), view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = lmmc_numeric_rng_uniform_q(rng.rng, bad, view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    bad.denominator = fraction;
    result = lmmc_numeric_rng_uniform_q(rng.rng, bad, view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(zero), view(infinity), &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    context.max_coefficient_bits = 64;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(zero), view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    context.max_coefficient_bits = 3;
    array = lmmc_numeric_rng_permutation_q(rng.rng, 19, &context);
    CHECK(array.code == LMMC_NUMERIC_RESOURCE_LIMIT && !array.array);
    context.max_coefficient_bits = SIZE_MAX;
    context.work_user = &remaining; context.charge = charge_budget;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(zero), view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value);
    context.charge = NULL;
    reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &context));
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(zero), view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value);
    lmmc_decimal_delete(result.value);
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(negative);
    lmmc_decimal_delete(fraction); lmmc_decimal_delete(infinity);
    return 1;
}

static int singleton_support(void) {
    char upper[203];
    lmmc_numeric_context_t context, normal;
    lmmc_numeric_rng_result_t rng;
    lmmc_numeric_result_t result;
    lmmc_decimal_t *lo = number("1"), *hi;
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    reference r;
    size_t allocations, calls, i;
    upper[0] = '1'; upper[1] = '.';
    memset(upper + 2, '0', 199); upper[201] = '1'; upper[202] = 0;
    hi = number(upper);
    CHECK(lmmc_numeric_context_init(&normal, 100));
    normal.decimal.round = LMMC_DECIMAL_ROUND_UP;
    context = normal;
    context.allocator.user = &memory;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting; context.charge = charge;
    rng = lmmc_numeric_rng_create_q(SEED, &normal);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
    allocations = memory.calls; calls = accounting.calls;
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1"));
    /* The affine sum retains the upper bound's 200-place quantum before rounding. */
    CHECK(result.status == LMMC_DECIMAL_ROUNDED);
    CHECK(allocations > 100 && calls > 100);
    lmmc_decimal_delete(result.value);
    CHECK(memory.live == 0);
    reference_seed(&r, SEED);
    for (i = 0; i != 6; ++i) (void)reference_next(&r);
    CHECK(same_next(rng.rng, &r, &normal));

    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
    memory.calls = 0; memory.fail_at = allocations; accounting.calls = 0;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
    CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.value && memory.live == 0);
    reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &normal));

    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
    memory.calls = 0; memory.fail_at = 0;
    accounting.calls = 0; accounting.stop_at = calls;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && memory.live == 0);
    reference_seed(&r, SEED); CHECK(same_next(rng.rng, &r, &normal));
    accounting.stop_at = 0;
    result = lmmc_numeric_rng_uniform_q(rng.rng, view(lo), view(hi), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1"));
    lmmc_decimal_delete(result.value);
    CHECK(memory.live == 0);
    {
        lmmc_numeric_array_result_t batch;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        batch = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 3, &context);
        CHECK(batch.code == LMMC_NUMERIC_OK && batch.array && batch.status == LMMC_DECIMAL_ROUNDED);
        CHECK(lmmc_numeric_array_size(batch.array) == 3);
        for (i = 0; i < 3; ++i) CHECK(equal(lmmc_numeric_array_get(batch.array, i), "1"));
        lmmc_numeric_array_delete(batch.array);
        CHECK(memory.live == 0);
        reference_seed(&r, SEED);
        for (i = 0; i < 18; ++i) (void)reference_next(&r);
        CHECK(same_next(rng.rng, &r, &normal));
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    return 1;
}

static int uniform_batch_status(void) {
    lmmc_numeric_context_t context, failure_context;
    lmmc_numeric_rng_result_t batch, scalar;
    lmmc_numeric_array_result_t result;
    lmmc_decimal_t *lo = number("0"), *hi = number("1");
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    uint32_t flags = 0;
    uint64_t next_batch, next_scalar, first;
    reference r;
    size_t i, allocations, calls, first_calls;
    CHECK(lmmc_numeric_context_init(&context, 1));
    failure_context = context;
    failure_context.allocator.user = &memory;
    failure_context.allocator.allocate = allocate; failure_context.allocator.deallocate = deallocate;
    failure_context.work_user = &accounting; failure_context.charge = charge;
    batch = lmmc_numeric_rng_create_q(0, &context);
    scalar = lmmc_numeric_rng_create_q(0, &context);
    CHECK(batch.code == LMMC_NUMERIC_OK && scalar.code == LMMC_NUMERIC_OK);
    reference_seed(&r, 0);
    result = lmmc_numeric_rng_uniform_array_q(batch.rng, view(lo), view(hi), 8, &failure_context);
    calls = accounting.calls;
    CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 8);
    for (i = 0; i < 8; ++i) {
        uint32_t expected_flags = 0;
        lmmc_decimal_t *expected = reference_uniform(&r, view(lo), view(hi), &context.decimal, &expected_flags);
        lmmc_numeric_result_t value = lmmc_numeric_rng_uniform_q(scalar.rng, view(lo), view(hi), &context);
        CHECK(value.code == LMMC_NUMERIC_OK && value.status == expected_flags);
        CHECK(order(value.value, expected) == 0 && order(lmmc_numeric_array_get(result.array, i), expected) == 0);
        CHECK(value.status == (i == 7 ? 0 : LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        flags |= value.status;
        lmmc_decimal_delete(expected); lmmc_decimal_delete(value.value);
    }
    CHECK(result.status == flags && flags == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    CHECK(lmmc_numeric_rng_next_u64_q(batch.rng, &next_batch, &context).code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_next_u64_q(scalar.rng, &next_scalar, &context).code == LMMC_NUMERIC_OK);
    CHECK(next_batch == next_scalar && next_batch == reference_next(&r));
    lmmc_numeric_array_delete(result.array);
    CHECK(memory.live == 0);
    CHECK(lmmc_numeric_rng_seed_q(batch.rng, 0, &context).code == LMMC_NUMERIC_OK);
    memory.calls = 0; accounting.calls = 0;
    result = lmmc_numeric_rng_uniform_array_q(batch.rng, view(lo), view(hi), 1, &failure_context);
    allocations = memory.calls; first_calls = accounting.calls;
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == flags);
    lmmc_numeric_array_delete(result.array);
    CHECK(memory.live == 0);
    reference_seed(&r, 0); first = reference_next(&r);
    CHECK(lmmc_numeric_rng_seed_q(batch.rng, 0, &context).code == LMMC_NUMERIC_OK);
    memory.calls = 0; memory.fail_at = allocations + 1;
    result = lmmc_numeric_rng_uniform_array_q(batch.rng, view(lo), view(hi), 8, &failure_context);
    CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.array && memory.live == 0);
    CHECK(result.status == (flags | LMMC_DECIMAL_MALLOC_ERROR));
    CHECK(lmmc_numeric_rng_next_u64_q(batch.rng, &next_batch, &context).code == LMMC_NUMERIC_OK &&
        next_batch == first);
    memory.fail_at = 0;
    for (i = 0; i < 2; ++i) {
        CHECK(lmmc_numeric_rng_seed_q(batch.rng, 0, &context).code == LMMC_NUMERIC_OK);
        accounting.calls = 0; accounting.stop_at = i ? calls : first_calls;
        result = lmmc_numeric_rng_uniform_array_q(batch.rng, view(lo), view(hi), 8, &failure_context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.array && memory.live == 0);
        CHECK(result.status == flags);
        CHECK(lmmc_numeric_rng_next_u64_q(batch.rng, &next_batch, &context).code == LMMC_NUMERIC_OK &&
            next_batch == first);
    }
    lmmc_numeric_rng_delete(batch.rng); lmmc_numeric_rng_delete(scalar.rng);
    lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    return 1;
}

static int uniform_batches(void) {
    lmmc_numeric_context_t normal, context;
    lmmc_numeric_rng_result_t rng, scalar;
    lmmc_numeric_array_result_t result;
    lmmc_decimal_t *lo = number("0"), *hi = number("1");
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    size_t i, allocations, calls, failure;
    uint64_t next_batch, next_scalar;
    CHECK(lmmc_numeric_context_init(&normal, 100));
    context = normal;
    context.allocator.user = &memory;
    context.allocator.allocate = allocate; context.allocator.deallocate = deallocate;
    context.work_user = &accounting; context.charge = charge;
    rng = lmmc_numeric_rng_create_q(SEED, &normal);
    scalar = lmmc_numeric_rng_create_q(SEED, &normal);
    CHECK(rng.code == LMMC_NUMERIC_OK && scalar.code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 3, &context);
    allocations = memory.calls; calls = accounting.calls;
    CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 3);
    for (i = 0; i < 3; ++i) {
        lmmc_numeric_result_t expected = lmmc_numeric_rng_uniform_q(scalar.rng, view(lo), view(hi), &normal);
        CHECK(expected.code == LMMC_NUMERIC_OK &&
            order(lmmc_numeric_array_get(result.array, i), expected.value) == 0);
        lmmc_decimal_delete(expected.value);
    }
    lmmc_numeric_array_delete(result.array);
    CHECK(memory.live == 0);
    CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &next_batch, &normal).code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_next_u64_q(scalar.rng, &next_scalar, &normal).code == LMMC_NUMERIC_OK);
    CHECK(next_batch == next_scalar);
    for (failure = 1; failure <= allocations; ++failure) {
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        memory.calls = 0; memory.fail_at = failure;
        result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 3, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.array && memory.live == 0);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &next_batch, &normal).code == LMMC_NUMERIC_OK && next_batch == FIRST);
    }
    memory.fail_at = 0;
    for (i = 0; i < 3; ++i) {
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        accounting.calls = 0;
        accounting.stop_at = i == 0 ? 1 : i == 1 ? calls / 2 : calls;
        result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 3, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.array && memory.live == 0);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &next_batch, &normal).code == LMMC_NUMERIC_OK && next_batch == FIRST);
    }
    accounting.stop_at = 0;
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 0, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && lmmc_numeric_array_size(result.array) == 0);
    lmmc_numeric_array_delete(result.array);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(hi), view(lo), 0, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.array);
    CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &next_batch, &normal).code == LMMC_NUMERIC_OK && next_batch == FIRST);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 3, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array);
    lmmc_numeric_rng_delete(rng.rng); lmmc_numeric_rng_delete(scalar.rng);
    CHECK(lmmc_numeric_array_size(result.array) == 3);
    lmmc_numeric_array_delete(result.array);
    CHECK(memory.live == 0);
    lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    return 1;
}

static int uniform_empty_support(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_numeric_array_result_t result;
    lmmc_decimal_t *lo = number("1.001"), *hi = number("1.002");
    reference r;
    uint32_t flags = 0;
    CHECK(lmmc_numeric_context_init(&context, 3));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 0, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && result.status == 0);
    CHECK(lmmc_numeric_array_size(result.array) == 0);
    lmmc_numeric_array_delete(result.array);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 1, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.array && result.status == 0);
    CHECK(lmmc_decimal_set_i64_exact_q(lo, 0, &flags));
    CHECK(lmmc_decimal_set_i64_exact_q(hi, 1, &flags) && !flags);
    context.decimal.precision = 100;
    context.max_coefficient_bits = 8;
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 0, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && result.status == 0);
    lmmc_numeric_array_delete(result.array);
    result = lmmc_numeric_rng_uniform_array_q(rng.rng, view(lo), view(hi), 1, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.array && result.status == 0);
    reference_seed(&r, SEED);
    CHECK(same_next(rng.rng, &r, &context));
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
    return 1;
}

int main(void) {
    return streams_and_integers() && affine_uniform() && affine_cancellation() &&
        rounded_support() && permutations() &&
        failures_and_ownership() && invalid_and_resource() && singleton_support() &&
        uniform_batch_status() && uniform_batches() && uniform_empty_support() ? 0 : 1;
}
