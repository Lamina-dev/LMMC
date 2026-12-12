#include <lmmc/numeric_random.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)
#define SEED UINT64_C(0x0123456789abcdef)
#define FIRST UINT64_C(0xa2c2a42038d4ec3d)

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}
static lmmc_numeric_real_view_t view(const lmmc_decimal_t *value) {
    lmmc_numeric_real_view_t result = {value, NULL};
    return result;
}
static int next_word(lmmc_numeric_rng_t *rng, uint64_t expected, const lmmc_numeric_context_t *context) {
    uint64_t word = 0;
    CHECK(lmmc_numeric_rng_next_u64_q(rng, &word, context).code == LMMC_NUMERIC_OK);
    CHECK(word == expected);
    return 1;
}

/* References evaluated independently at 200 decimal digits with mpmath:
 * SplitMix64/xoshiro256**, unbiased base-10 blocks, then the published PTRD
 * and BTRD transforms. Acceptance uses loggamma(k+1) and the direct binomial
 * loggamma formula, not the production deviance/Stirling kernels. Seed 42
 * exercises both proposal branches and rejection; no moment tolerances. */
static int seeded_sequences(void) {
    static const int64_t precisions[] = {1, 15, 100};
    static const size_t poisson[][8] = {
        {1009, 995, 1021, 1036, 1025, 1011, 939, 979},
        {987, 1003, 987, 1010, 993, 973, 992, 969},
        {987, 964, 992, 975, 1071, 958, 1007, 1056}};
    static const size_t binomial[][8] = {
        {370113, 370960, 370282, 370481, 369003, 370340, 370741, 369843},
        {369787, 370015, 369794, 370125, 369877, 369581, 369867, 369524},
        {369787, 369439, 369867, 369603, 369359, 370087, 370695, 369272}};
    static const uint64_t next_poisson[] = {UINT64_C(0xe0b55a68b96677fa),
        UINT64_C(0x7d3babc0d1e23440), UINT64_C(0x8eaf25678092df83)};
    static const uint64_t next_binomial[] = {UINT64_C(0xb60dec3bf2d887cd),
        UINT64_C(0x7d3babc0d1e23440), UINT64_C(0x11425a6b0a2787c9)};
    static const uint64_t next_small[] = {UINT64_C(0x05fc25d0738e7b0f),
        UINT64_C(0x625e7bff938e701e), UINT64_C(0xf88dd57849668d67)};
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *rate = number("1000"), *probability = number("0.37");
    lmmc_decimal_t *small_rate = number("2.5"), *small_probability = number("0.3");
    size_t p, i, out;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(42, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    for (p = 0; p != 3; ++p) {
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        /* Final Decimal rounding and exponent bounds do not round integers. */
        context.decimal.round = LMMC_DECIMAL_ROUND_UP;
        context.decimal.emax = 0;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, 42, &context).code == LMMC_NUMERIC_OK);
        for (i = 0; i != 8; ++i) {
            lmmc_numeric_rng_status_t result = lmmc_numeric_rng_poisson_q(rng.rng, view(rate), &out, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0 && out == poisson[p][i]);
        }
        CHECK(next_word(rng.rng, next_poisson[p], &context));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, 42, &context).code == LMMC_NUMERIC_OK);
        for (i = 0; i != 8; ++i) {
            lmmc_numeric_rng_status_t result = lmmc_numeric_rng_binomial_q(rng.rng, 1000000,
                view(probability), &out, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0 && out == binomial[p][i]);
        }
        CHECK(next_word(rng.rng, next_binomial[p], &context));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(small_rate), &out, &context).code == LMMC_NUMERIC_OK);
        CHECK(out == 1 && next_word(rng.rng, next_small[p], &context));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        CHECK(lmmc_numeric_rng_binomial_q(rng.rng, 8, view(small_probability), &out, &context).code == LMMC_NUMERIC_OK);
        CHECK(out == (p == 0 ? 2 : 1) && next_word(rng.rng, next_small[p], &context));
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(rate); lmmc_decimal_delete(probability);
    lmmc_decimal_delete(small_rate); lmmc_decimal_delete(small_probability);
    return 1;
}

static int full_size_and_ratios(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *zero = number("0"), *one = number("1"), *half = number("0.5");
    lmmc_decimal_t *seven = number("7"), *tiny = number("5e-324");
    lmmc_decimal_t *small = number("1e-999999999999999999");
    lmmc_decimal_t *large = number("1e999999999999999999");
    lmmc_numeric_real_view_t ratio = {seven, seven};
    size_t out = 123;
    CHECK(lmmc_numeric_context_init(&context, 1));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(zero), &out, &context).code == LMMC_NUMERIC_OK && out == 0);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, 0, view(half), &out, &context).code == LMMC_NUMERIC_OK && out == 0);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(one), &out, &context).code == LMMC_NUMERIC_OK && out == SIZE_MAX);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, ratio, &out, &context).code == LMMC_NUMERIC_OK && out == SIZE_MAX);
    CHECK(next_word(rng.rng, FIRST, &context));
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(tiny), &out, &context).code == LMMC_NUMERIC_OK && out == 0);
    CHECK(next_word(rng.rng, UINT64_C(0x05fc25d0738e7b0f), &context));
    /* The borrowed ratio is below the global Decimal exponent range. */
    ratio.numerator = small; ratio.denominator = large;
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, ratio, &out, &context).code == LMMC_NUMERIC_OK && out == 0);
    CHECK(next_word(rng.rng, UINT64_C(0x05fc25d0738e7b0f), &context));
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, ratio, &out, &context).code == LMMC_NUMERIC_OK && out == 0);
    CHECK(next_word(rng.rng, UINT64_C(0x05fc25d0738e7b0f), &context));
#if SIZE_MAX == UINT64_MAX
    {
        static const int64_t precisions[] = {1, 15, 100};
        static const uint64_t expected_half[] = {UINT64_C(9223372036089753888),
            UINT64_C(9223372035285983761), UINT64_C(9223372035285983761)};
        static const uint64_t expected_wide[] = {UINT64_C(4503599610465742),
            UINT64_C(4503599592704763), UINT64_C(4503599592704763)};
        static const uint64_t expected_poisson[] = {UINT64_C(18446744072146843951),
            UINT64_C(18446744070548047857), UINT64_C(18446744070548047857)};
        lmmc_decimal_t *denominator = number("10000000000000000000");
        lmmc_decimal_t *numerator = number("9999999999999999999");
        lmmc_decimal_t *rate = number("18446744073709551615");
        size_t p;
        for (p = 0; p != 3; ++p) {
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(half), &out, &context).code == LMMC_NUMERIC_OK);
            CHECK(out == expected_half[p]);
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_rng_binomial_q(rng.rng, UINT64_C(9007199254740993), view(half), &out, &context).code == LMMC_NUMERIC_OK);
            CHECK(out == expected_wide[p]);
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(rate), &out, &context).code == LMMC_NUMERIC_OK);
            CHECK(out == expected_poisson[p]);
            ratio.numerator = one; ratio.denominator = denominator;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, ratio, &out, &context).code == LMMC_NUMERIC_OK && out == 1);
            ratio.numerator = numerator;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, 42, &context).code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, ratio, &out, &context).code == LMMC_NUMERIC_OK);
            CHECK(out == SIZE_MAX - (p == 0 ? 2 : 1));
        }
        lmmc_decimal_delete(denominator); lmmc_decimal_delete(numerator); lmmc_decimal_delete(rate);
    }
#endif
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(half);
    lmmc_decimal_delete(seven); lmmc_decimal_delete(tiny);
    lmmc_decimal_delete(small); lmmc_decimal_delete(large);
    return 1;
}

static int invalid_and_range(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *zero = number("0"), *one = number("1"), *negative = number("-1");
    lmmc_decimal_t *two = number("2"), *infinity = number("Infinity");
    lmmc_decimal_t *huge = number("1e308"), *valid = number("0.3");
    lmmc_numeric_real_view_t bad = {one, zero};
    size_t out = 123;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(zero), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(negative), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(infinity), &out, &context).code == LMMC_NUMERIC_DOMAIN);
    CHECK(lmmc_numeric_rng_poisson_q(NULL, view(one), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(one), NULL, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, 0, view(negative), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(two), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, bad, &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(infinity), &out, &context).code == LMMC_NUMERIC_DOMAIN);
    CHECK(lmmc_numeric_rng_binomial_q(NULL, SIZE_MAX, view(one), &out, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, SIZE_MAX, view(one), NULL, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(huge), &out, &context).code == LMMC_NUMERIC_RANGE);
    CHECK(out == 123 && next_word(rng.rng, FIRST, &context));
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    context.max_coefficient_bits = 8;
    CHECK(lmmc_numeric_rng_poisson_q(rng.rng, view(one), &out, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, 100, view(valid), &out, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    CHECK(out == 123);
    context.max_coefficient_bits = SIZE_MAX;
    CHECK(next_word(rng.rng, FIRST, &context));
    CHECK(lmmc_numeric_rng_binomial_q(rng.rng, 8, view(valid), &out, &context).code == LMMC_NUMERIC_OK);
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(negative);
    lmmc_decimal_delete(two); lmmc_decimal_delete(infinity); lmmc_decimal_delete(huge); lmmc_decimal_delete(valid);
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
static lmmc_numeric_rng_status_t perform(unsigned task, lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t parameter, size_t *out, const lmmc_numeric_context_t *context) {
    return task ? lmmc_numeric_rng_binomial_q(rng, 1000000, parameter, out, context) :
        lmmc_numeric_rng_poisson_q(rng, parameter, out, context);
}
static int transactional_failures(void) {
    lmmc_numeric_context_t context, normal;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *parameters[] = {number("1000"), number("0.37")};
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    unsigned task, failure, point;
    size_t allocations, calls, out, expected;
    uint64_t expected_next, actual_next;
    CHECK(lmmc_numeric_context_init(&normal, 15));
    context = normal;
    context.allocator.user = &memory;
    context.allocator.allocate = allocate; context.allocator.deallocate = deallocate;
    context.work_user = &accounting; context.charge = charge;
    rng = lmmc_numeric_rng_create_q(42, &normal);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    for (task = 0; task != 2; ++task) {
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, 42, &normal).code == LMMC_NUMERIC_OK);
        memory.calls = 0; accounting.calls = 0;
        CHECK(perform(task, rng.rng, view(parameters[task]), &expected, &context).code == LMMC_NUMERIC_OK);
        CHECK(memory.live == 0);
        allocations = memory.calls; calls = accounting.calls;
        CHECK(allocations > 4 && calls > 4);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &expected_next, &normal).code == LMMC_NUMERIC_OK);
        for (failure = 0; failure != 2; ++failure) for (point = 0; point != 3; ++point) {
            size_t count = failure ? calls : allocations;
            size_t checkpoint = point == 0 ? 1 : point == 1 ? count / 2 : count;
            lmmc_numeric_rng_status_t result;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, 42, &normal).code == LMMC_NUMERIC_OK);
            memory.calls = 0; accounting.calls = 0;
            memory.fail_at = failure ? 0 : checkpoint;
            accounting.stop_at = failure ? checkpoint : 0;
            out = 123;
            result = perform(task, rng.rng, view(parameters[task]), &out, &context);
            CHECK(result.code == (failure ? LMMC_NUMERIC_INTERRUPTED : LMMC_NUMERIC_ALLOCATION_FAILURE));
            CHECK(failure ? result.status == 0 : (result.status & LMMC_DECIMAL_MALLOC_ERROR) != 0);
            CHECK(out == 123 && memory.live == 0);
            memory.fail_at = 0; accounting.stop_at = 0;
            /* Recover without reseeding: both the sample and next word must
             * match the successful call, even at the last failure checkpoint. */
            CHECK(perform(task, rng.rng, view(parameters[task]), &out, &context).code == LMMC_NUMERIC_OK);
            CHECK(out == expected && memory.live == 0);
            CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &actual_next, &normal).code == LMMC_NUMERIC_OK);
            CHECK(actual_next == expected_next);
        }
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(parameters[0]); lmmc_decimal_delete(parameters[1]);
    return 1;
}

int main(void) {
    return seeded_sequences() && full_size_and_ratios() && invalid_and_range() &&
        transactional_failures() ? 0 : 1;
}
