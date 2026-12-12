#include <lmmc/numeric_random.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)
#define SEED UINT64_C(0x0123456789abcdef)
#define FIRST UINT64_C(0xa2c2a42038d4ec3d)

static lmmc_decimal_t *number(const char *text) {
    uint32_t flags = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &flags);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &flags) || flags) abort();
    return value;
}
static int order(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    int result = 2;
    uint32_t flags = 0;
    if (!lmmc_decimal_order_q(&result, a, b, &flags) || flags) abort();
    return result;
}
static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    int result = order(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return result;
}
static lmmc_numeric_real_view_t view(const lmmc_decimal_t *value) {
    lmmc_numeric_real_view_t result = {value, NULL};
    return result;
}
static lmmc_numeric_result_t sample(unsigned family, lmmc_numeric_rng_t *rng,
    lmmc_numeric_real_view_t first, lmmc_numeric_real_view_t second,
    const lmmc_numeric_context_t *context) {
    switch (family) {
    case 0: return lmmc_numeric_rng_normal_q(rng, first, second, context);
    case 1: return lmmc_numeric_rng_exponential_q(rng, second, context);
    case 2: return lmmc_numeric_rng_gamma_q(rng, first, second, context);
    case 3: return lmmc_numeric_rng_beta_q(rng, first, second, context);
    case 4: return lmmc_numeric_rng_chi_squared_q(rng, second, context);
    case 5: return lmmc_numeric_rng_student_t_q(rng, second, context);
    default: return lmmc_numeric_rng_f_q(rng, first, second, context);
    }
}

/* Independent mpmath, 260 decimal digits: SplitMix64/xoshiro256** words,
 * full-word rejection modulo 10^19 (last block shorter), followed by exact
 * (M+1/2)/10^(p+16). Polar x*sqrt(-2*log(r)/r), then the original
 * Marsaglia-Tsang acceptance formula and Gamma boost identity. The reference
 * evaluates ordinary mathematical expressions, not the production series,
 * logarithmic clipping, normalization or limiting branches.
 * Parameters: mean=1/3, shape=2/3, scale/rate/df=7/5. */
static const struct { const char *value; uint64_t next; } references[2][7] = {
    {
        {"-1.29202622807208", UINT64_C(13086776817198750337)},
        {"1.25396629311263", UINT64_C(7088239201150201886)},
        {"0.372757230278806", UINT64_C(17720311894835865955)},
        {"0.0818173597700991", UINT64_C(1940808327524255886)},
        {"0.566340297402088", UINT64_C(17720311894835865955)},
        {"-2.41841194086287", UINT64_C(7734768162860382805)},
        {"0.1149676986917", UINT64_C(3815963411738557552)}
    }, {
        {"-0.4286438523044589072611563467728412690242366988507841938712877288892117582562327590454546566826246622", UINT64_C(11203178945247911528)},
        {"1.253966293112625492996347940089707076892534333439118362868195092316533731921720062600638424799283069", UINT64_C(17910206005726580071)},
        {"1.084876930942620369917310908373222617599554674895159360433493838860052231434516998766320610960574868", UINT64_C(17126756643570737019)},
        {"0.3365350387551719923709105647878835052080243299688792872623455953797128174325480796998109757565822773", UINT64_C(1439135201902179739)},
        {"1.601774615969599374216433803965942469436812788341775006385288766146195421671947812563383551789051717", UINT64_C(17126756643570737019)},
        {"-0.3624359790276044562659941653390550746578338390835185803353736369523161927258380843072132279309183663", UINT64_C(1884365914635788884)},
        {"0.6873187179843827990200388013021025120539765135104227059064023005698204742405697668659262767132889215", UINT64_C(1884365914635788884)}
    }
};

static int fixed_references(void) {
    static const char *directed[7][2] = {
        {"-1.29202622807209", "-1.29202622807208"},
        {"1.25396629311262", "1.25396629311263"},
        {"0.372757230278805", "0.372757230278806"},
        {"0.081817359770099", "0.0818173597700991"},
        {"0.566340297402088", "0.566340297402089"},
        {"-2.41841194086288", "-2.41841194086287"},
        {"0.1149676986917", "0.114967698691701"}
    };
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *one = number("1.00"), *two = number("2.00"), *three = number("3.00");
    lmmc_decimal_t *seven = number("7.000"), *five = number("5.0");
    uint64_t hashes[5], word;
    lmmc_decimal_t *inputs[] = {one, two, three, seven, five};
    unsigned p, f, rounding, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK && rng.rng);
    for (i = 0; i != 5; ++i) hashes[i] = lmmc_decimal_hash_representation(inputs[i]);
    for (p = 0; p != 2; ++p) for (f = 0; f != 7; ++f) {
        lmmc_numeric_real_view_t a = {f == 0 ? one : two, three}, b = {seven, five};
        lmmc_numeric_result_t result;
        CHECK(lmmc_numeric_context_init(&context, p ? 100 : 15));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        result = sample(f, rng.rng, a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(equal(result.value, references[p][f].value));
        CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        lmmc_decimal_delete(result.value);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK);
        CHECK(word == references[p][f].next);
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (rounding = 0; rounding != 2; ++rounding) for (f = 0; f != 7; ++f) {
        lmmc_numeric_real_view_t a = {f == 0 ? one : two, three}, b = {seven, five};
        lmmc_numeric_result_t result;
        context.decimal.round = rounding ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        result = sample(f, rng.rng, a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(equal(result.value, directed[f][rounding]));
        lmmc_decimal_delete(result.value);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK);
        CHECK(word == references[0][f].next);
    }
    for (i = 0; i != 5; ++i) {
        CHECK(lmmc_decimal_hash_representation(inputs[i]) == hashes[i]);
        lmmc_decimal_delete(inputs[i]);
    }
    lmmc_numeric_rng_delete(rng.rng);
    return 1;
}

static int large_shape_reference(void) {
    static const char *expected[] = {
        "0.998203942045008",
        "0.9990823280776334858803972167656454951911214561400485555238967964222592868258491429632959413848078106"
    };
    static const uint64_t next[] = {UINT64_C(1120678062349637716), UINT64_C(6536680887238042398)};
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *shape = number("1e6"), *scale = number("1e-6");
    unsigned p;
    uint64_t word;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(7, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    /* Seed 7 at p15 misses the squeeze: x=-1.79680087073145798...,
     * U=0.827814597643809666.... The independent 260-digit expression
     * x*x/2+d*(1-v+log(v)) accepts the first candidate. */
    for (p = 0; p != 2; ++p) {
        lmmc_numeric_result_t result;
        CHECK(lmmc_numeric_context_init(&context, p ? 100 : 15));
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, 7, &context).code == LMMC_NUMERIC_OK);
        result = lmmc_numeric_rng_gamma_q(rng.rng, view(shape), view(scale), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, expected[p]));
        lmmc_decimal_delete(result.value);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK && word == next[p]);
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(shape); lmmc_decimal_delete(scale);
    return 1;
}

static int extremes(void) {
    static const char *tiny[] = {"5e-324", "1e-308", "0.001"};
    lmmc_numeric_context_t context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *zero = number("0"), *one = number("1"), *two = number("2");
    lmmc_decimal_t *large = number("1e308"), *small = number("1e-308");
    lmmc_decimal_t *bottom = number("1e-999999999999999999"), *top = number("1e999999999999999999");
    lmmc_numeric_real_view_t subglobal = {bottom, top};
    lmmc_numeric_result_t result;
    unsigned p, i, j;
    uint64_t word;
    CHECK(lmmc_numeric_context_init(&context, 15));
    rng = lmmc_numeric_rng_create_q(SEED, &context);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    for (p = 0; p != 2; ++p) {
        CHECK(lmmc_numeric_context_init(&context, p ? 100 : 15));
        for (i = 0; i != 3; ++i) {
            lmmc_decimal_t *shape = number(tiny[i]);
            for (j = 0; j != 3; ++j) {
                lmmc_numeric_real_view_t a = j == 2 ? view(two) : view(shape);
                lmmc_numeric_real_view_t b = j == 0 ? view(shape) : j == 1 ? view(two) : view(shape);
                CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
                result = lmmc_numeric_rng_beta_q(rng.rng, a, b, &context);
                CHECK(result.code == LMMC_NUMERIC_OK && result.value);
                CHECK(order(result.value, zero) >= 0 && order(result.value, one) <= 0);
                lmmc_decimal_delete(result.value);
            }
            if (i < 2) {
                result = lmmc_numeric_rng_chi_squared_q(rng.rng, view(shape), &context);
                CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0"));
                CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
                lmmc_decimal_delete(result.value);
            }
            lmmc_decimal_delete(shape);
        }
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        result = lmmc_numeric_rng_gamma_q(rng.rng, view(large), view(small), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1"));
        lmmc_decimal_delete(result.value);
        result = lmmc_numeric_rng_gamma_q(rng.rng, view(large), view(large), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1e616"));
        lmmc_decimal_delete(result.value);
        result = lmmc_numeric_rng_beta_q(rng.rng, subglobal, subglobal, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(order(result.value, zero) >= 0 && order(result.value, one) <= 0);
        lmmc_decimal_delete(result.value);
        result = lmmc_numeric_rng_chi_squared_q(rng.rng, subglobal, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0"));
        CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
        lmmc_decimal_delete(result.value);
        result = lmmc_numeric_rng_f_q(rng.rng, subglobal, view(two), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0"));
        lmmc_decimal_delete(result.value);
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        result = lmmc_numeric_rng_student_t_q(rng.rng, subglobal, &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK && word == FIRST);
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.emax = 20; context.decimal.emin = -20;
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    result = lmmc_numeric_rng_gamma_q(rng.rng, view(large), view(small), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0.999999999999999"));
    lmmc_decimal_delete(result.value);
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_normal_q(rng.rng, view(one), subglobal, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "0.999999999999999"));
    lmmc_decimal_delete(result.value);
    context.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
    result = lmmc_numeric_rng_gamma_q(rng.rng, view(large), view(large), &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_OVERFLOW));
    CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK && word == FIRST);
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    result = lmmc_numeric_rng_exponential_q(rng.rng, view(large), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1e-34"));
    CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
    lmmc_decimal_delete(result.value);
    result = lmmc_numeric_rng_gamma_q(rng.rng, subglobal, view(one), &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1e-34"));
    CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
    lmmc_decimal_delete(result.value);
    for (i = 0; i != 2; ++i) {
        context.decimal.round = i ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &context).code == LMMC_NUMERIC_OK);
        result = lmmc_numeric_rng_normal_q(rng.rng, view(zero), subglobal, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value &&
            equal(result.value, i ? "-0" : "-1e-34") && lmmc_decimal_sign(result.value));
        CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
        lmmc_decimal_delete(result.value);
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(two);
    lmmc_decimal_delete(large); lmmc_decimal_delete(small);
    lmmc_decimal_delete(bottom); lmmc_decimal_delete(top);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *h = user;
    void *result;
    if (++h->calls == h->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++h->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *h = user;
    if (value) { --h->live; free(value); }
}
typedef struct work { size_t calls, stop_at; } work;
static int charge(void *user, size_t count) {
    work *w = user;
    (void)count;
    return ++w->calls != w->stop_at;
}

static int recovery(void) {
    lmmc_numeric_context_t normal, context;
    lmmc_numeric_rng_result_t rng;
    lmmc_decimal_t *one = number("1"), *two = number("2"), *zero = number("0"), *negative = number("-1");
    heap memory = {0, 0, 0};
    work accounting = {0, 0};
    unsigned family, kind, i;
    uint64_t word;
    CHECK(lmmc_numeric_context_init(&normal, 15));
    context = normal;
    context.allocator.user = &memory; context.allocator.allocate = allocate; context.allocator.deallocate = deallocate;
    context.work_user = &accounting; context.charge = charge;
    rng = lmmc_numeric_rng_create_q(SEED, &normal);
    CHECK(rng.code == LMMC_NUMERIC_OK);
    for (family = 0; family != 7; ++family) {
        lmmc_numeric_result_t result;
        size_t counts[2];
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        memory.calls = accounting.calls = 0;
        result = sample(family, rng.rng, view(one), view(two), &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value && memory.live > 0);
        counts[0] = memory.calls; counts[1] = accounting.calls;
        lmmc_decimal_delete(result.value);
        CHECK(memory.live == 0);
        for (kind = 0; kind != 2; ++kind) for (i = 0; i != 3; ++i) {
            const size_t point = i == 0 ? 1 : i == 1 ? counts[kind] / 2 : counts[kind];
            CHECK(point > 0);
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            memory.calls = accounting.calls = 0;
            memory.fail_at = kind ? 0 : point; accounting.stop_at = kind ? point : 0;
            result = sample(family, rng.rng, view(one), view(two), &context);
            CHECK(result.code == (kind ? LMMC_NUMERIC_INTERRUPTED : LMMC_NUMERIC_ALLOCATION_FAILURE));
            CHECK(!result.value && memory.live == 0);
            CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &normal).code == LMMC_NUMERIC_OK && word == FIRST);
            memory.fail_at = accounting.stop_at = 0;
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            result = sample(family, rng.rng, view(one), view(two), &context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.value);
            lmmc_decimal_delete(result.value);
            CHECK(memory.live == 0);
        }
        for (i = 0; i != 2; ++i) {
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            result = sample(family, rng.rng, view(one), view(i ? negative : zero), &normal);
            CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
            CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &normal).code == LMMC_NUMERIC_OK && word == FIRST);
            if (family == 2 || family == 3 || family == 6) {
                CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
                result = sample(family, rng.rng, view(i ? negative : zero), view(two), &normal);
                CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
                CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &normal).code == LMMC_NUMERIC_OK && word == FIRST);
            }
        }
        {
            lmmc_numeric_real_view_t invalid = {one, negative};
            CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
            result = sample(family, rng.rng, view(one), invalid, &normal);
            CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
            CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &normal).code == LMMC_NUMERIC_OK && word == FIRST);
        }
        CHECK(lmmc_numeric_rng_seed_q(rng.rng, SEED, &normal).code == LMMC_NUMERIC_OK);
        context.max_coefficient_bits = 16;
        result = sample(family, rng.rng, view(one), view(two), &context);
        CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value && memory.live == 0);
        CHECK(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &normal).code == LMMC_NUMERIC_OK && word == FIRST);
        context.max_coefficient_bits = SIZE_MAX;
    }
    lmmc_numeric_rng_delete(rng.rng);
    lmmc_decimal_delete(one); lmmc_decimal_delete(two); lmmc_decimal_delete(zero); lmmc_decimal_delete(negative);
    return 1;
}

int main(void) {
    return fixed_references() && large_shape_reference() && extremes() && recovery() ? 0 : 1;
}
