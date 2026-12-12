#include <lmmc/numeric.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    uint32_t status = 0;
    int order = 2;
    const int ok = value && lmmc_decimal_order_q(&order, value, expected, &status);
    const int sign = value && lmmc_decimal_sign(value) == lmmc_decimal_sign(expected);
    lmmc_decimal_delete(expected);
    return ok && sign && status == 0 && order == 0;
}

static lmmc_numeric_result_t call(lmmc_numeric_function_t function, const char *n,
                                  const char *d, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *numerator = number(n), *denominator = d ? number(d) : NULL;
    lmmc_numeric_real_view_t input = {numerator, denominator};
    lmmc_numeric_result_t result = lmmc_numeric_real_q(function, input, context);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return result;
}

static int fixture(lmmc_numeric_function_t function, const char *n, const char *d,
                   const char *expected, int exact, const lmmc_numeric_context_t *context) {
    lmmc_numeric_result_t result = call(function, n, d, context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, expected));
    CHECK(result.status == (exact ? 0 : (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED)));
    lmmc_decimal_delete(result.value);
    return 1;
}

/* Independent mpmath 1.3.0 values at 360 digits, exported at 350 digits and
 * rounded once with Python Decimal. The rational input is mpf(1)/3.
 * https://mpmath.org/doc/1.3.0/functions/expintegrals.html#error-functions */
static const struct reference {
    lmmc_numeric_function_t function;
    const char *n, *d, *p15, *p100;
} references[] = {
    {LMMC_NUMERIC_ERF, "1", NULL, "0.842700792949715",
     "0.8427007929497148693412206350826092592960669979663029084599378978347172540960108412619833253481448885"},
    {LMMC_NUMERIC_ERFC, "1", NULL, "0.157299207050285",
     "0.1572992070502851306587793649173907407039330020336970915400621021652827459039891587380166746518551115"},
    {LMMC_NUMERIC_ERF, "2", NULL, "0.995322265018953",
     "0.9953222650189527341620692563672529286108917970400600767383523262004372807199951773676290080196806805"},
    {LMMC_NUMERIC_ERFC, "2", NULL, "0.00467773498104727",
     "0.004677734981047265837930743632747071389108202959939923261647673799562719280004822632370991980319319512"},
    {LMMC_NUMERIC_ERF, "5", NULL, "0.999999999998463",
     "0.9999999999984625402055719651498116565146166211098819496852766200693120859440796086354413085352818561"},
    {LMMC_NUMERIC_ERFC, "5", NULL, "1.53745979442803e-12",
     "1.537459794428034850188343485383378890118050314723379930687914055920391364558691464718143859464188769e-12"},
    {LMMC_NUMERIC_ERF, "10", NULL, "1",
     "0.9999999999999999999999999999999999999999999979115124162374552429992137050422113884391818806788362730"},
    {LMMC_NUMERIC_ERFC, "10", NULL, "2.08848758376254e-45",
     "2.088487583762544757000786294957788611560818119321163727012213713938174695833440290610766384285723554e-45"},
    {LMMC_NUMERIC_ERF, "30", NULL, "1", "1"},
    {LMMC_NUMERIC_ERFC, "30", NULL, "2.56465620375611e-393",
     "2.564656203756111600033397277501447146548889722778617054122599586184238694779197350757455924600231926e-393"},
    {LMMC_NUMERIC_ERF, "1", "3", "0.362648111766063",
     "0.3626481117660629334081786401478658796921415903725372392400185940574592693607102820066494286377752688"},
    {LMMC_NUMERIC_ERFC, "1", "3", "0.637351888233937",
     "0.6373518882339370665918213598521341203078584096274627607599814059425407306392897179933505713622247312"},
    {LMMC_NUMERIC_ERF, "1e-100", NULL, "1.12837916709551e-100",
     "1.128379167095512573896158903121545171688101258657997713688171443421284936882986828973487320404214727e-100"},
    {LMMC_NUMERIC_ERFC, "1e-100", NULL, "1",
     "0.9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999"}
};

static int reference_values(void) {
    lmmc_numeric_context_t context;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i != sizeof(references) / sizeof(references[0]); ++i) {
        const struct reference *r = &references[i];
        CHECK(fixture(r->function, r->n, r->d, r->p15, 0, &context));
    }
    CHECK(lmmc_numeric_context_init(&context, 100));
    for (i = 0; i != sizeof(references) / sizeof(references[0]); ++i) {
        const struct reference *r = &references[i];
        CHECK(fixture(r->function, r->n, r->d, r->p100, 0, &context));
    }
    return 1;
}

static int endpoints_and_rounding(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_ERF, "0", NULL, "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-0", "3", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "0", NULL, "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-0", "3", "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1", NULL, "-0.842700792949715", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1", NULL, "1.84270079294971", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-2", NULL, "-0.995322265018953", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-2", NULL, "1.99532226501895", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "1e1000000", "3", "1", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1e1000000", NULL, "-1", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e1000000", NULL, "2", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "1e-1000000", NULL, "1.12837916709551e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1e-1000000", NULL, "-1.12837916709551e-1000000", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_ERF, "1", NULL, "0.842700792949714", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1", NULL, "-0.842700792949715", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1", NULL, "0.157299207050285", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "10", NULL, "2.08848758376254e-45", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "1e1000000", NULL, "0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e1000000", NULL, "1.99999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "9.99999999999999999e999999999999999999", "1",
                  "0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-9.99999999999999999e999999999999999999", "1",
                  "1.99999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1e-1000000", NULL, "0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e-1000000", NULL, "1", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ERF, "1", NULL, "0.842700792949715", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1", NULL, "-0.842700792949714", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1", NULL, "0.157299207050286", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "10", NULL, "2.08848758376255e-45", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-1e1000000", NULL, "-0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1e-1000000", NULL, "1", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e-1000000", NULL, "1.00000000000001", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "-9.99999999999999999e999999999999999999", "1",
                  "-0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-9.99999999999999999e999999999999999999", "1",
                  "2", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1e-999999999999999999", "1e1000",
                  "0.999999999999999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e-999999999999999999", "1e1000",
                  "1", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1e-999999999999999999", "1e1000",
                  "1", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e-999999999999999999", "1e1000",
                  "1.00000000000001", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1e-999999999999999999", "1e1000",
                  "1", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "-1e-999999999999999999", "1e1000",
                  "1", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 100));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_ERF, "1", NULL,
        "0.8427007929497148693412206350826092592960669979663029084599378978347172540960108412619833253481448884", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "10", NULL,
        "2.088487583762544757000786294957788611560818119321163727012213713938174695833440290610766384285723553e-45", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ERF, "1", NULL, references[0].p100, 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERFC, "10", NULL, references[7].p100, 0, &context));
    return 1;
}

static int failures(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    static const char *const invalid[] = {"NaN", "Infinity", "-Infinity"};
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i != sizeof(invalid) / sizeof(invalid[0]); ++i) {
        result = call(LMMC_NUMERIC_ERF, invalid[i], NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
        result = call(LMMC_NUMERIC_ERFC, invalid[i], NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    }
    result = call(LMMC_NUMERIC_ERFC, "1", "0", &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = call(LMMC_NUMERIC_ERF, "1", "0.5", &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    context.max_coefficient_bits = 2;
    result = call(LMMC_NUMERIC_ERFC, "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    context.max_coefficient_bits = SIZE_MAX;
    CHECK(fixture(LMMC_NUMERIC_ERFC, "1", NULL, references[1].p15, 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = call(LMMC_NUMERIC_ERF, "0.001", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    result = call(LMMC_NUMERIC_ERFC, "10", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    {
        static const int rounds[] = {
            LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
            LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR,
            LMMC_DECIMAL_ROUND_HALF_UP, LMMC_DECIMAL_ROUND_HALF_DOWN,
            LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
            LMMC_DECIMAL_ROUND_TRUNC
        };
        lmmc_decimal_t *tiny, *negative_tiny, *ten = number("10"), *rounded = number("0");
        char text[64];
        int clamp;
        CHECK(lmmc_numeric_context_init(&context, 15));
        snprintf(text, sizeof(text), "1e%" PRId64,
                 context.decimal.emin - context.decimal.precision + 1);
        tiny = number(text);
        snprintf(text, sizeof(text), "-1e%" PRId64,
                 context.decimal.emin - context.decimal.precision + 1);
        negative_tiny = number(text);
        for (clamp = 0; clamp != 2; ++clamp) {
            context.decimal.clamp = clamp;
            for (i = 0; i != sizeof(rounds) / sizeof(rounds[0]); ++i) {
                uint32_t status = 0;
                context.decimal.round = rounds[i];
                CHECK(lmmc_decimal_divide_q(rounded, tiny, ten, &context.decimal, &status));
                result = call(LMMC_NUMERIC_ERFC, "1e1000000", NULL, &context);
                CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
                CHECK(result.status == status && (status & LMMC_DECIMAL_UNDERFLOW));
                result = call(LMMC_NUMERIC_ERFC, "3e9", NULL, &context);
                CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
                CHECK(result.status == status);
                result = call(LMMC_NUMERIC_ERFC, "9.99999999999999999e999999999999999999", "1", &context);
                CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
                CHECK(result.status == status);
                result = call(LMMC_NUMERIC_ERF, "1e-999999999999999999", "1e1000", &context);
                CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
                CHECK(result.status == status);
                status = 0;
                CHECK(lmmc_decimal_divide_q(rounded, negative_tiny, ten, &context.decimal, &status));
                result = call(LMMC_NUMERIC_ERF, "-1e-999999999999999999", "1e1000", &context);
                CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
                CHECK(result.status == status && (status & LMMC_DECIMAL_UNDERFLOW));
            }
        }
        lmmc_decimal_delete(tiny);
        lmmc_decimal_delete(negative_tiny);
        lmmc_decimal_delete(ten);
        lmmc_decimal_delete(rounded);
    }
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *value;
    if (++state->calls == state->fail_at) return NULL;
    value = malloc(bytes);
    if (value) ++state->live;
    return value;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) {
        if (!state->live) abort();
        --state->live;
        free(value);
    }
}
typedef struct work { size_t calls, stop_at, steps; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    state->steps += steps;
    return ++state->calls != state->stop_at;
}

static int fault_case(const struct reference *r) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *numerator = number(r->n), *denominator = r->d ? number(r->d) : NULL;
    lmmc_numeric_real_view_t input = {numerator, denominator};
    const uint64_t before_n = lmmc_decimal_hash_representation(numerator);
    const uint64_t before_d = denominator ? lmmc_decimal_hash_representation(denominator) : 0;
    lmmc_numeric_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0, 0};
    size_t allocations, steps, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    result = lmmc_numeric_real_q(r->function, input, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, r->p15));
    CHECK(state.live != 0 && accounting.steps != 0);
    allocations = state.calls;
    steps = accounting.calls;
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    /* Sample adaptive stages and exhaust the final publication checkpoints. */
    for (i = 1; i <= allocations; i += allocations - i <= 16 ? 1 : (allocations - i - 16) / 15 + 1) {
        state.calls = 0;
        state.fail_at = i;
        result = lmmc_numeric_real_q(r->function, input, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.value && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 1; i <= steps; i += steps - i <= 16 ? 1 : (steps - i - 16) / 15 + 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = lmmc_numeric_real_q(r->function, input, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && state.live == 0);
    }
    accounting.stop_at = 0;
    result = lmmc_numeric_real_q(r->function, input, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, r->p15));
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    CHECK(lmmc_decimal_hash_representation(numerator) == before_n);
    CHECK(!denominator || lmmc_decimal_hash_representation(denominator) == before_d);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return 1;
}

int main(void) {
    return reference_values() && endpoints_and_rounding() && failures() &&
        fault_case(&references[10]) && fault_case(&references[7]) ? 0 : 1;
}
