#include <lmmc/numeric.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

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
    lmmc_decimal_delete(expected);
    return ok && status == 0 && order == 0;
}

static lmmc_numeric_complex_result_t power(const char *a, const char *ad, const char *b, const char *bd,
                                           const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *values[4] = {number(a), ad ? number(ad) : NULL, number(b), bd ? number(bd) : NULL};
    lmmc_numeric_real_view_t base = {values[0], values[1]}, exponent = {values[2], values[3]};
    lmmc_numeric_complex_result_t result = lmmc_numeric_real_power_q(base, exponent, context);
    unsigned i;
    for (i = 0; i != 4; ++i) lmmc_decimal_delete(values[i]);
    return result;
}

static int fixture(const char *a, const char *ad, const char *b, const char *bd,
                   const char *re, const char *im, const lmmc_numeric_context_t *context) {
    lmmc_numeric_complex_result_t result = power(a, ad, b, bd, context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, re) && equal(result.imaginary, im));
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    return 1;
}

static int references(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 15));
    /* Independent fixtures: Python decimal at 340 digits, not LMMC. Compute
     * pi = 426880*sqrt(10005)/sum(k=0..25) [(-1)^k (6k)!
     * (13591409+545140134k)/((3k)!(k!)^3 640320^(3k))]. The Chudnovsky tail
     * of the sum is <2e-362; 340-digit arithmetic leaves >130 guard digits here.
     * Evaluate -cos(pi*(b-1)), -sin(pi*(b-1)) by factorial series until the
     * next term is <1e-330, then round ONCE to 15/100/200 digits HALF_EVEN.
     * The base -2 fixture multiplies by exp(b*ln(2)) before rounding.
     * Cube-root 2 uses exp(ln(2)/3). None use host binary floating point. */
    CHECK(fixture("-1", NULL, "0.999999999999999", NULL, "-1", "3.14159265358979e-15", &context));
    CHECK(fixture("-1", NULL, "1.00000000000000", NULL, "-1", "0", &context));
    CHECK(fixture("-1", NULL, "1.00000000000001", NULL, "-1", "-3.14159265358979e-14", &context));
    CHECK(fixture("-1", NULL, "1.00000000000002", NULL, "-1", "-6.28318530717959e-14", &context));
    CHECK(fixture("-2", NULL, "1.00000000000001", NULL, "-2.00000000000001", "-6.28318530717963e-14", &context));
    CHECK(fixture("2", NULL, "1", "3", "1.25992104989487", "0", &context));
    CHECK(fixture("8", NULL, "1", "3", "2", "0", &context));
    CHECK(fixture("2", "3", "-1", NULL, "1.5", "0", &context));
    CHECK(fixture("4", "9", "-1", "2", "1.5", "0", &context));
    CHECK(fixture("-8", NULL, "1", "3", "1", "1.73205080756888", &context));
    CHECK(fixture("-4", NULL, "1", "4", "1", "1", &context));
    CHECK(fixture("-4", NULL, "-1", "4", "0.5", "-0.5", &context));
    CHECK(fixture("-4", NULL, "1", "2", "0", "2", &context));
    CHECK(fixture("-4", NULL, "3", "2", "0", "-8", &context));
    CHECK(fixture("-4", NULL, "-1", "2", "0", "-0.5", &context));
    CHECK(fixture("-4", NULL, "-3", "2", "0", "0.125", &context));
    CHECK(fixture("-2", NULL, "3", NULL, "-8", "0", &context));
    CHECK(fixture("-2", NULL, "-3", NULL, "-0.125", "0", &context));
    CHECK(fixture("-2", NULL, "0", NULL, "1", "0", &context));
    CHECK(fixture("0", NULL, "1", "2", "0", "0", &context));
    /* These are exact modular identities, not epsilon-integrality cases.
     * 10^1000000 == 4 (mod 6); 3*10^1000000/(2*10^1000000) == 3/2. */
    context.max_coefficient_bits = 256;
    CHECK(fixture("1e1000000", NULL, "1", "1000000", "10", "0", &context));
    CHECK(fixture("8", NULL, "100000000000000000001", "300000000000000000003", "2", "0", &context));
    CHECK(fixture("8", NULL, "1e20", "300000000000000000000", "2", "0", &context));
    CHECK(fixture("-1", NULL, "1e1000000", NULL, "1", "0", &context));
    CHECK(fixture("-1", NULL, "1e1000000", "3", "-0.5", "-0.866025403784439", &context));
    CHECK(fixture("-1", NULL, "3e1000000", "2e1000000", "0", "-1", &context));
    CHECK(fixture("-1", NULL, "9007199254740993", NULL, "-1", "0", &context));
    CHECK(fixture("-1", NULL, "9007199254740992", NULL, "1", "0", &context));
    {
        lmmc_numeric_complex_result_t result = power("1e900000000000000000", NULL, "2", "3", &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0);
        CHECK(equal(result.real, "1e600000000000000000") && equal(result.imaginary, "0"));
        lmmc_decimal_delete(result.real);
        lmmc_decimal_delete(result.imaginary);
    }
    CHECK(fixture("-1e900000000000000000", NULL, "2", "3",
        "-5e599999999999999999", "8.66025403784439e599999999999999999", &context));
    CHECK(fixture("1e900000000000000000", NULL, "-2", "3", "1e-600000000000000000", "0", &context));
    CHECK(fixture("-1e-900000000000000000", NULL, "2", "3",
        "-5e-600000000000000001", "8.66025403784439e-600000000000000001", &context));
    CHECK(fixture("-4e800000000000000000", NULL, "1", "4",
        "1e200000000000000000", "1e200000000000000000", &context));
    /* Equality certificate scales exceed uint64, while each result fits. */
    CHECK(fixture("1e820000000000000000", NULL, "40", "41",
        "1e800000000000000000", "0", &context));
    context.max_coefficient_bits = SIZE_MAX;
    CHECK(lmmc_decimal_context_set_precision(&context.decimal, 100));
    CHECK(fixture("-1", NULL, "1.00000000000001", NULL,
        "-0.9999999999999999999999999995065197799455320690582754500467795644984827118198106072982910647741963301",
        "-3.141592653589793238462643382762731606192172396450500569882089646002835051293352312895312892956048086e-14", &context));
    CHECK(lmmc_decimal_context_set_precision(&context.decimal, 200));
    CHECK(fixture("-1", NULL, "1.00000000000001", NULL,
        "-0.99999999999999999999999999950651977994553206905827545004677956449848271181981060729829106477419633008011669210519588776339166538059610369254208124566005025300756332110886757205572284213940238121032244",
        "-3.1415926535897932384626433827627316061921723964505005698820896460028350512933523128953128929560480861665048290497571676202110733066947964462932427261910933131979956161680234513769972875197024783565143e-14", &context));
    return 1;
}

static int rounding_and_range(void) {
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    static const char *const ties[] = {"2", "1", "2", "1", "2", "1", "2", "1", "1"};
    static const char *const negative[] = {"-0.7", "-0.6", "-0.6", "-0.7", "-0.7", "-0.7", "-0.7", "-0.6", "-0.6"};
    lmmc_numeric_context_t context;
    lmmc_numeric_complex_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 1));
    for (i = 0; i != sizeof(modes) / sizeof(modes[0]); ++i) {
        context.decimal.round = modes[i];
        CHECK(fixture("9", NULL, "0.5", NULL, "3", "0", &context));
        CHECK(fixture("81", NULL, "0.25", NULL, "3", "0", &context));
        CHECK(fixture("2.25", NULL, "0.5", NULL, ties[i], "0", &context));
        CHECK(fixture("-2.25", NULL, "0.5", NULL, "0", ties[i], &context));
        CHECK(fixture("-2.25", NULL, "-0.5", NULL, "0", negative[i], &context));
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.round = LMMC_DECIMAL_ROUND_DOWN;
    CHECK(fixture("-1", NULL, "1.00000000000001", NULL, "-0.999999999999999", "-3.14159265358979e-14", &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture("-1", NULL, "1.00000000000001", NULL, "-1", "-3.14159265358980e-14", &context));
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    result = power("10", NULL, "3", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_OVERFLOW));
    CHECK(!result.real && !result.imaginary);
    result = power("10", NULL, "-5", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(!result.real && !result.imaginary);
    result = power("10", NULL, "-3", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == LMMC_DECIMAL_SUBNORMAL);
    CHECK(equal(result.real, "0.001") && equal(result.imaginary, "0"));
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    CHECK(lmmc_decimal_context_set_clamp(&context.decimal, 1));
    result = power("1e1", NULL, "2", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_CLAMPED));
    CHECK(equal(result.real, "100") && lmmc_decimal_exponent(result.real) == 0);
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    result = power("0", NULL, "0", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = power("-0", NULL, "-1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = power("2", NULL, "1", "0", &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.real && !result.imaginary);
    context.max_coefficient_bits = 2;
    result = power("-2", NULL, "0.5", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.real && !result.imaginary);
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
typedef struct work { size_t calls, stop_at; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    (void)steps;
    return ++state->calls != state->stop_at;
}

static int ownership_and_faults(void) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *base = number("-1"), *exponent = number("1.00000000000001");
    lmmc_numeric_real_view_t a = {base, NULL}, b = {exponent, NULL};
    const uint64_t before_a = lmmc_decimal_hash_representation(base);
    const uint64_t before_b = lmmc_decimal_hash_representation(exponent);
    lmmc_numeric_complex_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0};
    size_t allocations, steps, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    result = lmmc_numeric_real_power_q(a, b, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.real && result.imaginary && state.live != 0);
    CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    allocations = state.calls;
    steps = accounting.calls;
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    CHECK(state.live == 0 && allocations > 16 && steps > 16);
    /* Sample the whole adaptive computation, then every checkpoint in its
     * final two-component publication. The small exact-phase path is tested
     * exhaustively below, keeping the C consumer bounded in runtime. */
    for (i = 1; i <= allocations; i += i < allocations - 16 ? (allocations - 16 - i) / 31 + 1 : 1) {
        state.calls = 0;
        state.fail_at = i;
        result = lmmc_numeric_real_power_q(a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.real && !result.imaginary && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 1; i <= steps; i += i < steps - 16 ? (steps - 16 - i) / 31 + 1 : 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = lmmc_numeric_real_power_q(a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.real && !result.imaginary && state.live == 0);
    }
    accounting.stop_at = 0;
    CHECK(lmmc_decimal_hash_representation(base) == before_a && lmmc_decimal_hash_representation(exponent) == before_b);
    lmmc_decimal_delete(exponent);
    exponent = number("0.5");
    b.numerator = exponent;
    state.calls = 0;
    result = lmmc_numeric_real_power_q(a, b, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, "0") && equal(result.imaginary, "1") && result.status == 0);
    allocations = state.calls;
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    for (i = 1; i <= allocations; ++i) {
        state.calls = 0;
        state.fail_at = i;
        result = lmmc_numeric_real_power_q(a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.real && !result.imaginary && state.live == 0);
    }
    lmmc_decimal_delete(base);
    lmmc_decimal_delete(exponent);
    base = number("-4e800000000000000000");
    exponent = number("0.25");
    a.numerator = base;
    b.numerator = exponent;
    context.max_coefficient_bits = 256;
    state.fail_at = 0;
    state.calls = 0;
    accounting.calls = 0;
    result = lmmc_numeric_real_power_q(a, b, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0);
    CHECK(equal(result.real, "1e200000000000000000") && equal(result.imaginary, "1e200000000000000000"));
    allocations = state.calls;
    steps = accounting.calls;
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    CHECK(state.live == 0 && allocations > 24 && steps > 24);
    /* Exercise scale certificates and component squaring, including the last
     * eight allocation/cancellation checkpoints at atomic publication. */
    for (i = 0; i != 24; ++i) {
        state.calls = 0;
        state.fail_at = i < 16 ? 1 + i * ((allocations - 9) / 16) : allocations - 7 + i - 16;
        result = lmmc_numeric_real_power_q(a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.real && !result.imaginary && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 0; i != 24; ++i) {
        accounting.calls = 0;
        accounting.stop_at = i < 16 ? 1 + i * ((steps - 9) / 16) : steps - 7 + i - 16;
        result = lmmc_numeric_real_power_q(a, b, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.real && !result.imaginary && state.live == 0);
    }
    CHECK(equal(base, "-4e800000000000000000") && equal(exponent, "0.25"));
    lmmc_decimal_delete(base);
    lmmc_decimal_delete(exponent);
    return 1;
}

int main(void) {
    return references() && rounding_and_range() && ownership_and_faults() ? 0 : 1;
}
