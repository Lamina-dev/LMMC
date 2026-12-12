#include <lmmc/numeric_distribution.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

#define TINY "1e-999999999999999999"
#define TWICE_TINY "2e-999999999999999999"
#define DENOMINATOR "1e1000"

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}

static lmmc_numeric_result_t evaluate(lmmc_numeric_distribution_t family,
    lmmc_numeric_distribution_operation_t operation, const char *x, const char *xd,
    const char *a, const char *ad, const char *b, const char *bd,
    size_t count, size_t trials, size_t iterations, const lmmc_numeric_context_t *context) {
    const char *texts[] = {x, xd, a, ad, b, bd};
    lmmc_decimal_t *values[6];
    lmmc_numeric_distribution_request_t request;
    lmmc_numeric_result_t result;
    size_t i;
    for (i = 0; i < 6; ++i) values[i] = texts[i] ? number(texts[i]) : NULL;
    request.distribution = family;
    request.operation = operation;
    request.argument.numerator = values[0]; request.argument.denominator = values[1];
    request.first.numerator = values[2]; request.first.denominator = values[3];
    request.second.numerator = values[4]; request.second.denominator = values[5];
    request.count = count; request.trials = trials; request.maximum_iterations = iterations;
    result = lmmc_numeric_distribution_q(&request, context);
    for (i = 0; i < 6; ++i) lmmc_decimal_delete(values[i]);
    return result;
}

static int close_to(const lmmc_decimal_t *value, const char *reference,
    const char *tolerance, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *expected = number(reference), *error = number("0"), *bound = number(tolerance);
    uint32_t status = 0;
    int order = 2, ok = value != NULL;
    if (ok) ok = lmmc_decimal_subtract_q(error, value, expected, &context->decimal, &status) &&
        lmmc_decimal_abs_q(error, error, &context->decimal, &status) &&
        lmmc_decimal_abs_q(expected, expected, &context->decimal, &status) &&
        lmmc_decimal_multiply_q(bound, bound, expected, &context->decimal, &status) &&
        lmmc_decimal_order_q(&order, error, bound, &status) && order <= 0;
    lmmc_decimal_delete(expected); lmmc_decimal_delete(error); lmmc_decimal_delete(bound);
    return ok;
}

static int success(lmmc_numeric_result_t result, const char *reference,
    const char *tolerance, const lmmc_numeric_context_t *context) {
    CHECK(result.code == LMMC_NUMERIC_OK && result.value);
    CHECK(!(result.status & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW)));
    CHECK(close_to(result.value, reference, tolerance, context));
    lmmc_decimal_delete(result.value);
    return 1;
}

static int limits(void) {
    static const char *const student =
        "1.58113883008418966599944677221635926685977756966260841342875242639629721931961911067212405418965014759367364207642e-500000000000000500";
    lmmc_numeric_context_t context;
    size_t pass;
    for (pass = 0; pass < 2; ++pass) {
        const char *tolerance = pass ? "1e-94" : "2e-14";
        CHECK(lmmc_numeric_context_init(&context, pass ? 100 : 15));
        /* For t=10^(-1000000000000000999), Student f(0)=sqrt(t)/2
           times 1+O(t), from Gamma((t+1)/2)/(sqrt(pi*t)Gamma(t/2)). */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY,
            "0", NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 0, &context), student, tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_CUMULATIVE,
            "1", NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 10000, &context), "0.5", tolerance, &context));
        /* Gamma(t,1) at x=t: f=exp(t log t-t)/Gamma(1+t).
           ChiSquared(t) has shape=t/2 and scale=2, giving f(t)~1/2. */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_DENSITY,
            TINY, DENOMINATOR, TINY, DENOMINATOR, "1", NULL, 0, 0, 0, &context), "1", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_CHI_SQUARED, LMMC_NUMERIC_DIST_DENSITY,
            TINY, DENOMINATOR, TINY, DENOMINATOR, NULL, NULL, 0, 0, 0, &context), "0.5", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
            TINY, DENOMINATOR, TINY, DENOMINATOR, "1", NULL, 0, 0, 10000, &context), "1", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_CHI_SQUARED, LMMC_NUMERIC_DIST_CUMULATIVE,
            "1", NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 10000, &context), "1", tolerance, &context));
        /* B(t,2t)~3/(2t). Both tails retain their endpoint mass;
           the relative remainders are <32t(1+|log x|+|log(1-x)|). */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
            "0.25", NULL, TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 10000, &context),
            "0.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY,
            TINY, DENOMINATOR, TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 0, &context),
            "0.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE,
            "1", NULL, TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 10000, &context),
            "0.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_DENSITY,
            TINY, DENOMINATOR, TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 0, &context),
            "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", tolerance, &context));
        /* F(2,t), x=t has exact density 3^(-1-t/2). */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_DENSITY,
            TINY, DENOMINATOR, "2", NULL, TINY, DENOMINATOR, 0, 0, 0, &context),
            "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_CUMULATIVE,
            NULL, NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 10000, &context), "1", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_DENSITY,
            NULL, NULL, TINY, "1000", NULL, NULL, 1, 1000000, 0, &context),
            "1e-999999999999999996", tolerance, &context));
        /* Ordinary parameters must still reach the ordinary kernel:
           I_(1/2)(2,3)=6x^2-8x^3+3x^4=11/16. */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
            "0.5", NULL, "2", NULL, "3", NULL, 0, 0, 10000, &context), "0.6875", tolerance, &context));
    }
    return 1;
}

static int integrals(void) {
    lmmc_numeric_context_t context;
    size_t pass;
    for (pass = 0; pass < 2; ++pass) {
        const char *tolerance = pass ? "1e-94" : "2e-14";
        CHECK(lmmc_numeric_context_init(&context, pass ? 100 : 15));
        /* I_x(2,b)/b -> J_2(x)=-x-log(1-x), not an endpoint.
           b*(2/a+|log a|+|log(1-x)|+8) bounds the relative error.
           Constants below were evaluated with Python Decimal, prec=150. */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
            "0.5", NULL, "2", NULL, "1e-999999999999999990", NULL, 0, 0, 10000, &context),
            "1.9314718055994530941723212145817656807550013436025525412068000949339362196969471560586332699641868754200148102057e-999999999999999991",
            tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
            "0.9", NULL, "2", NULL, "1e-999999999999999990", NULL, 0, 0, 10000, &context),
            "1.4025850929940456840179914546843642076011014886287729760333279009675726096773524802359972050895982983419677840423e-999999999999999990",
            tolerance, &context));
        /* F(2,t), x=1: CDF=1-(t/(t+2))^(t/2).
           For t=10^-E, E=10^18+2, this is
           (t/2)*(E*log(10)+log(2)), relative error <t*(E+2).
           The logarithmic factor rescues an otherwise out-of-range t. */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE,
            "1", NULL, "2", NULL, TINY, "1000", 0, 0, 10000, &context),
            "1.15129254649702284465815441061620044252715825972783897965551550629268690793234414583226802320699898720991276060895e-999999999999999984",
            tolerance, &context));
    }
    return 1;
}

static int inverses(void) {
    lmmc_numeric_context_t context;
    size_t pass;
    for (pass = 0; pass < 2; ++pass) {
        const char *tolerance = pass ? "1e-94" : "2e-14";
        CHECK(lmmc_numeric_context_init(&context, pass ? 100 : 15));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_QUANTILE,
            "0.5", NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 10000, &context), "0", "0", &context));
        /* At the exact limiting mass, the root-location bound is
           |logit(x_beta)|<32(a+b), rather than merely a flat residual. */
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_QUANTILE,
            "2", "3", TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 10000, &context), "0.5", tolerance, &context));
        CHECK(success(evaluate(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_QUANTILE,
            "2", "3", TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 10000, &context), "2", tolerance, &context));
    }
    return 1;
}

static int failures(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    CHECK(lmmc_numeric_context_init(&context, 100));
    result = evaluate(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_DENSITY,
        NULL, NULL, TINY, DENOMINATOR, NULL, NULL, 1, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_UNDERFLOW));
    result = evaluate(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_DENSITY,
        "0", NULL, "1", NULL, TINY, DENOMINATOR, 0, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_OVERFLOW));
    result = evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "0.5", NULL, "2", NULL, "1e-999999999999999990", NULL, 0, 0, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "0.5", NULL, "-1", NULL, TINY, DENOMINATOR, 0, 0, 10000, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1", NULL, TINY, DENOMINATOR, "0", NULL, 0, 0, 10000, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_QUANTILE,
        "1", NULL, TINY, DENOMINATOR, TWICE_TINY, DENOMINATOR, 0, 0, 10000, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    context.decimal.emin = -100;
    result = evaluate(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY,
        "0", NULL, TINY, DENOMINATOR, NULL, NULL, 0, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_UNDERFLOW));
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
    if (value) { if (!state->live) abort(); --state->live; free(value); }
}
typedef struct work { size_t calls, stop_at; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    (void)steps;
    return ++state->calls != state->stop_at;
}

static int recovery(void) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *x = number("0"), *n = number(TINY), *d = number(DENOMINATOR);
    const uint64_t before_n = lmmc_decimal_hash_representation(n), before_d = lmmc_decimal_hash_representation(d);
    lmmc_numeric_distribution_request_t request = {LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY,
        {x, NULL}, {n, d}, {NULL, NULL}, 0, 0, 0};
    lmmc_numeric_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0};
    size_t allocations, calls, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state; context.allocator.allocate = allocate; context.allocator.deallocate = deallocate;
    context.work_user = &accounting; context.charge = charge;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && state.live && accounting.calls);
    allocations = state.calls; calls = accounting.calls;
    lmmc_decimal_delete(result.value); CHECK(!state.live);
    for (i = 1; i <= allocations; i += allocations - i <= 8 ? 1 : (allocations - i - 8) / 8 + 1) {
        state.calls = 0; state.fail_at = i;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.value && !state.live);
    }
    state.fail_at = 0;
    for (i = 1; i <= calls; i += calls - i <= 8 ? 1 : (calls - i - 8) / 8 + 1) {
        accounting.calls = 0; accounting.stop_at = i;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && !state.live);
    }
    accounting.stop_at = 0; context.max_coefficient_bits = 8;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value && !state.live);
    context.max_coefficient_bits = SIZE_MAX;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value);
    lmmc_decimal_delete(result.value);
    CHECK(!state.live && lmmc_decimal_hash_representation(n) == before_n && lmmc_decimal_hash_representation(d) == before_d);
    lmmc_decimal_delete(x); lmmc_decimal_delete(n); lmmc_decimal_delete(d);
    return 1;
}

int main(void) {
    return limits() && integrals() && inverses() && failures() && recovery() ? 0 : 1;
}
