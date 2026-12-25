#include <lmmc/numeric_ode.h>
#include <lmmc/decimal_compare.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_numeric_ode_request_t request;
    lmmc_decimal_t *owned[32];
    size_t owned_count;
    const lmmc_decimal_t *state[2];
    const lmmc_decimal_t *times[8];
    lmmc_decimal_t *three;
    const lmmc_decimal_t *endpoint;
    size_t calls, fail_at, cancel_at;
    lmmc_numeric_code_t failure;
    int equation, cancelled, saw_endpoint;
} fixture;

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}

static int compare(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t status = 0;
    int order = 2;
    if (!a || !b || !lmmc_decimal_order_q(&order, a, b, &status) || status) abort();
    return order;
}

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    const int ok = value && compare(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return ok;
}

static lmmc_decimal_t *own(fixture *f, const char *text) {
    lmmc_decimal_t *value = number(text);
    if (f->owned_count == sizeof(f->owned) / sizeof(f->owned[0])) abort();
    f->owned[f->owned_count++] = value;
    return value;
}

static int charge(void *user, size_t steps) {
    fixture *f = (fixture *)user;
    (void)steps;
    return !f->cancelled;
}

static lmmc_numeric_code_t rhs(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    fixture *f = (fixture *)user;
    uint32_t status = 0;
    size_t i;
    int ok = 1;
    ++f->calls;
    if (f->endpoint && compare(time, f->endpoint) == 0) f->saw_endpoint = 1;
    for (i = 0; i < dimension; ++i) {
        if (f->equation == 0) {
            ok = lmmc_decimal_copy_q(output[i], state[i], &status);
        } else if (f->equation == 1) {
            /* y'=-y^2/3, y(0)=3: y(t)=3/(1+t). */
            ok = lmmc_decimal_multiply_q(output[i], state[i], state[i], &context->decimal, &status) &&
                lmmc_decimal_divide_q(output[i], output[i], f->three, &context->decimal, &status) &&
                lmmc_decimal_minus_q(output[i], output[i], &context->decimal, &status);
        } else {
            ok = lmmc_decimal_set_i64_q(output[i], f->equation == 2 ? (int64_t)i + 1 : 0,
                &context->decimal, &status);
        }
        if (!ok) return LMMC_NUMERIC_ALLOCATION_FAILURE;
        /* Fail after writing only the first component. */
        if (f->fail_at == f->calls) return f->failure;
    }
    if (f->cancel_at == f->calls) f->cancelled = 1;
    return status & LMMC_DECIMAL_ERRORS ? LMMC_NUMERIC_DOMAIN : LMMC_NUMERIC_OK;
}

static void init(fixture *f, lmmc_numeric_ode_method_t method, int precision, const char *step) {
    memset(f, 0, sizeof(*f));
    if (!lmmc_numeric_context_init(&f->context, precision)) abort();
    f->request.method = method;
    f->request.dimension = 1;
    f->request.initial_time = own(f, "0");
    f->state[0] = own(f, "1");
    f->request.initial_state = f->state;
    f->request.times = f->times;
    f->request.options.initial_step = own(f, step);
    f->request.options.minimum_step = own(f, "0");
    f->request.options.maximum_step = f->request.options.initial_step;
    f->request.options.absolute_tolerance = own(f, "1e-12");
    f->request.options.relative_tolerance = own(f, "0");
    f->request.options.maximum_steps = 100000;
    f->request.options.maximum_newton_iterations = 12;
    f->request.rhs = rhs;
    f->request.user = f;
    f->three = own(f, "3");
    f->failure = LMMC_NUMERIC_DOMAIN;
}

static void grid(fixture *f, const char *const *times, size_t count) {
    size_t i;
    f->request.time_count = count;
    for (i = 0; i < count; ++i) f->times[i] = own(f, times[i]);
}

static void clear(fixture *f) {
    size_t i;
    for (i = 0; i < f->owned_count; ++i) lmmc_decimal_delete(f->owned[i]);
}

static lmmc_decimal_t *error(const lmmc_decimal_t *value, const char *reference) {
    lmmc_decimal_t *expected = number(reference), *out = number("0");
    lmmc_numeric_context_t context;
    uint32_t status = 0;
    if (!value || !lmmc_numeric_context_init(&context, 100) ||
        !lmmc_decimal_subtract_q(out, value, expected, &context.decimal, &status) ||
        !lmmc_decimal_abs_q(out, out, &context.decimal, &status)) abort();
    lmmc_decimal_delete(expected);
    return out;
}

static int near(const lmmc_decimal_t *value, const char *reference, const char *bound) {
    lmmc_decimal_t *difference = error(value, reference), *limit = number(bound);
    const int ok = compare(difference, limit) < 0;
    lmmc_decimal_delete(difference);
    lmmc_decimal_delete(limit);
    return ok;
}

static const char *const exponential[] = {
    "1",
    "1.284025416687741484073420568062436458336280865281463089217507",
    "1.648721270700128146848650787814163571653776100710148011575079",
    "2.117000016612674668545369819837095610134491584702403421779134",
    "2.718281828459045235360287471352662497757247093699959574966968"
};

static lmmc_numeric_code_t second_component(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    uint32_t status = 0;
    (void)time; (void)user; (void)context;
    if (dimension != 2) return LMMC_NUMERIC_INVALID_ARGUMENT;
    return lmmc_decimal_copy_q(output[0], state[1], &status) ? LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static lmmc_numeric_code_t component_product(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    uint32_t status = 0;
    (void)time; (void)user;
    if (dimension != 2) return LMMC_NUMERIC_INVALID_ARGUMENT;
    return lmmc_decimal_multiply_q(output[0], state[0], state[1], &context->decimal, &status)
        ? LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static int dense_events(void) {
    fixture f;
    const char *times[] = {"0", "0.25", "0.25", "0.75", "1"};
    lmmc_numeric_ode_result_t result;
    init(&f, LMMC_NUMERIC_ODE_CASH_KARP, 30, "1");
    f.equation = 2;
    f.request.dimension = 2;
    f.state[1] = own(&f, "-1");
    grid(&f, times, 5);
    f.request.options.maximum_steps = 1;
    f.request.dense_output = 1;
    f.request.event = second_component;
    f.request.event_direction = 1;
    f.request.terminal = 1;
    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ODE_EVENT);
    CHECK(result.accepted_steps == 1 && result.samples == 3 && result.events == 1);
    CHECK(equal(lmmc_numeric_ode_sample_value(result.solution, 2, 1), "-0.5"));
    CHECK(equal(lmmc_numeric_ode_event_time(result.solution, 0), "0.5"));
    CHECK(equal(lmmc_numeric_ode_event_value(result.solution, 0, 0), "1.5"));
    CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "0"));
    CHECK(!lmmc_numeric_ode_event_time(result.solution, 1));
    CHECK(!lmmc_numeric_ode_event_value(result.solution, 0, 2));
    lmmc_numeric_ode_solution_delete(result.solution);
    f.request.event_direction = -1;
    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.events == 0 && result.samples == 5);
    CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "1"));
    lmmc_numeric_ode_solution_delete(result.solution);
    f.state[0] = own(&f, "-0.25");
    f.request.event = component_product;
    f.request.event_direction = 1;
    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ODE_EVENT);
    CHECK(result.events == 1 && result.samples == 3 && equal(lmmc_numeric_ode_last_time(result.solution), "0.5"));
    lmmc_numeric_ode_solution_delete(result.solution);
    f.request.event_direction = -1;
    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ODE_EVENT);
    CHECK(result.events == 1 && result.samples == 3 && equal(lmmc_numeric_ode_last_time(result.solution), "0.25"));
    CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "-0.5"));
    lmmc_numeric_ode_solution_delete(result.solution);
    clear(&f);
    return 1;
}

static int sampled_grids(void) {
    static const int precision[] = {15, 60};
    static const char *const times[] = {"0", "0.25", "0.5", "0.75", "1"};
    static const char *const bounds[] = {"0.014", "3e-10", "1e-11"};
    size_t p, m, i;
    /* References are the exponential series, independent of the ODE tableau. */
    for (p = 0; p < 2; ++p) for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, precision[p], "0.01");
        grid(&f, times, 5);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ODE_COMPLETE);
        CHECK(result.solution && result.samples == 5 && result.accepted_steps >= 100);
        for (i = 0; i < 5; ++i) {
            CHECK(equal(lmmc_numeric_ode_sample_time(result.solution, i), times[i]));
            CHECK(near(lmmc_numeric_ode_sample_value(result.solution, i, 0), exponential[i], bounds[m]));
        }
        CHECK(equal(f.state[0], "1") && equal(f.request.initial_time, "0"));
        CHECK(!lmmc_numeric_ode_sample_value(result.solution, 5, 0));
        CHECK(!lmmc_numeric_ode_sample_value(result.solution, 0, 1));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int order_and_tableau(void) {
    static const char *const times[] = {"1"};
    static const char *const steps[] = {"0.1", "0.05"};
    static const char *const lower[] = {"1.8", "14", "25"};
    static const char *const upper[] = {"2.1", "18", "40"};
    /* One step at h=1: Euler 2, RK4 65/24, Cash-Karp 6523/2400.
     * The latter is P5(1)+1/800, not the embedded fourth-order polynomial. */
    static const char *const numerator[] = {"2", "65", "6523"};
    static const char *const denominator[] = {"1", "24", "2400"};
    size_t m, h;
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        lmmc_decimal_t *errors[2], *ratio = number("0"), *lo = number(lower[m]), *hi = number(upper[m]);
        uint32_t status = 0;
        for (h = 0; h < 2; ++h) {
            init(&f, (lmmc_numeric_ode_method_t)m, 60, steps[h]);
            f.request.options.absolute_tolerance = own(&f, "1");
            grid(&f, times, 1);
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.rejected_steps == 0);
            errors[h] = error(lmmc_numeric_ode_last_value(result.solution, 0), exponential[4]);
            lmmc_numeric_ode_solution_delete(result.solution);
            clear(&f);
        }
        CHECK(lmmc_decimal_divide_q(ratio, errors[0], errors[1], &f.context.decimal, &status));
        CHECK(compare(ratio, lo) > 0 && compare(ratio, hi) < 0);
        lmmc_decimal_delete(errors[0]); lmmc_decimal_delete(errors[1]);
        lmmc_decimal_delete(ratio); lmmc_decimal_delete(lo); lmmc_decimal_delete(hi);
        init(&f, (lmmc_numeric_ode_method_t)m, 60, "1");
        f.request.options.absolute_tolerance = own(&f, "1");
        grid(&f, times, 1);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 1);
        {
            lmmc_decimal_t *scaled = number("0"), *d = number(denominator[m]);
            CHECK(lmmc_decimal_multiply_q(scaled, lmmc_numeric_ode_last_value(result.solution, 0),
                d, &f.context.decimal, &status));
            CHECK(near(scaled, numerator[m], "1e-55"));
            lmmc_decimal_delete(scaled); lmmc_decimal_delete(d);
        }
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int adaptive_refinement(void) {
    static const char *const times[] = {"0.25", "0.5", "0.75", "1"};
    static const char *const tolerance[] = {"1e-5", "1e-10"};
    lmmc_decimal_t *errors[2], *hundred = number("100"), *scaled = number("0");
    size_t accepted[2], i, j;
    fixture f;
    uint32_t status = 0;
    for (i = 0; i < 2; ++i) {
        lmmc_numeric_ode_result_t result;
        init(&f, LMMC_NUMERIC_ODE_CASH_KARP, 60, "1");
        f.request.options.absolute_tolerance = own(&f, tolerance[i]);
        grid(&f, times, 4);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 4);
        CHECK(result.local_error_norm && compare(result.local_error_norm, f.state[0]) <= 0);
        for (j = 0; j < 4; ++j)
            CHECK(near(lmmc_numeric_ode_sample_value(result.solution, j, 0), exponential[j + 1],
                i == 0 ? "1e-5" : "1e-9"));
        errors[i] = error(lmmc_numeric_ode_last_value(result.solution, 0), exponential[4]);
        accepted[i] = result.accepted_steps;
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    CHECK(accepted[1] > accepted[0]);
    CHECK(lmmc_decimal_multiply_q(scaled, errors[1], hundred, &f.context.decimal, &status));
    CHECK(compare(scaled, errors[0]) < 0);
    lmmc_decimal_delete(errors[0]); lmmc_decimal_delete(errors[1]);
    lmmc_decimal_delete(hundred); lmmc_decimal_delete(scaled);
    init(&f, LMMC_NUMERIC_ODE_CASH_KARP, 15, "1");
    f.context.decimal.emax = 15;
    f.request.options.absolute_tolerance = own(&f, "1e-14");
    f.request.options.minimum_step = f.request.options.initial_step;
    grid(&f, times + 3, 1);
    {
        lmmc_numeric_ode_result_t result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ODE_STEP_SIZE_LIMIT);
        CHECK(!result.accepted_steps && result.rejected_steps == 1);
        CHECK(result.local_error_norm && compare(result.local_error_norm, f.state[0]) > 0);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "1"));
        lmmc_numeric_ode_solution_delete(result.solution);
    }
    clear(&f);
    return 1;
}

static int rational_problem(void) {
    static const char *const times[] = {"0", "0.25", "0.5", "0.75", "1"};
    static const char *const expected[] = {"3", "2.4", "2", "1.714285714285714285714285714285714285714285714285714285714286", "1.5"};
    static const char *const bounds[] = {"0.001", "1e-11", "1e-12"};
    size_t m, p, i;
    for (p = 0; p < 2; ++p) for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, p == 0 ? 15 : 60, "0.001");
        f.equation = 1;
        f.state[0] = f.three;
        grid(&f, times, 5);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 5);
        for (i = 0; i < 5; ++i)
            CHECK(near(lmmc_numeric_ode_sample_value(result.solution, i, 0), expected[i], bounds[m]));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int backward_repeated_empty(void) {
    static const char *const times[] = {"1", "0.75", "0.75", "0.5", "0"};
    static const char *const expected[] = {"1", "0.75", "0.75", "0.5", "0"};
    size_t m, i;
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, 60, "0.25");
        f.equation = 2;
        f.request.initial_time = own(&f, "1");
        grid(&f, times, 5);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 5 && result.accepted_steps == 4);
        for (i = 0; i < 5; ++i) {
            CHECK(equal(lmmc_numeric_ode_sample_time(result.solution, i), times[i]));
            CHECK(near(lmmc_numeric_ode_sample_value(result.solution, i, 0), expected[i], "1e-55"));
        }
        lmmc_numeric_ode_solution_delete(result.solution);
        f.request.time_count = 0;
        f.request.times = NULL;
        f.calls = 0;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 0 && result.accepted_steps == 0);
        CHECK(f.calls == 0 && equal(lmmc_numeric_ode_last_time(result.solution), "1"));
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        f.request.method = (lmmc_numeric_ode_method_t)99;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.solution && !f.calls);
        clear(&f);
    }
    return 1;
}

static int interruptions(void) {
    static const char *const times[] = {"0.1", "0.2"};
    static const size_t stages[] = {1, 4, 6};
    size_t m, failure;
    for (m = 0; m < 3; ++m) for (failure = 0; failure < 4; ++failure) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, 60, "0.1");
        f.equation = 2;
        f.request.dimension = 2;
        f.state[1] = own(&f, "2");
        grid(&f, times, 2);
        if (failure == 2) {
            f.cancel_at = stages[m] + 1;
            f.context.charge = charge;
            f.context.work_user = &f;
        } else {
            f.fail_at = 2 * stages[m];
            f.failure = failure == 0 ? LMMC_NUMERIC_DOMAIN :
                failure == 1 ? LMMC_NUMERIC_RESOURCE_LIMIT : (lmmc_numeric_code_t)99;
        }
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == (failure == 2 ? LMMC_NUMERIC_INTERRUPTED :
            failure == 3 ? LMMC_NUMERIC_INTERNAL_INVARIANT : f.failure));
        CHECK(result.stop == LMMC_NUMERIC_ODE_EXECUTION_FAILURE && result.samples == 1);
        CHECK(result.accepted_steps == 1 && equal(lmmc_numeric_ode_last_time(result.solution), "0.1"));
        CHECK(near(lmmc_numeric_ode_last_value(result.solution, 0), "1.1", "1e-55"));
        CHECK(near(lmmc_numeric_ode_last_value(result.solution, 1), "2.2", "1e-55"));
        CHECK(equal(f.state[0], "1") && equal(f.state[1], "2"));
        lmmc_numeric_ode_solution_delete(result.solution);
        f.fail_at = f.cancel_at = 0;
        f.cancelled = 0;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 2);
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int translated_times(void) {
    static const char *const forward[] = {"100010"}, *const backward[] = {"100000"};
    size_t m, reverse;
    for (m = 0; m < 3; ++m) for (reverse = 0; reverse < 2; ++reverse) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, 6, "0.7");
        f.equation = 2;
        f.state[0] = own(&f, "0");
        f.request.initial_time = own(&f, reverse ? "100010" : "100000");
        f.request.options.absolute_tolerance = own(&f, "0.0001");
        f.request.options.maximum_steps = 15;
        grid(&f, reverse ? backward : forward, 1);
        f.endpoint = own(&f, reverse ? (m == 0 ? "100009.3" : m == 1 ? "100009.65" : "100009.86")
                                    : (m == 0 ? "100000.7" : m == 1 ? "100000.35" : "100000.14"));
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 15 && f.saw_endpoint);
        CHECK(compare(lmmc_numeric_ode_last_time(result.solution), f.times[0]) == 0);
        CHECK(near(lmmc_numeric_ode_last_value(result.solution, 0), reverse ? "-10" : "10", "0.0001"));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int roundoff_and_endpoint(void) {
    static const char *const times[] = {"0.1"};
    static const char *const clipped[] = {"0.1234567"};
    size_t m;
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, 2, "0.1");
        f.equation = 2;
        f.state[0] = own(&f, "1e8");
        grid(&f, times, 1);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT);
        CHECK(result.accepted_steps == 0 && result.samples == 0);
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "0"));
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "1e8"));
        lmmc_numeric_ode_solution_delete(result.solution);
        f.equation = 3;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 1);
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "0.1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        f.context.decimal.precision = 6;
        f.request.dimension = 2;
        f.state[1] = own(&f, "0");
        f.equation = 2;
        f.request.options.absolute_tolerance = own(&f, "1");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT && result.accepted_steps == 0);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "0"));
        lmmc_numeric_ode_solution_delete(result.solution);
        f.state[0] = own(&f, "1");
        f.equation = 0;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 1);
        CHECK(compare(lmmc_numeric_ode_last_value(result.solution, 0), f.state[0]) > 0);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "0"));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
        if (m == 0) continue;
        init(&f, (lmmc_numeric_ode_method_t)m, 3, "1");
        f.equation = 3;
        grid(&f, clipped, 1);
        f.endpoint = f.times[0];
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && f.saw_endpoint);
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), clipped[0]));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_ode_result_t result;
        static const char *const forward[] = {"1.24"};
        static const char *const backward[] = {"1.22"};
        size_t direction;
        for (direction = 0; direction < 2; ++direction) {
            init(&f, (lmmc_numeric_ode_method_t)m, 3, "0.0001");
            f.request.initial_time = own(&f, direction ? "1.2355" : "1.2345");
            grid(&f, direction ? backward : forward, 1);
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE &&
                result.stop == LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT);
            CHECK(result.accepted_steps == 0 && result.samples == 0);
            CHECK(compare(lmmc_numeric_ode_last_time(result.solution), f.request.initial_time) == 0);
            CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "1"));
            lmmc_numeric_ode_solution_delete(result.solution);
            clear(&f);
        }
    }
    {
        fixture f;
        lmmc_numeric_ode_result_t result;
        static const char *const final[] = {"90", "90"};
        init(&f, LMMC_NUMERIC_ODE_CASH_KARP, 15, "90");
        f.context.decimal.emax = 1;
        f.equation = 3;
        grid(&f, final, 2);
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 2 && result.accepted_steps == 1);
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "90"));
        CHECK(equal(lmmc_numeric_ode_sample_value(result.solution, 1, 0), "1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

typedef struct heap {
    size_t calls, fail_at, live;
} heap;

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

static int allocation_recovery(void) {
    static const char *const times[] = {"0.1"};
    size_t m, fail_at;
    for (m = 0; m < 3; ++m) {
        fixture f;
        heap state = {0, 0, 0};
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)m, 30, "0.1");
        grid(&f, times, 1);
        f.context.allocator.user = &state;
        f.context.allocator.allocate = allocate;
        f.context.allocator.deallocate = deallocate;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && state.calls >= 24);
        lmmc_numeric_ode_solution_delete(result.solution);
        CHECK(state.live == 0);
        for (fail_at = 1; fail_at <= 24; ++fail_at) {
            state.calls = 0;
            state.fail_at = fail_at;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE);
            lmmc_numeric_ode_solution_delete(result.solution);
            CHECK(state.live == 0 && equal(f.state[0], "1"));
        }
        state.fail_at = 0;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 1);
        lmmc_numeric_ode_solution_delete(result.solution);
        CHECK(state.live == 0);
        clear(&f);
    }
    return 1;
}

int main(void) {
    return sampled_grids() && dense_events() && order_and_tableau() && adaptive_refinement() &&
        rational_problem() && backward_repeated_empty() && interruptions() &&
        translated_times() && roundoff_and_endpoint() && allocation_recovery() ? 0 : 1;
}
