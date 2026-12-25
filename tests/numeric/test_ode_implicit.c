#include <lmmc/numeric_ode.h>
#include <lmmc/decimal_compare.h>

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

static void set(lmmc_decimal_t *value, const char *text) {
    uint32_t status = 0;
    if (!lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
}

static int compare(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t status = 0;
    int order = 2;
    if (!a || !b || !lmmc_decimal_order_q(&order, a, b, &status) || status) abort();
    return order;
}

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    const int result = value && compare(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return result;
}

static lmmc_decimal_t *distance(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *result = number("0");
    uint32_t status = 0;
    if (!lmmc_numeric_context_init(&context, 120)
        || !lmmc_decimal_subtract_q(result, a, b, &context.decimal, &status)
        || !lmmc_decimal_abs_q(result, result, &context.decimal, &status)) abort();
    return result;
}

static int close_to(const lmmc_decimal_t *value, const lmmc_decimal_t *expected, const char *bound) {
    lmmc_decimal_t *error = distance(value, expected);
    lmmc_decimal_t *limit = number(bound);
    const int result = compare(error, limit) < 0;
    lmmc_decimal_delete(error);
    lmmc_decimal_delete(limit);
    return result;
}

struct heap {
    size_t calls, fail_at, live;
    int fail;
};

static void *allocate(void *user, size_t bytes) {
    struct heap *heap = (struct heap *)user;
    void *result;
    ++heap->calls;
    if (heap->fail || (heap->fail_at && heap->calls == heap->fail_at)) return NULL;
    result = malloc(bytes);
    if (result) ++heap->live;
    return result;
}

static void deallocate(void *user, void *value) {
    struct heap *heap = (struct heap *)user;
    if (value) {
        if (!heap->live) abort();
        --heap->live;
        free(value);
    }
}

enum equation { EXPONENTIAL, RATIONAL, POLYNOMIAL, CONSTANT, STIFF, PIVOT, CUBIC };
enum fault { NO_FAULT, CALLBACK_FAULT, ALLOCATION_FAULT, CANCEL_FAULT, RESOURCE_FAULT };

struct problem {
    enum equation equation;
    enum fault fault;
    lmmc_numeric_code_t callback_code;
    lmmc_decimal_t *one, *two, *lambda, *fail_after;
    struct heap *heap;
    int cancelled, fail_jacobian, fail_dfdt;
    size_t rhs_calls, jacobian_calls, dfdt_calls;
};

static int charge(void *user, size_t steps) {
    struct problem *problem = (struct problem *)user;
    (void)steps;
    return !problem->cancelled;
}

static lmmc_numeric_code_t callback_result(int ok, uint32_t status) {
    if (!ok || (status & LMMC_DECIMAL_MALLOC_ERROR)) return LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (status & LMMC_DECIMAL_ERRORS) return LMMC_NUMERIC_DOMAIN;
    return LMMC_NUMERIC_OK;
}

static lmmc_numeric_code_t rhs(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    struct problem *problem = (struct problem *)user;
    uint32_t status = 0;
    int ok = 1;
    size_t i;
    ++problem->rhs_calls;
    if (problem->fault != NO_FAULT && compare(time, problem->fail_after) > 0) {
        if (problem->fault == CALLBACK_FAULT) return problem->callback_code;
        if (problem->fault == ALLOCATION_FAULT) problem->heap->fail = 1;
        if (problem->fault == CANCEL_FAULT) problem->cancelled = 1;
        if (problem->fault == RESOURCE_FAULT) {
            static const char large[] =
                "123456789012345678901234567890123456789012345678901234567890123456789"
                "012345678901234567890123456789012345678901234567890123456789012345678";
            for (i = 0; i < dimension; ++i)
                ok = ok && lmmc_decimal_set_text_exact_q(output[i], large, sizeof(large) - 1, &status);
            return callback_result(ok, status);
        }
    }
    for (i = 0; i < dimension; ++i) {
        switch (problem->equation) {
        case EXPONENTIAL:
            ok = ok && lmmc_decimal_copy_q(output[i], state[i], &status);
            break;
        case RATIONAL:
            ok = ok && lmmc_decimal_multiply_q(output[i], state[i], state[i], &context->decimal, &status);
            ok = ok && lmmc_decimal_minus_q(output[i], output[i], &context->decimal, &status);
            break;
        case POLYNOMIAL:
            ok = ok && lmmc_decimal_multiply_q(output[i], problem->two, time, &context->decimal, &status);
            break;
        case CONSTANT:
            ok = ok && lmmc_decimal_copy_q(output[i], problem->one, &status);
            break;
        case STIFF:
            ok = ok && lmmc_decimal_multiply_q(output[i], problem->lambda, state[i], &context->decimal, &status);
            ok = ok && lmmc_decimal_minus_q(output[i], output[i], &context->decimal, &status);
            break;
        case PIVOT:
            ok = ok && lmmc_decimal_add_q(output[i], state[0], state[1], &context->decimal, &status);
            ok = ok && lmmc_decimal_multiply_q(output[i], problem->lambda, output[i], &context->decimal, &status);
            break;
        case CUBIC:
            ok = ok && lmmc_decimal_multiply_q(output[i], time, time, &context->decimal, &status);
            ok = ok && lmmc_decimal_multiply_q(output[i], output[i], time, &context->decimal, &status);
            break;
        }
    }
    return callback_result(ok, status);
}

static lmmc_numeric_code_t jacobian(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    struct problem *problem = (struct problem *)user;
    uint32_t status = 0;
    int ok = 1;
    size_t i, j;
    (void)time;
    ++problem->jacobian_calls;
    if (problem->fail_jacobian) return problem->callback_code;
    for (i = 0; i < dimension; ++i) {
        for (j = 0; j < dimension; ++j) {
            lmmc_decimal_t *out = output[i * dimension + j];
            if (problem->equation == PIVOT) {
                ok = ok && lmmc_decimal_copy_q(out, problem->lambda, &status);
            } else if (i != j || problem->equation == POLYNOMIAL
                       || problem->equation == CONSTANT || problem->equation == CUBIC) {
                ok = ok && lmmc_decimal_set_i64_q(out, 0, &context->decimal, &status);
            } else if (problem->equation == EXPONENTIAL) {
                ok = ok && lmmc_decimal_copy_q(out, problem->one, &status);
            } else if (problem->equation == STIFF) {
                ok = ok && lmmc_decimal_minus_q(out, problem->lambda, &context->decimal, &status);
            } else {
                ok = ok && lmmc_decimal_multiply_q(out, problem->two, state[i], &context->decimal, &status);
                ok = ok && lmmc_decimal_minus_q(out, out, &context->decimal, &status);
            }
        }
    }
    return callback_result(ok, status);
}

static lmmc_numeric_code_t dfdt(const lmmc_decimal_t *time,
    const lmmc_decimal_t *const *state, lmmc_decimal_t *const *output,
    size_t dimension, void *user, const lmmc_numeric_context_t *context) {
    struct problem *problem = (struct problem *)user;
    uint32_t status = 0;
    int ok = 1;
    size_t i;
    (void)state;
    ++problem->dfdt_calls;
    if (problem->fail_dfdt) return problem->callback_code;
    for (i = 0; i < dimension; ++i) {
        if (problem->equation == CUBIC) {
            ok = ok && lmmc_decimal_multiply_q(output[i], time, time, &context->decimal, &status);
            ok = ok && lmmc_decimal_multiply_q(output[i], problem->lambda, output[i], &context->decimal, &status);
        } else {
            ok = ok && lmmc_decimal_set_i64_q(output[i], problem->equation == POLYNOMIAL ? 2 : 0,
                                            &context->decimal, &status);
        }
    }
    return callback_result(ok, status);
}

struct fixture {
    lmmc_numeric_context_t context;
    lmmc_numeric_ode_request_t request;
    struct problem problem;
    lmmc_decimal_t *zero, *initial, *step, *minimum, *tolerance;
    lmmc_decimal_t *times[4];
    const lmmc_decimal_t *state[2], *grid[4];
};

static void init(struct fixture *f, lmmc_numeric_ode_method_t method, int64_t precision) {
    size_t i;
    memset(f, 0, sizeof(*f));
    if (!lmmc_numeric_context_init(&f->context, precision)) abort();
    f->zero = number("0");
    f->initial = number("1");
    f->step = number("0.05");
    f->minimum = number("0");
    f->tolerance = number("1e-9");
    f->problem.one = number("1");
    f->problem.two = number("2");
    f->problem.lambda = number("100");
    f->problem.fail_after = number("0.1");
    f->problem.callback_code = LMMC_NUMERIC_DOMAIN;
    for (i = 0; i < 4; ++i) {
        f->times[i] = number("0");
        f->grid[i] = f->times[i];
    }
    set(f->times[1], "0.1");
    set(f->times[2], "0.2");
    set(f->times[3], "0.4");
    f->state[0] = f->state[1] = f->initial;
    f->request.method = method;
    f->request.dimension = 1;
    f->request.initial_time = f->zero;
    f->request.initial_state = f->state;
    f->request.times = f->grid;
    f->request.time_count = 4;
    f->request.options.initial_step = f->step;
    f->request.options.minimum_step = f->minimum;
    f->request.options.maximum_step = f->step;
    f->request.options.absolute_tolerance = f->tolerance;
    f->request.options.relative_tolerance = f->tolerance;
    f->request.options.maximum_steps = 100000;
    f->request.options.maximum_newton_iterations = 20;
    f->request.rhs = rhs;
    f->request.jacobian = jacobian;
    f->request.time_derivative = dfdt;
    f->request.user = &f->problem;
}

static void destroy(struct fixture *f) {
    size_t i;
    lmmc_decimal_delete(f->zero);
    lmmc_decimal_delete(f->initial);
    lmmc_decimal_delete(f->step);
    lmmc_decimal_delete(f->minimum);
    lmmc_decimal_delete(f->tolerance);
    lmmc_decimal_delete(f->problem.one);
    lmmc_decimal_delete(f->problem.two);
    lmmc_decimal_delete(f->problem.lambda);
    lmmc_decimal_delete(f->problem.fail_after);
    for (i = 0; i < 4; ++i) lmmc_decimal_delete(f->times[i]);
}

static lmmc_decimal_t *exact(const struct fixture *f, const lmmc_decimal_t *time) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *value = number("0");
    uint32_t status = 0;
    if (!lmmc_numeric_context_init(&context, 120)) abort();
    if (f->problem.equation == EXPONENTIAL || f->problem.equation == STIFF) {
        lmmc_numeric_real_view_t input;
        lmmc_numeric_result_t result;
        if (f->problem.equation == STIFF) {
            if (!lmmc_decimal_multiply_q(value, f->problem.lambda, time, &context.decimal, &status)
                || !lmmc_decimal_minus_q(value, value, &context.decimal, &status)) abort();
        } else if (!lmmc_decimal_copy_q(value, time, &status)) abort();
        input.numerator = value;
        input.denominator = NULL;
        result = lmmc_numeric_real_q(LMMC_NUMERIC_EXP, input, &context);
        if (result.code != LMMC_NUMERIC_OK) abort();
        lmmc_decimal_delete(value);
        return result.value;
    }
    if (f->problem.equation == RATIONAL) {
        if (!lmmc_decimal_add_q(value, f->problem.one, time, &context.decimal, &status)
            || !lmmc_decimal_divide_q(value, f->problem.one, value, &context.decimal, &status)) abort();
    } else if (f->problem.equation == POLYNOMIAL) {
        if (!lmmc_decimal_fma_q(value, time, time, f->problem.one, &context.decimal, &status)) abort();
    } else {
        if (!lmmc_decimal_add_q(value, time, f->initial, &context.decimal, &status)) abort();
    }
    return value;
}

static int analytic_grids(void) {
    static const int64_t precisions[] = {15, 50};
    int method, equation, provided;
    size_t p, i;
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        for (p = 0; p < sizeof(precisions) / sizeof(precisions[0]); ++p) {
            for (equation = EXPONENTIAL; equation <= POLYNOMIAL; ++equation) {
                for (provided = 0; provided < 2; ++provided) {
                    struct fixture f;
                    lmmc_numeric_ode_result_t result;
                    const char *bound = method == LMMC_NUMERIC_ODE_IMPLICIT_EULER ? "0.03"
                        : method == LMMC_NUMERIC_ODE_TRAPEZOIDAL ? "0.001" : "1e-7";
                    init(&f, (lmmc_numeric_ode_method_t)method, precisions[p]);
                    f.problem.equation = (enum equation)equation;
                    if (!provided) f.request.jacobian = f.request.time_derivative = NULL;
                    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
                    CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ODE_COMPLETE);
                    CHECK(result.samples == 4 && result.solution && result.dimension == 1);
                    CHECK(equal(lmmc_numeric_ode_sample_value(result.solution, 0, 0), "1"));
                    for (i = 1; i < 4; ++i) {
                        lmmc_decimal_t *expected = exact(&f, f.times[i]);
                        CHECK(compare(lmmc_numeric_ode_sample_time(result.solution, i), f.times[i]) == 0);
                        CHECK(close_to(lmmc_numeric_ode_sample_value(result.solution, i, 0), expected, bound));
                        lmmc_decimal_delete(expected);
                    }
                    if (method <= LMMC_NUMERIC_ODE_TRAPEZOIDAL)
                        CHECK(result.accepted_steps == 8 && result.rejected_steps == 0);
                    if (provided && equation != POLYNOMIAL) CHECK(f.problem.jacobian_calls != 0);
                    if (provided && method == LMMC_NUMERIC_ODE_GRK4T) CHECK(f.problem.dfdt_calls != 0);
                    CHECK(equal(f.initial, "1") && equal(f.zero, "0"));
                    lmmc_numeric_ode_solution_delete(result.solution);
                    destroy(&f);
                }
            }
        }
    }
    return 1;
}

static int ratio_between(const lmmc_decimal_t *coarse, const lmmc_decimal_t *fine,
                         const char *lower, const char *upper) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *ratio = number("0"), *lo = number(lower), *hi = number(upper);
    uint32_t status = 0;
    int result;
    if (!lmmc_numeric_context_init(&context, 100)
        || !lmmc_decimal_divide_q(ratio, coarse, fine, &context.decimal, &status)) abort();
    result = compare(ratio, lo) > 0 && compare(ratio, hi) < 0;
    lmmc_decimal_delete(ratio);
    lmmc_decimal_delete(lo);
    lmmc_decimal_delete(hi);
    return result;
}

static int order_and_refinement(void) {
    int method, pass;
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        lmmc_decimal_t *errors[2];
        for (pass = 0; pass < 2; ++pass) {
            struct fixture f;
            lmmc_numeric_ode_result_t result;
            lmmc_decimal_t *expected;
            init(&f, (lmmc_numeric_ode_method_t)method, 50);
            f.request.times = f.grid + 3;
            f.request.time_count = 1;
            set(f.step, pass ? "0.025" : "0.05");
            /* A loose error test keeps adaptive methods on the capped grid.
             * The linear stage equations still solve to working precision. */
            set(f.tolerance, method >= LMMC_NUMERIC_ODE_SDIRK4 ? "1" : "1e-25");
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.rejected_steps == 0);
            CHECK(result.accepted_steps == (pass ? 16u : 8u));
            expected = exact(&f, f.times[3]);
            errors[pass] = distance(lmmc_numeric_ode_last_value(result.solution, 0), expected);
            lmmc_decimal_delete(expected);
            lmmc_numeric_ode_solution_delete(result.solution);
            destroy(&f);
        }
        CHECK(ratio_between(errors[0], errors[1],
            method == LMMC_NUMERIC_ODE_IMPLICIT_EULER ? "1.8" : method == LMMC_NUMERIC_ODE_TRAPEZOIDAL ? "3.8" : "13",
            method == LMMC_NUMERIC_ODE_IMPLICIT_EULER ? "2.2" : method == LMMC_NUMERIC_ODE_TRAPEZOIDAL ? "4.2" : "19"));
        lmmc_decimal_delete(errors[0]);
        lmmc_decimal_delete(errors[1]);
    }
    for (method = LMMC_NUMERIC_ODE_SDIRK4; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        lmmc_decimal_t *errors[2];
        size_t steps[2];
        for (pass = 0; pass < 2; ++pass) {
            struct fixture f;
            lmmc_numeric_ode_result_t result;
            lmmc_decimal_t *expected;
            init(&f, (lmmc_numeric_ode_method_t)method, 50);
            f.problem.equation = RATIONAL;
            f.request.times = f.grid + 3;
            f.request.time_count = 1;
            set(f.times[3], "1");
            set(f.step, "0.25");
            set(f.tolerance, pass ? "1e-9" : "1e-4");
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            expected = exact(&f, f.times[3]);
            errors[pass] = distance(lmmc_numeric_ode_last_value(result.solution, 0), expected);
            steps[pass] = result.accepted_steps;
            if (pass) CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected, "1e-7"));
            lmmc_decimal_delete(expected);
            lmmc_numeric_ode_solution_delete(result.solution);
            destroy(&f);
        }
        CHECK(steps[1] > steps[0]);
        CHECK(ratio_between(errors[0], errors[1], "10", "1e12"));
        lmmc_decimal_delete(errors[0]);
        lmmc_decimal_delete(errors[1]);
    }
    return 1;
}

static int high_precision_grk4t(void) {
    struct fixture f;
    lmmc_numeric_ode_result_t result;
    lmmc_decimal_t *expected, *errors[2];
    int pass;
    init(&f, LMMC_NUMERIC_ODE_GRK4T, 100);
    f.problem.equation = CONSTANT;
    f.request.times = f.grid + 3;
    f.request.time_count = 1;
    set(f.step, "0.125");
    set(f.times[3], "0.125");
    set(f.tolerance, "1e-85");
    result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 1);
    expected = number("1.125");
    /* The rounded legacy coefficients have a nonzero constant-RHS defect. */
    CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected, "1e-85"));
    lmmc_decimal_delete(expected);
    lmmc_numeric_ode_solution_delete(result.solution);
    destroy(&f);
    for (pass = 0; pass < 2; ++pass) {
        init(&f, LMMC_NUMERIC_ODE_GRK4T, 100);
        f.request.times = f.grid + 3;
        f.request.time_count = 1;
        set(f.step, pass ? "0.000005" : "0.00001");
        set(f.times[3], pass ? "0.000005" : "0.00001");
        set(f.tolerance, "1");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 1);
        expected = exact(&f, f.times[3]);
        CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected, "1e-24"));
        errors[pass] = distance(lmmc_numeric_ode_last_value(result.solution, 0), expected);
        lmmc_decimal_delete(expected);
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);
    }
    CHECK(ratio_between(errors[0], errors[1], "31", "33"));
    lmmc_decimal_delete(errors[0]);
    lmmc_decimal_delete(errors[1]);
    return 1;
}

static int nonautonomous_order(void) {
    int method, provided;
    for (method = LMMC_NUMERIC_ODE_SDIRK4; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        for (provided = 0; provided < 2; ++provided) {
            struct fixture f;
            lmmc_numeric_ode_result_t result;
            lmmc_decimal_t *expected = number("1.0009765625");
            init(&f, (lmmc_numeric_ode_method_t)method, 100);
            f.problem.equation = CUBIC;
            set(f.problem.lambda, "3");
            set(f.step, "0.125");
            set(f.times[2], "0.125");
            set(f.times[3], "0.25");
            set(f.tolerance, "1");
            f.request.times = f.grid + 2;
            f.request.time_count = 2;
            if (!provided) f.request.jacobian = f.request.time_derivative = NULL;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 2);
            CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected,
                           provided ? "1e-85" : "1e-45"));
            lmmc_decimal_delete(expected);
            lmmc_numeric_ode_solution_delete(result.solution);
            destroy(&f);
        }
    }
    return 1;
}

static int stiff_and_pivot(void) {
    int method;
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        struct fixture f;
        lmmc_numeric_ode_result_t result;
        lmmc_decimal_t *expected;
        init(&f, (lmmc_numeric_ode_method_t)method, 50);
        f.problem.equation = STIFF;
        set(f.step, "0.01");
        set(f.tolerance, "1e-12");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        expected = exact(&f, f.times[3]);
        CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected,
            method <= LMMC_NUMERIC_ODE_TRAPEZOIDAL ? "1e-10" : "1e-11"));
        CHECK(compare(lmmc_numeric_ode_last_value(result.solution, 0), f.initial) < 0);
        lmmc_decimal_delete(expected);
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);
    }
    {
        struct fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, LMMC_NUMERIC_ODE_IMPLICIT_EULER, 50);
        f.problem.equation = PIVOT;
        set(f.problem.lambda, "10");
        set(f.step, "0.1");
        f.request.dimension = 2;
        f.request.times = f.grid + 1;
        f.request.time_count = 1;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.dimension == 2);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "-1"));
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "-1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);
    }
    return 1;
}

static int stagnation_and_newton(void) {
    int method;
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        struct fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)method, 3);
        f.problem.equation = CONSTANT;
        set(f.initial, "1000");
        set(f.step, "0.01");
        set(f.tolerance, "1e-12");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT);
        CHECK(result.accepted_steps == 0 && result.samples == 1);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "1000"));
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "0"));
        lmmc_numeric_ode_solution_delete(result.solution);
        /* A true equilibrium must not be mistaken for lost increments. */
        set(f.initial, "0");
        f.problem.equation = EXPONENTIAL;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 4);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "0"));
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);

        init(&f, (lmmc_numeric_ode_method_t)method, 6);
        f.problem.equation = CONSTANT;
        f.request.dimension = 2;
        f.request.time_count = 2;
        f.state[0] = f.zero;
        set(f.initial, "1e6");
        set(f.step, "0.1");
        set(f.tolerance, "0.001");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT && result.accepted_steps == 0);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "0"));
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 1), "1e6"));
        lmmc_numeric_ode_solution_delete(result.solution);
        set(f.initial, "1");
        f.problem.equation = EXPONENTIAL;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 2);
        CHECK(equal(lmmc_numeric_ode_last_value(result.solution, 0), "0"));
        CHECK(compare(lmmc_numeric_ode_last_value(result.solution, 1), f.initial) > 0);
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);

        init(&f, (lmmc_numeric_ode_method_t)method, 6);
        f.problem.equation = CONSTANT;
        set(f.initial, "0");
        set(f.zero, "100000");
        set(f.times[3], "100010");
        set(f.step, "0.7");
        set(f.tolerance, "0.001");
        f.request.times = f.grid + 3;
        f.request.time_count = 1;
        f.request.options.maximum_steps = 15;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.accepted_steps == 15);
        CHECK(equal(lmmc_numeric_ode_last_time(result.solution), "100010"));
        {
            lmmc_decimal_t *expected = number("10");
            CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), expected, "0.001"));
            lmmc_decimal_delete(expected);
        }
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);
    }
    {
        struct fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, LMMC_NUMERIC_ODE_IMPLICIT_EULER, 50);
        f.problem.equation = RATIONAL;
        f.request.options.maximum_newton_iterations = 1;
        set(f.tolerance, "1e-30");
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ODE_NEWTON_LIMIT);
        CHECK(result.accepted_steps == 0 && equal(lmmc_numeric_ode_last_value(result.solution, 0), "1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        destroy(&f);
    }
    return 1;
}

static int failures_and_recovery(void) {
    int method, fault;
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        for (fault = CALLBACK_FAULT; fault <= RESOURCE_FAULT; ++fault) {
            struct fixture f;
            struct heap heap = {0, 0, 0, 0};
            lmmc_numeric_ode_result_t result;
            lmmc_decimal_t *accepted = number("1.1");
            const lmmc_numeric_code_t code = fault == CALLBACK_FAULT ? LMMC_NUMERIC_DOMAIN
                : fault == ALLOCATION_FAULT ? LMMC_NUMERIC_ALLOCATION_FAILURE
                : fault == CANCEL_FAULT ? LMMC_NUMERIC_INTERRUPTED : LMMC_NUMERIC_RESOURCE_LIMIT;
            init(&f, (lmmc_numeric_ode_method_t)method, 50);
            f.problem.equation = CONSTANT;
            f.problem.fault = (enum fault)fault;
            f.problem.heap = &heap;
            set(f.step, "0.1");
            f.context.allocator.user = &heap;
            f.context.allocator.allocate = allocate;
            f.context.allocator.deallocate = deallocate;
            f.context.work_user = &f.problem;
            f.context.charge = charge;
            f.context.max_coefficient_bits = 256;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == code && result.stop == LMMC_NUMERIC_ODE_EXECUTION_FAILURE);
            const int second_committed = fault == ALLOCATION_FAULT && result.accepted_steps == 2;
            CHECK(result.solution && result.samples == 2 &&
                (result.accepted_steps == 1 || second_committed));
            CHECK(equal(lmmc_numeric_ode_last_time(result.solution), second_committed ? "0.2" : "0.1"));
            CHECK(close_to(lmmc_numeric_ode_sample_value(result.solution, 1, 0), accepted, "1e-45"));
            if (second_committed) set(accepted, "1.2");
            CHECK(close_to(lmmc_numeric_ode_last_value(result.solution, 0), accepted, "1e-45"));
            CHECK(lmmc_numeric_ode_sample_value(result.solution, 2, 0) == NULL);
            lmmc_numeric_ode_solution_delete(result.solution);
            CHECK(heap.live == 0 && equal(f.initial, "1"));
            heap.fail = 0;
            f.problem.fault = NO_FAULT;
            f.problem.cancelled = 0;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.samples == 4);
            lmmc_numeric_ode_solution_delete(result.solution);
            CHECK(heap.live == 0);
            lmmc_decimal_delete(accepted);
            destroy(&f);
        }
    }
    for (method = LMMC_NUMERIC_ODE_IMPLICIT_EULER; method <= LMMC_NUMERIC_ODE_GRK4T; ++method) {
        struct fixture f;
        lmmc_numeric_ode_result_t result;
        init(&f, (lmmc_numeric_ode_method_t)method, 50);
        f.problem.fail_jacobian = 1;
        f.problem.callback_code = LMMC_NUMERIC_RANGE;
        result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && result.accepted_steps == 0);
        CHECK(result.solution && equal(lmmc_numeric_ode_last_value(result.solution, 0), "1"));
        lmmc_numeric_ode_solution_delete(result.solution);
        if (method == LMMC_NUMERIC_ODE_GRK4T) {
            f.problem.fail_jacobian = 0;
            f.problem.fail_dfdt = 1;
            f.problem.callback_code = LMMC_NUMERIC_RESOURCE_LIMIT;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && result.accepted_steps == 0);
            CHECK(result.solution && equal(lmmc_numeric_ode_last_time(result.solution), "0"));
            lmmc_numeric_ode_solution_delete(result.solution);
        }
        destroy(&f);
    }
    {
        size_t fail_at;
        struct fixture f;
        struct heap heap = {0, 0, 0, 0};
        init(&f, LMMC_NUMERIC_ODE_GRK4T, 15);
        f.context.allocator.user = &heap;
        f.context.allocator.allocate = allocate;
        f.context.allocator.deallocate = deallocate;
        for (fail_at = 1; fail_at <= 64; ++fail_at) {
            lmmc_numeric_ode_result_t result;
            heap.calls = 0;
            heap.fail_at = fail_at;
            result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE);
            lmmc_numeric_ode_solution_delete(result.solution);
            CHECK(heap.live == 0);
        }
        heap.fail_at = 0;
        {
            lmmc_numeric_ode_result_t result = lmmc_numeric_ode_solve_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            lmmc_numeric_ode_solution_delete(result.solution);
        }
        CHECK(heap.live == 0);
        destroy(&f);
    }
    return 1;
}

int main(void) {
    return analytic_grids() && order_and_refinement() && high_precision_grk4t()
        && nonautonomous_order() && stiff_and_pivot()
        && stagnation_and_newton() && failures_and_recovery() ? 0 : 1;
}
