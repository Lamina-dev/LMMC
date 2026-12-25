#include <lmmc/numeric_root.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_roots.h>
#include <lmmc/decimal_transcend.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_numeric_root_request_t request;
    lmmc_decimal_t *owned[40];
    size_t owned_count, calls, fail_at, poison_at, cancel_at, work, budget;
    lmmc_decimal_t *zero, *one, *two, *minus_two, *three, *scale, *scratch;
    const lmmc_decimal_t *watch_lower, *watch_upper;
    lmmc_numeric_code_t failure;
    uint32_t flags;
    int equation, derivative_mode, cancelled, outside;
} fixture;

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}

static lmmc_decimal_t *own(fixture *f, const char *text) {
    lmmc_decimal_t *value = number(text);
    if (f->owned_count == sizeof(f->owned) / sizeof(f->owned[0])) abort();
    f->owned[f->owned_count++] = value;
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
    int ok = value && compare(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return ok;
}

static int near(const lmmc_decimal_t *value, const char *text, const char *bound) {
    lmmc_decimal_t *reference = number(text), *limit = number(bound), *difference = number("0");
    lmmc_numeric_context_t context;
    uint32_t status = 0;
    int ok;
    if (!value || !lmmc_numeric_context_init(&context, 110) ||
        !lmmc_decimal_subtract_q(difference, value, reference, &context.decimal, &status) ||
        !lmmc_decimal_copy_abs_q(difference, difference, &status)) abort();
    ok = compare(difference, limit) < 0;
    lmmc_decimal_delete(reference); lmmc_decimal_delete(limit); lmmc_decimal_delete(difference);
    return ok;
}

static lmmc_numeric_code_t function(const lmmc_decimal_t *x, lmmc_decimal_t *out,
    void *user, const lmmc_numeric_context_t *context, uint32_t *status) {
    fixture *f = (fixture *)user;
    int ok;
    ++f->calls;
    if (f->watch_lower && (compare(x, f->watch_lower) < 0 || compare(x, f->watch_upper) > 0))
        f->outside = 1;
    if (f->equation == 6 && f->outside) return LMMC_NUMERIC_DOMAIN;
    *status |= f->flags;
    if (f->calls == f->poison_at) return LMMC_NUMERIC_OK;
    if (f->calls == f->fail_at) {
        if (!lmmc_decimal_set_i64_q(out, 99, &context->decimal, status)) return LMMC_NUMERIC_ALLOCATION_FAILURE;
        return f->failure;
    }
    if (f->equation == 0) {
        ok = lmmc_decimal_fma_q(out, x, x, f->minus_two, &context->decimal, status);
    } else if (f->equation == 1) {
        ok = lmmc_decimal_exp_q(out, x, &context->decimal, status) &&
            lmmc_decimal_subtract_q(out, out, f->two, &context->decimal, status);
    } else if (f->equation == 2) {
        ok = lmmc_decimal_subtract_q(out, x, f->one, &context->decimal, status) &&
            lmmc_decimal_multiply_q(out, out, f->scale, &context->decimal, status);
    } else if (f->equation == 3) {
        /* x^3 - 2x + 2: Newton at zero leaves [-2,0]. */
        ok = lmmc_decimal_fma_q(out, x, x, f->minus_two, &context->decimal, status) &&
            lmmc_decimal_fma_q(out, out, x, f->two, &context->decimal, status);
    } else if (f->equation == 4) {
        ok = lmmc_decimal_copy_q(out, f->one, status);
    } else if (f->equation == 6) {
        ok = lmmc_decimal_sqrt_q(out, x, &context->decimal, status) &&
            lmmc_decimal_subtract_q(out, out, f->one, &context->decimal, status);
    } else {
        ok = lmmc_decimal_copy_q(out, x, status);
    }
    if (f->calls == f->cancel_at) f->cancelled = 1;
    return ok ? LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static lmmc_numeric_code_t derivative(const lmmc_decimal_t *x, lmmc_decimal_t *out,
    void *user, const lmmc_numeric_context_t *context, uint32_t *status) {
    fixture *f = (fixture *)user;
    int ok;
    if (f->derivative_mode == 1) return LMMC_NUMERIC_OK; /* Poison must be detected. */
    if (f->derivative_mode == 2) return LMMC_NUMERIC_DOMAIN;
    if (f->derivative_mode == 3) return lmmc_decimal_copy_q(out, f->zero, status) ?
        LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (f->derivative_mode == 4) return lmmc_decimal_copy_q(out, f->three, status) ?
        LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (f->equation == 0) ok = lmmc_decimal_multiply_q(out, f->two, x, &context->decimal, status);
    else if (f->equation == 1) ok = lmmc_decimal_exp_q(out, x, &context->decimal, status);
    else if (f->equation == 3) {
        ok = lmmc_decimal_multiply_q(out, x, x, &context->decimal, status) &&
            lmmc_decimal_fma_q(out, f->three, out, f->minus_two, &context->decimal, status);
    } else ok = lmmc_decimal_copy_q(out, f->scale, status);
    return ok ? LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static int charge(void *user, size_t steps) {
    fixture *f = (fixture *)user;
    if (f->cancelled || steps > f->budget - f->work) return 0;
    f->work += steps;
    return 1;
}

static void init(fixture *f, lmmc_numeric_root_method_t method, int precision) {
    memset(f, 0, sizeof(*f));
    if (!lmmc_numeric_context_init(&f->context, precision)) abort();
    f->zero = own(f, "0"); f->one = own(f, "1"); f->two = own(f, "2");
    f->minus_two = own(f, "-2"); f->three = own(f, "3");
    f->scale = f->one; f->scratch = own(f, "0");
    f->request.method = method; f->request.function = function;
    f->request.derivative = derivative; f->request.user = f;
    f->request.initial = f->one; f->request.second_initial = f->two;
    if (method == LMMC_NUMERIC_ROOT_BISECTION) {
        f->request.lower = f->one; f->request.upper = f->two;
    }
    f->request.residual_tolerance = own(f, precision == 100 ? "1e-85" : "1e-11");
    f->request.absolute_step_tolerance = f->zero;
    f->request.relative_step_tolerance = f->zero;
    f->request.minimum_derivative = f->zero;
    f->request.derivative_step = own(f, "1e-4");
    f->request.maximum_iterations = 400;
    f->failure = LMMC_NUMERIC_DOMAIN;
    f->budget = (size_t)-1;
}

static void clear(fixture *f) {
    size_t i;
    for (i = 0; i < f->owned_count; ++i) lmmc_decimal_delete(f->owned[i]);
}

static void release(lmmc_numeric_root_result_t result) {
    lmmc_decimal_delete(result.root); lmmc_decimal_delete(result.function_value);
    lmmc_decimal_delete(result.absolute_residual);
}

static int consistent(fixture *f, lmmc_numeric_root_result_t result) {
    uint32_t status = 0;
    CHECK(result.root && result.function_value && result.absolute_residual);
    CHECK(function(result.root, f->scratch, f, &f->context, &status) == LMMC_NUMERIC_OK);
    CHECK(compare(f->scratch, result.function_value) == 0);
    CHECK(lmmc_decimal_copy_abs_q(f->scratch, f->scratch, &status));
    CHECK(compare(f->scratch, result.absolute_residual) == 0);
    return 1;
}

static int known_roots(void) {
    /* sqrt(2) from the integer square-root expansion; ln(2) from
     * 2 sum_{k>=0} (1/3)^(2k+1)/(2k+1), not a second solver. */
    static const char *const roots[] = {
        "1.414213562373095048801688724209698078569671875376948073176679737990732478462107038850387534327641572735014",
        "0.693147180559945309417232121458176568075500134360255254120680009493393621969694715605863326996418687542001"
    };
    size_t p, m, equation;
    for (p = 0; p < 2; ++p) for (m = 0; m < 3; ++m) for (equation = 0; equation < 2; ++equation) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)m, p ? 100 : 15);
        f.equation = (int)equation;
        if (equation) {
            f.request.initial = f.zero; f.request.second_initial = f.one;
            if (m == LMMC_NUMERIC_ROOT_BISECTION) {
                f.request.lower = f.zero; f.request.upper = f.one;
            }
        }
        f.watch_lower = f.request.lower; f.watch_upper = f.request.upper;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
        CHECK(near(result.root, roots[equation], p ? "1e-84" : "1e-10"));
        CHECK(compare(result.absolute_residual, f.request.residual_tolerance) <= 0);
        CHECK(result.function_evaluations == f.calls && !f.outside);
        CHECK(consistent(&f, result));
        CHECK(equal(f.one, "1") && equal(f.two, "2"));
        release(result); clear(&f);
    }
    return 1;
}

static int derivative_modes(void) {
    size_t p;
    for (p = 0; p < 2; ++p) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, p ? 100 : 15);
        f.request.derivative = NULL;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.derivative_evaluations == 0);
        CHECK(result.function_evaluations == 1 + 3 * result.iterations);
        CHECK(near(result.root, "1.414213562373095048801688724209698078569671875376948073176679737990732478462107038850387534327641572735014", p ? "1e-84" : "1e-10"));
        CHECK(consistent(&f, result));
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 100);
        f.equation = 3; f.request.initial = f.zero;
        f.request.lower = f.minus_two; f.request.upper = f.zero;
        f.watch_lower = f.request.lower; f.watch_upper = f.request.upper;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.outside);
        /* The cubic changes sign here and has derivative > 7 throughout. */
        CHECK(compare(result.root, own(&f, "-1.77")) > 0 && compare(result.root, own(&f, "-1.76")) < 0);
        CHECK(compare(result.absolute_residual, f.request.residual_tolerance) <= 0 && consistent(&f, result));
        release(result);
        f.equation = 0; f.request.lower = f.one; f.request.upper = f.two;
        f.request.initial = f.one; f.derivative_mode = 3;
        f.watch_lower = f.one; f.watch_upper = f.two;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.outside && result.derivative_evaluations > 10);
        CHECK(consistent(&f, result));
        release(result); clear(&f);
    }
    return 1;
}

static int stopping(void) {
    size_t m, limit;
    for (m = 0; m < 3; ++m) for (limit = 0; limit < 2; ++limit) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)m, 15);
        f.request.maximum_iterations = limit;
        f.request.residual_tolerance = f.zero;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_ITERATION_LIMIT);
        CHECK(result.iterations == limit && consistent(&f, result));
        if (!limit) CHECK(equal(result.root, m == LMMC_NUMERIC_ROOT_NEWTON ? "1" : "2"));
        else if (m != LMMC_NUMERIC_ROOT_SECANT) CHECK(equal(result.root, "1.5"));
        release(result); clear(&f);
    }
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)m, 15);
        f.request.residual_tolerance = f.zero;
        f.request.absolute_step_tolerance = f.one;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == (m == LMMC_NUMERIC_ROOT_BISECTION ? LMMC_NUMERIC_OK : LMMC_NUMERIC_NONCONVERGENCE));
        CHECK(result.iterations == 1 && !equal(result.absolute_residual, "0"));
        CHECK(result.stop == (m == LMMC_NUMERIC_ROOT_BISECTION ? LMMC_NUMERIC_ROOT_BRACKET_TOLERANCE : LMMC_NUMERIC_ROOT_STEP_TOLERANCE));
        CHECK(consistent(&f, result)); release(result);
        f.request.absolute_step_tolerance = f.zero; f.request.relative_step_tolerance = f.one;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == (m == LMMC_NUMERIC_ROOT_BISECTION ? LMMC_NUMERIC_OK : LMMC_NUMERIC_NONCONVERGENCE));
        CHECK(result.iterations == 1 && consistent(&f, result));
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
        f.request.minimum_derivative = f.three;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_DERIVATIVE_LIMIT);
        CHECK(equal(result.root, "1") && equal(result.function_value, "-1")); release(result);
        f.request.minimum_derivative = f.zero; f.derivative_mode = 3;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_DERIVATIVE_LIMIT);
        release(result); clear(&f);
        init(&f, LMMC_NUMERIC_ROOT_SECANT, 15); f.equation = 4;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_SECANT_LIMIT);
        CHECK(equal(result.root, "2") && equal(result.absolute_residual, "1")); release(result); clear(&f);
    }
    return 1;
}

static int brackets_and_scale(void) {
    static const char *const scales[] = {"1", "1e-1000", "1e1000", "-1e-1000"};
    size_t i;
    for (i = 0; i < 4; ++i) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_SECANT, 100);
        f.equation = 2; f.scale = own(&f, scales[i]);
        f.request.initial = f.zero; f.request.residual_tolerance = f.zero;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        CHECK(equal(result.root, "1") && equal(result.absolute_residual, "0"));
        release(result);
        f.request.initial = f.two; f.request.second_initial = f.three;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.root, "1"));
        release(result);
        f.request.initial = own(&f, "1e80");
        f.request.second_initial = own(&f, "1.0000000000000000000000000000000000000001e80");
        f.request.maximum_iterations = 1;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.root, "1") && consistent(&f, result));
        release(result); clear(&f);
    }
    for (i = 0; i < 3; ++i) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)i, 15); f.equation = 2;
        f.request.maximum_iterations = 0;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && result.function_evaluations == 1);
        CHECK(equal(result.root, "1") && equal(result.function_value, "0"));
        release(result); clear(&f);
    }
    for (i = 0; i < 2; ++i) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, i ? LMMC_NUMERIC_ROOT_NEWTON : LMMC_NUMERIC_ROOT_BISECTION, 15);
        f.equation = 2; f.request.lower = f.one; f.request.upper = f.one;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
        CHECK(result.function_evaluations == 1 && result.iterations == 0 && equal(result.root, "1"));
        release(result);
        f.request.initial = f.two; f.request.lower = f.two; f.request.upper = f.two;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && result.function_evaluations == 1);
        CHECK(equal(result.root, "2") && equal(result.function_value, "1"));
        release(result); clear(&f);
    }
    for (i = 0; i < 2; ++i) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, i ? LMMC_NUMERIC_ROOT_NEWTON : LMMC_NUMERIC_ROOT_BISECTION, 30);
        f.equation = 2;
        f.scale = own(&f, "1e-15");
        f.request.lower = f.request.initial = f.two;
        f.request.upper = f.three;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && result.function_evaluations == 2);
        CHECK(equal(result.root, "3") && equal(result.absolute_residual, "2e-15"));
        release(result);
        f.request.lower = f.request.initial = f.zero;
        f.request.upper = f.one;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && equal(result.root, "1"));
        CHECK(equal(result.absolute_residual, "0") && result.function_evaluations == 2);
        release(result);
        f.request.upper = f.zero;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.function_evaluations == 1);
        CHECK(result.stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE && equal(result.absolute_residual, "1e-15"));
        release(result); clear(&f);
    }
    for (i = 0; i < 2; ++i) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, i ? LMMC_NUMERIC_ROOT_SECANT : LMMC_NUMERIC_ROOT_BISECTION, 15);
        f.equation = 5; f.context.decimal.emax = 2;
        f.request.initial = own(&f, "-900"); f.request.second_initial = own(&f, "900");
        f.request.lower = f.request.initial; f.request.upper = f.request.second_initial;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.root, "0"));
        CHECK(!(result.status & LMMC_DECIMAL_OVERFLOW));
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_BISECTION, 15);
        f.request.lower = f.two; f.request.upper = f.three;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && result.iterations == 0);
        CHECK(consistent(&f, result)); release(result);
        f.request.lower = f.three;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && result.function_evaluations == 1);
        CHECK(equal(result.root, "3") && equal(result.function_value, "7") && equal(result.absolute_residual, "7"));
        release(result); clear(&f);
    }
    return 1;
}

static int roundoff(void) {
    size_t m;
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)m, 3);
        f.request.residual_tolerance = f.zero;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT);
        CHECK(result.iterations < f.request.maximum_iterations && consistent(&f, result));
        CHECK(compare(result.absolute_residual, f.zero) > 0);
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 3);
        f.request.derivative = NULL; f.request.derivative_step = own(&f, "1e-20");
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT);
        CHECK(result.function_evaluations == 1 && equal(result.root, "1"));
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 30);
        f.equation = 3;
        f.request.initial = f.zero;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_ROOT_STAGNATION);
        CHECK(result.iterations == 2 && equal(result.root, "0") && consistent(&f, result));
        release(result); clear(&f);
    }
    return 1;
}

static int failures(void) {
    size_t m, mode;
    for (m = 0; m < 3; ++m) for (mode = 0; mode < 4; ++mode) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, (lmmc_numeric_root_method_t)m, 15);
        if (mode == 0) { f.fail_at = 2; f.flags = LMMC_DECIMAL_ROUNDED; }
        if (mode == 1) f.poison_at = 2;
        if (mode == 2) { f.fail_at = 2; f.failure = (lmmc_numeric_code_t)99; }
        if (mode == 3) { f.fail_at = 2; f.failure = LMMC_NUMERIC_RANGE; }
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == (mode == 2 ? LMMC_NUMERIC_INTERNAL_INVARIANT : mode == 3 ? LMMC_NUMERIC_RANGE : LMMC_NUMERIC_DOMAIN));
        CHECK(result.stop == LMMC_NUMERIC_ROOT_EXECUTION_FAILURE && result.function_evaluations == 2);
        CHECK(equal(result.root, "1") && equal(result.function_value, "-1") && equal(result.absolute_residual, "1"));
        if (mode == 0) CHECK(result.status & LMMC_DECIMAL_ROUNDED);
        release(result); clear(&f);
    }
    for (mode = 1; mode < 3; ++mode) {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15); f.derivative_mode = (int)mode;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && result.derivative_evaluations == 1);
        CHECK(equal(result.root, "1") && equal(result.function_value, "-1"));
        release(result); clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_root_result_t result;
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
        f.flags = LMMC_DECIMAL_OVERFLOW;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && result.status & LMMC_DECIMAL_OVERFLOW);
        CHECK(!result.root && !result.function_value && !result.absolute_residual);
        release(result); clear(&f);
    }
    return 1;
}

static int work_recovery(void) {
    fixture f;
    lmmc_numeric_root_result_t result;
    init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
    f.context.charge = charge; f.context.work_user = &f; f.budget = 0;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.root); release(result);
    f.budget = (size_t)-1; f.cancel_at = 2;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && equal(result.root, "1"));
    CHECK(equal(result.function_value, "-1") && equal(result.absolute_residual, "1")); release(result);
    f.cancelled = 0; f.cancel_at = 0; f.context.max_coefficient_bits = 1;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT); release(result);
    f.context.max_coefficient_bits = (size_t)-1;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && f.work > 0); release(result); clear(&f);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;

static void *allocate(void *user, size_t bytes) {
    heap *h = (heap *)user;
    void *value;
    if (++h->calls == h->fail_at) return NULL;
    value = malloc(bytes);
    if (value) ++h->live;
    return value;
}

static void deallocate(void *user, void *value) {
    heap *h = (heap *)user;
    if (value) {
        if (!h->live) abort();
        --h->live; free(value);
    }
}

static int allocation_recovery(void) {
    size_t m, i;
    for (m = 0; m < 3; ++m) {
        fixture f;
        heap h = {0, 0, 0};
        lmmc_numeric_root_result_t result;
        size_t count;
        init(&f, (lmmc_numeric_root_method_t)m, 15);
        f.request.maximum_iterations = 1;
        f.context.allocator.user = &h;
        f.context.allocator.allocate = allocate; f.context.allocator.deallocate = deallocate;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE);
        count = h.calls; release(result); CHECK(h.live == 0 && count > 20);
        for (i = 1; i <= count; ++i) {
            h.calls = 0; h.fail_at = i;
            result = lmmc_numeric_root_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE);
            CHECK(result.stop == LMMC_NUMERIC_ROOT_EXECUTION_FAILURE);
            CHECK((result.root != NULL) == (result.function_value != NULL));
            CHECK((result.root != NULL) == (result.absolute_residual != NULL));
            if (result.root) CHECK(consistent(&f, result));
            release(result); CHECK(h.live == 0 && equal(f.one, "1"));
        }
        h.fail_at = 0;
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && consistent(&f, result));
        release(result); CHECK(h.live == 0); clear(&f);
    }
    return 1;
}

static int safeguards_and_arguments(void) {
    fixture f;
    lmmc_numeric_root_result_t result;
    size_t mode;
    init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
    f.equation = 2; f.request.initial = f.zero; f.derivative_mode = 4;
    f.three = own(&f, "1e-100"); f.context.decimal.emax = 2;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && result.stop == LMMC_NUMERIC_ROOT_EXECUTION_FAILURE);
    CHECK(equal(result.root, "0") && equal(result.function_value, "-1"));
    release(result);
    f.request.lower = f.zero; f.request.upper = f.two;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.root, "1"));
    CHECK(result.status & LMMC_DECIMAL_OVERFLOW);
    release(result); clear(&f);
    init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
    f.request.lower = f.one; f.request.upper = f.two;
    f.derivative_mode = 4; f.three = own(&f, "1e100");
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && consistent(&f, result));
    release(result); clear(&f);
    init(&f, LMMC_NUMERIC_ROOT_NEWTON, 3);
    f.request.lower = f.one; f.request.upper = f.two;
    f.request.derivative = NULL; f.request.derivative_step = own(&f, "1e-20");
    f.request.residual_tolerance = own(&f, "0.1");
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.derivative_evaluations == 0);
    CHECK(compare(result.absolute_residual, f.request.residual_tolerance) <= 0);
    release(result); clear(&f);
    for (mode = 0; mode < 4; ++mode) {
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, mode < 2 ? 15 : 100);
        f.equation = 6;
        f.request.lower = f.zero; f.request.upper = own(&f, "4");
        f.request.initial = mode % 2 ? f.request.upper : f.request.lower;
        f.request.derivative = NULL;
        f.watch_lower = f.request.lower; f.watch_upper = f.request.upper;
        f.request.derivative_step = f.three; /* No centered probe fits the domain. */
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
        CHECK(!f.outside && result.derivative_evaluations == 0 && result.iterations == 2);
        CHECK(equal(result.root, "1") && equal(result.function_value, "0") && equal(result.absolute_residual, "0"));
        CHECK(consistent(&f, result));
        release(result);
        f.request.derivative_step = own(&f, "1e-4");
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.outside && consistent(&f, result));
        CHECK(compare(result.absolute_residual, f.request.residual_tolerance) <= 0);
        release(result); clear(&f);
    }
    init(&f, LMMC_NUMERIC_ROOT_NEWTON, 30);
    f.equation = 2; f.request.derivative = NULL;
    f.watch_lower = f.request.lower = f.zero;
    f.watch_upper = f.request.upper = f.three;
    f.request.initial = own(&f, "1.5"); f.request.maximum_iterations = 1;
    result = lmmc_numeric_root_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && !f.outside && equal(result.root, "1"));
    CHECK(result.function_evaluations == 6 && consistent(&f, result));
    release(result); clear(&f);
    for (mode = 0; mode < 11; ++mode) {
        init(&f, LMMC_NUMERIC_ROOT_NEWTON, 15);
        switch (mode) {
        case 0: f.request.function = NULL; break;
        case 1: f.request.residual_tolerance = own(&f, "-1"); break;
        case 2: f.request.absolute_step_tolerance = own(&f, "NaN"); break;
        case 3: f.request.relative_step_tolerance = own(&f, "Infinity"); break;
        case 4: f.request.minimum_derivative = own(&f, "-1"); break;
        case 5: f.request.lower = f.zero; break;
        case 6: f.request.derivative = NULL; f.request.derivative_step = f.zero; break;
        case 7: f.request.method = LMMC_NUMERIC_ROOT_SECANT; f.request.second_initial = f.one; break;
        case 8: f.request.lower = f.two; f.request.upper = f.three; break;
        case 9: f.request.method = (lmmc_numeric_root_method_t)99; break;
        case 10: f.request.step_tolerance = (lmmc_numeric_root_step_tolerance_t)99; break;
        }
        result = lmmc_numeric_root_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && result.stop == LMMC_NUMERIC_ROOT_EXECUTION_FAILURE);
        CHECK(!result.root && !result.function_value && !result.absolute_residual);
        release(result); clear(&f);
    }
    return 1;
}

int main(void) {
    return known_roots() && derivative_modes() && stopping() && brackets_and_scale() &&
        roundoff() && failures() && safeguards_and_arguments() && work_recovery() &&
        allocation_recovery() ? 0 : 1;
}
