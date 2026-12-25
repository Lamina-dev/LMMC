#include <lmmc/numeric_optimize.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_roots.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *owned[256];
    size_t count;
} fixture;
static lmmc_decimal_t *number(fixture *f, const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *v = lmmc_decimal_new(NULL, &status);
    if (!v || !lmmc_decimal_set_text_exact_q(v, text, strlen(text), &status) || status || f->count == 256) abort();
    f->owned[f->count++] = v;
    return v;
}
static void clear(fixture *f) {
    size_t i;
    for (i = 0; i < f->count; ++i) lmmc_decimal_delete(f->owned[i]);
}
static int compare(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    int order = 2;
    uint32_t status = 0;
    if (!a || !b || !lmmc_decimal_order_q(&order, a, b, &status) || status) abort();
    return order;
}
static int near(const lmmc_decimal_t *value, const char *text, const char *bound) {
    fixture f = {0};
    uint32_t status = 0;
    int answer;
    lmmc_decimal_t *expected = number(&f, text), *limit = number(&f, bound), *delta = number(&f, "0");
    if (!value || !lmmc_numeric_context_init(&f.context, 130) ||
        !lmmc_decimal_subtract_q(delta, value, expected, &f.context.decimal, &status) ||
        !lmmc_decimal_copy_abs_q(delta, delta, &status)) abort();
    answer = compare(delta, limit) <= 0;
    clear(&f);
    return answer;
}

enum { IDENTITY, SQUARE, POSITIVE_SQUARE, COUPLED, QUADRATIC, ROSENBROCK, ABSOLUTE, CONSTANT };
enum { FUNCTION, JACOBIAN, OBJECTIVE, GRADIENT };
enum { NONLINEAR = 8, STALLED, FIT };
typedef struct callbacks {
    int model, fail_kind, unwritten, nonfinite;
    size_t fail_at, calls[4];
    lmmc_numeric_code_t failure;
    const lmmc_decimal_t *zero, *one, *two, *three, *four, *five, *seven, *hundred, *scale;
    const lmmc_decimal_t *expected_initial;
    int initial_seen;
    int64_t precision;
} callbacks;
static void setup_callbacks(fixture *f, callbacks *c, int model) {
    memset(c, 0, sizeof(*c));
    c->model = model; c->fail_kind = -1; c->unwritten = -1; c->nonfinite = -1;
    c->failure = LMMC_NUMERIC_INTERRUPTED; c->precision = f->context.decimal.precision;
    c->zero = number(f, "0"); c->one = number(f, "1"); c->two = number(f, "2");
    c->three = number(f, "3"); c->four = number(f, "4"); c->five = number(f, "5");
    c->seven = number(f, "7"); c->hundred = number(f, "100"); c->scale = c->one;
}
static lmmc_numeric_code_t decimal_code(int ok, uint32_t status) {
    if (!ok || (status & LMMC_DECIMAL_MALLOC_ERROR)) return LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (status & LMMC_DECIMAL_OVERFLOW) return LMMC_NUMERIC_RANGE;
    if (status & LMMC_DECIMAL_ERRORS) return LMMC_NUMERIC_DOMAIN;
    return LMMC_NUMERIC_OK;
}
#define OP(expression) do { int ok_ = (expression); if (!ok_ || (status & (LMMC_DECIMAL_ERRORS | LMMC_DECIMAL_MALLOC_ERROR | LMMC_DECIMAL_OVERFLOW))) { \
    code = decimal_code(ok_, status); goto done; } } while (0)
static lmmc_numeric_code_t evaluate(int kind, const lmmc_decimal_t *const *x, size_t n,
    lmmc_decimal_t *const *out, size_t count, void *user, const lmmc_numeric_context_t *context) {
    callbacks *c = (callbacks *)user;
    uint32_t status = 0;
    size_t i;
    lmmc_numeric_code_t code = LMMC_NUMERIC_OK;
    lmmc_decimal_t *t[4] = {NULL, NULL, NULL, NULL};
    const size_t m = c->model == FIT ? 2 : n;
    ++c->calls[kind];
    if (context->decimal.precision != c->precision || count != (kind == JACOBIAN ? m * n : kind == OBJECTIVE ? 1 : m))
        return LMMC_NUMERIC_INTERNAL_INVARIANT;
    if (c->expected_initial && !c->initial_seen) {
        if (compare(x[0], c->expected_initial)) return LMMC_NUMERIC_INTERNAL_INVARIANT;
        c->initial_seen = 1;
    }
    if (c->fail_kind == kind && c->calls[kind] == c->fail_at) return c->failure;
    if (c->unwritten == kind) return LMMC_NUMERIC_OK;
    if (c->nonfinite == kind) {
        if (!lmmc_decimal_set_text_exact_q(out[0], "Infinity", 8, &status)) return LMMC_NUMERIC_ALLOCATION_FAILURE;
        return LMMC_NUMERIC_OK;
    }
    for (i = 0; i < 4; ++i) {
        t[i] = lmmc_decimal_new(&context->allocator, &status);
        if (!t[i]) { code = LMMC_NUMERIC_ALLOCATION_FAILURE; goto done; }
    }
    if (c->model == FIT) {
        if (n != 1 || compare(x[0], c->zero) < 0 || compare(x[0], c->scale) > 0) {
            code = LMMC_NUMERIC_DOMAIN;
            goto done;
        }
        if (kind == FUNCTION) {
            OP(lmmc_decimal_subtract_q(out[0], x[0], c->one, &context->decimal, &status));
            OP(lmmc_decimal_subtract_q(out[1], x[0], c->three, &context->decimal, &status));
        } else {
            OP(lmmc_decimal_copy_q(out[0], c->one, &status));
            OP(lmmc_decimal_copy_q(out[1], c->one, &status));
        }
    } else if (kind == FUNCTION) {
        for (i = 0; i < n; ++i) {
            if (c->model == CONSTANT) OP(lmmc_decimal_copy_q(out[i], c->one, &status));
            else if (c->model == NONLINEAR) {
                OP(lmmc_decimal_multiply_q(out[i], x[i], x[i], &context->decimal, &status));
                OP(lmmc_decimal_add_q(out[i], out[i], x[1 - i], &context->decimal, &status));
                OP(lmmc_decimal_subtract_q(out[i], out[i], i ? c->five : c->three, &context->decimal, &status));
            }
            else if (c->model == SQUARE || c->model == POSITIVE_SQUARE) {
                OP(lmmc_decimal_multiply_q(out[i], x[i], x[i], &context->decimal, &status));
                if (c->model == SQUARE) OP(lmmc_decimal_subtract_q(out[i], out[i], c->two, &context->decimal, &status));
                else OP(lmmc_decimal_add_q(out[i], out[i], c->one, &context->decimal, &status));
            } else if (c->model == COUPLED) {
                OP(lmmc_decimal_multiply_q(out[i], x[i], i ? c->three : c->two, &context->decimal, &status));
                OP(lmmc_decimal_add_q(out[i], out[i], x[1 - i], &context->decimal, &status));
                OP(lmmc_decimal_subtract_q(out[i], out[i], i ? c->seven : c->five, &context->decimal, &status));
            } else OP(lmmc_decimal_copy_q(out[i], x[i], &status));
        }
    } else if (kind == JACOBIAN) {
        for (i = 0; i < n * n; ++i) {
            if (c->model == COUPLED) OP(lmmc_decimal_copy_q(out[i], i == 0 ? c->two : i == 3 ? c->three : c->one, &status));
            else if (c->model == STALLED) OP(lmmc_decimal_copy_q(out[i], c->scale, &status));
            else if (c->model == NONLINEAR && i / n != i % n) OP(lmmc_decimal_copy_q(out[i], c->one, &status));
            else if (c->model == CONSTANT || i / n != i % n) OP(lmmc_decimal_copy_q(out[i], c->zero, &status));
            else if (c->model == SQUARE || c->model == POSITIVE_SQUARE || c->model == NONLINEAR)
                OP(lmmc_decimal_multiply_q(out[i], c->two, x[i / n], &context->decimal, &status));
            else OP(lmmc_decimal_copy_q(out[i], c->one, &status));
        }
    } else if (c->model == ABSOLUTE) {
        if (kind == OBJECTIVE) OP(lmmc_decimal_copy_abs_q(out[0], x[0], &status));
        else if (lmmc_decimal_is_zero(x[0])) code = LMMC_NUMERIC_DOMAIN;
        else if (lmmc_decimal_sign(x[0])) OP(lmmc_decimal_copy_negate_q(out[0], c->one, &status));
        else OP(lmmc_decimal_copy_q(out[0], c->one, &status));
    } else if (c->model == ROSENBROCK) {
        OP(lmmc_decimal_multiply_q(t[0], x[0], x[0], &context->decimal, &status));
        OP(lmmc_decimal_subtract_q(t[0], x[1], t[0], &context->decimal, &status));
        OP(lmmc_decimal_subtract_q(t[1], c->one, x[0], &context->decimal, &status));
        if (kind == OBJECTIVE) {
            OP(lmmc_decimal_multiply_q(t[2], t[0], t[0], &context->decimal, &status));
            OP(lmmc_decimal_multiply_q(t[2], t[2], c->hundred, &context->decimal, &status));
            OP(lmmc_decimal_fma_q(out[0], t[1], t[1], t[2], &context->decimal, &status));
        } else {
            OP(lmmc_decimal_multiply_q(out[1], c->two, c->hundred, &context->decimal, &status));
            OP(lmmc_decimal_multiply_q(out[1], out[1], t[0], &context->decimal, &status));
            OP(lmmc_decimal_multiply_q(out[0], x[0], out[1], &context->decimal, &status));
            OP(lmmc_decimal_add_q(out[0], out[0], t[1], &context->decimal, &status));
            OP(lmmc_decimal_multiply_q(out[0], out[0], c->two, &context->decimal, &status));
            OP(lmmc_decimal_copy_negate_q(out[0], out[0], &status));
        }
    } else if (kind == GRADIENT) {
        for (i = 0; i < n; ++i)
            OP(lmmc_decimal_multiply_q(out[i], x[i], i ? c->four : c->scale, &context->decimal, &status));
    } else {
        OP(lmmc_decimal_copy_q(out[0], c->zero, &status));
        for (i = 0; i < n; ++i) {
            OP(lmmc_decimal_multiply_q(t[0], x[i], x[i], &context->decimal, &status));
            OP(lmmc_decimal_fma_q(out[0], t[0], i ? c->four : c->scale, out[0], &context->decimal, &status));
        }
        OP(lmmc_decimal_divide_q(out[0], out[0], c->two, &context->decimal, &status));
    }
done:
    for (i = 0; i < 4; ++i) lmmc_decimal_delete(t[i]);
    return code;
}
#undef OP
#define CALLBACK(name, kind) static lmmc_numeric_code_t name(const lmmc_decimal_t *const *x, size_t n, \
    lmmc_decimal_t *const *out, size_t count, void *user, const lmmc_numeric_context_t *context) { \
    return evaluate(kind, x, n, out, count, user, context); }
CALLBACK(function, FUNCTION)
CALLBACK(jacobian, JACOBIAN)
CALLBACK(objective, OBJECTIVE)
CALLBACK(gradient, GRADIENT)
#undef CALLBACK
static lmmc_numeric_optimize_request_t request(fixture *f, callbacks *c,
    const lmmc_decimal_t *const *initial, size_t dimension, int method) {
    lmmc_numeric_optimize_request_t r = {0};
    r.method = (lmmc_numeric_optimize_method_t)method;
    r.dimension = dimension; r.initial_state = initial;
    r.options.absolute_tolerance = number(f, f->context.decimal.precision == 100 ? "1e-90" : "1e-10");
    r.options.relative_tolerance = c->zero;
    r.options.maximum_iterations = 100; r.options.maximum_trials = 50; r.options.lbfgs_memory = 5;
    r.options.initial_damping = c->one;
    r.function = function; r.jacobian = jacobian; r.objective = objective; r.gradient = gradient; r.user = c;
    return r;
}

static int root_methods(void) {
    int precision, variant;
    for (precision = 15; precision <= 100; precision += 85) for (variant = 0; variant < 3; ++variant) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[2];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        lmmc_decimal_t *square, *delta;
        uint32_t status = 0;
        CHECK(lmmc_numeric_context_init(&f.context, precision)); setup_callbacks(&f, &c, SQUARE);
        x[0] = number(&f, "1"); r = request(&f, &c, x, 1, variant == 2 ? LMMC_NUMERIC_OPTIMIZE_BROYDEN : LMMC_NUMERIC_OPTIMIZE_NEWTON);
        if (variant != 0) r.jacobian = NULL;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations > 1);
        CHECK(near(x[0], "1", "0"));
        square = number(&f, "0"); delta = number(&f, "0");
        CHECK(lmmc_decimal_multiply_q(square, lmmc_numeric_optimize_value(result.solution, 0),
            lmmc_numeric_optimize_value(result.solution, 0), &f.context.decimal, &status));
        CHECK(lmmc_decimal_subtract_q(delta, square, c.two, &f.context.decimal, &status));
        CHECK(lmmc_decimal_copy_abs_q(delta, delta, &status));
        CHECK(compare(delta, r.options.absolute_tolerance) <= 0);
        CHECK(compare(delta, lmmc_numeric_optimize_residual(result.solution)) == 0);
        CHECK(result.function_evaluations == c.calls[FUNCTION] && result.jacobian_evaluations == c.calls[JACOBIAN]);
        if (variant == 2) CHECK(result.function_evaluations == result.iterations + 2 && !result.jacobian_evaluations);
        CHECK(lmmc_numeric_optimize_gradient_norm(result.solution) == NULL && lmmc_numeric_optimize_objective(result.solution) == NULL);
        CHECK(lmmc_numeric_optimize_value(result.solution, 1) == NULL);
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.model = COUPLED; memset(c.calls, 0, sizeof(c.calls));
        x[0] = number(&f, "0"); x[1] = x[0]; r.dimension = 2; r.options.maximum_iterations = 1;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1.6", "0"));
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 1), "1.8", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
    }
    return 1;
}

static int root_final_states(void) {
    int method, supplied;
    for (method = 0; method <= 1; ++method) for (supplied = 0; supplied <= 1; ++supplied) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[1];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 100)); setup_callbacks(&f, &c, IDENTITY);
        x[0] = c.one; r = request(&f, &c, x, 1, method); r.options.maximum_iterations = 1;
        if (!supplied) r.jacobian = NULL;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        x[0] = c.zero;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && result.function_evaluations == 1 && result.jacobian_evaluations == 0);
        lmmc_numeric_optimize_solution_delete(result.solution);
        x[0] = c.one; c.model = SQUARE;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1.5", "1e-48"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.25", "1e-48"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        if (method == LMMC_NUMERIC_OPTIMIZE_BROYDEN) {
            r.options.maximum_iterations = 2;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT && result.function_evaluations == 4);
            CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1.4", "1e-48"));
            CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.04", "1e-48"));
            lmmc_numeric_optimize_solution_delete(result.solution); r.options.maximum_iterations = 1;
        }
        c.model = CONSTANT;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_SINGULAR_JACOBIAN && result.iterations == 0);
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.model = IDENTITY; c.fail_kind = FUNCTION; c.failure = LMMC_NUMERIC_DOMAIN;
        c.calls[FUNCTION] = 0;
        c.fail_at = method == LMMC_NUMERIC_OPTIMIZE_BROYDEN || !supplied ? 3 : 2;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE);
        CHECK(result.iterations == 0 && result.function_evaluations == c.fail_at && c.calls[FUNCTION] == c.fail_at);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.model = SQUARE; r.options.maximum_iterations = 2;
        c.calls[FUNCTION] = 0;
        c.fail_at = method == LMMC_NUMERIC_OPTIMIZE_BROYDEN ? 4 : supplied ? 3 : 5;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE);
        CHECK(result.iterations == 1 && result.function_evaluations == c.fail_at && c.calls[FUNCTION] == c.fail_at);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1.5", "1e-48"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.25", "1e-48"));
        lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
    }
    return 1;
}

static int gradient_final_states(void) {
    int method;
    for (method = LMMC_NUMERIC_OPTIMIZE_LBFGS; method <= LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT; method += 2) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[1];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 100)); setup_callbacks(&f, &c, QUADRATIC);
        x[0] = c.one; r = request(&f, &c, x, 1, method); r.options.maximum_iterations = 1;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0", "0"));
        CHECK(result.gradient_evaluations == 2 && result.objective_evaluations == 2);
        lmmc_numeric_optimize_solution_delete(result.solution);
        x[0] = c.zero;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && result.gradient_evaluations == 1 && result.objective_evaluations == 1);
        lmmc_numeric_optimize_solution_delete(result.solution); x[0] = c.one;
        c.scale = number(&f, "0.5");
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0.5", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.25", "0"));
        CHECK(near(lmmc_numeric_optimize_gradient_norm(result.solution), "0.25", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0.0625", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        r.options.relative_tolerance = c.scale;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        lmmc_numeric_optimize_solution_delete(result.solution); r.options.relative_tolerance = c.zero;
        r.options.maximum_iterations = 2;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.iterations == 2);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), method == LMMC_NUMERIC_OPTIMIZE_LBFGS ? "0" : "0.25", "0"));
        CHECK(result.code == (method == LMMC_NUMERIC_OPTIMIZE_LBFGS ? LMMC_NUMERIC_OK : LMMC_NUMERIC_NONCONVERGENCE));
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.scale = c.four; r.options.maximum_trials = 1;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED && result.iterations == 0);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "2", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "4", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.model = ABSOLUTE; r.options.maximum_trials = 50;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0", "0"));
        CHECK(lmmc_numeric_optimize_residual(result.solution) == NULL && lmmc_numeric_optimize_gradient_norm(result.solution) == NULL);
        lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
    }
    return 1;
}

static int least_squares_states(void) {
    int supplied, updates;
    for (supplied = 0; supplied <= 1; ++supplied) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[1];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 100)); setup_callbacks(&f, &c, IDENTITY);
        x[0] = c.one; r = request(&f, &c, x, 1, LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT);
        if (!supplied) r.jacobian = NULL;
        r.options.maximum_iterations = 1;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0.5", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.5", "0"));
        CHECK(near(lmmc_numeric_optimize_gradient_norm(result.solution), "0.5", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0.125", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        r.options.absolute_tolerance = number(&f, "0.5");
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.model = POSITIVE_SQUARE; r.options.absolute_tolerance = number(&f, "1e-45");
        r.options.initial_damping = number(&f, "1.5");
        for (updates = 0; updates <= 1; ++updates) {
            x[0] = updates ? number(&f, "0.5") : c.zero;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == (size_t)updates);
            CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "1e-45"));
            CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "1e-45"));
            CHECK(near(lmmc_numeric_optimize_gradient_norm(result.solution), "0", "1e-45"));
            lmmc_numeric_optimize_solution_delete(result.solution);
        }
        x[0] = number(&f, "0.5"); r.options.initial_damping = number(&f, "3.5");
        r.options.absolute_tolerance = c.zero; r.options.relative_tolerance = number(&f, "0.5");
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0.22222222222222222222222222222222222222222222222222222", "1e-45"));
        CHECK(compare(lmmc_numeric_optimize_residual(result.solution), c.one) > 0);
        CHECK(compare(lmmc_numeric_optimize_gradient_norm(result.solution), number(&f, "0.625")) < 0);
        lmmc_numeric_optimize_solution_delete(result.solution);
        if (supplied) {
            x[0] = c.zero; c.nonfinite = JACOBIAN; r.options.absolute_tolerance = c.two;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_DOMAIN && result.iterations == 0);
            CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
            CHECK(lmmc_numeric_optimize_gradient_norm(result.solution) == NULL);
            lmmc_numeric_optimize_solution_delete(result.solution);
        }
        clear(&f);
    }
    return 1;
}

static int rectangular_bounds(void) {
    int supplied;
    for (supplied = 0; supplied < 2; ++supplied) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[1], *lo[1], *hi[1];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 60)); setup_callbacks(&f, &c, FIT);
        x[0] = lo[0] = c.zero;
        hi[0] = c.one;
        r = request(&f, &c, x, 1, LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT);
        r.residual_count = 2;
        r.lower_bounds = lo;
        r.upper_bounds = hi;
        r.options.initial_damping = number(&f, "0.001");
        if (!supplied) r.jacobian = NULL;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.residual_count == 2 && result.step_rank == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "2", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "2", "0"));
        CHECK(near(lmmc_numeric_optimize_gradient_norm(result.solution), "0", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        c.scale = hi[0] = c.three;
        x[0] = c.three;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "2", "1e-28"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "1", "1e-28"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        lo[0] = hi[0];
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && result.function_evaluations == 1);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "3", "0"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "2", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
        clear(&f);
    }
    return 1;
}

static int minimization_values(void) {
    int precision, method;
    for (precision = 15; precision <= 100; precision += 85)
        for (method = LMMC_NUMERIC_OPTIMIZE_LBFGS; method <= LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT; method += 2) {
            fixture f = {0}; callbacks c;
            const lmmc_decimal_t *x[2];
            lmmc_numeric_optimize_request_t r;
            lmmc_numeric_optimize_result_t result;
            const lmmc_decimal_t *state[2];
            lmmc_decimal_t *g[2], *obj[1], *norm;
            uint32_t status = 0;
            CHECK(lmmc_numeric_context_init(&f.context, precision)); setup_callbacks(&f, &c, QUADRATIC);
            x[0] = number(&f, "3"); x[1] = number(&f, "-2");
            r = request(&f, &c, x, 2, method);
            r.options.lbfgs_memory = 1; r.options.maximum_iterations = 2000;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.iterations > 2);
            state[0] = lmmc_numeric_optimize_value(result.solution, 0);
            state[1] = lmmc_numeric_optimize_value(result.solution, 1);
            CHECK(near(state[0], "0", precision == 100 ? "1e-89" : "1e-9"));
            CHECK(near(state[1], "0", precision == 100 ? "1e-89" : "1e-9"));
            g[0] = number(&f, "0"); g[1] = number(&f, "0"); obj[0] = number(&f, "0"); norm = number(&f, "0");
            CHECK(gradient(state, 2, g, 2, &c, &f.context) == LMMC_NUMERIC_OK);
            CHECK(objective(state, 2, obj, 1, &c, &f.context) == LMMC_NUMERIC_OK);
            CHECK(compare(obj[0], lmmc_numeric_optimize_objective(result.solution)) == 0);
            CHECK(lmmc_decimal_multiply_q(norm, g[0], g[0], &f.context.decimal, &status));
            CHECK(lmmc_decimal_fma_q(norm, g[1], g[1], norm, &f.context.decimal, &status));
            CHECK(lmmc_decimal_sqrt_q(norm, norm, &f.context.decimal, &status));
            CHECK(compare(norm, r.options.absolute_tolerance) <= 0);
            CHECK(compare(lmmc_numeric_optimize_residual(result.solution), r.options.absolute_tolerance) <= 0);
            lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
        }
    {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[2];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 100)); setup_callbacks(&f, &c, ROSENBROCK);
        x[0] = number(&f, "-1.2"); x[1] = c.one;
        r = request(&f, &c, x, 2, LMMC_NUMERIC_OPTIMIZE_LBFGS);
        r.options.maximum_iterations = 2000; r.options.absolute_tolerance = number(&f, "1e-30");
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations > r.options.lbfgs_memory);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "1e-27"));
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 1), "1", "1e-27"));
        CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0", "1e-54"));
        CHECK(compare(lmmc_numeric_optimize_gradient_norm(result.solution), r.options.absolute_tolerance) <= 0);
        lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
    }
    return 1;
}

static int callback_failures(void) {
    int method, kind, bad;
    for (method = 0; method <= 4; ++method) for (kind = 0; kind <= 3; ++kind) {
        const int minimizer = method == LMMC_NUMERIC_OPTIMIZE_LBFGS || method == LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT;
        if (minimizer ? kind < OBJECTIVE : kind > JACOBIAN) continue;
        if (method == LMMC_NUMERIC_OPTIMIZE_BROYDEN && kind == JACOBIAN) continue;
        for (bad = 0; bad < 3; ++bad) {
            fixture f = {0}; callbacks c;
            const lmmc_decimal_t *x[1];
            lmmc_numeric_optimize_request_t r;
            lmmc_numeric_optimize_result_t result;
            CHECK(lmmc_numeric_context_init(&f.context, 15)); setup_callbacks(&f, &c, IDENTITY);
            x[0] = c.one; r = request(&f, &c, x, 1, method);
            if (!bad) { c.fail_kind = kind; c.fail_at = 1; c.failure = LMMC_NUMERIC_RESOURCE_LIMIT; }
            else if (bad == 1) c.unwritten = kind;
            else c.nonfinite = kind;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == (bad ? LMMC_NUMERIC_DOMAIN : LMMC_NUMERIC_RESOURCE_LIMIT));
            CHECK(result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE && result.iterations == 0);
            CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
            CHECK(c.calls[kind] == 1);
            if (kind == FUNCTION || kind == GRADIENT) CHECK(lmmc_numeric_optimize_residual(result.solution) == NULL);
            if (kind == JACOBIAN) CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
            if (kind == OBJECTIVE) CHECK(lmmc_numeric_optimize_objective(result.solution) == NULL);
            lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
        }
    }
    for (method = 0; method <= 4; ++method) {
        fixture f = {0}; callbacks c;
        const lmmc_decimal_t *x[1];
        lmmc_numeric_optimize_request_t r;
        lmmc_numeric_optimize_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 15)); setup_callbacks(&f, &c, IDENTITY);
        x[0] = c.one; r = request(&f, &c, x, 1, method);
        c.fail_kind = method == 2 || method == 4 ? OBJECTIVE : FUNCTION;
        c.fail_at = 2; c.failure = LMMC_NUMERIC_INTERRUPTED;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && c.calls[c.fail_kind] == 2);
        CHECK(result.iterations == 0 && near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
        if (method == 2 || method == 4) CHECK(near(lmmc_numeric_optimize_objective(result.solution), "0.5", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution); clear(&f);
    }
    return 1;
}

static int invalid_request(lmmc_numeric_optimize_request_t *r, lmmc_numeric_context_t *context,
    lmmc_numeric_code_t expected) {
    lmmc_numeric_optimize_result_t result = lmmc_numeric_optimize_q(r, context);
    int ok = result.code == expected && result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE &&
        !result.solution && !result.function_evaluations && !result.jacobian_evaluations &&
        !result.objective_evaluations && !result.gradient_evaluations;
    lmmc_numeric_optimize_solution_delete(result.solution);
    return ok;
}
static int validation(void) {
    fixture f = {0}; callbacks c;
    const lmmc_decimal_t *x[1];
    lmmc_numeric_optimize_request_t r, bad;
    int method;
    CHECK(lmmc_numeric_context_init(&f.context, 15)); setup_callbacks(&f, &c, IDENTITY);
    x[0] = c.one; r = request(&f, &c, x, 1, 0);
    CHECK(invalid_request(NULL, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(invalid_request(&r, NULL, LMMC_NUMERIC_INVALID_ARGUMENT));
    for (method = 0; method <= 4; ++method) {
        r.method = (lmmc_numeric_optimize_method_t)method;
        bad = r; bad.dimension = 0; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.dimension = SIZE_MAX; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_RESOURCE_LIMIT));
        bad = r; bad.initial_state = NULL; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.options.maximum_iterations = 0; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.options.absolute_tolerance = number(&f, "-1"); CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.options.relative_tolerance = c.one; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.options.relative_tolerance = number(&f, "-0.1"); CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.options.absolute_tolerance = NULL; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        bad = r; bad.function = NULL; bad.gradient = NULL;
        CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        if (method >= 2) {
            bad = r; bad.options.maximum_trials = 0; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        }
        if (method == LMMC_NUMERIC_OPTIMIZE_LBFGS) {
            bad = r; bad.options.lbfgs_memory = 0; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
            bad = r; bad.options.lbfgs_memory = SIZE_MAX; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_RESOURCE_LIMIT));
        }
        if (method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT) {
            bad = r; bad.options.initial_damping = c.zero; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
            bad = r; bad.residual_count = SIZE_MAX; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_RESOURCE_LIMIT));
            bad = r; bad.lower_bounds = &c.two; CHECK(invalid_request(&bad, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
        }
    }
    r.method = (lmmc_numeric_optimize_method_t)5; CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
    r.method = (lmmc_numeric_optimize_method_t)99; CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
    r.method = LMMC_NUMERIC_OPTIMIZE_NEWTON;
    x[0] = number(&f, "NaN"); CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_DOMAIN)); x[0] = c.one;
    f.context.decimal.precision = 0; CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    x[0] = number(&f, "123456789"); f.context.max_coefficient_bits = 3;
    CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_RESOURCE_LIMIT));
    CHECK(lmmc_numeric_optimize_value(NULL, 0) == NULL);
    CHECK(lmmc_numeric_optimize_residual(NULL) == NULL);
    CHECK(lmmc_numeric_optimize_gradient_norm(NULL) == NULL);
    CHECK(lmmc_numeric_optimize_objective(NULL) == NULL);
    lmmc_numeric_optimize_solution_delete(NULL);
    clear(&f);
    return 1;
}

static int scales_and_payloads(void) {
    fixture f = {0}; callbacks c;
    const lmmc_decimal_t *x[2];
    lmmc_numeric_optimize_request_t r;
    lmmc_numeric_optimize_result_t result;
    int small, method;
    CHECK(lmmc_numeric_context_init(&f.context, 15)); setup_callbacks(&f, &c, IDENTITY);
    x[0] = c.one; x[1] = c.one; r = request(&f, &c, x, 2, 0);
    f.context.decimal.emax = 300; f.context.decimal.emin = -300;
    r.options.absolute_tolerance = number(&f, "1e250");
    for (small = 0; small <= 1; ++small) {
        x[0] = number(&f, small ? "3e-200" : "3e200");
        x[1] = number(&f, small ? "4e-200" : "4e200");
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0);
        CHECK(near(lmmc_numeric_optimize_residual(result.solution), small ? "5e-200" : "5e200", "0"));
        lmmc_numeric_optimize_solution_delete(result.solution);
    }
    for (method = 0; method <= 4; ++method) {
        r.method = (lmmc_numeric_optimize_method_t)method; r.dimension = 1;
        x[0] = number(&f, "1.0000000000000000000000000000000000000001");
        c.expected_initial = x[0]; c.initial_seen = 0;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 0 && c.initial_seen);
        CHECK(compare(lmmc_numeric_optimize_value(result.solution, 0), x[0]) == 0);
        lmmc_numeric_optimize_solution_delete(result.solution);
    }
    c.expected_initial = NULL; r.method = LMMC_NUMERIC_OPTIMIZE_NEWTON; r.jacobian = NULL;
    CHECK(lmmc_numeric_context_init(&f.context, 3)); c.precision = 3;
    f.context.decimal.emax = 2; f.context.decimal.emin = -2;
    x[0] = number(&f, "999"); r.options.absolute_tolerance = c.zero; r.options.maximum_iterations = 1;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1 && result.function_evaluations == 3);
    CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "0"));
    lmmc_numeric_optimize_solution_delete(result.solution);
    /* The requested h underflows; next-plus supplies a nonzero actual increment. */
    CHECK(lmmc_numeric_context_init(&f.context, 1)); c.precision = 1;
    f.context.decimal.emin = 0; f.context.decimal.emax = 3; x[0] = c.one;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
    CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0", "0"));
    lmmc_numeric_optimize_solution_delete(result.solution);
    clear(&f);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live, work, budget; int cancelled; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *h = (heap *)user;
    void *result;
    if (++h->calls == h->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++h->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *h = (heap *)user;
    if (value) { if (!h->live) abort(); --h->live; free(value); }
}
static int charge(void *user, size_t steps) {
    heap *h = (heap *)user;
    if (h->cancelled || steps > h->budget - h->work) return 0;
    h->work += steps;
    return 1;
}
static int scalar_diagnostics(const lmmc_numeric_optimize_result_t *result, int method, int model) {
    fixture f = {0};
    uint32_t status = 0;
    const lmmc_decimal_t *x, *residual, *gradient_norm, *objective_value;
    lmmc_decimal_t *expected, *half, *two;
    const int minimizer = method == LMMC_NUMERIC_OPTIMIZE_LBFGS || method == LMMC_NUMERIC_OPTIMIZE_GRADIENT_DESCENT;
    if (!result->solution) return 1;
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    x = lmmc_numeric_optimize_value(result->solution, 0);
    residual = lmmc_numeric_optimize_residual(result->solution);
    gradient_norm = lmmc_numeric_optimize_gradient_norm(result->solution);
    objective_value = lmmc_numeric_optimize_objective(result->solution);
    CHECK(x && lmmc_decimal_kind(x) == LMMC_DECIMAL_FINITE);
    expected = number(&f, "0"); half = number(&f, "0.5"); two = number(&f, "2");
    CHECK(lmmc_decimal_copy_q(expected, x, &status));
    if (model == SQUARE) {
        CHECK(lmmc_decimal_multiply_q(expected, x, x, &f.context.decimal, &status));
        CHECK(lmmc_decimal_subtract_q(expected, expected, two, &f.context.decimal, &status));
    } else if (minimizer) CHECK(lmmc_decimal_multiply_q(expected, x, half, &f.context.decimal, &status));
    CHECK(lmmc_decimal_copy_abs_q(expected, expected, &status));
    if (residual) CHECK(compare(residual, expected) == 0);
    if (gradient_norm) CHECK(compare(gradient_norm, expected) == 0);
    if (objective_value) {
        CHECK(minimizer || method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT);
        CHECK(lmmc_decimal_multiply_q(expected, x, x, &f.context.decimal, &status));
        if (minimizer) CHECK(lmmc_decimal_multiply_q(expected, expected, half, &f.context.decimal, &status));
        CHECK(lmmc_decimal_divide_q(expected, expected, two, &f.context.decimal, &status));
        CHECK(compare(objective_value, expected) == 0);
    }
    clear(&f);
    return 1;
}

static int resource_failures(void) {
    fixture f = {0}; callbacks c; heap h = {0};
    const lmmc_decimal_t *x[1];
    lmmc_numeric_optimize_request_t r;
    lmmc_numeric_optimize_result_t result;
    int variant;
    size_t fail, allocations, work;
    CHECK(lmmc_numeric_context_init(&f.context, 15)); setup_callbacks(&f, &c, IDENTITY);
    c.scale = number(&f, "0.5"); x[0] = c.one; r = request(&f, &c, x, 1, 0);
    r.options.maximum_iterations = 2;
    f.context.allocator.user = &h; f.context.allocator.allocate = allocate; f.context.allocator.deallocate = deallocate;
    f.context.work_user = &h; f.context.charge = charge;
    for (variant = 0; variant < 7; ++variant) {
        r.method = (lmmc_numeric_optimize_method_t)(variant < 5 ? variant : variant == 5 ? 0 : 3);
        r.jacobian = variant < 5 ? jacobian : NULL;
        c.model = variant == LMMC_NUMERIC_OPTIMIZE_BROYDEN ? SQUARE : IDENTITY;
        h.calls = h.fail_at = h.work = 0; h.budget = SIZE_MAX;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK || result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT);
        allocations = h.calls; work = h.work;
        lmmc_numeric_optimize_solution_delete(result.solution); CHECK(h.live == 0);
        for (fail = 1; fail <= allocations; ++fail) {
            h.calls = h.work = 0; h.fail_at = fail;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE);
            CHECK(scalar_diagnostics(&result, r.method, c.model));
            lmmc_numeric_optimize_solution_delete(result.solution); CHECK(h.live == 0);
        }
        h.fail_at = 0;
        /* Every charged boundary, including after an accepted update, unwinds. */
        for (fail = 0; fail < work; ++fail) {
            h.calls = h.work = 0; h.budget = fail;
            result = lmmc_numeric_optimize_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.stop == LMMC_NUMERIC_OPTIMIZE_EXECUTION_FAILURE);
            CHECK(scalar_diagnostics(&result, r.method, c.model));
            lmmc_numeric_optimize_solution_delete(result.solution); CHECK(h.live == 0);
        }
        h.work = 0; h.budget = SIZE_MAX; h.cancelled = 1;
        CHECK(invalid_request(&r, &f.context, LMMC_NUMERIC_INTERRUPTED)); CHECK(h.live == 0);
        h.cancelled = 0; h.work = 0;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK || result.stop == LMMC_NUMERIC_OPTIMIZE_ITERATION_LIMIT);
        lmmc_numeric_optimize_solution_delete(result.solution); CHECK(h.live == 0);
    }
    clear(&f);
    return 1;
}

static int nonlinear_and_stops(void) {
    fixture f = {0}; callbacks c;
    const lmmc_decimal_t *x[2];
    lmmc_numeric_optimize_request_t r;
    lmmc_numeric_optimize_result_t result;
    int method;
    CHECK(lmmc_numeric_context_init(&f.context, 100)); setup_callbacks(&f, &c, NONLINEAR);
    x[0] = number(&f, "0.5"); x[1] = number(&f, "1.5");
    r = request(&f, &c, x, 2, 0); r.options.maximum_iterations = 1000;
    for (method = 0; method <= 3; ++method) {
        if (method == LMMC_NUMERIC_OPTIMIZE_LBFGS) continue;
        r.method = (lmmc_numeric_optimize_method_t)method;
        result = lmmc_numeric_optimize_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "1e-88"));
        CHECK(near(lmmc_numeric_optimize_value(result.solution, 1), "2", "1e-88"));
        CHECK(compare(lmmc_numeric_optimize_residual(result.solution), r.options.absolute_tolerance) <= 0 ||
            (method == LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT &&
             compare(lmmc_numeric_optimize_gradient_norm(result.solution), r.options.absolute_tolerance) <= 0));
        lmmc_numeric_optimize_solution_delete(result.solution);
    }
    r.dimension = 1; r.method = LMMC_NUMERIC_OPTIMIZE_NEWTON; x[0] = c.one;
    c.model = SQUARE; r.options.maximum_iterations = 1; r.options.relative_tolerance = number(&f, "0.5");
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.iterations == 1);
    CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.25", "0"));
    lmmc_numeric_optimize_solution_delete(result.solution);
    CHECK(lmmc_numeric_context_init(&f.context, 15)); c.precision = 15;
    c.model = STALLED; c.scale = number(&f, "1e100"); r.options.relative_tolerance = c.zero;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT);
    CHECK(result.iterations == 0 && near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
    CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
    lmmc_numeric_optimize_solution_delete(result.solution);
    c.scale = number(&f, "-1"); r.method = LMMC_NUMERIC_OPTIMIZE_LEVENBERG_MARQUARDT;
    r.options.maximum_trials = 3;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED);
    CHECK(result.iterations == 0 && result.function_evaluations == 4);
    CHECK(result.rejected_trials == 3 && near(lmmc_numeric_optimize_objective(result.solution), "0.5", "0"));
    CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "1", "0"));
    CHECK(near(lmmc_numeric_optimize_residual(result.solution), "1", "0"));
    CHECK(near(lmmc_numeric_optimize_gradient_norm(result.solution), "1", "0"));
    lmmc_numeric_optimize_solution_delete(result.solution);
    c.model = IDENTITY; c.fail_kind = JACOBIAN; c.fail_at = c.calls[JACOBIAN] + 2;
    c.failure = LMMC_NUMERIC_INTERRUPTED;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.iterations == 1);
    CHECK(near(lmmc_numeric_optimize_value(result.solution, 0), "0.5", "0"));
    CHECK(near(lmmc_numeric_optimize_residual(result.solution), "0.5", "0"));
    CHECK(lmmc_numeric_optimize_gradient_norm(result.solution) == NULL);
    lmmc_numeric_optimize_solution_delete(result.solution);
    c.fail_kind = FUNCTION; c.fail_at = c.calls[FUNCTION] + 1; c.failure = (lmmc_numeric_code_t)99;
    result = lmmc_numeric_optimize_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INTERNAL_INVARIANT && result.function_evaluations == 1);
    lmmc_numeric_optimize_solution_delete(result.solution);
    clear(&f);
    return 1;
}

int main(void) {
    return root_methods() && root_final_states() && gradient_final_states() && least_squares_states() &&
        rectangular_bounds() && minimization_values() && callback_failures() && validation() && scales_and_payloads() &&
        nonlinear_and_stops() && resource_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
