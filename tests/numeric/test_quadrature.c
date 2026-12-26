#include <lmmc/numeric_quadrature.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_roots.h>
#include <lmmc/decimal_transcend.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct heap {
    size_t calls, fail_at, live;
} heap;

typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_numeric_quadrature_request_t request;
    lmmc_decimal_t *owned[32], *samples[2048];
    size_t owned_count, sample_count, calls, fail_at, cancel_at, poison_at, flag_at;
    size_t work, work_limit, allocation_at;
    uint32_t flags;
    int kind, degree, cancelled, duplicate, record, endpoint, wrong_precision;
    lmmc_numeric_code_t failure;
    lmmc_decimal_t *one, *scratch, *coefficient;
    heap memory;
} fixture;

static lmmc_decimal_t *number(const char *text) {
    uint32_t flags = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &flags);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &flags) || flags) abort();
    return value;
}

static int compare(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t flags = 0;
    int order = 2;
    if (!a || !b || !lmmc_decimal_order_q(&order, a, b, &flags) || flags) abort();
    return order;
}

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    const int ok = value && compare(value, expected) == 0;
    lmmc_decimal_delete(expected);
    return ok;
}

static int near_value(const lmmc_decimal_t *value, const lmmc_decimal_t *reference, const char *bound) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *difference = number("0"), *limit = number(bound);
    uint32_t flags = 0;
    int ok = value && reference;
    if (!lmmc_numeric_context_init(&context, 140)) abort();
    if (ok) {
        if (!lmmc_decimal_subtract_q(difference, value, reference, &context.decimal, &flags) ||
            !lmmc_decimal_abs_q(difference, difference, &context.decimal, &flags)) abort();
        ok = compare(difference, limit) < 0;
    }
    lmmc_decimal_delete(difference);
    lmmc_decimal_delete(limit);
    return ok;
}

static int near(const lmmc_decimal_t *value, const char *reference, const char *bound) {
    lmmc_decimal_t *expected = number(reference);
    const int ok = near_value(value, expected, bound);
    lmmc_decimal_delete(expected);
    return ok;
}

static lmmc_decimal_t *own(fixture *f, const char *text) {
    lmmc_decimal_t *value = number(text);
    if (f->owned_count == sizeof(f->owned) / sizeof(f->owned[0])) abort();
    f->owned[f->owned_count++] = value;
    return value;
}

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
        --h->live;
        free(value);
    }
}

static int charge(void *user, size_t steps) {
    fixture *f = (fixture *)user;
    if (steps > f->work_limit - f->work) return 0;
    f->work += steps;
    return !f->cancelled;
}

static lmmc_numeric_code_t function(const lmmc_decimal_t *x, lmmc_decimal_t *out,
    void *user, const lmmc_numeric_context_t *context, uint32_t *flags) {
    fixture *f = (fixture *)user;
    size_t i;
    int ok = 1;
    ++f->calls;
    if (context->decimal.precision != f->context.decimal.precision) f->wrong_precision = 1;
    if (f->request.lower && (compare(x, f->request.lower) == 0 || compare(x, f->request.upper) == 0))
        f->endpoint = 1;
    if (f->record) {
        if (f->sample_count == sizeof(f->samples) / sizeof(f->samples[0])) return LMMC_NUMERIC_RESOURCE_LIMIT;
        for (i = 0; i < f->sample_count; ++i)
            if (compare(x, f->samples[i]) == 0) f->duplicate = 1;
        f->samples[f->sample_count] = number("0");
        ok = lmmc_decimal_copy_q(f->samples[f->sample_count++], x, flags);
    }
    if (f->calls == f->poison_at) return LMMC_NUMERIC_OK;
    if (f->kind == 0 || f->kind == 4) {
        ok = ok && lmmc_decimal_set_i64_q(out, 1, &context->decimal, flags);
        for (i = 0; i < (size_t)f->degree; ++i)
            ok = ok && lmmc_decimal_multiply_q(out, out, x, &context->decimal, flags);
        if (f->kind == 4) {
            ok = ok && lmmc_decimal_multiply_q(f->scratch, x, f->coefficient, &context->decimal, flags) &&
                lmmc_decimal_add_q(out, out, f->scratch, &context->decimal, flags);
        }
    } else if (f->kind == 1) {
        ok = ok && lmmc_decimal_exp_q(out, x, &context->decimal, flags);
    } else if (f->kind == 2) {
        /* The two endpoint singularities have independent integral pi. */
        if (equal(x, "0") || equal(x, "1")) return LMMC_NUMERIC_DOMAIN;
        ok = ok && lmmc_decimal_subtract_q(f->scratch, f->one, x, &context->decimal, flags) &&
            lmmc_decimal_multiply_q(out, x, f->scratch, &context->decimal, flags) &&
            lmmc_decimal_sqrt_q(out, out, &context->decimal, flags) &&
            lmmc_decimal_divide_q(out, f->one, out, &context->decimal, flags);
    } else if (f->kind == 3) {
        ok = ok && lmmc_decimal_set_i64_q(out, f->calls == 1, &context->decimal, flags);
    } else if (f->kind == 5) {
        ok = ok && lmmc_decimal_copy_q(out, f->coefficient, flags);
    } else if (f->kind == 6) {
        ok = ok && lmmc_decimal_copy_negate_q(f->scratch, x, flags) &&
            lmmc_decimal_exp_q(out, f->scratch, &context->decimal, flags);
    } else if (f->kind == 7) {
        ok = ok && lmmc_decimal_subtract_q(out, x, f->coefficient, &context->decimal, flags);
    } else if (f->kind == 8) {
        ok = ok && lmmc_decimal_copy_q(out, x, flags);
        for (i = 1; i <= 4; ++i)
            ok = ok && lmmc_decimal_set_u64_q(f->scratch, i, &context->decimal, flags) &&
                lmmc_decimal_subtract_q(f->scratch, x, f->scratch, &context->decimal, flags) &&
                lmmc_decimal_multiply_q(out, out, f->scratch, &context->decimal, flags);
        ok = ok && lmmc_decimal_fma_q(out, out, out, f->coefficient, &context->decimal, flags);
    } else if (f->kind == 9) {
        /* Compact endpoint layer: 17s max(1-sx,0)^16 has integral one. */
        ok = ok && lmmc_decimal_multiply_q(out, x, f->coefficient, &context->decimal, flags);
        if (ok && compare(out, f->one) >= 0)
            ok = lmmc_decimal_set_i64_q(out, 0, &context->decimal, flags);
        else {
            ok = ok && lmmc_decimal_subtract_q(out, f->one, out, &context->decimal, flags);
            for (i = 0; i < 4; ++i)
                ok = ok && lmmc_decimal_multiply_q(out, out, out, &context->decimal, flags);
            ok = ok && lmmc_decimal_set_i64_q(f->scratch, 17, &context->decimal, flags) &&
                lmmc_decimal_multiply_q(out, out, f->scratch, &context->decimal, flags) &&
                lmmc_decimal_multiply_q(out, out, f->coefficient, &context->decimal, flags);
        }
    }
    if (!ok) return LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (f->calls == f->cancel_at) f->cancelled = 1;
    if (f->calls == f->allocation_at) f->memory.fail_at = f->memory.calls + 1;
    if (f->calls == f->flag_at) *flags |= f->flags;
    if (f->calls == f->fail_at) return f->failure;
    return LMMC_NUMERIC_OK;
}

static void init(fixture *f, lmmc_numeric_quadrature_method_t method, int precision) {
    memset(f, 0, sizeof(*f));
    if (!lmmc_numeric_context_init(&f->context, precision)) abort();
    f->context.work_user = f;
    f->context.charge = charge;
    f->work_limit = SIZE_MAX;
    f->request.method = method;
    f->request.function = function;
    f->request.user = f;
    f->request.lower = own(f, "0");
    f->request.upper = own(f, "1");
    f->request.absolute_tolerance = own(f, "1e-11");
    f->request.relative_tolerance = own(f, "0");
    f->request.panels = 8;
    f->request.order = 8;
    f->request.maximum_depth = 20;
    f->request.maximum_levels = 16;
    f->request.maximum_evaluations = 100000;
    f->one = own(f, "1");
    f->scratch = own(f, "0");
    f->coefficient = own(f, "10000");
    f->failure = LMMC_NUMERIC_DOMAIN;
}

static void reset(fixture *f) {
    size_t i;
    for (i = 0; i < f->sample_count; ++i) lmmc_decimal_delete(f->samples[i]);
    f->sample_count = f->calls = f->work = 0;
    f->duplicate = f->endpoint = f->wrong_precision = f->cancelled = 0;
}

static void clear(fixture *f) {
    size_t i;
    reset(f);
    for (i = 0; i < f->owned_count; ++i) lmmc_decimal_delete(f->owned[i]);
}

static void release(lmmc_numeric_quadrature_result_t result) {
    lmmc_decimal_delete(result.value);
    lmmc_decimal_delete(result.absolute_error);
}

static int fixed_polynomials(void) {
    int precision, method, degree;
    const char *references[] = {"1", "0.5", "0.333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", "0.25"};
    for (precision = 15; precision <= 100; precision += 85) {
        for (method = 0; method < 2; ++method) for (degree = 0; degree <= (method ? 3 : 1); ++degree) {
            fixture f;
            lmmc_numeric_quadrature_result_t result;
            init(&f, (lmmc_numeric_quadrature_method_t)method, precision);
            f.degree = degree;
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && !result.absolute_error && result.evaluations == 9);
            CHECK(near(result.value, references[degree], precision == 15 ? "1e-13" : "1e-97"));
            CHECK(!f.wrong_precision);
            release(result);
            clear(&f);
        }
        for (method = 0; method < 2; ++method) {
            fixture f;
            lmmc_numeric_quadrature_result_t result;
            init(&f, (lmmc_numeric_quadrature_method_t)method, precision);
            f.kind = 7;
            f.record = 1;
            f.request.lower = f.coefficient = own(&f, "1e40");
            f.request.upper = own(&f, "10000000000000000000000000000000000000001");
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, "0.5"));
            CHECK(f.sample_count == 9 && !f.duplicate && !f.wrong_precision);
            CHECK(equal(f.samples[5], "10000000000000000000000000000000000000000.5"));
            release(result);
            clear(&f);
        }
    }
    return 1;
}

static int gaussian_moments(size_t m, size_t selected_order, int selected_precision) {
    const lmmc_numeric_quadrature_method_t methods[] = {
        LMMC_NUMERIC_QUADRATURE_LEGENDRE, LMMC_NUMERIC_QUADRATURE_HERMITE, LMMC_NUMERIC_QUADRATURE_LAGUERRE};
    const char *sqrt_pi = "1.7724538509055160272981674833411451827975494561223871282138077898529112845910321813749506567385446654162268236";
    size_t order, k;
    int precision;
    lmmc_numeric_context_t reference;
    CHECK(lmmc_numeric_context_init(&reference, 140));
    for (precision = 15; precision <= 100; precision += 85) {
        if (selected_precision && precision != selected_precision) continue;
        for (order = 1; order <= 20; ++order) {
            if (selected_order && order != selected_order) continue;
            fixture f;
            lmmc_numeric_quadrature_result_t result;
            lmmc_decimal_t *expected = number(m == 1 ? sqrt_pi : "1");
            lmmc_decimal_t *factor = number("1"), *ratio = number("0"), *two = number("2");
            uint32_t flags = 0;
            init(&f, methods[m], precision);
            f.request.order = order;
            f.degree = (int)(2 * order - (m == 2 ? 1 : 2));
            if (m == 0) {
                f.request.lower = own(&f, "-1");
                CHECK(lmmc_decimal_set_i64_q(factor, f.degree + 1, &reference.decimal, &flags));
                CHECK(lmmc_decimal_divide_q(expected, two, factor, &reference.decimal, &flags));
            } else {
                /* Gaussian moments: Gamma(k+1/2), or k!, not a second quadrature rule. */
                for (k = 1; k <= (m == 1 ? (size_t)f.degree / 2 : (size_t)f.degree); ++k) {
                    CHECK(lmmc_decimal_set_u64_q(factor, m == 1 ? 2 * k - 1 : k, &reference.decimal, &flags));
                    CHECK(lmmc_decimal_multiply_q(expected, expected, factor, &reference.decimal, &flags));
                    if (m == 1) CHECK(lmmc_decimal_divide_q(expected, expected, two, &reference.decimal, &flags));
                }
                f.request.lower = f.request.upper = NULL;
            }
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.evaluations == order && !result.absolute_error);
            CHECK(result.value && !f.wrong_precision && lmmc_decimal_digits(result.value) <= (size_t)precision);
            CHECK(lmmc_decimal_divide_q(ratio, result.value, expected, &reference.decimal, &flags));
            CHECK(near(ratio, "1", precision == 15 ? "2e-12" : "2e-90"));
            release(result);
            clear(&f);
            lmmc_decimal_delete(expected);
            lmmc_decimal_delete(factor);
            lmmc_decimal_delete(ratio);
            lmmc_decimal_delete(two);
        }
    }
    return 1;
}

static int gaussian_nodes_weights(void) {
    const lmmc_numeric_quadrature_method_t methods[] = {
        LMMC_NUMERIC_QUADRATURE_LEGENDRE, LMMC_NUMERIC_QUADRATURE_HERMITE, LMMC_NUMERIC_QUADRATURE_LAGUERRE};
    lmmc_numeric_context_t context;
    size_t m;
    CHECK(lmmc_numeric_context_init(&context, 130));
    for (m = 0; m < 3; ++m) {
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        lmmc_decimal_t *square = number("0"), *expected = number("1"), *factor = number("3");
        uint32_t flags = 0;
        init(&f, methods[m], 100);
        f.request.order = m == 1 ? 3 : 2;
        f.kind = 3;
        f.record = 1;
        f.request.lower = own(&f, "-1");
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && f.sample_count == f.request.order && !f.wrong_precision);
        CHECK(compare(f.samples[0], f.samples[1]) < 0);
        if (m == 0) {
            CHECK(lmmc_decimal_multiply_q(square, f.samples[0], f.samples[0], &context.decimal, &flags));
            CHECK(lmmc_decimal_divide_q(expected, expected, factor, &context.decimal, &flags));
            CHECK(near_value(square, expected, "1e-100"));
            CHECK(near(result.value, "1", "1e-98"));
        } else if (m == 1) {
            CHECK(lmmc_decimal_multiply_q(square, f.samples[0], f.samples[0], &context.decimal, &flags));
            CHECK(near(square, "1.5", "1e-100") && equal(f.samples[1], "0"));
            CHECK(lmmc_decimal_set_i64_q(factor, 6, &context.decimal, &flags));
            CHECK(lmmc_decimal_multiply_q(square, result.value, factor, &context.decimal, &flags));
            CHECK(near(square, "1.7724538509055160272981674833411451827975494561223871282138077898529112845910321813749506567385446654162268236", "1e-98"));
        } else {
            CHECK(lmmc_decimal_set_i64_q(factor, 2, &context.decimal, &flags));
            CHECK(lmmc_decimal_subtract_q(square, f.samples[0], factor, &context.decimal, &flags));
            CHECK(lmmc_decimal_multiply_q(square, square, square, &context.decimal, &flags));
            CHECK(near(square, "2", "1e-100"));
            CHECK(lmmc_decimal_set_i64_q(factor, 4, &context.decimal, &flags));
            CHECK(lmmc_decimal_multiply_q(square, result.value, factor, &context.decimal, &flags));
            CHECK(near_value(square, f.samples[1], "1e-98"));
        }
        release(result);
        clear(&f);
        lmmc_decimal_delete(square);
        lmmc_decimal_delete(expected);
        lmmc_decimal_delete(factor);
    }
    return 1;
}

static int orientation(int selected_method) {
    int method;
    for (method = 0; method <= LMMC_NUMERIC_QUADRATURE_TANH_SINH; ++method) {
        if (selected_method >= 0 && method != selected_method) continue;
        fixture f;
        lmmc_numeric_quadrature_result_t forward, backward, zero;
        const lmmc_decimal_t *swap;
        init(&f, (lmmc_numeric_quadrature_method_t)method, 30);
        f.degree = 1;
        forward = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(forward.code == LMMC_NUMERIC_OK && near(forward.value, "0.5", "1e-11"));
        swap = f.request.lower; f.request.lower = f.request.upper; f.request.upper = swap;
        reset(&f);
        backward = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(backward.code == LMMC_NUMERIC_OK && near(backward.value, "-0.5", "1e-11"));
        CHECK(forward.evaluations == backward.evaluations);
        f.request.upper = f.request.lower;
        f.request.maximum_evaluations = 0;
        reset(&f);
        zero = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(zero.code == LMMC_NUMERIC_OK && equal(zero.value, "0") && zero.evaluations == 0);
        if (method >= LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON)
            CHECK(zero.absolute_error && equal(zero.absolute_error, "0"));
        release(forward); release(backward); release(zero);
        clear(&f);
    }
    return 1;
}

static int nonpolynomial(int selected_method, int selected_precision) {
    const lmmc_numeric_quadrature_method_t methods[] = {
        LMMC_NUMERIC_QUADRATURE_TRAPEZOID, LMMC_NUMERIC_QUADRATURE_SIMPSON,
        LMMC_NUMERIC_QUADRATURE_LEGENDRE, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON,
        LMMC_NUMERIC_QUADRATURE_ROMBERG, LMMC_NUMERIC_QUADRATURE_TANH_SINH};
    const char *bounds[] = {"1e-5", "1e-9", "1e-14", "1e-10", "1e-10", "1e-10"};
    size_t m;
    int precision;
    for (precision = 15; precision <= 100; precision += 85) for (m = 0; m < 6; ++m) {
        if ((selected_method >= 0 && m != (size_t)selected_method) ||
            (selected_precision && precision != selected_precision)) continue;
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, methods[m], precision);
        f.kind = 1;
        f.request.panels = 128;
        if (precision == 100 && m >= 4) f.request.absolute_tolerance = own(&f, "1e-60");
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.wrong_precision);
        CHECK(near(result.value, "1.7182818284590452353602874713526624977572470936999595749669676277240766303535475945713821785251664274274663919",
                   precision == 100 && m >= 4 ? "1e-59" : bounds[m]));
        if (m >= 3) CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) <= 0);
        release(result);
        clear(&f);
    }
    return 1;
}

static int aliased_samples(void) {
    int method, offset;
    for (method = LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON; method <= LMMC_NUMERIC_QUADRATURE_ROMBERG; ++method)
        for (offset = 0; offset < 2; ++offset) {
            fixture f;
            lmmc_numeric_quadrature_result_t result;
            init(&f, (lmmc_numeric_quadrature_method_t)method, 30);
            f.kind = 8;
            f.coefficient = own(&f, offset ? "1" : "0");
            f.request.upper = own(&f, "4");
            f.request.absolute_tolerance = own(&f, "1e-12");
            f.request.maximum_levels = 8;
            f.request.maximum_depth = 10;
            f.request.maximum_evaluations = method == LMMC_NUMERIC_QUADRATURE_ROMBERG ? 3 : 5;
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT);
            CHECK(result.value && result.evaluations == f.request.maximum_evaluations);
            release(result);
            reset(&f);
            f.request.maximum_evaluations = 100000;
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            if (method == LMMC_NUMERIC_QUADRATURE_ROMBERG)
                CHECK(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_QUADRATURE_COMPLETE);
            else
                CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT);
            CHECK(near(result.value, offset ? "18.7763347763347763347763347763" : "14.7763347763347763347763347763", "1e-11"));
            CHECK(result.absolute_error && result.evaluations > 5 && !f.wrong_precision);
            release(result);
            clear(&f);
        }
    return 1;
}

static int adaptive_stops(void) {
    fixture f;
    lmmc_numeric_quadrature_result_t base, result;
    init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 30);
    f.degree = 6;
    f.request.maximum_depth = 0;
    base = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(base.code == LMMC_NUMERIC_NONCONVERGENCE && base.stop == LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT);
    CHECK(base.value && base.absolute_error && base.evaluations == 5 && base.refinements == 0);
    f.request.maximum_depth = 2;
    f.request.absolute_tolerance = own(&f, "1e-25");
    f.record = 1;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT);
    CHECK(result.evaluations == 17 && result.refinements == 3 && !f.duplicate);
    release(result);
    f.record = 0;
    f.request.maximum_depth = 20;
    f.request.maximum_evaluations = 8;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT);
    CHECK(result.evaluations == 5 && compare(result.value, base.value) == 0 && compare(result.absolute_error, base.absolute_error) == 0);
    release(result);
    f.request.maximum_evaluations = 3;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.value && !result.absolute_error && result.evaluations == 3);
    release(result);
    release(base);
    f.degree = 0;
    f.request.maximum_evaluations = 7;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT);
    CHECK(result.evaluations == 7 && equal(result.value, "1") && result.absolute_error);
    release(result);
    f.request.maximum_evaluations = 100000;
    f.cancel_at = 8;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.evaluations == 8 && equal(result.value, "1"));
    release(result);
    f.cancel_at = 0;
    f.degree = 6;
    f.request.absolute_tolerance = own(&f, "1e-12");
    f.request.relative_tolerance = own(&f, "1e-6");
    f.request.lower = own(&f, "-1");
    f.kind = 4;
    reset(&f);
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.refinements > 0);
    CHECK(near(result.value, "0.285714285714285714285714285714285714285714285714285714285714", "3e-7"));
    CHECK(near(result.absolute_error, "0", "3e-7"));
    release(result);
    clear(&f);
    init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 6);
    f.degree = 2;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT);
    CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) > 0);
    CHECK(equal(result.value, "0.333333"));
    release(result);
    clear(&f);
    init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 100);
    f.degree = 2;
    f.request.absolute_tolerance = own(&f, "1e-90");
    f.request.maximum_depth = 0;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && !f.wrong_precision && result.refinements == 0);
    CHECK(near(result.value, "0.333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", "1e-97"));
    CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) <= 0);
    release(result);
    reset(&f);
    f.request.maximum_depth = 20;
    f.request.lower = f.one;
    f.request.upper = own(&f, "0");
    f.kind = 5;
    f.coefficient = own(&f, "0");
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, "0") && equal(result.absolute_error, "0"));
    release(result);
    clear(&f);
    return aliased_samples();
}

static int level_and_evaluation_stops(void) {
    const lmmc_numeric_quadrature_method_t methods[] = {
        LMMC_NUMERIC_QUADRATURE_ROMBERG, LMMC_NUMERIC_QUADRATURE_TANH_SINH};
    size_t m;
    for (m = 0; m < 2; ++m) {
        fixture f;
        lmmc_numeric_quadrature_result_t first, second, partial;
        init(&f, methods[m], 30);
        f.kind = 1;
        f.request.maximum_levels = 1;
        f.request.absolute_tolerance = own(&f, "1e-25");
        first = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(first.code == LMMC_NUMERIC_NONCONVERGENCE && first.stop == LMMC_NUMERIC_QUADRATURE_LEVEL_LIMIT);
        CHECK(first.value && !first.absolute_error && first.refinements == 0);
        f.request.maximum_levels = 2;
        reset(&f);
        second = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(second.code == LMMC_NUMERIC_NONCONVERGENCE && second.stop == LMMC_NUMERIC_QUADRATURE_LEVEL_LIMIT);
        CHECK(second.value && second.absolute_error && second.refinements == 1);
        f.request.maximum_evaluations = second.evaluations - 1;
        reset(&f);
        partial = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(partial.code == LMMC_NUMERIC_NONCONVERGENCE && partial.stop == LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT);
        CHECK(compare(partial.value, first.value) == 0 && !partial.absolute_error);
        CHECK(partial.evaluations <= f.request.maximum_evaluations);
        release(partial);
        f.request.maximum_evaluations = 100000;
        f.fail_at = first.evaluations + 1;
        reset(&f);
        partial = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(partial.code == LMMC_NUMERIC_DOMAIN && partial.stop == LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE);
        CHECK(compare(partial.value, first.value) == 0 && !partial.absolute_error);
        release(first); release(second); release(partial);
        clear(&f);
    }
    return 1;
}

static int singular_endpoints(int selected_precision) {
    int precision;
    for (precision = 15; precision <= 100; precision += 85) {
        if (selected_precision && precision != selected_precision) continue;
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, LMMC_NUMERIC_QUADRATURE_TANH_SINH, precision);
        f.kind = 2;
        f.request.absolute_tolerance = own(&f, precision == 15 ? "1e-10" : "1e-75");
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.endpoint && !f.wrong_precision);
        CHECK(near(result.value, "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679821480865",
                   precision == 15 ? "1e-9" : "1e-74"));
        CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) <= 0);
        release(result);
        clear(&f);
        init(&f, LMMC_NUMERIC_QUADRATURE_TANH_SINH, precision);
        f.kind = 9;
        f.coefficient = own(&f, "1e12");
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.endpoint && near(result.value, "1", "1e-10"));
        CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) <= 0);
        release(result);
        reset(&f);
        f.request.method = LMMC_NUMERIC_QUADRATURE_GAUSS_KRONROD;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !f.endpoint && near(result.value, "1", "1e-10"));
        CHECK(result.absolute_error && compare(result.absolute_error, f.request.absolute_tolerance) <= 0);
        release(result);
        clear(&f);
    }
    return 1;
}

static int callback_boundaries(void) {
    fixture f;
    lmmc_numeric_quadrature_result_t base, result;
    int failure;
    init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 30);
    f.degree = 6;
    f.request.maximum_depth = 0;
    base = lmmc_numeric_quadrature_q(&f.request, &f.context);
    f.request.maximum_depth = 20;
    for (failure = 0; failure < 7; ++failure) {
        reset(&f);
        f.fail_at = f.poison_at = f.flag_at = f.cancel_at = 0;
        if (failure == 0) { f.fail_at = 6; f.failure = LMMC_NUMERIC_DOMAIN; }
        if (failure == 1) f.poison_at = 6;
        if (failure == 2) { f.flag_at = 6; f.flags = LMMC_DECIMAL_INVALID_OPERATION; }
        if (failure == 3) { f.flag_at = 6; f.flags = LMMC_DECIMAL_OVERFLOW; }
        if (failure == 4) { f.fail_at = 6; f.failure = LMMC_NUMERIC_RESOURCE_LIMIT; }
        if (failure == 5) { f.fail_at = 6; f.failure = (lmmc_numeric_code_t)99; }
        if (failure == 6) f.cancel_at = 6;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == (failure <= 2 ? LMMC_NUMERIC_DOMAIN : failure == 3 ? LMMC_NUMERIC_RANGE :
              failure == 4 ? LMMC_NUMERIC_RESOURCE_LIMIT : failure == 5 ? LMMC_NUMERIC_INTERNAL_INVARIANT : LMMC_NUMERIC_INTERRUPTED));
        CHECK(result.stop == LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE && result.evaluations == 6);
        CHECK(compare(result.value, base.value) == 0 && compare(result.absolute_error, base.absolute_error) == 0);
        if (failure == 2 || failure == 3) CHECK(result.status & f.flags);
        release(result);
    }
    f.fail_at = f.poison_at = f.flag_at = f.cancel_at = 0;
    reset(&f);
    f.flag_at = 1;
    f.flags = LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED;
    f.degree = 0;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & f.flags) == f.flags && equal(result.value, "1"));
    release(result); release(base);
    clear(&f);
    return 1;
}

static int resources(int selected_method) {
    int method;
    size_t fail_at, allocations;
    for (method = 0; method <= LMMC_NUMERIC_QUADRATURE_LAGUERRE; ++method) {
        if (selected_method >= 0 && method != selected_method) continue;
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, (lmmc_numeric_quadrature_method_t)method, 15);
        f.context.allocator.user = &f.memory;
        f.context.allocator.allocate = allocate;
        f.context.allocator.deallocate = deallocate;
        f.request.order = 2;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        allocations = f.memory.calls;
        release(result);
        CHECK(f.memory.live == 0);
        for (fail_at = 1; fail_at <= 24 && fail_at <= allocations; ++fail_at) {
            reset(&f);
            f.memory.calls = 0;
            f.memory.fail_at = fail_at;
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
            release(result);
            CHECK(f.memory.live == 0);
        }
        f.memory.fail_at = 0;
        reset(&f);
        f.work_limit = 10;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.stop == LMMC_NUMERIC_QUADRATURE_EXECUTION_FAILURE);
        release(result);
        CHECK(f.memory.live == 0);
        reset(&f);
        f.work_limit = SIZE_MAX;
        f.context.max_coefficient_bits = 1;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT);
        release(result);
        CHECK(f.memory.live == 0);
        reset(&f);
        f.context.max_coefficient_bits = SIZE_MAX;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        release(result);
        CHECK(f.memory.live == 0 && equal(f.request.lower, "0") && equal(f.request.upper, "1"));
        clear(&f);
    }
    if (selected_method < 0 || selected_method == LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON) {
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 30);
        f.degree = 6;
        f.context.allocator.user = &f.memory;
        f.context.allocator.allocate = allocate;
        f.context.allocator.deallocate = deallocate;
        f.allocation_at = 6;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && result.value && result.absolute_error);
        release(result);
        CHECK(f.memory.live == 0);
        f.allocation_at = f.memory.fail_at = 0;
        reset(&f);
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        release(result);
        CHECK(f.memory.live == 0);
        clear(&f);
    }
    return 1;
}

static int invalid_and_range(void) {
    fixture f;
    lmmc_numeric_quadrature_result_t result;
    int method;
    init(&f, LMMC_NUMERIC_QUADRATURE_TRAPEZOID, 15);
    f.request.method = (lmmc_numeric_quadrature_method_t)99;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value && !result.evaluations);
    f.request.method = LMMC_NUMERIC_QUADRATURE_TRAPEZOID;
    f.request.panels = 0;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value && !result.evaluations);
    f.request.method = LMMC_NUMERIC_QUADRATURE_SIMPSON;
    f.request.panels = 3;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT);
    f.request.method = LMMC_NUMERIC_QUADRATURE_LEGENDRE;
    f.request.order = 21;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT);
    f.request.method = LMMC_NUMERIC_QUADRATURE_ROMBERG;
    f.request.maximum_levels = 0;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT);
    f.request.maximum_levels = 2;
    f.request.absolute_tolerance = f.request.relative_tolerance;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT);
    clear(&f);
    for (method = 0; method <= LMMC_NUMERIC_QUADRATURE_LAGUERRE; ++method) {
        init(&f, (lmmc_numeric_quadrature_method_t)method, 15);
        f.request.maximum_evaluations = 0;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_EVALUATION_LIMIT);
        CHECK(!result.value && !result.absolute_error && !result.evaluations);
        clear(&f);
    }
    init(&f, LMMC_NUMERIC_QUADRATURE_TRAPEZOID, 15);
    f.kind = 5;
    f.coefficient = own(&f, "9e9");
    f.context.decimal.emax = 9;
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_OVERFLOW) && !result.value);
    clear(&f);
    init(&f, LMMC_NUMERIC_QUADRATURE_ADAPTIVE_SIMPSON, 3);
    f.context.decimal.emin = -2;
    f.request.upper = own(&f, "1e-100");
    result = lmmc_numeric_quadrature_q(&f.request, &f.context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.stop == LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT && !result.evaluations);
    clear(&f);
    return 1;
}

static int weighted_nonpolynomial(int selected_method, int selected_precision) {
    int precision, method;
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 130));
    for (precision = 15; precision <= 100; precision += 85) for (method = 0; method < 2; ++method) {
        if ((selected_method >= 0 && method != selected_method) ||
            (selected_precision && precision != selected_precision)) continue;
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        lmmc_decimal_t *expected = number("0.5");
        lmmc_decimal_t *quarter = number("0.25");
        lmmc_decimal_t *sqrt_pi = number("1.7724538509055160272981674833411451827975494561223871282138077898529112845910321813749506567385446654162268236");
        uint32_t flags = 0;
        init(&f, method ? LMMC_NUMERIC_QUADRATURE_LAGUERRE : LMMC_NUMERIC_QUADRATURE_HERMITE, precision);
        f.request.lower = f.request.upper = NULL;
        f.request.order = 20;
        f.kind = method ? 6 : 1;
        if (!method) {
            /* Complete the square: integral exp(-x*x+x) = sqrt(pi)*exp(1/4). */
            CHECK(lmmc_decimal_exp_q(expected, quarter, &context.decimal, &flags));
            CHECK(lmmc_decimal_multiply_q(expected, expected, sqrt_pi, &context.decimal, &flags));
        }
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.evaluations == 20);
        CHECK(near_value(result.value, expected, precision == 15 ? "1e-13" : method ? "1e-17" : "1e-27"));
        release(result);
        clear(&f);
        lmmc_decimal_delete(expected);
        lmmc_decimal_delete(quarter);
        lmmc_decimal_delete(sqrt_pi);
    }
    return 1;
}

static int guarded_precision_limits(void) {
    const lmmc_numeric_quadrature_method_t methods[] = {
        LMMC_NUMERIC_QUADRATURE_LEGENDRE, LMMC_NUMERIC_QUADRATURE_TANH_SINH};
    size_t m;
    for (m = 0; m < 2; ++m) {
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, methods[m], 100);
        f.context.max_coefficient_bits = 128;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value && !result.evaluations);
        f.context.max_coefficient_bits = SIZE_MAX;
        f.context.decimal.precision = LMMC_DECIMAL_MAX_PRECISION;
        reset(&f);
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value && !result.evaluations);
        clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, LMMC_NUMERIC_QUADRATURE_LAGUERRE, 15);
        f.request.order = 4;
        f.degree = 7;
        f.request.lower = f.request.upper = NULL;
        f.work_limit = 15000;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.evaluations == 4 && !result.absolute_error);
        CHECK(!f.wrong_precision && lmmc_decimal_digits(result.value) <= 15);
        CHECK(near(result.value, "5040", "1e-8"));
        release(result);
        clear(&f);
    }
    {
        fixture f;
        lmmc_numeric_quadrature_result_t result;
        init(&f, LMMC_NUMERIC_QUADRATURE_LAGUERRE, 100);
        f.request.order = 12;
        f.degree = 23;
        f.request.lower = f.request.upper = NULL;
        f.work_limit = 200000;
        result = lmmc_numeric_quadrature_q(&f.request, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.evaluations == 12 && !result.absolute_error);
        CHECK(!f.wrong_precision && lmmc_decimal_digits(result.value) <= 100);
        CHECK(near(result.value, "25852016738884976640000", "1e-70"));
        release(result);
        clear(&f);
    }
    return 1;
}

static int close_payload_bounds(int selected_method) {
    int method, negative, reversed;
    for (method = 0; method <= LMMC_NUMERIC_QUADRATURE_TANH_SINH; ++method)
        for (negative = 0; negative < 2; ++negative) for (reversed = 0; reversed < 2; ++reversed) {
            if (selected_method >= 0 && method != selected_method) continue;
            fixture f;
            lmmc_numeric_quadrature_result_t result;
            const lmmc_decimal_t *lower, *upper;
            init(&f, (lmmc_numeric_quadrature_method_t)method, 3);
            lower = own(&f, negative ? "-1.0002" : "1.0001");
            upper = own(&f, negative ? "-1.0001" : "1.0002");
            f.request.lower = reversed ? upper : lower;
            f.request.upper = reversed ? lower : upper;
            result = lmmc_numeric_quadrature_q(&f.request, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.evaluations > 0);
            CHECK(equal(result.value, reversed ? "-0.0001" : "0.0001"));
            CHECK(!f.wrong_precision);
            release(result);
            clear(&f);
        }
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    const char *methods[] = {"legendre", "hermite", "laguerre"};
    size_t m;
    if (argc == 4) {
        const int index = atoi(argv[2]), precision = atoi(argv[3]);
        if (precision != 15 && precision != 100) return 1;
        for (m = 0; m < sizeof(methods) / sizeof(methods[0]); ++m)
            if (strcmp(argv[1], methods[m]) == 0) {
                if (index < 1 || index > 20) return 1;
                return gaussian_moments(m, (size_t)index, precision) ? 0 : 1;
            }
        if (strcmp(argv[1], "nonpolynomial") == 0) {
            if (index < 0 || index > 5) return 1;
            return nonpolynomial(index, precision) ? 0 : 1;
        }
        if (strcmp(argv[1], "weighted_nonpolynomial") == 0) {
            if (index < 0 || index > 1) return 1;
            return weighted_nonpolynomial(index, precision) ? 0 : 1;
        }
    }
    if (argc == 3) {
        const int index = atoi(argv[2]);
        if (strcmp(argv[1], "singular_endpoints") == 0) {
            if (index != 15 && index != 100) return 1;
            return singular_endpoints(index) ? 0 : 1;
        }
        if (strcmp(argv[1], "resources") == 0) {
            if (index < 0 || index > LMMC_NUMERIC_QUADRATURE_LAGUERRE) return 1;
            return resources(index) ? 0 : 1;
        }
        if (strcmp(argv[1], "orientation") == 0) {
            if (index < 0 || index > LMMC_NUMERIC_QUADRATURE_TANH_SINH) return 1;
            return orientation(index) ? 0 : 1;
        }
        if (strcmp(argv[1], "close_payload_bounds") == 0) {
            if (index < 0 || index > LMMC_NUMERIC_QUADRATURE_TANH_SINH) return 1;
            return close_payload_bounds(index) ? 0 : 1;
        }
    }
    if (argc == 1) {
        for (m = 0; m < sizeof(methods) / sizeof(methods[0]); ++m)
            if (!gaussian_moments(m, 0, 0)) return 1;
    } else if (argc == 2) {
        for (m = 0; m < sizeof(methods) / sizeof(methods[0]); ++m)
            if (strcmp(argv[1], methods[m]) == 0) return gaussian_moments(m, 0, 0) ? 0 : 1;
        if (strcmp(argv[1], "fixed_polynomials") == 0) return fixed_polynomials() ? 0 : 1;
        if (strcmp(argv[1], "gaussian_nodes_weights") == 0) return gaussian_nodes_weights() ? 0 : 1;
        if (strcmp(argv[1], "adaptive_stops") == 0) return adaptive_stops() ? 0 : 1;
        if (strcmp(argv[1], "level_and_evaluation_stops") == 0) return level_and_evaluation_stops() ? 0 : 1;
        if (strcmp(argv[1], "callback_boundaries") == 0) return callback_boundaries() ? 0 : 1;
        if (strcmp(argv[1], "invalid_and_range") == 0) return invalid_and_range() ? 0 : 1;
        if (strcmp(argv[1], "guarded_precision_limits") == 0) return guarded_precision_limits() ? 0 : 1;
        if (strcmp(argv[1], "core") != 0) return 1;
    } else return 1;
    return fixed_polynomials() && close_payload_bounds(-1) && gaussian_nodes_weights() &&
        orientation(-1) && nonpolynomial(-1, 0) && adaptive_stops() && level_and_evaluation_stops() &&
        singular_endpoints(0) && weighted_nonpolynomial(-1, 0) && callback_boundaries() &&
        resources(-1) && invalid_and_range() && guarded_precision_limits() ? 0 : 1;
}
