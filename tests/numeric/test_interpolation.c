#include <lmmc/numeric_interpolation.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *owned[512];
    size_t count;
} fixture;

static lmmc_decimal_t *number(fixture *f, const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status || f->count == 512) abort();
    f->owned[f->count++] = value;
    return value;
}
static lmmc_decimal_t *integer(fixture *f, int64_t value) {
    uint32_t status = 0;
    lmmc_decimal_t *result = number(f, "0");
    if (!lmmc_decimal_set_i64_exact_q(result, value, &status) || status) abort();
    return result;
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
    int result;
    lmmc_decimal_t *expected = number(&f, text), *limit = number(&f, bound), *difference = number(&f, "0");
    if (!value || !lmmc_numeric_context_init(&f.context, 130) ||
        !lmmc_decimal_subtract_q(difference, value, expected, &f.context.decimal, &status) ||
        !lmmc_decimal_copy_abs_q(difference, difference, &status)) abort();
    result = compare(difference, limit) <= 0;
    clear(&f);
    return result;
}
static int failed(lmmc_numeric_array_result_t value, lmmc_numeric_code_t code) {
    int result = value.code == code && value.array == NULL;
    lmmc_numeric_array_delete(value.array);
    return result;
}

static int polynomial_methods(void) {
    const int precisions[] = {15, 100};
    size_t p, i;
    int method;
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        const lmmc_decimal_t *x[5], *y[5], *q[5];
        const int64_t nodes[] = {-2, -1, 1, 3, 5};
        const char *queries[] = {"-2", "-0.5", "0", "2.5", "5"};
        const char *expected[] = {"-3", "0", "1", "6", "11"};
        lmmc_numeric_interpolation_request_t r = {0};
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        for (i = 0; i < 5; ++i) {
            x[i] = integer(&f, nodes[i]); y[i] = integer(&f, 2 * nodes[i] + 1); q[i] = number(&f, queries[i]);
        }
        r.x = x; r.y = y; r.count = 5; r.queries = q; r.query_count = 5;
        r.controls.akima_tolerance = number(&f, "0");
        for (method = LMMC_NUMERIC_INTERPOLATION_LINEAR; method <= LMMC_NUMERIC_INTERPOLATION_AKIMA; ++method) {
            lmmc_numeric_array_result_t result;
            r.method = (lmmc_numeric_interpolation_method_t)method;
            result = lmmc_numeric_interpolate_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 5);
            for (i = 0; i < 5; ++i) CHECK(near(lmmc_numeric_array_get(result.array, i), expected[i], p ? "1e-95" : "1e-13"));
            CHECK(lmmc_numeric_array_get(result.array, 5) == NULL);
            lmmc_numeric_array_delete(result.array);
        }
        /* Unsorted, distinct Lagrange nodes and extrapolation reproduce x^3. */
        x[0] = integer(&f, 2); x[1] = integer(&f, -1); x[2] = integer(&f, 0); x[3] = integer(&f, 4);
        y[0] = integer(&f, 8); y[1] = integer(&f, -1); y[2] = integer(&f, 0); y[3] = integer(&f, 64);
        r.count = 4; r.method = LMMC_NUMERIC_INTERPOLATION_LAGRANGE;
        {
            const char *cubes[] = {"-8", "-0.125", "0", "15.625", "125"};
            lmmc_numeric_array_result_t result = lmmc_numeric_interpolate_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            for (i = 0; i < 5; ++i) CHECK(near(lmmc_numeric_array_get(result.array, i), cubes[i], p ? "1e-94" : "1e-12"));
            lmmc_numeric_array_delete(result.array);
        }
        r.count = 1;
        {
            lmmc_numeric_array_result_t result = lmmc_numeric_interpolate_q(&r, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            for (i = 0; i < 5; ++i) CHECK(near(lmmc_numeric_array_get(result.array, i), "8", "0"));
            lmmc_numeric_array_delete(result.array);
        }
        clear(&f);
    }
    return 1;
}

static int spline_boundaries(void) {
    fixture f = {0};
    const lmmc_decimal_t *x[5], *y[5], *q[5];
    lmmc_numeric_interpolation_request_t r = {0};
    lmmc_numeric_array_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    for (i = 0; i < 5; ++i) x[i] = integer(&f, (int64_t)i);
    y[0] = number(&f, "0"); y[1] = number(&f, "1"); y[2] = y[0];
    q[0] = number(&f, "0.25"); q[1] = number(&f, "0.5"); q[2] = number(&f, "0.75");
    r.method = LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE;
    r.x = x; r.y = y; r.count = 3; r.queries = q; r.query_count = 3;
    /* Natural moments (0,-3,0) give (3*x-x^3)/2 on [0,1]. */
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(near(lmmc_numeric_array_get(result.array, 0), "0.3671875", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 1), "0.6875", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 2), "0.9140625", "1e-95"));
    lmmc_numeric_array_delete(result.array);
    r.controls.boundary = (lmmc_numeric_spline_boundary_t)99;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.controls.boundary = LMMC_NUMERIC_SPLINE_PERIODIC;
    r.controls.periodic_tolerance = number(&f, "0");
    /* Three-node periodic moments (6,-6,6): 3*x^2-2*x^3. */
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(near(lmmc_numeric_array_get(result.array, 0), "0.15625", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 1), "0.5", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 2), "0.84375", "1e-95"));
    lmmc_numeric_array_delete(result.array);
    y[3] = number(&f, "-1"); y[4] = y[0]; r.count = 5;
    q[0] = number(&f, "0.5"); q[1] = number(&f, "2.5"); q[2] = number(&f, "3.5");
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(near(lmmc_numeric_array_get(result.array, 0), "0.6875", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 1), "-0.6875", "1e-95"));
    CHECK(near(lmmc_numeric_array_get(result.array, 2), "-0.6875", "1e-95"));
    lmmc_numeric_array_delete(result.array);
    y[4] = number(&f, "1e-40");
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.controls.periodic_tolerance = number(&f, "1e-39");
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK); lmmc_numeric_array_delete(result.array);
    y[0] = number(&f, "-1e-150"); y[4] = number(&f, "1");
    r.controls.periodic_tolerance = number(&f, "1");
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    /* Nonuniform clamped and not-a-knot recover a cubic, including endpoint slopes. */
    x[0] = number(&f, "-1"); x[1] = number(&f, "0.25"); x[2] = number(&f, "2"); x[3] = number(&f, "5");
    y[0] = number(&f, "-1"); y[1] = number(&f, "0.015625"); y[2] = number(&f, "8"); y[3] = number(&f, "125");
    r.count = 4;
    r.controls.derivative_left = number(&f, "3"); r.controls.derivative_right = number(&f, "75");
    for (i = LMMC_NUMERIC_SPLINE_CLAMPED; i <= LMMC_NUMERIC_SPLINE_NOT_A_KNOT; ++i) {
        r.controls.boundary = (lmmc_numeric_spline_boundary_t)i;
        result = lmmc_numeric_interpolate_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "0.125", "1e-94"));
        CHECK(near(lmmc_numeric_array_get(result.array, 1), "15.625", "1e-94"));
        CHECK(near(lmmc_numeric_array_get(result.array, 2), "42.875", "1e-94"));
        lmmc_numeric_array_delete(result.array);
    }
    r.count = 3; r.query_count = 1;
    y[0] = number(&f, "1"); y[1] = number(&f, "0.0625"); y[2] = number(&f, "4");
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && near(lmmc_numeric_array_get(result.array, 0), "0.25", "1e-95"));
    lmmc_numeric_array_delete(result.array);
    clear(&f);
    return 1;
}

static int shape_preservation(void) {
    fixture f = {0};
    const lmmc_decimal_t *x[5], *y[5], *q[81];
    lmmc_numeric_interpolation_request_t r = {0};
    lmmc_numeric_array_result_t result;
    lmmc_decimal_t *denominator;
    uint32_t flags = 0;
    size_t i;
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    for (i = 0; i < 5; ++i) x[i] = integer(&f, (int64_t)i);
    y[0] = number(&f, "0"); y[1] = number(&f, "0.1"); y[2] = number(&f, "0.1");
    y[3] = number(&f, "3"); y[4] = number(&f, "3.01");
    denominator = integer(&f, 20);
    for (i = 0; i < 81; ++i) {
        lmmc_decimal_t *query = integer(&f, (int64_t)i);
        CHECK(lmmc_decimal_divide_q(query, query, denominator, &f.context.decimal, &flags));
        q[i] = query;
    }
    r.method = LMMC_NUMERIC_INTERPOLATION_PCHIP; r.x = x; r.y = y; r.count = 5; r.queries = q; r.query_count = 81;
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    for (i = 1; i < 81; ++i) CHECK(compare(lmmc_numeric_array_get(result.array, i - 1), lmmc_numeric_array_get(result.array, i)) <= 0);
    for (i = 20; i <= 40; ++i) CHECK(near(lmmc_numeric_array_get(result.array, i), "0.1", "0"));
    lmmc_numeric_array_delete(result.array);
    /* Akima quadratic slopes are symmetric and reproduce x^2, including the extrapolated endpoint slopes. */
    for (i = 0; i < 5; ++i) y[i] = integer(&f, (int64_t)(i * i));
    r.method = LMMC_NUMERIC_INTERPOLATION_AKIMA;
    r.controls.akima_tolerance = number(&f, "0");
    r.queries = q + 10; r.query_count = 1;
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && near(lmmc_numeric_array_get(result.array, 0), "0.25", "1e-95"));
    lmmc_numeric_array_delete(result.array);
    clear(&f);
    return 1;
}

static int nonuniform_grids(void) {
    const int64_t nodes[] = {-2, -1, 1, 3, 6};
    const char *queries[] = {"-2", "-1.5", "0.5", "5.5", "6"};
    fixture f = {0};
    const lmmc_decimal_t *x[5], *z[25], *q[5];
    lmmc_numeric_grid_interpolation_request_t r = {0};
    lmmc_numeric_array_result_t result;
    size_t i, j;
    int p, method;
    for (i = 0; i < 5; ++i) { x[i] = integer(&f, nodes[i]); q[i] = number(&f, queries[i]); }
    r.x = x; r.y = x; r.nx = 5; r.ny = 5; r.values = z; r.value_count = 25;
    r.query_x = q; r.query_y = q; r.query_count = 5;
    for (p = 15; p <= 100; p += 85) for (method = 0; method < 2; ++method) {
        const char *bilinear[] = {"3", "2.75", "6.75", "51.75", "59"};
        const char *bicubic[] = {"65", "12.390625", "1.015625", "27681.640625", "46657"};
        CHECK(lmmc_numeric_context_init(&f.context, p));
        r.method = method ? LMMC_NUMERIC_INTERPOLATION_BICUBIC : LMMC_NUMERIC_INTERPOLATION_BILINEAR;
        for (i = 0; i < 5; ++i) for (j = 0; j < 5; ++j) {
            const int64_t a = nodes[i], b = nodes[j];
            z[5 * i + j] = integer(&f, method ? a*a*a*b*b*b + 1 : a*b + 3*a + 5);
        }
        result = lmmc_numeric_interpolate_grid_q(&r, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        for (i = 0; i < 5; ++i) CHECK(near(lmmc_numeric_array_get(result.array, i), method ? bicubic[i] : bilinear[i], p == 15 ? "1e-9" : "1e-90"));
        lmmc_numeric_array_delete(result.array);
    }
    r.value_count = 24;
    CHECK(failed(lmmc_numeric_interpolate_grid_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.value_count = 25; r.nx = (size_t)-1;
    CHECK(failed(lmmc_numeric_interpolate_grid_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.nx = 5; q[4] = number(&f, "7");
    CHECK(failed(lmmc_numeric_interpolate_grid_q(&r, &f.context), LMMC_NUMERIC_DOMAIN));
    r.query_count = 0; r.query_x = NULL; r.query_y = NULL;
    result = lmmc_numeric_interpolate_grid_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && lmmc_numeric_array_size(result.array) == 0);
    lmmc_numeric_array_delete(result.array);
    r.method = (lmmc_numeric_grid_interpolation_method_t)99;
    CHECK(failed(lmmc_numeric_interpolate_grid_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    clear(&f);
    return 1;
}

static int precision_range_and_validation(void) {
    fixture f = {0};
    const lmmc_decimal_t *x[5], *y[5], *q[2];
    lmmc_numeric_interpolation_request_t r = {0};
    lmmc_numeric_array_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    x[0] = number(&f, "0"); x[1] = number(&f, "3");
    y[0] = x[0]; y[1] = number(&f, "1"); q[0] = y[1];
    r.x = x; r.y = y; r.count = 2; r.queries = q; r.query_count = 1;
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(near(lmmc_numeric_array_get(result.array, 0), "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333", "1e-100"));
    lmmc_numeric_array_delete(result.array);
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && near(lmmc_numeric_array_get(result.array, 0), "0.333333333333333", "0"));
    lmmc_numeric_array_delete(result.array);
    x[1] = number(&f, "1");
    y[0] = number(&f, "1e40"); y[1] = x[0];
    q[0] = number(&f, "0.9999999999999999999999999999999999999999");
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && near(lmmc_numeric_array_get(result.array, 0), "1", "0"));
    lmmc_numeric_array_delete(result.array);
    x[0] = number(&f, "-1e1000"); x[1] = number(&f, "1e1000");
    y[0] = number(&f, "-1e1000"); y[1] = number(&f, "1e1000"); q[0] = number(&f, "0");
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && near(lmmc_numeric_array_get(result.array, 0), "0", "0"));
    /* Output owns its data, independent of subsequent sample mutation. */
    { uint32_t flags = 0; CHECK(lmmc_decimal_set_i64_exact_q((lmmc_decimal_t *)y[0], 17, &flags)); }
    CHECK(near(lmmc_numeric_array_get(result.array, 0), "0", "0"));
    lmmc_numeric_array_delete(result.array);
    q[0] = x[1];
    f.context.decimal.emax = 3;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_RANGE));
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    for (i = 0; i < 5; ++i) { x[i] = integer(&f, (int64_t)i); y[i] = x[i]; }
    r.count = 5; r.controls.akima_tolerance = number(&f, "0");
    for (i = 0; i < 5; ++i) {
        r.method = (lmmc_numeric_interpolation_method_t)i;
        q[0] = number(&f, "1"); q[1] = number(&f, "6"); r.query_count = 2;
        if (i != LMMC_NUMERIC_INTERPOLATION_LAGRANGE)
            CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_DOMAIN));
        r.query_count = 1; q[0] = number(&f, "NaN");
        CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
        q[0] = x[0]; x[2] = x[1];
        CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
        x[2] = integer(&f, 2);
    }
    r.method = (lmmc_numeric_interpolation_method_t)99;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.method = LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE; r.controls.boundary = LMMC_NUMERIC_SPLINE_CLAMPED;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.method = LMMC_NUMERIC_INTERPOLATION_AKIMA; r.count = 4;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    r.method = LMMC_NUMERIC_INTERPOLATION_LINEAR; r.count = 2; r.queries = NULL; r.query_count = 0;
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.array && lmmc_numeric_array_size(result.array) == 0);
    lmmc_numeric_array_delete(result.array);
    r.count = SIZE_MAX;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    r.count = 2; r.queries = q; r.query_count = SIZE_MAX;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    r.queries = NULL; r.query_count = 0;
    f.context.decimal.precision = 0;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(lmmc_numeric_context_init(&f.context, 15)); f.context.max_coefficient_bits = 3;
    CHECK(failed(lmmc_numeric_interpolate_q(&r, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    clear(&f);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live, work, budget; } heap;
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
    if (steps > h->budget - h->work) return 0;
    h->work += steps;
    return 1;
}
static int borrowed_allocator(void) {
    fixture f = {0};
    heap input = {0}, execution = {0};
    lmmc_decimal_allocator_t allocator = {&input, allocate, deallocate};
    char upper[102], midpoint[104];
    const char *text[] = {"1e100", upper, "2", "4", midpoint};
    lmmc_decimal_t *owned[5], *saved[5];
    const lmmc_decimal_t *x[2], *y[2], *q[1];
    lmmc_numeric_interpolation_request_t r = {0};
    lmmc_numeric_array_result_t result;
    uint32_t status = 0;
    size_t i, calls, allocations, live, fail;
    memset(upper, '0', sizeof(upper) - 1);
    upper[0] = upper[100] = '1'; upper[101] = '\0';
    memset(midpoint, '0', 101);
    midpoint[0] = '1'; midpoint[101] = '.'; midpoint[102] = '5'; midpoint[103] = '\0';
    CHECK(lmmc_numeric_context_init(&f.context, 110));
    f.context.allocator.user = &execution;
    f.context.allocator.allocate = allocate;
    f.context.allocator.deallocate = deallocate;
    for (i = 0; i < 5; ++i) {
        owned[i] = lmmc_decimal_new(&allocator, &status);
        CHECK(owned[i] && lmmc_decimal_set_text_exact_q(owned[i], text[i], strlen(text[i]), &status));
        saved[i] = number(&f, text[i]);
    }
    CHECK(status == 0);
    x[0] = owned[0]; x[1] = owned[1]; y[0] = owned[2]; y[1] = owned[3]; q[0] = owned[4];
    r.x = x; r.y = y; r.count = 2; r.queries = q; r.query_count = 1;
    r.method = LMMC_NUMERIC_INTERPOLATION_LINEAR;
    calls = input.calls; input.fail_at = calls + 1;
    result = lmmc_numeric_interpolate_q(&r, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0);
    CHECK(lmmc_numeric_array_size(result.array) == 1 && near(lmmc_numeric_array_get(result.array, 0), "3", "0"));
    CHECK(input.calls == calls);
    allocations = execution.calls; live = execution.live;
    CHECK(allocations != 0);
    for (fail = 1; fail <= allocations; ++fail) {
        lmmc_numeric_array_result_t failure;
        execution.calls = 0; execution.fail_at = fail;
        failure = lmmc_numeric_interpolate_q(&r, &f.context);
        CHECK(failure.status & LMMC_DECIMAL_MALLOC_ERROR);
        CHECK(failed(failure, LMMC_NUMERIC_ALLOCATION_FAILURE) && execution.live == live);
        CHECK(input.calls == calls && near(lmmc_numeric_array_get(result.array, 0), "3", "0"));
        for (i = 0; i < 5; ++i) CHECK(lmmc_decimal_same_representation(owned[i], saved[i]));
    }
    lmmc_numeric_array_delete(result.array);
    CHECK(execution.live == 0);
    for (i = 0; i < 5; ++i) lmmc_decimal_delete(owned[i]);
    CHECK(input.live == 0);
    clear(&f);
    return 1;
}

static int resource_failures(void) {
    fixture f = {0};
    heap h = {0};
    const lmmc_decimal_t *x[5], *y[5], *q[2], *z[25];
    lmmc_numeric_interpolation_request_t r = {0};
    lmmc_numeric_grid_interpolation_request_t grid = {0};
    size_t i, fail, allocations;
    int method;
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    for (i = 0; i < 5; ++i) { x[i] = integer(&f, (int64_t)i); y[i] = x[i]; }
    for (i = 0; i < 25; ++i) z[i] = x[i % 5];
    q[0] = number(&f, "0.5"); q[1] = number(&f, "3.5");
    r.x = x; r.y = y; r.count = 5; r.queries = q; r.query_count = 2;
    r.controls.akima_tolerance = number(&f, "0");
    grid.x = x; grid.y = x; grid.nx = 5; grid.ny = 5; grid.values = z; grid.value_count = 25;
    grid.query_x = q; grid.query_y = q; grid.query_count = 2;
    f.context.allocator.user = &h; f.context.allocator.allocate = allocate; f.context.allocator.deallocate = deallocate;
    f.context.work_user = &h; f.context.charge = charge;
    for (method = 0; method < 7; ++method) {
        lmmc_numeric_array_result_t result;
        r.method = (lmmc_numeric_interpolation_method_t)(method < 5 ? method : 0);
        grid.method = method == 5 ? LMMC_NUMERIC_INTERPOLATION_BILINEAR : LMMC_NUMERIC_INTERPOLATION_BICUBIC;
        h.calls = h.fail_at = h.work = 0; h.budget = (size_t)-1;
        result = method < 5 ? lmmc_numeric_interpolate_q(&r, &f.context) : lmmc_numeric_interpolate_grid_q(&grid, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK); allocations = h.calls;
        lmmc_numeric_array_delete(result.array); CHECK(h.live == 0);
        for (fail = 1; fail <= allocations; ++fail) {
            h.calls = h.work = 0; h.fail_at = fail;
            result = method < 5 ? lmmc_numeric_interpolate_q(&r, &f.context) : lmmc_numeric_interpolate_grid_q(&grid, &f.context);
            CHECK(failed(result, LMMC_NUMERIC_ALLOCATION_FAILURE)); CHECK(h.live == 0);
        }
        h.fail_at = 0; h.calls = h.work = 0; h.budget = 80;
        result = method < 5 ? lmmc_numeric_interpolate_q(&r, &f.context) : lmmc_numeric_interpolate_grid_q(&grid, &f.context);
        CHECK(failed(result, LMMC_NUMERIC_INTERRUPTED)); CHECK(h.live == 0);
        h.work = 0; h.budget = (size_t)-1;
        result = method < 5 ? lmmc_numeric_interpolate_q(&r, &f.context) : lmmc_numeric_interpolate_grid_q(&grid, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        lmmc_numeric_array_delete(result.array); CHECK(h.live == 0);
    }
    clear(&f);
    return 1;
}

int main(void) {
    return borrowed_allocator() && polynomial_methods() && spline_boundaries() && shape_preservation() && nonuniform_grids() &&
        precision_range_and_validation() && resource_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
