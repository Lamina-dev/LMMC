#include <lmmc/numeric_eigen.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef lmmc_decimal_t D;
static D *number(const char *text) {
    uint32_t status = 0;
    D *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}
static int equal(const D *a, const D *b) {
    uint32_t status = 0;
    int order = 2;
    return lmmc_decimal_order_q(&order, a, b, &status) && !status && !order;
}
static int near(const D *a, const D *b, const char *tolerance) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    int order = 2;
    D *delta = number("0"), *limit = number(tolerance);
    int ok = lmmc_decimal_context_init(&policy, 160) &&
        lmmc_decimal_subtract_q(delta, a, b, &policy, &status) &&
        lmmc_decimal_abs_q(delta, delta, &policy, &status) &&
        lmmc_decimal_order_q(&order, delta, limit, &status);
    lmmc_decimal_delete(delta);
    lmmc_decimal_delete(limit);
    return ok && !(status & LMMC_DECIMAL_ERRORS) && order < 0;
}
static int empty(lmmc_numeric_eigen_result_t r) {
    return !r.real_values && !r.imaginary_values && !r.real_vectors && !r.imaginary_vectors;
}

/* Residuals use independent 160-digit arithmetic on the unscaled rational
 * matrix. Scaling only the oracle comparison keeps extreme cases meaningful. */
static int residual(const lmmc_numeric_real_view_t *a, size_t n,
    lmmc_numeric_eigen_result_t r, int symmetric, const D *scale, const char *tolerance) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    D *sumr = number("0"), *sumi = number("0"), *x = number("0"), *t = number("0");
    D *yr = number("0"), *yi = number("0"), *norm = number("0"), *zero = number("0"), *one = number("1");
    size_t i, j, k;
    CHECK(lmmc_decimal_context_init(&policy, 160));
    for (j = 0; j < n; ++j) {
        const D *lr = lmmc_numeric_array_get(r.real_values, j);
        const D *li = symmetric ? zero : lmmc_numeric_array_get(r.imaginary_values, j);
        CHECK(lmmc_decimal_copy_q(norm, zero, &status));
        for (i = 0; i < n; ++i) {
            const D *vr = lmmc_numeric_array_get(r.real_vectors, i * n + j);
            const D *vi = symmetric ? zero : lmmc_numeric_array_get(r.imaginary_vectors, i * n + j);
            CHECK(lmmc_decimal_fma_q(norm, vr, vr, norm, &policy, &status));
            CHECK(lmmc_decimal_fma_q(norm, vi, vi, norm, &policy, &status));
            CHECK(lmmc_decimal_copy_q(sumr, zero, &status));
            CHECK(lmmc_decimal_copy_q(sumi, zero, &status));
            for (k = 0; k < n; ++k) {
                if (a[i * n + k].denominator)
                    CHECK(lmmc_decimal_divide_q(x, a[i * n + k].numerator, a[i * n + k].denominator, &policy, &status));
                else CHECK(lmmc_decimal_copy_q(x, a[i * n + k].numerator, &status));
                CHECK(lmmc_decimal_divide_q(x, x, scale, &policy, &status));
                CHECK(lmmc_decimal_fma_q(sumr, x, lmmc_numeric_array_get(r.real_vectors, k * n + j), sumr, &policy, &status));
                if (!symmetric) CHECK(lmmc_decimal_fma_q(sumi, x, lmmc_numeric_array_get(r.imaginary_vectors, k * n + j), sumi, &policy, &status));
            }
            CHECK(lmmc_decimal_divide_q(x, lr, scale, &policy, &status));
            CHECK(lmmc_decimal_multiply_q(yr, x, vr, &policy, &status));
            CHECK(lmmc_decimal_multiply_q(yi, x, vi, &policy, &status));
            CHECK(lmmc_decimal_divide_q(x, li, scale, &policy, &status));
            CHECK(lmmc_decimal_multiply_q(t, x, vi, &policy, &status));
            CHECK(lmmc_decimal_subtract_q(yr, yr, t, &policy, &status));
            CHECK(lmmc_decimal_fma_q(yi, x, vr, yi, &policy, &status));
            CHECK(near(sumr, yr, tolerance) && near(sumi, yi, tolerance));
        }
        CHECK(near(norm, one, tolerance));
        if (symmetric) for (k = 0; k < j; ++k) {
            CHECK(lmmc_decimal_copy_q(norm, zero, &status));
            for (i = 0; i < n; ++i) CHECK(lmmc_decimal_fma_q(norm,
                lmmc_numeric_array_get(r.real_vectors, i * n + j),
                lmmc_numeric_array_get(r.real_vectors, i * n + k), norm, &policy, &status));
            CHECK(near(norm, zero, tolerance));
        }
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    lmmc_decimal_delete(sumr); lmmc_decimal_delete(sumi); lmmc_decimal_delete(x); lmmc_decimal_delete(t);
    lmmc_decimal_delete(yr); lmmc_decimal_delete(yi); lmmc_decimal_delete(norm);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
    return 1;
}

static int example(const char *const *texts, size_t n, const char *denominator,
    const char *const *er, const char *const *ei, int symmetric, const char *scale_text, int64_t precision) {
    lmmc_numeric_real_view_t entries[25];
    D *owned[25], *expected_real[5], *expected_imaginary[5];
    uint64_t hashes[25];
    int used[5] = {0};
    D *scale = number(scale_text), *den = denominator ? number(denominator) : NULL;
    D *real = number("0"), *imag = number("0"), *zero = number("0");
    lmmc_numeric_context_t context;
    lmmc_decimal_context_t policy;
    lmmc_numeric_eigen_result_t result, values;
    uint32_t status = 0;
    size_t i, j;
    const char *tolerance = precision == 15 ? "1e-11" : "1e-94";
    CHECK(n <= 5 && lmmc_numeric_context_init(&context, precision));
    CHECK(lmmc_decimal_context_init(&policy, 160));
    for (i = 0; i < n * n; ++i) {
        owned[i] = number(texts[i]);
        CHECK(lmmc_decimal_multiply_q(owned[i], owned[i], scale, &policy, &status));
        hashes[i] = lmmc_decimal_hash_representation(owned[i]);
        entries[i] = (lmmc_numeric_real_view_t){owned[i], den};
    }
    for (i = 0; i < n; ++i) {
        expected_real[i] = number(er[i]);
        expected_imaginary[i] = number(ei ? ei[i] : "0");
    }
    result = lmmc_numeric_eigen_q(entries, n, symmetric, 1, 2000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.real_values && result.real_vectors);
    CHECK(lmmc_numeric_array_size(result.real_values) == n);
    CHECK(lmmc_numeric_array_size(result.real_vectors) == n * n);
    CHECK(symmetric ? !result.imaginary_values && !result.imaginary_vectors :
        lmmc_numeric_array_size(result.imaginary_values) == n && lmmc_numeric_array_size(result.imaginary_vectors) == n * n);
    values = lmmc_numeric_eigen_q(entries, n, symmetric, 0, 2000, &context);
    CHECK(values.code == LMMC_NUMERIC_OK && !values.real_vectors && !values.imaginary_vectors);
    CHECK(values.iterations == result.iterations);
    for (i = 0; i < n; ++i) {
        CHECK(equal(lmmc_numeric_array_get(values.real_values, i), lmmc_numeric_array_get(result.real_values, i)));
        CHECK(lmmc_decimal_divide_q(real, lmmc_numeric_array_get(result.real_values, i), scale, &policy, &status));
        if (!symmetric) {
            CHECK(equal(lmmc_numeric_array_get(values.imaginary_values, i), lmmc_numeric_array_get(result.imaginary_values, i)));
            CHECK(lmmc_decimal_divide_q(imag, lmmc_numeric_array_get(result.imaginary_values, i), scale, &policy, &status));
        }
        for (j = 0; j < n; ++j) if (!used[j] && near(real, expected_real[j], tolerance) && near(imag, expected_imaginary[j], tolerance)) break;
        CHECK(j < n);
        used[j] = 1;
        if (symmetric && i) {
            int order = 2;
            CHECK(lmmc_decimal_order_q(&order, lmmc_numeric_array_get(result.real_values, i - 1), lmmc_numeric_array_get(result.real_values, i), &status));
            CHECK(order <= 0);
        }
        if (!symmetric && !lmmc_decimal_is_zero(lmmc_numeric_array_get(result.imaginary_values, i)) &&
            !lmmc_decimal_sign(lmmc_numeric_array_get(result.imaginary_values, i))) {
            CHECK(i + 1 < n);
            CHECK(equal(lmmc_numeric_array_get(result.real_values, i), lmmc_numeric_array_get(result.real_values, i + 1)));
            CHECK(lmmc_decimal_add_q(real, lmmc_numeric_array_get(result.imaginary_values, i), lmmc_numeric_array_get(result.imaginary_values, i + 1), &policy, &status));
            CHECK(equal(real, zero));
        }
    }
    CHECK(residual(entries, n, result, symmetric, scale, tolerance));
    for (i = 0; i < n * n; ++i) CHECK(hashes[i] == lmmc_decimal_hash_representation(owned[i]));
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    lmmc_numeric_eigen_result_clear(&result);
    lmmc_numeric_eigen_result_clear(&result);
    lmmc_numeric_eigen_result_clear(&values);
    CHECK(empty(result) && result.code == LMMC_NUMERIC_OK && !result.iterations);
    for (i = 0; i < n * n; ++i) lmmc_decimal_delete(owned[i]);
    for (i = 0; i < n; ++i) { lmmc_decimal_delete(expected_real[i]); lmmc_decimal_delete(expected_imaginary[i]); }
    lmmc_decimal_delete(scale); lmmc_decimal_delete(den); lmmc_decimal_delete(real);
    lmmc_decimal_delete(imag); lmmc_decimal_delete(zero);
    return 1;
}

static int spectra(void) {
    const char *sym[] = {"41", "-20", "-4", "-20", "35", "16", "-4", "16", "23"};
    const char *general[] = {"-9", "12", "2", "-80", "67", "16", "240", "-180", "-47"};
    const char *complex[] = {"-247", "189", "51", "-132", "104", "27", "-732", "549", "152"};
    const char *hadamard[] = {"15", "-5", "-9", "3", "-5", "15", "3", "-9", "-9", "3", "15", "-5", "3", "-9", "-5", "15"};
    const char *cycle[] = {"0", "1", "0", "0", "0", "0", "1", "0", "0", "0", "0", "1", "1", "0", "0", "0"};
    const char *real3[] = {"1", "3", "7"};
    const char *complex_real[] = {"2", "2", "5"}, *complex_imag[] = {"3", "-3", "0"};
    const char *real4[] = {"1", "2", "4", "8"};
    const char *cycle_real[] = {"1", "-1", "0", "0"}, *cycle_imag[] = {"0", "0", "1", "-1"};
    const char *scales[] = {"1", "1e20000", "1e-20000"};
    const int64_t precisions[] = {15, 100};
    size_t p, s;
    for (p = 0; p < 2; ++p) {
        for (s = 0; s < 3; ++s) {
            CHECK(example(sym, 3, "9", real3, NULL, 1, scales[s], precisions[p]));
            CHECK(example(general, 3, NULL, real3, NULL, 0, scales[s], precisions[p]));
            CHECK(example(complex, 3, NULL, complex_real, complex_imag, 0, scales[s], precisions[p]));
        }
        CHECK(example(hadamard, 4, "4", real4, NULL, 1, "1", precisions[p]));
        CHECK(example(hadamard, 4, "4", real4, NULL, 0, "1", precisions[p]));
        CHECK(example(cycle, 4, NULL, cycle_real, cycle_imag, 0, "1", precisions[p]));
    }
    return 1;
}

static int repeated_and_tiny(void) {
    const char *repeated[] = {"3", "1", "1", "1", "3", "1", "1", "1", "3"};
    const char *repeated_values[] = {"2", "2", "5"};
    const char *jordan[] = {"2", "1", "0", "0", "2", "1", "0", "0", "2"};
    const char *jordan_values[] = {"2", "2", "2"};
    const char *identity[] = {"1", "0", "0", "0", "1", "0", "0", "0", "1"};
    const char *ones[] = {"1", "1", "1"};
    const char *zeros[] = {"0", "0", "0", "0", "0", "0", "0", "0", "0"};
    const char *zero_values[] = {"0", "0", "0"};
    const char *single[] = {"-3"};
    int mode;
    for (mode = 0; mode < 2; ++mode) {
        const int64_t precision = mode ? 100 : 15;
        int symmetric;
        CHECK(example(jordan, 3, NULL, jordan_values, NULL, 0, "1", precision));
        CHECK(example(single, 1, NULL, single, NULL, 0, "1", precision));
        for (symmetric = 0; symmetric < 2; ++symmetric) {
            lmmc_numeric_context_t context;
            lmmc_numeric_eigen_result_t result;
            D *zero = number("0"), *one = number("1"), *tiny = number("1e-20000"), *small = number("2e-20000");
            lmmc_numeric_real_view_t diagonal[] = {{one, NULL}, {zero, NULL}, {zero, NULL},
                {zero, NULL}, {tiny, NULL}, {zero, NULL}, {zero, NULL}, {zero, NULL}, {small, NULL}};
            size_t i;
            int found = 0;
            CHECK(example(repeated, 3, NULL, repeated_values, NULL, symmetric, "1", precision));
            CHECK(example(identity, 3, NULL, ones, NULL, symmetric, "1", precision));
            CHECK(example(zeros, 3, NULL, zero_values, NULL, symmetric, "1", precision));
            CHECK(lmmc_numeric_context_init(&context, precision));
            result = lmmc_numeric_eigen_q(diagonal, 3, symmetric, 1, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            for (i = 0; i < 3; ++i) if (equal(lmmc_numeric_array_get(result.real_values, i), tiny)) ++found;
            CHECK(found == 1);
            CHECK(residual(diagonal, 3, result, symmetric, one, mode ? "1e-95" : "1e-12"));
            lmmc_numeric_eigen_result_clear(&result);
            lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(tiny); lmmc_decimal_delete(small);
        }
    }
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *result;
    if (++state->calls == state->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++state->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) { if (!state->live) abort(); --state->live; free(value); }
}
typedef struct work { size_t remaining; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    if (steps > state->remaining) return 0;
    state->remaining -= steps;
    return 1;
}
static int failures(void) {
    D *zero = number("0"), *one = number("1"), *two = number("2"), *three = number("3");
    D *nan = number("NaN"), *infinity = number("Infinity"), *fraction = number("0.5");
    D *near_one = number("1.000000000000000000000000000000000000000000000000000001");
    lmmc_numeric_real_view_t entries[] = {{one, NULL}, {one, NULL}, {zero, NULL},
        {one, NULL}, {two, NULL}, {one, NULL}, {zero, NULL}, {one, NULL}, {three, NULL}};
    lmmc_numeric_context_t context;
    lmmc_numeric_eigen_result_t result;
    heap memory = {0, 0, 0};
    work budget = {0};
    size_t i;
    int symmetric;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(lmmc_numeric_eigen_q(NULL, 1, 0, 0, 1, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_eigen_q(entries, 0, 0, 0, 1, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_eigen_q(entries, 1, 2, 0, 1, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_eigen_q(entries, 1, 0, 2, 1, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_eigen_q(entries, 1, 0, 0, 0, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_eigen_q(entries, SIZE_MAX, 0, 0, 1, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    CHECK(lmmc_numeric_eigen_q(entries, 1, 0, 0, 1, NULL).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    for (symmetric = 0; symmetric < 2; ++symmetric) {
        result = lmmc_numeric_eigen_q(entries, 3, symmetric, 1, 1, &context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && empty(result));
    }
    entries[0].numerator = nan;
    result = lmmc_numeric_eigen_q(entries, 3, 0, 1, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && empty(result));
    entries[0].numerator = infinity;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_DOMAIN);
    entries[0].numerator = NULL;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    entries[0].numerator = one;
    entries[0].denominator = fraction;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    entries[0].denominator = zero;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    entries[0].denominator = NULL;
    entries[1].numerator = near_one;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 1, 0, 100, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    entries[1].numerator = one;
    context.max_coefficient_bits = 4;
    result = lmmc_numeric_eigen_q(entries, 3, 0, 1, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && empty(result));
    context.max_coefficient_bits = SIZE_MAX;
    context.decimal.precision = 0;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    context.decimal.precision = LMMC_DECIMAL_MAX_PRECISION;
    CHECK(lmmc_numeric_eigen_q(entries, 3, 0, 0, 100, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    context.decimal.precision = 15;
    context.allocator = (lmmc_decimal_allocator_t){&memory, allocate, deallocate};
    for (symmetric = 0; symmetric < 2; ++symmetric) {
        size_t calls, steps;
        lmmc_numeric_real_view_t diagonal[] = {{one, NULL}, {zero, NULL}, {zero, NULL}, {two, NULL}};
        memory.calls = 0;
        result = lmmc_numeric_eigen_q(diagonal, 2, symmetric, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        calls = memory.calls;
        lmmc_numeric_eigen_result_clear(&result);
        CHECK(!memory.live);
        for (i = 1; i <= calls; ++i) {
            memory.calls = 0; memory.fail_at = i;
            result = lmmc_numeric_eigen_q(diagonal, 2, symmetric, 1, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && empty(result) && !memory.live);
        }
        memory.fail_at = 0;
        memory.calls = 0;
        context.charge = charge; context.work_user = &budget;
        budget.remaining = SIZE_MAX;
        result = lmmc_numeric_eigen_q(entries, 3, symmetric, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        calls = memory.calls;
        steps = SIZE_MAX - budget.remaining;
        lmmc_numeric_eigen_result_clear(&result);
        CHECK(!memory.live);
        {
            const size_t stops[] = {0, 1, steps / 4, steps / 2, steps - 1};
            for (i = 0; i < sizeof(stops) / sizeof(stops[0]); ++i) {
                budget.remaining = stops[i];
                result = lmmc_numeric_eigen_q(entries, 3, symmetric, 1, 100, &context);
                CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && empty(result) && !memory.live);
            }
        }
        context.charge = NULL;
        {
            const size_t faults[] = {calls / 4, calls / 2, calls - 1, calls};
            for (i = 0; i < sizeof(faults) / sizeof(faults[0]); ++i) {
                memory.calls = 0; memory.fail_at = faults[i];
                result = lmmc_numeric_eigen_q(entries, 3, symmetric, 1, 100, &context);
                CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && empty(result) && !memory.live);
            }
        }
        memory.fail_at = 0;
        result = lmmc_numeric_eigen_q(entries, 3, symmetric, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        lmmc_numeric_eigen_result_clear(&result);
        CHECK(!memory.live);
    }
    lmmc_numeric_eigen_result_clear(NULL);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(two); lmmc_decimal_delete(three);
    lmmc_decimal_delete(nan); lmmc_decimal_delete(infinity); lmmc_decimal_delete(fraction); lmmc_decimal_delete(near_one);
    return 1;
}

static int extreme_scales(void) {
    D *zero = number("0"), *one = number("1"), *two = number("2");
    D *huge = number("1e600000000000000000"), *twice = number("2e600000000000000000");
    D *tiny = number("1e-600000000000000000"), *negative = number("-1e-600000000000000000");
    lmmc_numeric_context_t context;
    lmmc_numeric_eigen_result_t result;
    lmmc_numeric_real_view_t diagonal[] = {{huge, NULL}, {zero, NULL}, {zero, NULL}, {tiny, NULL}};
    lmmc_numeric_real_view_t pair[] = {{one, NULL}, {zero, NULL}, {zero, NULL},
        {zero, NULL}, {zero, NULL}, {tiny, NULL}, {zero, NULL}, {tiny, NULL}, {zero, NULL}};
    lmmc_numeric_real_view_t ratios[] = {{one, NULL}, {huge, huge}, {twice, twice}, {one, NULL}};
    lmmc_numeric_real_view_t connected[] = {{huge, NULL}, {tiny, NULL}, {tiny, NULL}, {tiny, NULL}};
    const uint64_t huge_hash = lmmc_decimal_hash_representation(huge);
    const uint64_t tiny_hash = lmmc_decimal_hash_representation(tiny);
    int precision, symmetric, vectors;
    size_t i;
    for (precision = 0; precision < 2; ++precision) {
        CHECK(lmmc_numeric_context_init(&context, precision ? 100 : 15));
        for (symmetric = 0; symmetric < 2; ++symmetric) for (vectors = 0; vectors < 2; ++vectors) {
            int found_huge = 0, found_tiny = 0, found_one = 0, found_negative = 0;
            result = lmmc_numeric_eigen_q(diagonal, 2, symmetric, vectors, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            CHECK(!(result.status & LMMC_DECIMAL_UNDERFLOW));
            for (i = 0; i < 2; ++i) {
                found_huge += equal(lmmc_numeric_array_get(result.real_values, i), huge);
                found_tiny += equal(lmmc_numeric_array_get(result.real_values, i), tiny);
            }
            CHECK(found_huge == 1 && found_tiny == 1);
            lmmc_numeric_eigen_result_clear(&result);
            result = lmmc_numeric_eigen_q(pair, 3, symmetric, vectors, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            found_tiny = 0;
            for (i = 0; i < 3; ++i) {
                found_one += equal(lmmc_numeric_array_get(result.real_values, i), one);
                found_tiny += equal(lmmc_numeric_array_get(result.real_values, i), tiny);
                found_negative += equal(lmmc_numeric_array_get(result.real_values, i), negative);
            }
            CHECK(found_one == 1 && found_tiny == 1 && found_negative == 1);
            lmmc_numeric_eigen_result_clear(&result);
            result = lmmc_numeric_eigen_q(ratios, 2, symmetric, vectors, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            CHECK((equal(lmmc_numeric_array_get(result.real_values, 0), zero) &&
                   equal(lmmc_numeric_array_get(result.real_values, 1), two)) ||
                  (equal(lmmc_numeric_array_get(result.real_values, 1), zero) &&
                   equal(lmmc_numeric_array_get(result.real_values, 0), two)));
            lmmc_numeric_eigen_result_clear(&result);
            result = lmmc_numeric_eigen_q(connected, 2, symmetric, vectors, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_RANGE && empty(result));
        }
        /* The upper coupling keeps this in one component: the trailing Schur
         * block, not just the original connected component, needs local scaling. */
        pair[1].numerator = one;
        for (vectors = 0; vectors < 2; ++vectors) {
            int found_tiny = 0, found_negative = 0;
            result = lmmc_numeric_eigen_q(pair, 3, 0, vectors, 100, &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            for (i = 0; i < 3; ++i) {
                found_tiny += equal(lmmc_numeric_array_get(result.real_values, i), tiny);
                found_negative += equal(lmmc_numeric_array_get(result.real_values, i), negative);
            }
            CHECK(found_tiny == 1 && found_negative == 1);
            lmmc_numeric_eigen_result_clear(&result);
        }
        pair[1].numerator = zero;
        /* Only final rounding obeys the caller's narrower exponent policy. */
        context.decimal.emin = -10;
        result = lmmc_numeric_eigen_q(&diagonal[3], 1, 1, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_UNDERFLOW));
        CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.real_values, 0)));
        lmmc_numeric_eigen_result_clear(&result);
        context.decimal.emax = 10;
        result = lmmc_numeric_eigen_q(diagonal, 2, 1, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && empty(result));
        CHECK(lmmc_numeric_context_init(&context, precision ? 100 : 15));
        result = lmmc_numeric_eigen_q(diagonal, 2, 1, 1, 100, &context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        lmmc_numeric_eigen_result_clear(&result);
    }
    CHECK(huge_hash == lmmc_decimal_hash_representation(huge));
    CHECK(tiny_hash == lmmc_decimal_hash_representation(tiny));
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(two);
    lmmc_decimal_delete(huge); lmmc_decimal_delete(twice);
    lmmc_decimal_delete(tiny); lmmc_decimal_delete(negative);
    return 1;
}

int main(void) {
    return spectra() && repeated_and_tiny() && failures() && extreme_scales() ? 0 : 1;
}
