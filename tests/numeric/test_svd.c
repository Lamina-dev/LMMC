#include <lmmc/numeric_svd.h>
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
static int near(const D *a, const D *b, const D *scale, const char *tolerance) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    int order = 2, ok;
    D *delta = number("0"), *bound = number(tolerance);
    ok = lmmc_decimal_context_init(&policy, 160) &&
        lmmc_decimal_subtract_q(delta, a, b, &policy, &status) &&
        lmmc_decimal_abs_q(delta, delta, &policy, &status);
    if (scale && !lmmc_decimal_is_zero(scale))
        ok = ok && lmmc_decimal_divide_q(delta, delta, scale, &policy, &status);
    ok = ok && lmmc_decimal_order_q(&order, delta, bound, &status);
    lmmc_decimal_delete(delta); lmmc_decimal_delete(bound);
    return ok && !(status & LMMC_DECIMAL_ERRORS) && order <= 0;
}

/* Independent row/column products at 160 digits, using only the public API. */
static int residuals(const lmmc_numeric_svd_result_t *result,
    const lmmc_numeric_real_view_t *entries, size_t rows, size_t columns, const char *bound) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    D *sum = number("0"), *product = number("0"), *expected = number("0");
    D *scale = number("0"), *zero = number("0"), *one = number("1");
    const size_t n = rows < columns ? rows : columns;
    size_t i, j, k, side;
    CHECK(lmmc_decimal_context_init(&policy, 160));
    CHECK(lmmc_numeric_array_size(result->left) == rows * rows);
    CHECK(lmmc_numeric_array_size(result->singular) == n);
    CHECK(lmmc_numeric_array_size(result->right_transpose) == columns * columns);
    for (i = 0; i < rows * columns; ++i) {
        int order = 0;
        CHECK(lmmc_decimal_copy_q(expected, entries[i].numerator, &status));
        if (entries[i].denominator)
            CHECK(lmmc_decimal_divide_q(expected, expected, entries[i].denominator, &policy, &status));
        CHECK(lmmc_decimal_abs_q(expected, expected, &policy, &status));
        CHECK(lmmc_decimal_order_q(&order, expected, scale, &status));
        if (order > 0) CHECK(lmmc_decimal_copy_q(scale, expected, &status));
    }
    for (i = 0; i < n; ++i) {
        int order = 0;
        CHECK(lmmc_decimal_order_q(&order, lmmc_numeric_array_get(result->singular, i), zero, &status));
        CHECK(order >= 0);
        if (i) {
            CHECK(lmmc_decimal_order_q(&order, lmmc_numeric_array_get(result->singular, i - 1),
                lmmc_numeric_array_get(result->singular, i), &status));
            CHECK(order >= 0);
        }
    }
    for (i = 0; i < rows; ++i) {
        for (j = 0; j < columns; ++j) {
            CHECK(lmmc_decimal_copy_q(sum, zero, &status));
            for (k = 0; k < n; ++k) {
                CHECK(lmmc_decimal_multiply_q(product, lmmc_numeric_array_get(result->left, i * rows + k),
                    lmmc_numeric_array_get(result->singular, k), &policy, &status));
                CHECK(lmmc_decimal_fma_q(sum, product,
                    lmmc_numeric_array_get(result->right_transpose, k * columns + j), sum, &policy, &status));
            }
            CHECK(lmmc_decimal_copy_q(expected, entries[i * columns + j].numerator, &status));
            if (entries[i * columns + j].denominator)
                CHECK(lmmc_decimal_divide_q(expected, expected, entries[i * columns + j].denominator, &policy, &status));
            CHECK(near(sum, expected, scale, bound));
        }
    }
    for (side = 0; side < 2; ++side) {
        const size_t size = side ? columns : rows;
        const lmmc_numeric_array_t *matrix = side ? result->right_transpose : result->left;
        for (i = 0; i < size; ++i) {
            for (j = 0; j < size; ++j) {
                CHECK(lmmc_decimal_copy_q(sum, zero, &status));
                for (k = 0; k < size; ++k) {
                    const size_t x = side ? i * size + k : k * size + i;
                    const size_t y = side ? j * size + k : k * size + j;
                    CHECK(lmmc_decimal_fma_q(sum, lmmc_numeric_array_get(matrix, x),
                        lmmc_numeric_array_get(matrix, y), sum, &policy, &status));
                }
                CHECK(near(sum, i == j ? one : zero, NULL, bound));
            }
        }
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    lmmc_decimal_delete(sum); lmmc_decimal_delete(product); lmmc_decimal_delete(expected);
    lmmc_decimal_delete(scale); lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
    return 1;
}

static int example(const char *const *text, const char *denominator, size_t rows,
    size_t columns, int64_t precision, const char *const *spectrum, int scale) {
    D *owned[16], *den = denominator ? number(denominator) : NULL;
    lmmc_numeric_real_view_t entries[16];
    uint64_t hashes[16], den_hash = den ? lmmc_decimal_hash_representation(den) : 0;
    lmmc_numeric_context_t context;
    lmmc_numeric_svd_result_t result;
    size_t i;
    const char *bound = precision == 15 ? "1e-12" : "1e-96";
    CHECK(rows * columns <= 16);
    CHECK(lmmc_numeric_context_init(&context, precision));
    for (i = 0; i < rows * columns; ++i) {
        char value[192];
        if (scale) snprintf(value, sizeof(value), "%se%d", text[i], scale);
        else snprintf(value, sizeof(value), "%s", text[i]);
        owned[i] = number(value);
        entries[i] = (lmmc_numeric_real_view_t){owned[i], den};
        hashes[i] = lmmc_decimal_hash_representation(owned[i]);
    }
    result = lmmc_numeric_svd_q(entries, rows, columns, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(result.iterations <= 100);
    CHECK(residuals(&result, entries, rows, columns, bound));
    if (spectrum) {
        const size_t n = rows < columns ? rows : columns;
        for (i = 0; i < n; ++i) {
            char value[192];
            D *expected;
            if (scale) snprintf(value, sizeof(value), "%se%d", spectrum[i], scale);
            else snprintf(value, sizeof(value), "%s", spectrum[i]);
            expected = number(value);
            CHECK(near(lmmc_numeric_array_get(result.singular, i), expected, expected, bound));
            lmmc_decimal_delete(expected);
        }
    }
    for (i = 0; i < rows * columns; ++i) {
        CHECK(hashes[i] == lmmc_decimal_hash_representation(owned[i]));
        lmmc_decimal_delete(owned[i]);
    }
    if (den) CHECK(den_hash == lmmc_decimal_hash_representation(den));
    lmmc_decimal_delete(den);
    lmmc_numeric_svd_result_clear(&result);
    CHECK(!result.left && !result.singular && !result.right_transpose && result.code == LMMC_NUMERIC_OK);
    lmmc_numeric_svd_result_clear(&result);
    lmmc_numeric_svd_result_clear(NULL);
    return 1;
}

static int shapes_and_scales(void) {
    /* U=[3,-4;4,3]/5, Vt=[5,12;-12,5]/13, sigma=[5,2]. */
    static const char *const factors[] = {"171", "140", "28", "270"};
    static const char *const known[] = {"5", "2"};
    static const char *const tall[] = {"3", "0", "0", "4", "0", "3"};
    static const char *const wide[] = {"3", "0", "0", "0", "4", "3"};
    static const char *const rectangular[] = {"5", "3"};
    static const char *const deficient[] = {"1", "1", "2", "2", "3", "3"};
    static const char *const dependent[] = {"1", "2", "3", "4", "5", "9", "7", "8", "15"};
    static const char *const repeated[] = {"0", "2", "0", "2", "0", "0", "0", "0", "2"};
    static const char *const twos[] = {"2", "2", "2"};
    static const char *const zeros[] = {"0", "0", "0", "0", "0", "0"};
    static const char *const row[] = {"3", "0", "4"};
    static const char *const five[] = {"5"};
    static const char *const negative[] = {"-7"};
    static const char *const seven[] = {"7"};
    static const char *const diagonal[] = {"1", "0", "0", "1e-1000"};
    static const char *const tiny[] = {"1", "1e-1000"};
    static const char *const stored[] = {
        "1.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000125", "0", "0", "2"};
    static const char *const five_rows[] = {"3", "0", "0", "0", "4", "0", "0", "0", "12", "4", "0", "0", "0", "3", "0"};
    static const char *const five_columns[] = {"3", "0", "0", "4", "0", "0", "4", "0", "0", "3", "0", "0", "12", "0", "0"};
    static const char *const twelve[] = {"12", "5", "5"};
    static const char *const ratio[] = {"1e100000", "0", "0", "2e100000"};
    static const char *const two_one[] = {"2", "1"};
    const int64_t precisions[] = {15, 100};
    size_t p;
    for (p = 0; p < 2; ++p) {
        CHECK(example(factors, "65", 2, 2, precisions[p], known, 0));
        CHECK(example(factors, "65", 2, 2, precisions[p], known, 100000));
        CHECK(example(factors, "65", 2, 2, precisions[p], known, -100000));
        CHECK(example(tall, NULL, 3, 2, precisions[p], rectangular, 0));
        CHECK(example(wide, NULL, 2, 3, precisions[p], rectangular, 0));
        CHECK(example(deficient, NULL, 3, 2, precisions[p], NULL, 0));
        CHECK(example(dependent, NULL, 3, 3, precisions[p], NULL, 0));
        CHECK(example(repeated, NULL, 3, 3, precisions[p], twos, 0));
        CHECK(example(zeros, NULL, 3, 2, precisions[p], NULL, 0));
        CHECK(example(zeros, NULL, 2, 3, precisions[p], NULL, 0));
        CHECK(example(row, NULL, 1, 3, precisions[p], five, 0));
        CHECK(example(row, NULL, 3, 1, precisions[p], five, 0));
        CHECK(example(negative, NULL, 1, 1, precisions[p], seven, 0));
        CHECK(example(diagonal, NULL, 2, 2, precisions[p], tiny, 0));
        CHECK(example(stored, NULL, 2, 2, precisions[p], NULL, 0));
        CHECK(example(five_rows, NULL, 5, 3, precisions[p], twelve, 0));
        CHECK(example(five_columns, NULL, 3, 5, precisions[p], twelve, 0));
        CHECK(example(ratio, "1e100000", 2, 2, precisions[p], two_one, 0));
    }
    return 1;
}

/* Independent Moore-Penrose products for a rectangular matrix and its transpose. */
static int pseudoinverse(void) {
    const int64_t precisions[] = {15, 100};
    const char *const text[] = {"1", "2", "2", "4", "3", "6"};
    D *owned[6], *zero = number("0"), *negative = number("-1");
    D *tiny = number("1e-1000"), *one = number("1"), *cutoff = number("0.5");
    lmmc_numeric_real_view_t entries[6], diagonal[4];
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    size_t p, transposed, i, j, k, l;
    D *sum = number("0"), *aa[9], *pa[9];
    CHECK(lmmc_decimal_context_init(&policy, 160));
    for (i = 0; i < 6; ++i) owned[i] = number(text[i]);
    for (i = 0; i < 9; ++i) { aa[i] = number("0"); pa[i] = number("0"); }
    for (p = 0; p < 2; ++p) {
        lmmc_numeric_context_t context;
        const char *bound = p ? "1e-96" : "1e-12";
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        for (transposed = 0; transposed < 2; ++transposed) {
            const size_t m = transposed ? 2 : 3, n = transposed ? 3 : 2;
            lmmc_numeric_array_result_t pinv, automatic;
            lmmc_numeric_effective_rank_result_t rank;
            for (i = 0; i < m; ++i)
                for (j = 0; j < n; ++j)
                    entries[i * n + j] = (lmmc_numeric_real_view_t){owned[transposed ? j * 2 + i : i * 2 + j], NULL};
            pinv = lmmc_numeric_pinv_q(entries, m, n, (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            automatic = lmmc_numeric_pinv_q(entries, m, n, (lmmc_numeric_real_view_t){negative, NULL}, 100, &context);
            rank = lmmc_numeric_effective_rank_q(entries, m, n, (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            CHECK(pinv.code == LMMC_NUMERIC_OK && automatic.code == LMMC_NUMERIC_OK && rank.code == LMMC_NUMERIC_OK);
            CHECK(rank.rank == 1 && lmmc_numeric_array_size(pinv.array) == m * n);
            for (i = 0; i < m * n; ++i)
                CHECK(equal(lmmc_numeric_array_get(pinv.array, i), lmmc_numeric_array_get(automatic.array, i)));
            for (i = 0; i < m; ++i) {
                for (j = 0; j < m; ++j) {
                    CHECK(lmmc_decimal_copy_q(aa[i * m + j], zero, &status));
                    for (k = 0; k < n; ++k)
                        CHECK(lmmc_decimal_fma_q(aa[i * m + j], entries[i * n + k].numerator,
                            lmmc_numeric_array_get(pinv.array, k * m + j), aa[i * m + j], &policy, &status));
                }
            }
            for (i = 0; i < n; ++i) {
                for (j = 0; j < n; ++j) {
                    CHECK(lmmc_decimal_copy_q(pa[i * n + j], zero, &status));
                    for (k = 0; k < m; ++k)
                        CHECK(lmmc_decimal_fma_q(pa[i * n + j], lmmc_numeric_array_get(pinv.array, i * m + k),
                            entries[k * n + j].numerator, pa[i * n + j], &policy, &status));
                }
            }
            for (i = 0; i < m; ++i)
                for (j = 0; j < m; ++j) CHECK(near(aa[i * m + j], aa[j * m + i], NULL, bound));
            for (i = 0; i < n; ++i)
                for (j = 0; j < n; ++j) CHECK(near(pa[i * n + j], pa[j * n + i], NULL, bound));
            for (i = 0; i < m; ++i) {
                for (j = 0; j < n; ++j) {
                    CHECK(lmmc_decimal_copy_q(sum, zero, &status));
                    for (k = 0; k < m; ++k)
                        CHECK(lmmc_decimal_fma_q(sum, aa[i * m + k], entries[k * n + j].numerator, sum, &policy, &status));
                    CHECK(near(sum, entries[i * n + j].numerator, NULL, bound));
                }
            }
            for (i = 0; i < n; ++i) {
                for (j = 0; j < m; ++j) {
                    CHECK(lmmc_decimal_copy_q(sum, zero, &status));
                    for (l = 0; l < n; ++l)
                        CHECK(lmmc_decimal_fma_q(sum, pa[i * n + l], lmmc_numeric_array_get(pinv.array, l * m + j), sum, &policy, &status));
                    CHECK(near(sum, lmmc_numeric_array_get(pinv.array, i * m + j), NULL, bound));
                }
            }
            lmmc_numeric_array_delete(pinv.array); lmmc_numeric_array_delete(automatic.array);
        }
        diagonal[0] = (lmmc_numeric_real_view_t){one, NULL};
        diagonal[1] = diagonal[2] = (lmmc_numeric_real_view_t){zero, NULL};
        diagonal[3] = (lmmc_numeric_real_view_t){tiny, NULL};
        {
            lmmc_numeric_svd_result_t svd = lmmc_numeric_svd_q(diagonal, 2, 2, 1, &context);
            lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(diagonal, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 1, &context);
            lmmc_numeric_array_result_t pinv = lmmc_numeric_pinv_q(diagonal, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 1, &context);
            CHECK(svd.code == LMMC_NUMERIC_OK && equal(lmmc_numeric_array_get(svd.singular, 1), tiny));
            CHECK(rank.code == LMMC_NUMERIC_OK && rank.rank == 1 && pinv.code == LMMC_NUMERIC_OK);
            CHECK(equal(lmmc_numeric_array_get(pinv.array, 0), one) && equal(lmmc_numeric_array_get(pinv.array, 3), zero));
            lmmc_numeric_svd_result_clear(&svd); lmmc_numeric_array_delete(pinv.array);
            {
                D *retain = number("1e-1001"), *inverse = number("1e1000");
                rank = lmmc_numeric_effective_rank_q(diagonal, 2, 2,
                    (lmmc_numeric_real_view_t){retain, NULL}, 1, &context);
                pinv = lmmc_numeric_pinv_q(diagonal, 2, 2,
                    (lmmc_numeric_real_view_t){retain, NULL}, 1, &context);
                CHECK(rank.code == LMMC_NUMERIC_OK && rank.rank == 2);
                CHECK(pinv.code == LMMC_NUMERIC_OK && equal(lmmc_numeric_array_get(pinv.array, 3), inverse));
                lmmc_numeric_array_delete(pinv.array);
                lmmc_decimal_delete(retain); lmmc_decimal_delete(inverse);
            }
            diagonal[3].numerator = cutoff;
            rank = lmmc_numeric_effective_rank_q(diagonal, 2, 2, (lmmc_numeric_real_view_t){cutoff, NULL}, 1, &context);
            CHECK(rank.code == LMMC_NUMERIC_OK && rank.rank == 1);
            pinv = lmmc_numeric_pinv_q(diagonal, 2, 2, (lmmc_numeric_real_view_t){cutoff, NULL}, 1, &context);
            CHECK(pinv.code == LMMC_NUMERIC_OK && equal(lmmc_numeric_array_get(pinv.array, 3), zero));
            lmmc_numeric_array_delete(pinv.array);
            rank = lmmc_numeric_effective_rank_q(diagonal, 2, 2, (lmmc_numeric_real_view_t){one, NULL}, 1, &context);
            CHECK(rank.code == LMMC_NUMERIC_OK && rank.rank == 0);
        }
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    for (i = 0; i < 6; ++i) lmmc_decimal_delete(owned[i]);
    for (i = 0; i < 9; ++i) { lmmc_decimal_delete(aa[i]); lmmc_decimal_delete(pa[i]); }
    lmmc_decimal_delete(sum); lmmc_decimal_delete(zero);
    lmmc_decimal_delete(negative); lmmc_decimal_delete(tiny); lmmc_decimal_delete(one); lmmc_decimal_delete(cutoff);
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
static int empty(lmmc_numeric_svd_result_t result, lmmc_numeric_code_t code) {
    return result.code == code && !result.left && !result.singular && !result.right_transpose;
}

static int failures_and_recovery(void) {
    D *zero = number("0"), *one = number("1"), *two = number("2"), *three = number("3");
    D *nan = number("NaN"), *infinity = number("Infinity"), *fraction = number("1.5"), *negative = number("-1");
    lmmc_numeric_real_view_t entries[9] = {{one, NULL}, {two, NULL}, {three, NULL},
        {two, NULL}, {one, NULL}, {one, NULL}, {three, NULL}, {one, NULL}, {two, NULL}};
    lmmc_numeric_context_t context;
    lmmc_numeric_svd_result_t result;
    heap memory = {0, 0, 0};
    work budget = {0};
    size_t calls, fail, steps, projection;
    const uint64_t one_hash = lmmc_decimal_hash_representation(one);
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(empty(lmmc_numeric_svd_q(entries, 0, 1, 100, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(empty(lmmc_numeric_svd_q(NULL, 2, 2, 100, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(empty(lmmc_numeric_svd_q(entries, 2, 2, 0, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(empty(lmmc_numeric_svd_q(entries, SIZE_MAX, 2, 100, &context), LMMC_NUMERIC_RESOURCE_LIMIT));
    CHECK(empty(lmmc_numeric_svd_q(entries, 2, 2, 100, NULL), LMMC_NUMERIC_INVALID_ARGUMENT));
    result = lmmc_numeric_svd_q(entries, 3, 3, 1, &context);
    CHECK(empty(result, LMMC_NUMERIC_NONCONVERGENCE) && result.iterations == 1);
    entries[0].numerator = nan;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_DOMAIN));
    entries[0].numerator = infinity;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_DOMAIN));
    entries[0].numerator = NULL;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
    entries[0].numerator = one;
    {
        const D *bad[] = {zero, negative, fraction, infinity};
        for (fail = 0; fail < 4; ++fail) {
            entries[0].denominator = bad[fail];
            CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
        }
        entries[0].denominator = NULL;
    }
    context.decimal.precision = 0;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_INVALID_ARGUMENT));
    context.decimal.precision = LMMC_DECIMAL_MAX_PRECISION;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_RESOURCE_LIMIT));
    context.decimal.precision = 15;
    context.max_coefficient_bits = 16;
    CHECK(empty(lmmc_numeric_svd_q(entries, 3, 3, 100, &context), LMMC_NUMERIC_RESOURCE_LIMIT));
    context.max_coefficient_bits = SIZE_MAX;
    {
        D *large = number("1e20"), *small = number("1e-20");
        lmmc_numeric_real_view_t entry = {large, NULL};
        context.decimal.emax = 9;
        CHECK(empty(lmmc_numeric_svd_q(&entry, 1, 1, 1, &context), LMMC_NUMERIC_RANGE));
        context.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
        context.decimal.emin = -9;
        context.decimal.precision = 5;
        entry.numerator = small;
        result = lmmc_numeric_svd_q(&entry, 1, 1, 1, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_UNDERFLOW));
        CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.singular, 0)));
        lmmc_numeric_svd_result_clear(&result);
        lmmc_decimal_delete(large); lmmc_decimal_delete(small);
        context.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
        context.decimal.precision = 15;
    }
    CHECK(lmmc_numeric_pinv_q(entries, 2, 2, (lmmc_numeric_real_view_t){nan, NULL}, 100, &context).code == LMMC_NUMERIC_DOMAIN);
    CHECK(lmmc_numeric_effective_rank_q(entries, 2, 2, (lmmc_numeric_real_view_t){infinity, NULL}, 100, &context).code == LMMC_NUMERIC_DOMAIN);
    context.allocator = (lmmc_decimal_allocator_t){&memory, allocate, deallocate};
    result = lmmc_numeric_svd_q(entries, 2, 2, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    calls = memory.calls;
    lmmc_numeric_svd_result_clear(&result);
    CHECK(!memory.live);
    for (fail = 1; fail <= calls; ++fail) {
        memory.calls = 0; memory.fail_at = fail;
        result = lmmc_numeric_svd_q(entries, 2, 2, 100, &context);
        CHECK(empty(result, LMMC_NUMERIC_ALLOCATION_FAILURE) && !memory.live);
    }
    memory.fail_at = 0;
    context.charge = charge; context.work_user = &budget;
    budget.remaining = SIZE_MAX;
    result = lmmc_numeric_svd_q(entries, 3, 3, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    steps = SIZE_MAX - budget.remaining;
    lmmc_numeric_svd_result_clear(&result);
    CHECK(!memory.live);
    {
        const size_t stops[] = {0, 1, steps / 4, steps / 2, steps - 1};
        for (fail = 0; fail < sizeof(stops) / sizeof(stops[0]); ++fail) {
            budget.remaining = stops[fail];
            result = lmmc_numeric_svd_q(entries, 3, 3, 100, &context);
            CHECK(empty(result, LMMC_NUMERIC_INTERRUPTED) && !memory.live);
        }
    }
    context.charge = NULL;
    for (projection = 0; projection < 2; ++projection) {
        memory.calls = 0;
        if (projection) {
            lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(entries, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            CHECK(rank.code == LMMC_NUMERIC_OK);
        } else {
            lmmc_numeric_array_result_t pinv = lmmc_numeric_pinv_q(entries, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            CHECK(pinv.code == LMMC_NUMERIC_OK);
            lmmc_numeric_array_delete(pinv.array);
        }
        calls = memory.calls;
        CHECK(!memory.live);
        {
            const size_t faults[] = {1, 2, calls / 4, calls / 2, calls - 1, calls};
            for (fail = 0; fail < sizeof(faults) / sizeof(faults[0]); ++fail) {
                memory.calls = 0; memory.fail_at = faults[fail];
                if (projection) {
                    lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(entries, 2, 2,
                        (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
                    CHECK(rank.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !rank.rank);
                } else {
                    lmmc_numeric_array_result_t pinv = lmmc_numeric_pinv_q(entries, 2, 2,
                        (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
                    CHECK(pinv.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !pinv.array);
                }
                CHECK(!memory.live);
            }
        }
        memory.fail_at = 0;
        context.charge = charge;
        budget.remaining = SIZE_MAX;
        if (projection) {
            lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(entries, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            CHECK(rank.code == LMMC_NUMERIC_OK);
        } else {
            lmmc_numeric_array_result_t pinv = lmmc_numeric_pinv_q(entries, 2, 2,
                (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
            CHECK(pinv.code == LMMC_NUMERIC_OK);
            lmmc_numeric_array_delete(pinv.array);
        }
        steps = SIZE_MAX - budget.remaining;
        {
            const size_t stops[] = {0, steps / 2, steps - 1};
            for (fail = 0; fail < sizeof(stops) / sizeof(stops[0]); ++fail) {
                budget.remaining = stops[fail];
                if (projection) {
                    lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(entries, 2, 2,
                        (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
                    CHECK(rank.code == LMMC_NUMERIC_INTERRUPTED && !rank.rank);
                } else {
                    lmmc_numeric_array_result_t pinv = lmmc_numeric_pinv_q(entries, 2, 2,
                        (lmmc_numeric_real_view_t){zero, NULL}, 100, &context);
                    CHECK(pinv.code == LMMC_NUMERIC_INTERRUPTED && !pinv.array);
                }
                CHECK(!memory.live);
            }
        }
        context.charge = NULL;
    }
    budget.remaining = SIZE_MAX;
    context.charge = charge;
    result = lmmc_numeric_svd_q(entries, 3, 3, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    lmmc_numeric_svd_result_clear(&result);
    CHECK(!memory.live);
    CHECK(one_hash == lmmc_decimal_hash_representation(one));
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(two); lmmc_decimal_delete(three);
    lmmc_decimal_delete(nan); lmmc_decimal_delete(infinity); lmmc_decimal_delete(fraction); lmmc_decimal_delete(negative);
    return 1;
}

int main(void) {
    return shapes_and_scales() && pseudoinverse() && failures_and_recovery() ? 0 : 1;
}
