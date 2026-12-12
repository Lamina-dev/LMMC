#include <lmmc/numeric_statistics.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>
#include <lmmc/decimal_integer.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef lmmc_numeric_real_view_t view;
typedef struct fixture {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *owned[2048];
    size_t count;
} fixture;
static lmmc_decimal_t *number(fixture *f, const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || f->count == 2048 || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    f->owned[f->count++] = value;
    return value;
}
static view decimal(fixture *f, const char *text) {
    view value = {number(f, text), NULL};
    return value;
}
static view fraction(fixture *f, const char *n, const char *d) {
    view value = {number(f, n), number(f, d)};
    return value;
}
static view integer(fixture *f, int64_t n) {
    uint32_t status = 0;
    lmmc_decimal_t *value = number(f, "0");
    view result = {value, NULL};
    if (!lmmc_decimal_set_i64_exact_q(value, n, &status) || status) abort();
    return result;
}
static void clear(fixture *f) {
    size_t i;
    for (i = 0; i < f->count; ++i) lmmc_decimal_delete(f->owned[i]);
}
static int compare(const lmmc_decimal_t *x, const lmmc_decimal_t *y) {
    uint32_t status = 0;
    int order = 2;
    if (!x || !y || !lmmc_decimal_order_q(&order, x, y, &status) || status) abort();
    return order;
}
static int near(const lmmc_decimal_t *value, const char *text, const char *bound) {
    fixture f = {0};
    uint32_t status = 0;
    int ok;
    lmmc_decimal_t *expected = number(&f, text), *limit = number(&f, bound), *difference = number(&f, "0");
    if (!value || !lmmc_numeric_context_init(&f.context, 160) ||
        !lmmc_decimal_subtract_q(difference, value, expected, &f.context.decimal, &status) ||
        !lmmc_decimal_copy_abs_q(difference, difference, &status)) abort();
    ok = compare(difference, limit) <= 0;
    clear(&f);
    return ok;
}
static int scalar(lmmc_numeric_result_t result, const char *expected, const char *bound) {
    int ok = result.code == LMMC_NUMERIC_OK && result.value && near(result.value, expected, bound);
    lmmc_decimal_delete(result.value);
    return ok;
}
static int failed(lmmc_numeric_result_t result, lmmc_numeric_code_t code) {
    int ok = result.code == code && result.value == NULL;
    lmmc_decimal_delete(result.value);
    return ok;
}
static int array_failed(lmmc_numeric_array_result_t result, lmmc_numeric_code_t code) {
    int ok = result.code == code && result.array == NULL;
    lmmc_numeric_array_delete(result.array);
    return ok;
}
static const view unused = {NULL, NULL};

static int scalar_methods(void) {
    const int precisions[] = {15, 100};
    /* Analytic moments of 1,2,3,4: mean=5/2, population variance=5/4,
       sample variance=5/3. Radical strings are their positive square roots. */
    const char *expected[] = {
        "2.5", "1.25",
        "1.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667",
        "1.1180339887498948482045868343656381177203091798057628621354486227052604628189024497072072041893911374847541",
        "1.2909944487358056283930884665941332036109739017638636088625245887044943639789930111730957922862245059725395",
        "-2.5",
        "-3.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333",
        "-1", "-1", "2.5", "1.75"
    };
    size_t p, i;
    int method;
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        view x[4], y[4], probability;
        uint64_t hashes[8];
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        for (i = 0; i < 4; ++i) {
            x[i] = integer(&f, (int64_t)i + 1); y[i] = integer(&f, -2 * ((int64_t)i + 1));
            hashes[2 * i] = lmmc_decimal_hash_representation(x[i].numerator);
            hashes[2 * i + 1] = lmmc_decimal_hash_representation(y[i].numerator);
        }
        probability = fraction(&f, "1", "4");
        for (method = LMMC_NUMERIC_STAT_MEAN; method <= LMMC_NUMERIC_STAT_QUANTILE; ++method) {
            CHECK(scalar(lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)method, x, y, 4, probability, &f.context),
                expected[method], p ? "1e-98" : "1e-13"));
        }
        for (i = 0; i < 4; ++i) {
            CHECK(hashes[2 * i] == lmmc_decimal_hash_representation(x[i].numerator));
            CHECK(hashes[2 * i + 1] == lmmc_decimal_hash_representation(y[i].numerator));
        }
        x[0] = integer(&f, -1); x[1] = integer(&f, 0); x[2] = integer(&f, 1);
        y[0] = integer(&f, 0); y[1] = y[2] = integer(&f, 1);
        /* Pearson correlation is sqrt(3)/2, independent of the estimator denominator. */
        for (method = LMMC_NUMERIC_STAT_CORRELATION_POPULATION; method <= LMMC_NUMERIC_STAT_CORRELATION_SAMPLE; ++method)
            CHECK(scalar(lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)method, x, y, 3, unused, &f.context),
                "0.8660254037844386467637231707529361834714026269051903140279034897259665084544000185405730933786242878378131",
                p ? "1e-99" : "1e-14"));
        y[0] = integer(&f, 1); y[1] = integer(&f, -2); y[2] = y[0];
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_POPULATION, x, y, 3, unused, &f.context), "0", "0"));
        clear(&f);
    }
    return 1;
}

static int exact_cancellation(void) {
    const int precisions[] = {15, 100};
    size_t p, i;
    char huge_plus_one[1003], offset[1002];
    huge_plus_one[0] = '-'; huge_plus_one[1] = '1';
    memset(huge_plus_one + 2, '0', 999); huge_plus_one[1001] = '1'; huge_plus_one[1002] = '\0';
    offset[0] = '1'; memset(offset + 1, '0', 999); offset[1000] = '1'; offset[1001] = '\0';
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        view x[3], y[3];
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        x[0] = decimal(&f, "1e1000"); x[1] = integer(&f, 1); x[2] = decimal(&f, "-1e1000");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context),
            "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333",
            p ? "1e-99" : "1e-15"));
        x[0] = fraction(&f, "1e1000", "3"); x[2] = fraction(&f, huge_plus_one, "3");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context),
            "0.2222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222",
            p ? "1e-99" : "1e-15"));
        x[0] = decimal(&f, "1e1000"); x[1] = decimal(&f, offset);
        y[0] = integer(&f, 2); y[1] = integer(&f, 0);
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_POPULATION, x, NULL, 2, unused, &f.context), "0.25", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_SAMPLE, x, NULL, 2, unused, &f.context), "0.5", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, x, NULL, 2, unused, &f.context), "0.5", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_COVARIANCE_POPULATION, x, y, 2, unused, &f.context), "-0.5", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_POPULATION, x, y, 2, unused, &f.context), "-1", "0"));
        /* Every denominator is the same numeric integer in a different cohort. */
        for (i = 0; i < 3; ++i) x[i] = fraction(&f, i == 0 ? "1" : i == 1 ? "2" : "3", i == 0 ? "3" : i == 1 ? "3.0" : "3.00");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_SAMPLE, x, NULL, 3, unused, &f.context),
            "0.1111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111",
            p ? "1e-99" : "1e-15"));
        x[0] = fraction(&f, "30", "12.00");
        x[1] = fraction(&f, "45", "18");
        x[2] = fraction(&f, "7.5e1", "3e1");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context), "2.5", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_SAMPLE, x, NULL, 3, unused, &f.context), "0", "0"));
        /* Zero's stored quantum contributes no workspace span. */
        x[0] = decimal(&f, "0e-1000000"); x[1] = integer(&f, 2);
        f.context.max_coefficient_bits = 512;
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 2, unused, &f.context), "1", "0"));
        clear(&f);
    }
    return 1;
}

static int scales_and_range(void) {
    const int precisions[] = {15, 100};
    size_t p;
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        view large[2], small[2], matrix[4];
        lmmc_numeric_array_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        f.context.decimal.emax = 1000; f.context.decimal.emin = -1000;
        large[0] = decimal(&f, "-1e1000"); large[1] = decimal(&f, "1e1000");
        small[0] = decimal(&f, "-1e-1000"); small[1] = decimal(&f, "1e-1000");
        CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_POPULATION, large, NULL, 2, unused, &f.context), LMMC_NUMERIC_RANGE));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, large, NULL, 2, unused, &f.context), "1e1000", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, small, NULL, 2, unused, &f.context), "1e-1000", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_COVARIANCE_POPULATION, large, small, 2, unused, &f.context), "1", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_COVARIANCE_SAMPLE, large, small, 2, unused, &f.context), "2", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_SAMPLE, large, small, 2, unused, &f.context), "1", "0"));
        matrix[0] = large[0]; matrix[1] = small[0]; matrix[2] = large[1]; matrix[3] = small[1];
        result = lmmc_numeric_statistics_matrix_q(LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE, matrix, 2, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 1), "1", "0"));
        CHECK(compare(lmmc_numeric_array_get(result.array, 1), lmmc_numeric_array_get(result.array, 2)) == 0);
        lmmc_numeric_array_delete(result.array);
        large[0] = large[1] = decimal(&f, "9e1000");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, large, NULL, 2, unused, &f.context), "9e1000", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEDIAN, large, NULL, 2, unused, &f.context), "9e1000", "0"));
        /* Kernel-limit scales exercise exponent translation, not only caller limits. */
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        large[0] = decimal(&f, "-9e999999999999999999"); large[1] = decimal(&f, "9e999999999999999999");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, large, NULL, 2, unused, &f.context),
            "9e999999999999999999", "0"));
        large[0] = large[1];
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, large, NULL, 2, unused, &f.context),
            "9e999999999999999999", "0"));
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, large, NULL, 2,
            fraction(&f, "1", "3"), &f.context), "9e999999999999999999", "0"));
        f.context.decimal.emax = 3; f.context.decimal.emin = -1000;
        small[0] = decimal(&f, "-1e-999"); small[1] = decimal(&f, "1e-999");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, small, NULL, 2, unused, &f.context), "1e-999", "0"));
        clear(&f);
    }
    return 1;
}

static int matrix_methods(void) {
    const int precisions[] = {15, 100};
    size_t p, i;
    int method;
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        view values[8];
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        for (i = 0; i < 4; ++i) { values[2 * i] = integer(&f, (int64_t)i + 1); values[2 * i + 1] = integer(&f, -2 * ((int64_t)i + 1)); }
        for (method = LMMC_NUMERIC_STAT_COLUMN_MEAN; method <= LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE; ++method) {
            lmmc_numeric_array_result_t result = lmmc_numeric_statistics_matrix_q((lmmc_numeric_matrix_statistic_t)method, values, 4, 2, &f.context);
            const char *expected[4];
            CHECK(result.code == LMMC_NUMERIC_OK);
            if (method == LMMC_NUMERIC_STAT_COLUMN_MEAN) { expected[0] = "2.5"; expected[1] = "-5"; }
            else if (method == LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_POPULATION) {
                expected[0] = "1.25"; expected[1] = expected[2] = "-2.5"; expected[3] = "5";
            } else if (method == LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_SAMPLE) {
                expected[0] = "1.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667";
                expected[1] = expected[2] = "-3.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333";
                expected[3] = "6.6666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667";
            } else { expected[0] = expected[3] = "1"; expected[1] = expected[2] = "-1"; }
            CHECK(lmmc_numeric_array_size(result.array) == (method ? 4 : 2));
            for (i = 0; i < (method ? 4u : 2u); ++i)
                CHECK(near(lmmc_numeric_array_get(result.array, i), expected[i], p ? "1e-98" : "1e-13"));
            if (method) CHECK(lmmc_decimal_same_representation(lmmc_numeric_array_get(result.array, 1), lmmc_numeric_array_get(result.array, 2)));
            lmmc_numeric_array_delete(result.array);
        }
        for (i = 0; i < 3; ++i) {
            values[2 * i] = fraction(&f, i == 0 ? "1" : i == 1 ? "2" : "3", "3");
            values[2 * i + 1] = fraction(&f, i == 0 ? "3" : i == 1 ? "2" : "1", "7");
        }
        {
            /* Sample covariance of k/3 and (4-k)/7, k=1,2,3, is -1/21. */
            lmmc_numeric_array_result_t result = lmmc_numeric_statistics_matrix_q(
                LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_SAMPLE, values, 3, 2, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            CHECK(near(lmmc_numeric_array_get(result.array, 1),
                "-0.047619047619047619047619047619047619047619047619047619047619047619047619047619047619047619047619047619047619",
                p ? "1e-100" : "1e-16"));
            CHECK(lmmc_decimal_same_representation(lmmc_numeric_array_get(result.array, 1), lmmc_numeric_array_get(result.array, 2)));
            lmmc_numeric_array_delete(result.array);
        }
        clear(&f);
    }
    return 1;
}

static int ranks_and_bins(void) {
    const int precisions[] = {15, 100};
    size_t p, i;
    for (p = 0; p < 2; ++p) {
        fixture f = {0};
        view x[5], probability;
        lmmc_numeric_array_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, precisions[p]));
        x[0] = integer(&f, 5); x[1] = integer(&f, 1); x[2] = integer(&f, 3); x[3] = integer(&f, 2); x[4] = integer(&f, 4);
        for (i = 0; i < 5; ++i) {
            const char *expected[] = {"1", "2", "3", "4", "5"};
            probability = integer(&f, (int64_t)i); probability.denominator = number(&f, "4");
            CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, x, NULL, 5, probability, &f.context), expected[i], "0"));
        }
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEDIAN, x, NULL, 5, unused, &f.context), "3", "0"));
        x[0] = integer(&f, 0); x[1] = fraction(&f, "1", "3"); x[2] = fraction(&f, "2", "3"); x[3] = integer(&f, 1);
        probability = fraction(&f, "1", "3");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, x, NULL, 4, probability, &f.context),
            "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333",
            p ? "1e-99" : "1e-15"));
        probability = fraction(&f, "1", "2");
        CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, x, NULL, 4, probability, &f.context), "0.5", "0"));
        result = lmmc_numeric_histogram_q(x, 4, 3, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 7);
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "1", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 5), "1", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 6), "2", "0"));
        lmmc_numeric_array_delete(result.array);
        for (i = 0; i < 5; ++i) x[i] = integer(&f, 7);
        result = lmmc_numeric_histogram_q(x, 5, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "6.5", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 1), "7", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 2), "7.5", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 3), "0", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "5", "0"));
        lmmc_numeric_array_delete(result.array);
        for (i = 0; i < 5; ++i) x[i] = fraction(&f, "1", "3");
        result = lmmc_numeric_histogram_q(x, 5, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 1),
            "0.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333",
            p ? "1e-99" : "1e-15"));
        CHECK(near(lmmc_numeric_array_get(result.array, 3), "0", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "5", "0"));
        lmmc_numeric_array_delete(result.array);
        for (i = 0; i < 5; ++i) x[i] = decimal(&f, "1e1000");
        result = lmmc_numeric_histogram_q(x, 5, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "5e999", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 2), "1.5e1000", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "5", "0"));
        lmmc_numeric_array_delete(result.array);
        f.context.decimal.emax = 3;
        for (i = 0; i < 5; ++i) x[i] = decimal(&f, "-9e3");
        result = lmmc_numeric_histogram_q(x, 5, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        /* At these precisions +/-0.5 is distinguishable, so no scale fallback. */
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "-9000.5", "0"));
        lmmc_numeric_array_delete(result.array);
        clear(&f);
    }
    {
        fixture f = {0};
        view x[123];
        lmmc_numeric_array_result_t result;
        CHECK(lmmc_numeric_context_init(&f.context, 1));
        for (i = 0; i < 123; ++i) x[i] = decimal(&f, "9e3");
        f.context.decimal.emax = 3;
        result = lmmc_numeric_histogram_q(x, 123, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "4e3", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 2), "9e3", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "123", "0"));
        lmmc_numeric_array_delete(result.array);
        for (i = 0; i < 123; ++i) x[i] = decimal(&f, "-9e3");
        result = lmmc_numeric_histogram_q(x, 123, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(near(lmmc_numeric_array_get(result.array, 0), "-9e3", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 2), "-4e3", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 3), "123", "0"));
        lmmc_numeric_array_delete(result.array);
        x[0] = decimal(&f, "1000"); x[1] = decimal(&f, "1001"); x[2] = decimal(&f, "1002");
        result = lmmc_numeric_histogram_q(x, 3, 2, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK);
        CHECK(compare(lmmc_numeric_array_get(result.array, 0), lmmc_numeric_array_get(result.array, 2)) == 0);
        CHECK(near(lmmc_numeric_array_get(result.array, 3), "1", "0"));
        CHECK(near(lmmc_numeric_array_get(result.array, 4), "2", "0"));
        lmmc_numeric_array_delete(result.array);
        clear(&f);
    }
    return 1;
}

static int domains_and_rounding(void) {
    fixture f = {0};
    view x[3], y[3], probability;
    int method;
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    x[0] = x[1] = x[2] = integer(&f, 2);
    for (method = LMMC_NUMERIC_STAT_MEAN; method <= LMMC_NUMERIC_STAT_QUANTILE; ++method)
        CHECK(failed(lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)method, x, x, 0, unused, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    for (method = LMMC_NUMERIC_STAT_VARIANCE_SAMPLE; method <= LMMC_NUMERIC_STAT_CORRELATION_SAMPLE; method += 2)
        CHECK(failed(lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)method, x, x, 1, unused, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_POPULATION, x, NULL, 1, unused, &f.context), "0", "0"));
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_STDDEV_POPULATION, x, NULL, 1, unused, &f.context), "0", "0"));
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_POPULATION, x, x, 3, unused, &f.context), LMMC_NUMERIC_DOMAIN));
    probability = fraction(&f, "4", "3");
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, x, NULL, 3, probability, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    probability = decimal(&f, "-0.1");
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_QUANTILE, x, NULL, 3, probability, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(failed(lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)99, x, NULL, 3, unused, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(array_failed(lmmc_numeric_statistics_matrix_q((lmmc_numeric_matrix_statistic_t)99, x, 3, 1, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, NULL, NULL, 3, unused, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, SIZE_MAX, unused, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    CHECK(array_failed(lmmc_numeric_statistics_matrix_q(LMMC_NUMERIC_STAT_COLUMN_MEAN, x, SIZE_MAX, 2, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    CHECK(array_failed(lmmc_numeric_statistics_matrix_q(LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_SAMPLE, x, 1, 2, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(array_failed(lmmc_numeric_statistics_matrix_q(LMMC_NUMERIC_STAT_CORRELATION_MATRIX_POPULATION, x, 3, 1, &f.context), LMMC_NUMERIC_DOMAIN));
    CHECK(array_failed(lmmc_numeric_histogram_q(x, 3, 0, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    CHECK(array_failed(lmmc_numeric_histogram_q(x, 3, SIZE_MAX, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    x[0] = decimal(&f, "NaN");
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context), LMMC_NUMERIC_DOMAIN));
    CHECK(array_failed(lmmc_numeric_histogram_q(x, 3, 2, &f.context), LMMC_NUMERIC_DOMAIN));
    x[0] = fraction(&f, "1", "0");
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context), LMMC_NUMERIC_INVALID_ARGUMENT));
    x[0] = integer(&f, -1); x[1] = integer(&f, 0); x[2] = integer(&f, 1);
    y[0] = integer(&f, 1); y[1] = y[2] = integer(&f, 0);
    f.context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_POPULATION, x, y, 3, unused, &f.context), "-0.866025403784439", "0"));
    f.context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_CORRELATION_POPULATION, x, y, 3, unused, &f.context), "-0.866025403784438", "0"));
    f.context.max_coefficient_bits = 8;
    CHECK(failed(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_POPULATION, x, NULL, 3, unused, &f.context), LMMC_NUMERIC_RESOURCE_LIMIT));
    f.context.max_coefficient_bits = SIZE_MAX;
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 3, unused, &f.context), "0", "0"));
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
static int resource_call(fixture *f, view *x, view *matrix, view probability, int method, lmmc_numeric_code_t code) {
    if (method <= LMMC_NUMERIC_STAT_QUANTILE) {
        lmmc_numeric_result_t result = lmmc_numeric_statistic_q((lmmc_numeric_statistic_t)method, x, x, 3, probability, &f->context);
        int ok = result.code == code && (code == LMMC_NUMERIC_OK ? result.value != NULL : result.value == NULL);
        lmmc_decimal_delete(result.value);
        return ok;
    } else {
        lmmc_numeric_array_result_t result = method == 16 ? lmmc_numeric_histogram_q(x, 3, 3, &f->context) :
            lmmc_numeric_statistics_matrix_q((lmmc_numeric_matrix_statistic_t)(method - 11), matrix, 3, 2, &f->context);
        int ok = result.code == code && (code == LMMC_NUMERIC_OK ? result.array != NULL : result.array == NULL);
        lmmc_numeric_array_delete(result.array);
        return ok;
    }
}
static int resource_failures(void) {
    fixture f = {0};
    heap h = {0};
    view x[3], matrix[6], probability;
    size_t i, fail, allocations, work;
    int method;
    CHECK(lmmc_numeric_context_init(&f.context, 15));
    for (i = 0; i < 3; ++i) { x[i] = fraction(&f, i == 0 ? "1" : i == 1 ? "2" : "3", "3"); matrix[2 * i] = matrix[2 * i + 1] = x[i]; }
    probability = fraction(&f, "1", "3");
    f.context.allocator.user = &h; f.context.allocator.allocate = allocate; f.context.allocator.deallocate = deallocate;
    f.context.work_user = &h; f.context.charge = charge;
    for (method = 0; method < 17; ++method) {
        h.calls = h.fail_at = h.work = 0; h.budget = SIZE_MAX;
        CHECK(resource_call(&f, x, matrix, probability, method, LMMC_NUMERIC_OK));
        allocations = h.calls; work = h.work; CHECK(h.live == 0 && allocations > 0 && work > 0);
        for (fail = 1; fail <= allocations; ++fail) {
            h.calls = h.work = 0; h.fail_at = fail;
            CHECK(resource_call(&f, x, matrix, probability, method, LMMC_NUMERIC_ALLOCATION_FAILURE));
            CHECK(h.live == 0);
        }
        h.calls = h.fail_at = h.work = 0; h.budget = work / 2;
        CHECK(resource_call(&f, x, matrix, probability, method, LMMC_NUMERIC_INTERRUPTED));
        CHECK(h.live == 0);
        h.work = 0; h.budget = SIZE_MAX;
        CHECK(resource_call(&f, x, matrix, probability, method, LMMC_NUMERIC_OK));
        CHECK(h.live == 0);
    }
    clear(&f);
    return 1;
}

static int polynomial_population(void) {
    fixture f = {0};
    view x[1000];
    size_t i;
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    for (i = 0; i < 1000; ++i) x[i] = integer(&f, (int64_t)i + 1);
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_MEAN, x, NULL, 1000, unused, &f.context), "500.5", "0"));
    CHECK(scalar(lmmc_numeric_statistic_q(LMMC_NUMERIC_STAT_VARIANCE_POPULATION, x, NULL, 1000, unused, &f.context), "83333.25", "0"));
    clear(&f);
    return 1;
}
int main(void) {
    return scalar_methods() && exact_cancellation() && scales_and_range() && matrix_methods() && ranks_and_bins() &&
        domains_and_rounding() && resource_failures() && polynomial_population() ? EXIT_SUCCESS : EXIT_FAILURE;
}
