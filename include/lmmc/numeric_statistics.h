#ifndef LMMC_NUMERIC_STATISTICS_H
#define LMMC_NUMERIC_STATISTICS_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_statistic {
    LMMC_NUMERIC_STAT_MEAN,
    LMMC_NUMERIC_STAT_VARIANCE_POPULATION,
    LMMC_NUMERIC_STAT_VARIANCE_SAMPLE,
    LMMC_NUMERIC_STAT_STDDEV_POPULATION,
    LMMC_NUMERIC_STAT_STDDEV_SAMPLE,
    LMMC_NUMERIC_STAT_COVARIANCE_POPULATION,
    LMMC_NUMERIC_STAT_COVARIANCE_SAMPLE,
    LMMC_NUMERIC_STAT_CORRELATION_POPULATION,
    LMMC_NUMERIC_STAT_CORRELATION_SAMPLE,
    LMMC_NUMERIC_STAT_MEDIAN,
    LMMC_NUMERIC_STAT_QUANTILE
} lmmc_numeric_statistic_t;

/* Borrowed finite exact ratios, count > 0; sample statistics require count >= 2.
 * Covariance and correlation consume both arrays; other tasks consume x only.
 * Quantile consumes a finite probability in [0,1] and linearly interpolates
 * sorted ranks at probability*(count-1). Other tasks ignore probability.
 * Correlation requires positive variance in both arrays.
 * Arithmetic preserves stored observations; the result rounds under context.
 * Each successful result owns its value as specified by numeric.h. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_statistic_q(
    lmmc_numeric_statistic_t statistic,
    const lmmc_numeric_real_view_t *x, const lmmc_numeric_real_view_t *y,
    size_t count, lmmc_numeric_real_view_t probability,
    const lmmc_numeric_context_t *context);

typedef enum lmmc_numeric_matrix_statistic {
    LMMC_NUMERIC_STAT_COLUMN_MEAN,
    LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_POPULATION,
    LMMC_NUMERIC_STAT_COVARIANCE_MATRIX_SAMPLE,
    LMMC_NUMERIC_STAT_CORRELATION_MATRIX_POPULATION,
    LMMC_NUMERIC_STAT_CORRELATION_MATRIX_SAMPLE
} lmmc_numeric_matrix_statistic_t;

/* Row-major observations: rows samples of columns variables, both positive.
 * Column means return columns values; covariance/correlation return a
 * row-major columns-by-columns array. Sample tasks require rows >= 2.
 * Inputs and outputs follow the scalar ownership and rounding contract. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_statistics_matrix_q(
    lmmc_numeric_matrix_statistic_t statistic,
    const lmmc_numeric_real_view_t *values, size_t rows, size_t columns,
    const lmmc_numeric_context_t *context);

/* Equal-width histogram, count > 0 and bins > 0. The last bin includes max.
 * Constant data first try context-distinguishable value +/- 0.5 bounds;
 * otherwise bounds use half/one-and-a-half scaling within the finite range.
 * Counts use the unrounded mathematical bin boundaries. The owned array
 * contains bins+1 context-rounded edges followed by bins exact integer counts.
 * Rounded edges may coincide at low precision; counts retain their exact bins. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_histogram_q(
    const lmmc_numeric_real_view_t *values, size_t count, size_t bins,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
