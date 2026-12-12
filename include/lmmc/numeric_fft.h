#ifndef LMMC_NUMERIC_FFT_H
#define LMMC_NUMERIC_FFT_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_fft_direction {
    LMMC_NUMERIC_FFT_FORWARD,
    LMMC_NUMERIC_FFT_INVERSE
} lmmc_numeric_fft_direction_t;

typedef enum lmmc_numeric_fft_algorithm {
    LMMC_NUMERIC_FFT_AUTO,
    LMMC_NUMERIC_FFT_RADIX4
} lmmc_numeric_fft_algorithm_t;

typedef struct lmmc_numeric_fft_size_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    size_t size;
} lmmc_numeric_fft_size_result_t;

/* Borrowed finite Decimal components; neither input is modified. Any positive
 * length is accepted by AUTO: radix-4 for powers of four, radix-2 for other
 * powers of two, Bluestein otherwise. RADIX4 requires a power of four.
 * Forward has exp(-2*pi*i*j*k/n); inverse has the opposite sign and divides
 * by n. There is no implicit padding. Results are interleaved real/imaginary,
 * with 2*n owned Decimal entries. Failure publishes no array.
 *
 * Working precision is p + 16 + 2*decimal_digits(convolution_size). This covers
 * accumulated stage/twiddle error with a conservative size-dependent margin;
 * it is not a certified relative error bound near cancellation. Scalar sin/cos
 * are certified at their supplied (rounded) angles, not at an exact pi ratio.
 * Final components round to p. FFT results are numerical approximations, not
 * correctly-rounded exact DFT certificates. Stored inputs are copied exactly
 * before arithmetic; guard digits never recover information absent in inputs.
 * status accumulates working and final Decimal conditions.
 * Allocation, coefficient limits, range errors and interruption are recoverable. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_fft_q(
    const lmmc_decimal_t *const *real, const lmmc_decimal_t *const *imaginary,
    size_t size, lmmc_numeric_fft_direction_t direction,
    lmmc_numeric_fft_algorithm_t algorithm, const lmmc_numeric_context_t *context);

/* Smallest power of four >= size; zero is invalid, overflow is RESOURCE_LIMIT. */
LMMC_NUMERIC_API lmmc_numeric_fft_size_result_t lmmc_numeric_fft_radix4_next_size_q(
    size_t size, const lmmc_numeric_context_t *context);

/* Explicit zero padding to next_size. Input payloads are copied without
 * rounding; the interleaved tail is exact zero. Context precision is required
 * but does not discard stored digits in this storage-only task. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_fft_radix4_pad_q(
    const lmmc_decimal_t *const *real, const lmmc_decimal_t *const *imaginary,
    size_t size, const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
