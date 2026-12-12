#ifndef LMMC_NUMERIC_INTERPOLATION_H
#define LMMC_NUMERIC_INTERPOLATION_H

#include <lmmc/numeric_array.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_interpolation_method {
    LMMC_NUMERIC_INTERPOLATION_LINEAR,
    LMMC_NUMERIC_INTERPOLATION_LAGRANGE,
    LMMC_NUMERIC_INTERPOLATION_CUBIC_SPLINE,
    LMMC_NUMERIC_INTERPOLATION_PCHIP,
    LMMC_NUMERIC_INTERPOLATION_AKIMA
} lmmc_numeric_interpolation_method_t;

typedef enum lmmc_numeric_spline_boundary {
    LMMC_NUMERIC_SPLINE_NATURAL,
    LMMC_NUMERIC_SPLINE_CLAMPED,
    LMMC_NUMERIC_SPLINE_NOT_A_KNOT,
    LMMC_NUMERIC_SPLINE_PERIODIC
} lmmc_numeric_spline_boundary_t;

typedef struct lmmc_numeric_interpolation_controls {
    lmmc_numeric_spline_boundary_t boundary;
    const lmmc_decimal_t *derivative_left;
    const lmmc_decimal_t *derivative_right;
    const lmmc_decimal_t *periodic_tolerance;
    const lmmc_decimal_t *akima_tolerance;
} lmmc_numeric_interpolation_controls_t;

typedef struct lmmc_numeric_interpolation_request {
    lmmc_numeric_interpolation_method_t method;
    lmmc_numeric_interpolation_controls_t controls;
    const lmmc_decimal_t *const *x;
    const lmmc_decimal_t *const *y;
    size_t count;
    const lmmc_decimal_t *const *queries;
    size_t query_count;
} lmmc_numeric_interpolation_request_t;

typedef enum lmmc_numeric_grid_interpolation_method {
    LMMC_NUMERIC_INTERPOLATION_BILINEAR,
    LMMC_NUMERIC_INTERPOLATION_BICUBIC
} lmmc_numeric_grid_interpolation_method_t;

typedef struct lmmc_numeric_grid_interpolation_request {
    lmmc_numeric_grid_interpolation_method_t method;
    const lmmc_decimal_t *const *x;
    size_t nx;
    const lmmc_decimal_t *const *y;
    size_t ny;
    const lmmc_decimal_t *const *values;
    size_t value_count;
    const lmmc_decimal_t *const *query_x;
    const lmmc_decimal_t *const *query_y;
    size_t query_count;
} lmmc_numeric_grid_interpolation_request_t;

/* Borrowed inputs live only for the call; success owns query_count outputs.
 * All inputs are finite. Axes are strictly increasing, except Lagrange accepts
 * distinct nodes in any order and permits extrapolation. Other methods reject
 * queries outside the closed sampled interval/rectangle with DOMAIN.
 * Minimum counts: linear/PCHIP 2, Lagrange 1, spline 3, Akima 5; grid axes
 * bilinear 2, bicubic 4. Empty query batches are valid.
 * Clamped derivatives are required only for clamped splines. Periodic splines
 * require nonnegative periodic_tolerance and abs(y[0]-y[n-1]) <= tolerance;
 * endpoint acceptance uses directed bounds on the exact stored difference.
 * their queries are not wrapped. Akima requires nonnegative akima_tolerance:
 * use the mean slope when the sum of slope-change weights is zero or less
 * than this tolerance. Other controls are ignored.
 * Coefficients are built once per batch. Arithmetic uses p+16+digits(n)
 * significant digits, nearest-even, with the Decimal implementation's full
 * exponent range; final values use the caller's rounding/range policy at p.
 * This is numerical interpolation, not a correctly-rounded value certificate;
 * ill-conditioned nodes/cancellation may require greater requested precision.
 * Nonfinite inputs are INVALID_ARGUMENT; exhausted precision/storage limits,
 * allocation failures and cancellation publish no partial array. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_interpolate_q(
    const lmmc_numeric_interpolation_request_t *request,
    const lmmc_numeric_context_t *context);

/* values[i*ny+j] = f(x[i],y[j]). Bicubic uses tensor products of local
 * four-node barycentric bases on the actual, possibly nonuniform axes.
 * Internal precision uses n=max(nx,ny); all grid values are validated. */
LMMC_NUMERIC_API lmmc_numeric_array_result_t lmmc_numeric_interpolate_grid_q(
    const lmmc_numeric_grid_interpolation_request_t *request,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
