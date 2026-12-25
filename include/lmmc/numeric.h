#ifndef LMMC_NUMERIC_H
#define LMMC_NUMERIC_H

#include <stddef.h>
#include <stdint.h>
#include <lmmc/decimal.h>

#if defined(LMMC_NUMERIC_STATIC_DEFINE)
#  define LMMC_NUMERIC_API
#elif defined(_WIN32)
#  if defined(LMMC_NUMERIC_BUILDING)
#    define LMMC_NUMERIC_API __declspec(dllexport)
#  else
#    define LMMC_NUMERIC_API __declspec(dllimport)
#  endif
#else
#  define LMMC_NUMERIC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lmmc_numeric_code {
    LMMC_NUMERIC_OK,
    LMMC_NUMERIC_INVALID_ARGUMENT,
    LMMC_NUMERIC_DOMAIN,
    LMMC_NUMERIC_RESOURCE_LIMIT,
    LMMC_NUMERIC_ALLOCATION_FAILURE,
    LMMC_NUMERIC_INTERRUPTED,
    LMMC_NUMERIC_RANGE,
    LMMC_NUMERIC_NONCONVERGENCE,
    LMMC_NUMERIC_INTERNAL_INVARIANT,
    /* No result: an iteration stopped improving, or exhausted its step cap.
     * Neither stop is an external work-budget failure. */
    LMMC_NUMERIC_STAGNATION,
    LMMC_NUMERIC_ITERATION_LIMIT
} lmmc_numeric_code_t;

/* All temporary Decimal values and returned values use allocator. Its callback
 * data outlives those values. charge receives actual work increments; returning
 * zero interrupts execution. A zero increment checks cancellation/ownership.
 * NULL charge selects execution without an external work counter. */
typedef struct lmmc_numeric_context {
    lmmc_decimal_context_t decimal;
    lmmc_decimal_allocator_t allocator;
    size_t max_coefficient_bits;
    void *work_user;
    int (*charge)(void *work_user, size_t steps);
} lmmc_numeric_context_t;

/* Initializes the Decimal policy, default allocator and unlimited coefficient
 * budget. Invalid precision leaves the destination unchanged. */
LMMC_NUMERIC_API int lmmc_numeric_context_init(
    lmmc_numeric_context_t *context, int64_t precision);

/* Borrowed exact ratio. numerator is finite, except that ATAN also accepts
 * signed infinity; denominator is NULL for one or a positive finite integer.
 * Inputs remain unchanged throughout execution. */
typedef struct lmmc_numeric_real_view {
    const lmmc_decimal_t *numerator;
    const lmmc_decimal_t *denominator;
} lmmc_numeric_real_view_t;

/* Success transfers each non-NULL value to the caller, who releases it with
 * lmmc_decimal_delete. Failure returns NULL values. status describes the final
 * operation; working-precision rounding flags remain internal. */
typedef struct lmmc_numeric_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_decimal_t *value;
} lmmc_numeric_result_t;

typedef struct lmmc_numeric_complex_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_decimal_t *real;
    lmmc_decimal_t *imaginary;
} lmmc_numeric_complex_result_t;

typedef enum lmmc_numeric_function {
    LMMC_NUMERIC_SIN,
    LMMC_NUMERIC_COS,
    LMMC_NUMERIC_EXP,
    LMMC_NUMERIC_LN,
    LMMC_NUMERIC_LOG10,
    LMMC_NUMERIC_SQRT,
    LMMC_NUMERIC_ABS,
    LMMC_NUMERIC_ASIN,
    LMMC_NUMERIC_ACOS,
    LMMC_NUMERIC_ATAN,
    LMMC_NUMERIC_TAN,
    LMMC_NUMERIC_COT,
    LMMC_NUMERIC_SEC,
    LMMC_NUMERIC_CSC,
    LMMC_NUMERIC_SINH,
    LMMC_NUMERIC_COSH,
    LMMC_NUMERIC_TANH,
    LMMC_NUMERIC_ASINH,
    LMMC_NUMERIC_ACOSH,
    LMMC_NUMERIC_ATANH,
    LMMC_NUMERIC_EXPM1,
    LMMC_NUMERIC_LOG1P,
    LMMC_NUMERIC_ERF,
    LMMC_NUMERIC_ERFC,
    LMMC_NUMERIC_GAMMA,
    LMMC_NUMERIC_LOG_GAMMA,
    LMMC_NUMERIC_DIGAMMA,
    LMMC_NUMERIC_LAMBERT_W,
    LMMC_NUMERIC_LAMBERT_W_MINUS_ONE,
    LMMC_NUMERIC_SI,
    LMMC_NUMERIC_ZETA,
    LMMC_NUMERIC_ELLIPTIC_E,
    LMMC_NUMERIC_ELLIPTIC_K,
    LMMC_NUMERIC_EI,
    LMMC_NUMERIC_E1,
    LMMC_NUMERIC_CI,
    LMMC_NUMERIC_LI
} lmmc_numeric_function_t;

/* ASIN/ACOS require [-1,1]. ATAN accepts the extended real axis, with signed
 * infinity mapping to signed pi/2. Odd functions and EXPM1/LOG1P preserve
 * signed real zero. ACOSH requires [1,infinity), ATANH requires (-1,1),
 * LOG1P requires (-1,infinity). COT/CSC at zero are DOMAIN.
 * GAMMA and DIGAMMA exclude zero and negative integers. LOG_GAMMA requires
 * positive real inputs.
 * LAMBERT_W requires [-1/e,infinity); LAMBERT_W_MINUS_ONE requires [-1/e,0).
 * Branch tests use the exact borrowed ratio. ERF and LAMBERT_W preserve
 * signed zero. ERFC is evaluated directly in its small positive tail.
 * SI integrates sin(t)/t from zero. ZETA excludes the pole at one.
 * EI requires x != 0 and takes the real principal value for negative x.
 * E1 and CI require x > 0. LI is the unshifted principal value EI(ln x)
 * for x > 0, x != 1.
 * The complete elliptic integrals take the parameter m, not the modulus:
 * ELLIPTIC_E requires m <= 1 and ELLIPTIC_K requires m < 1. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_real_q(
    lmmc_numeric_function_t function, lmmc_numeric_real_view_t input,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_pi_q(
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_log10_phase_q(
    const lmmc_numeric_context_t *context);

/* Beta of two positive exact ratios, rounded once under the caller policy.
 * Symmetric inputs share the same result and final status. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_beta_q(
    lmmc_numeric_real_view_t left, lmmc_numeric_real_view_t right,
    const lmmc_numeric_context_t *context);
/* Principal complex extension for a real input, approached with imaginary +0.
 * ASIN outside [-1,1] has positive imaginary part; ACOS has negative imaginary
 * part (including -0 in its real domain). The two components and final flags
 * are returned together, including negative-real roots/logarithms. */
LMMC_NUMERIC_API lmmc_numeric_complex_result_t lmmc_numeric_real_principal_q(
    lmmc_numeric_function_t function, lmmc_numeric_real_view_t input,
    const lmmc_numeric_context_t *context);

/* Principal functions of finite exact ratios. Signed zeros select the side of
 * each cut. ABS returns magnitude and +0; LN/LOG10 at zero, ATAN at +/-i,
 * ATANH at +/-1, LOG1P at -1 and COT/CSC at zero are DOMAIN.
 * At negative x, EI and CI add +/-i*pi on the upper/lower bank, E1 adds
 * -/+i*pi. LI is EI(Log z), with cuts on (-infinity,0) and (0,1).
 * EI, E1, CI and LI exclude zero; LI also excludes one. GAMMA and DIGAMMA exclude
 * nonpositive integers, ZETA excludes one. W0 has its cut below -1/e;
 * W-1 excludes zero and takes its real values on [-1/e,0) on the upper
 * bank only. ELLIPTIC_K and ELLIPTIC_E use sqrt(1-m), cut at m > 1;
 * at m = 1 only E is finite. LOG_GAMMA remains real-only.
 * Both owned components and their final flags transfer together. */
LMMC_NUMERIC_API lmmc_numeric_complex_result_t lmmc_numeric_complex_q(
    lmmc_numeric_function_t function, lmmc_numeric_real_view_t real,
    lmmc_numeric_real_view_t imaginary, const lmmc_numeric_context_t *context);

/* Principal argument in [-pi,pi], with signed imaginary zero selecting the
 * negative-real cut side. The origin is DOMAIN. Only the angle is rounded. */
LMMC_NUMERIC_API lmmc_numeric_result_t lmmc_numeric_arg_q(
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_numeric_context_t *context);

/* Principal power of exact borrowed real ratios. Negative bases use Arg=+pi;
 * zero to a zero or negative exponent is DOMAIN. Both components are certified
 * under the caller's rounding/range policy and transferred atomically. */
LMMC_NUMERIC_API lmmc_numeric_complex_result_t lmmc_numeric_real_power_q(
    lmmc_numeric_real_view_t base, lmmc_numeric_real_view_t exponent,
    const lmmc_numeric_context_t *context);

typedef enum lmmc_numeric_binary {
    LMMC_NUMERIC_ADD,
    LMMC_NUMERIC_SUBTRACT,
    LMMC_NUMERIC_MULTIPLY,
    LMMC_NUMERIC_DIVIDE
} lmmc_numeric_binary_t;

/* Each component rounds once from the exact component expression, using the
 * shared Decimal policy. Returned components are committed together. */
LMMC_NUMERIC_API lmmc_numeric_complex_result_t lmmc_numeric_complex_arithmetic_q(
    lmmc_numeric_binary_t operation,
    lmmc_numeric_real_view_t ar, lmmc_numeric_real_view_t ai,
    lmmc_numeric_real_view_t br, lmmc_numeric_real_view_t bi,
    const lmmc_numeric_context_t *context);
LMMC_NUMERIC_API lmmc_numeric_complex_result_t lmmc_numeric_complex_negate_q(
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_numeric_context_t *context);

#ifdef __cplusplus
}
#endif
#endif
