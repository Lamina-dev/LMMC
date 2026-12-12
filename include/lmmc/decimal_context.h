#ifndef LMMC_DECIMAL_CONTEXT_H
#define LMMC_DECIMAL_CONTEXT_H

#include <stdint.h>

#ifndef LMMC_DECIMAL_API
#if defined(LMMC_DECIMAL_STATIC_DEFINE)
#define LMMC_DECIMAL_API
#elif defined(_WIN32)
#if defined(LMMC_DECIMAL_BUILD)
#define LMMC_DECIMAL_API __declspec(dllexport)
#else
#define LMMC_DECIMAL_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define LMMC_DECIMAL_API __attribute__((visibility("default")))
#else
#define LMMC_DECIMAL_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LMMC_DECIMAL_MAX_PRECISION INT64_C(999999999999999999)
#define LMMC_DECIMAL_MAX_EMAX INT64_C(999999999999999999)
#define LMMC_DECIMAL_MIN_EMIN (-INT64_C(999999999999999999))
#define LMMC_DECIMAL_MIN_ETINY (LMMC_DECIMAL_MIN_EMIN - LMMC_DECIMAL_MAX_PRECISION + 1)
#define LMMC_DECIMAL_DEFAULT_PRECISION INT64_C(38)
#define LMMC_DECIMAL_IEEE_CONTEXT_MAX_BITS 512
#define LMMC_DECIMAL_IEEE32 32
#define LMMC_DECIMAL_IEEE64 64
#define LMMC_DECIMAL_IEEE128 128

typedef enum lmmc_decimal_round {
    LMMC_DECIMAL_ROUND_UP,        /* Away from zero. */
    LMMC_DECIMAL_ROUND_DOWN,      /* Toward zero. */
    LMMC_DECIMAL_ROUND_CEILING,   /* Toward positive infinity. */
    LMMC_DECIMAL_ROUND_FLOOR,     /* Toward negative infinity. */
    LMMC_DECIMAL_ROUND_HALF_UP,   /* Nearest, ties away from zero. */
    LMMC_DECIMAL_ROUND_HALF_DOWN, /* Nearest, ties toward zero. */
    LMMC_DECIMAL_ROUND_HALF_EVEN, /* Nearest, ties to even. */
    LMMC_DECIMAL_ROUND_05UP,      /* Away if the retained last digit is 0 or 5. */
    LMMC_DECIMAL_ROUND_TRUNC      /* Toward zero, but overflow gives infinity. */
} lmmc_decimal_round_t;

typedef enum lmmc_decimal_clamp {
    LMMC_DECIMAL_CLAMP_DEFAULT,
    LMMC_DECIMAL_CLAMP_IEEE_754
} lmmc_decimal_clamp_t;

#define LMMC_DECIMAL_CLAMPED             UINT32_C(0x0001)
#define LMMC_DECIMAL_CONVERSION_SYNTAX   UINT32_C(0x0002)
#define LMMC_DECIMAL_DIVISION_BY_ZERO    UINT32_C(0x0004)
#define LMMC_DECIMAL_DIVISION_IMPOSSIBLE UINT32_C(0x0008)
#define LMMC_DECIMAL_DIVISION_UNDEFINED  UINT32_C(0x0010)
#define LMMC_DECIMAL_FPU_ERROR           UINT32_C(0x0020)
#define LMMC_DECIMAL_INEXACT             UINT32_C(0x0040)
#define LMMC_DECIMAL_INVALID_CONTEXT     UINT32_C(0x0080)
#define LMMC_DECIMAL_INVALID_OPERATION   UINT32_C(0x0100)
#define LMMC_DECIMAL_MALLOC_ERROR        UINT32_C(0x0200)
#define LMMC_DECIMAL_NOT_IMPLEMENTED     UINT32_C(0x0400)
#define LMMC_DECIMAL_OVERFLOW            UINT32_C(0x0800)
#define LMMC_DECIMAL_ROUNDED             UINT32_C(0x1000)
#define LMMC_DECIMAL_SUBNORMAL           UINT32_C(0x2000)
#define LMMC_DECIMAL_UNDERFLOW           UINT32_C(0x4000)
#define LMMC_DECIMAL_ALL_CONDITIONS      UINT32_C(0x7fff)
#define LMMC_DECIMAL_INSUFFICIENT_STORAGE LMMC_DECIMAL_MALLOC_ERROR

/* FPU_ERROR belongs to this mask, as in the 4.0.1 public header. */
#define LMMC_DECIMAL_IEEE_INVALID_OPERATION \
    (LMMC_DECIMAL_CONVERSION_SYNTAX | LMMC_DECIMAL_DIVISION_IMPOSSIBLE | \
     LMMC_DECIMAL_DIVISION_UNDEFINED | LMMC_DECIMAL_FPU_ERROR | \
     LMMC_DECIMAL_INVALID_CONTEXT | LMMC_DECIMAL_INVALID_OPERATION | \
     LMMC_DECIMAL_MALLOC_ERROR)
#define LMMC_DECIMAL_ERRORS \
    (LMMC_DECIMAL_IEEE_INVALID_OPERATION | LMMC_DECIMAL_DIVISION_BY_ZERO)

typedef struct lmmc_decimal_context lmmc_decimal_context_t;

/* Caller-owned, allocation-free, and copyable by value. Arithmetic callers may
 * share a const context with separate status accumulators. */
struct lmmc_decimal_context {
    int64_t precision;
    int64_t emax;       /* Maximum adjusted exponent. */
    int64_t emin;       /* Minimum normal adjusted exponent. */
    int round;
    int clamp;
};

/* Checked functions return 1 on success, 0 on invalid arguments, preserving
 * outputs on failure. Setters and constructors never allocate.
 * Required pointers to void functions and getters must be non-null.
 *
 * Default: precision 38, full exponent range, HALF_EVEN, clamp 0.
 * Basic: precision 9, HALF_UP, otherwise default.
 * Max: maximum precision, otherwise default. */
LMMC_DECIMAL_API int lmmc_decimal_context_init(lmmc_decimal_context_t *ctx, int64_t precision);
LMMC_DECIMAL_API void lmmc_decimal_context_default(lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API void lmmc_decimal_context_basic(lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API void lmmc_decimal_context_max(lmmc_decimal_context_t *ctx);

/* bits is a positive multiple of 32, up to and including 512 (the 4.0.1
 * implementation's boundary). precision = 9*(bits/32)-2;
 * emax = 3*2^(bits/16+3); emin = 1-emax. HALF_EVEN, clamp 1.
 * The common formats have (precision, emax) (7,96), (16,384), (34,6144).
 * This function uses the same success convention as the setters.
 */
LMMC_DECIMAL_API int lmmc_decimal_context_ieee(lmmc_decimal_context_t *ctx, int bits);

/* Precision and exponent bounds are independently configurable. valid checks
 * their representational ranges, rounding and clamp. Small or asymmetric
 * exponent ranges expose overflow and gradual underflow at a chosen precision.
 */
LMMC_DECIMAL_API int lmmc_decimal_context_valid(const lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API int lmmc_decimal_context_set_precision(lmmc_decimal_context_t *ctx, int64_t precision);
LMMC_DECIMAL_API int lmmc_decimal_context_set_emax(lmmc_decimal_context_t *ctx, int64_t emax);
LMMC_DECIMAL_API int lmmc_decimal_context_set_emin(lmmc_decimal_context_t *ctx, int64_t emin);
LMMC_DECIMAL_API int lmmc_decimal_context_set_round(lmmc_decimal_context_t *ctx, int round);
LMMC_DECIMAL_API int lmmc_decimal_context_set_clamp(lmmc_decimal_context_t *ctx, int clamp);
LMMC_DECIMAL_API int64_t lmmc_decimal_context_get_precision(const lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API int64_t lmmc_decimal_context_get_emax(const lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API int64_t lmmc_decimal_context_get_emin(const lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API int lmmc_decimal_context_get_round(const lmmc_decimal_context_t *ctx);
LMMC_DECIMAL_API int lmmc_decimal_context_get_clamp(const lmmc_decimal_context_t *ctx);

/* Require a valid arithmetic context; failure leaves *exponent unchanged. */
LMMC_DECIMAL_API int lmmc_decimal_context_etiny(const lmmc_decimal_context_t *ctx, int64_t *exponent);
LMMC_DECIMAL_API int lmmc_decimal_context_etop(const lmmc_decimal_context_t *ctx, int64_t *exponent);

/* OR into the caller's separate accumulator without touching any context.
 * Both the old accumulator and flags must be valid masks. */
LMMC_DECIMAL_API int lmmc_decimal_status_add(uint32_t *status, uint32_t flags);

#ifdef __cplusplus
}
#endif

#endif
