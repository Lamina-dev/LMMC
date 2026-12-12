#ifndef LMMC_DECIMAL_H
#define LMMC_DECIMAL_H

#include <lmmc/decimal_memory.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_decimal lmmc_decimal_t;
typedef enum lmmc_decimal_kind {
    LMMC_DECIMAL_FINITE,
    LMMC_DECIMAL_INFINITY,
    LMMC_DECIMAL_QUIET_NAN,
    LMMC_DECIMAL_SIGNALING_NAN
} lmmc_decimal_kind_t;

/* Values own their storage and preserve sign, coefficient and quantum. New
 * values are +0. All required pointers are non-null. Operands may alias outputs
 * by object identity. Concurrent mutation requires external synchronization.
 *
 * Operations accumulate conditions in *status and leave ctx untouched.
 * They return 1 when a result is published, including a special result reporting
 * a mathematical error. Allocation failure returns 0, adds MALLOC_ERROR and
 * preserves the destination value. Invalid contexts produce qNaN and
 * INVALID_CONTEXT.
 */
LMMC_DECIMAL_API lmmc_decimal_t *lmmc_decimal_new(
    const lmmc_decimal_allocator_t *allocator, uint32_t *status);
LMMC_DECIMAL_API void lmmc_decimal_delete(lmmc_decimal_t *value);
LMMC_DECIMAL_API int lmmc_decimal_copy_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, uint32_t *status);
LMMC_DECIMAL_API lmmc_decimal_kind_t lmmc_decimal_kind(const lmmc_decimal_t *value);
LMMC_DECIMAL_API int lmmc_decimal_sign(const lmmc_decimal_t *value);
LMMC_DECIMAL_API int64_t lmmc_decimal_exponent(const lmmc_decimal_t *value);
LMMC_DECIMAL_API size_t lmmc_decimal_digits(const lmmc_decimal_t *value);
LMMC_DECIMAL_API int lmmc_decimal_is_zero(const lmmc_decimal_t *value);

/* Finalization applies precision, exponent bounds and clamp without unary-plus
 * sign changes or sNaN quieting. NaN payloads retain the least significant
 * precision-clamp digits; trimming a payload raises no arithmetic condition.
 * Permits out==value and preserves out on allocation failure. */
LMMC_DECIMAL_API int lmmc_decimal_finalize_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx, uint32_t *status);

typedef enum lmmc_decimal_nan_result {
    LMMC_DECIMAL_NAN_RESOURCE = -1,
    LMMC_DECIMAL_NAN_ABSENT = 0,
    LMMC_DECIMAL_NAN_PUBLISHED = 1
} lmmc_decimal_nan_result_t;

/* Central NaN selection: a is required; b may be NULL for a single operand.
 * The first sNaN wins, otherwise the first qNaN. The selected sign is retained,
 * sNaN becomes qNaN and adds INVALID_OPERATION, even if allocation then fails.
 * Payload limiting is the same as finalize. No NaN leaves out/status/ctx
 * untouched, even with an invalid context. With a NaN, an invalid context
 * publishes empty qNaN/INVALID_CONTEXT instead. Resource failure preserves out.
 * This tri-state result differs from the ordinary 1/0 publication convention. */
LMMC_DECIMAL_API lmmc_decimal_nan_result_t lmmc_decimal_check_nan_q(
    lmmc_decimal_t *out, const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

/* ASCII decimal spans use the C decimal arithmetic grammar, including signed
 * Infinity, NaN and sNaN payloads. Exact input preserves all finite digits and
 * trailing zeros within the representational exponent range. Context input
 * applies the shared final rounding after parsing. Syntax errors produce qNaN
 * and CONVERSION_SYNTAX. */
LMMC_DECIMAL_API int lmmc_decimal_set_text_exact_q(lmmc_decimal_t *out,
    const char *text, size_t length, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_set_text_q(lmmc_decimal_t *out,
    const char *text, size_t length, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_set_i64_q(lmmc_decimal_t *out,
    int64_t value, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_set_u64_q(lmmc_decimal_t *out,
    uint64_t value, const lmmc_decimal_context_t *ctx, uint32_t *status);

/* Scientific text is round-trippable and preserves quantum and signed zero.
 * Its allocation belongs to the supplied allocator independently of value;
 * release it with lmmc_decimal_buffer_free and that same allocator. */
LMMC_DECIMAL_API char *lmmc_decimal_to_scientific(const lmmc_decimal_t *value,
    int capitals, const lmmc_decimal_allocator_t *allocator, uint32_t *status);

LMMC_DECIMAL_API int lmmc_decimal_plus_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_minus_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_abs_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *value, const lmmc_decimal_context_t *ctx, uint32_t *status);

LMMC_DECIMAL_API int lmmc_decimal_add_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_subtract_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_multiply_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_divide_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_context_t *ctx, uint32_t *status);
LMMC_DECIMAL_API int lmmc_decimal_fma_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b, const lmmc_decimal_t *c,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
