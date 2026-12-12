#ifndef LMMC_DECIMAL_ARITHMETIC_H
#define LMMC_DECIMAL_ARITHMETIC_H

#include <lmmc/decimal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute a*b + c*d, or a*b - c*d when subtract_second is nonzero, with
 * exact intermediate products and one final context rounding. Exponent gaps
 * do not require storage proportional to the gap. The preferred exponent is
 * min(a.exponent+b.exponent, c.exponent+d.exponent), subject to finalization.
 * Exact cancellation has negative sign only with ROUND_FLOOR; zero products
 * with the same effective sign retain it.
 *
 * Special-value precedence: invalid context; first sNaN in a,b,c,d; either
 * zero*Infinity; first qNaN in a,b,c,d; infinite products; finite arithmetic.
 * sNaN is quieted and adds INVALID_OPERATION. Zero*Infinity and opposite
 * effective infinite products produce empty positive qNaN/INVALID_OPERATION.
 * Other infinite products produce their effective signed Infinity. NaN sign
 * and payload follow the shared propagation rules, unaffected by subtraction.
 * This symmetric four-operand precedence does not change the FMA contract.
 *
 * All pointers are required. Inputs may alias each other and out. Calls
 * accumulate status without changing ctx; allocation failure returns 0 with
 * MALLOC_ERROR and preserves out. */
LMMC_DECIMAL_API int lmmc_decimal_sum_products_q(lmmc_decimal_t *out,
    const lmmc_decimal_t *a, const lmmc_decimal_t *b,
    const lmmc_decimal_t *c, const lmmc_decimal_t *d, int subtract_second,
    const lmmc_decimal_context_t *ctx, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
