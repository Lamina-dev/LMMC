#include "lmmc/decimal_context.h"

#include <stddef.h>

static int precision_valid(int64_t precision) {
    return precision >= 1 && precision <= LMMC_DECIMAL_MAX_PRECISION;
}

static int emax_valid(int64_t emax) {
    return emax >= 0 && emax <= LMMC_DECIMAL_MAX_EMAX;
}

static int emin_valid(int64_t emin) {
    return emin >= LMMC_DECIMAL_MIN_EMIN && emin <= 0;
}

static int round_valid(int round) {
    return round >= LMMC_DECIMAL_ROUND_UP && round <= LMMC_DECIMAL_ROUND_TRUNC;
}

static int flags_valid(uint32_t flags) {
    return (flags & ~LMMC_DECIMAL_ALL_CONDITIONS) == 0;
}

void lmmc_decimal_context_default(lmmc_decimal_context_t *ctx) {
    *ctx = (lmmc_decimal_context_t){
        .precision = LMMC_DECIMAL_DEFAULT_PRECISION,
        .emax = LMMC_DECIMAL_MAX_EMAX,
        .emin = LMMC_DECIMAL_MIN_EMIN,
        .round = LMMC_DECIMAL_ROUND_HALF_EVEN
    };
}

int lmmc_decimal_context_init(lmmc_decimal_context_t *ctx, int64_t precision) {
    if (ctx == NULL || !precision_valid(precision)) {
        return 0;
    }
    lmmc_decimal_context_default(ctx);
    ctx->precision = precision;
    return 1;
}

void lmmc_decimal_context_basic(lmmc_decimal_context_t *ctx) {
    lmmc_decimal_context_default(ctx);
    ctx->precision = 9;
    ctx->round = LMMC_DECIMAL_ROUND_HALF_UP;
}

void lmmc_decimal_context_max(lmmc_decimal_context_t *ctx) {
    lmmc_decimal_context_default(ctx);
    ctx->precision = LMMC_DECIMAL_MAX_PRECISION;
}

int lmmc_decimal_context_ieee(lmmc_decimal_context_t *ctx, int bits) {
    if (ctx == NULL || bits < 32 || bits > LMMC_DECIMAL_IEEE_CONTEXT_MAX_BITS || bits % 32 != 0) {
        return 0;
    }
    lmmc_decimal_context_default(ctx);
    ctx->precision = 9 * (bits / 32) - 2;
    ctx->emax = INT64_C(3) << (bits / 16 + 3);
    ctx->emin = 1 - ctx->emax;
    ctx->clamp = LMMC_DECIMAL_CLAMP_IEEE_754;
    return 1;
}

int lmmc_decimal_context_valid(const lmmc_decimal_context_t *ctx) {
    if (ctx == NULL || !precision_valid(ctx->precision) ||
        !emax_valid(ctx->emax) || !emin_valid(ctx->emin)) {
        return 0;
    }
    return round_valid(ctx->round) && (ctx->clamp == 0 || ctx->clamp == 1);
}

int lmmc_decimal_context_set_precision(lmmc_decimal_context_t *ctx, int64_t precision) {
    if (ctx == NULL || !precision_valid(precision)) {
        return 0;
    }
    ctx->precision = precision;
    return 1;
}

int lmmc_decimal_context_set_emax(lmmc_decimal_context_t *ctx, int64_t emax) {
    if (ctx == NULL || !emax_valid(emax)) {
        return 0;
    }
    ctx->emax = emax;
    return 1;
}

int lmmc_decimal_context_set_emin(lmmc_decimal_context_t *ctx, int64_t emin) {
    if (ctx == NULL || !emin_valid(emin)) {
        return 0;
    }
    ctx->emin = emin;
    return 1;
}

int lmmc_decimal_context_set_round(lmmc_decimal_context_t *ctx, int round) {
    if (ctx == NULL || !round_valid(round)) {
        return 0;
    }
    ctx->round = round;
    return 1;
}


int lmmc_decimal_context_set_clamp(lmmc_decimal_context_t *ctx, int clamp) {
    if (ctx == NULL || (clamp != 0 && clamp != 1)) {
        return 0;
    }
    ctx->clamp = clamp;
    return 1;
}


int64_t lmmc_decimal_context_get_precision(const lmmc_decimal_context_t *ctx) {
    return ctx->precision;
}

int64_t lmmc_decimal_context_get_emax(const lmmc_decimal_context_t *ctx) {
    return ctx->emax;
}

int64_t lmmc_decimal_context_get_emin(const lmmc_decimal_context_t *ctx) {
    return ctx->emin;
}

int lmmc_decimal_context_get_round(const lmmc_decimal_context_t *ctx) {
    return ctx->round;
}


int lmmc_decimal_context_get_clamp(const lmmc_decimal_context_t *ctx) {
    return ctx->clamp;
}


int lmmc_decimal_context_etiny(const lmmc_decimal_context_t *ctx, int64_t *exponent) {
    if (exponent == NULL || !lmmc_decimal_context_valid(ctx)) {
        return 0;
    }
    /* The validated endpoints keep this subtraction within int64_t. */
    *exponent = ctx->emin - (ctx->precision - 1);
    return 1;
}

int lmmc_decimal_context_etop(const lmmc_decimal_context_t *ctx, int64_t *exponent) {
    if (exponent == NULL || !lmmc_decimal_context_valid(ctx)) {
        return 0;
    }
    *exponent = ctx->emax - (ctx->precision - 1);
    return 1;
}


int lmmc_decimal_status_add(uint32_t *status, uint32_t flags) {
    if (status == NULL || !flags_valid(flags) || !flags_valid(*status)) {
        return 0;
    }
    *status |= flags;
    return 1;
}
