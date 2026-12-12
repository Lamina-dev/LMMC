#include "lmmc/decimal_context.h"

#include <stdio.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (0)

static int context_equal(const lmmc_decimal_context_t *a, const lmmc_decimal_context_t *b) {
    return a->precision == b->precision && a->emax == b->emax && a->emin == b->emin &&
           a->round == b->round && a->clamp == b->clamp;
}

#define REJECT(expr) do { \
    const lmmc_decimal_context_t saved = ctx; \
    CHECK(!(expr)); \
    CHECK(context_equal(&ctx, &saved)); \
} while (0)

static int test_constructors(void) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_default(&ctx);
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_get_precision(&ctx) == 38);
    CHECK(lmmc_decimal_context_get_emax(&ctx) == LMMC_DECIMAL_MAX_EMAX);
    CHECK(lmmc_decimal_context_get_emin(&ctx) == LMMC_DECIMAL_MIN_EMIN);
    CHECK(lmmc_decimal_context_get_round(&ctx) == LMMC_DECIMAL_ROUND_HALF_EVEN);
    CHECK(lmmc_decimal_context_get_clamp(&ctx) == 0);

    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(lmmc_decimal_context_get_precision(&ctx) == 15);
    CHECK(lmmc_decimal_context_get_round(&ctx) == LMMC_DECIMAL_ROUND_HALF_EVEN);
    REJECT(lmmc_decimal_context_init(&ctx, 0));
    REJECT(lmmc_decimal_context_init(&ctx, -1));
    REJECT(lmmc_decimal_context_init(&ctx, INT64_MIN));
    REJECT(lmmc_decimal_context_init(&ctx, INT64_MAX));
    REJECT(lmmc_decimal_context_init(&ctx, LMMC_DECIMAL_MAX_PRECISION + 1));
    CHECK(lmmc_decimal_context_init(&ctx, 1));
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_init(&ctx, LMMC_DECIMAL_MAX_PRECISION));
    CHECK(lmmc_decimal_context_valid(&ctx));

    lmmc_decimal_context_basic(&ctx);
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(ctx.precision == 9 && ctx.round == LMMC_DECIMAL_ROUND_HALF_UP);
    CHECK(ctx.emax == LMMC_DECIMAL_MAX_EMAX && ctx.emin == LMMC_DECIMAL_MIN_EMIN);
    CHECK(ctx.clamp == 0);

    lmmc_decimal_context_max(&ctx);
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(ctx.precision == LMMC_DECIMAL_MAX_PRECISION);
    CHECK(ctx.round == LMMC_DECIMAL_ROUND_HALF_EVEN);
    int64_t exponent = 0;
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent));
    CHECK(exponent == -INT64_C(1999999999999999997));
    CHECK(exponent == LMMC_DECIMAL_MIN_ETINY);
    CHECK(lmmc_decimal_context_etop(&ctx, &exponent));
    CHECK(exponent == 1);
    return 0;
}

static int test_ieee(void) {
    static const struct {
        int bits;
        int64_t precision;
        int64_t emax;
        int64_t etiny;
        int64_t etop;
    } formats[] = {
        {LMMC_DECIMAL_IEEE32, 7, 96, -101, 90},
        {LMMC_DECIMAL_IEEE64, 16, 384, -398, 369},
        {LMMC_DECIMAL_IEEE128, 34, 6144, -6176, 6111}
    };
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_default(&ctx);
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i) {
        int64_t exponent;
        CHECK(lmmc_decimal_context_ieee(&ctx, formats[i].bits));
        CHECK(ctx.precision == formats[i].precision && ctx.emax == formats[i].emax);
        CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == formats[i].etiny);
        CHECK(lmmc_decimal_context_etop(&ctx, &exponent) && exponent == formats[i].etop);
    }
    int64_t emax = 96;
    for (int bits = 32; bits <= LMMC_DECIMAL_IEEE_CONTEXT_MAX_BITS; bits += 32) {
        CHECK(lmmc_decimal_context_ieee(&ctx, bits));
        CHECK(lmmc_decimal_context_valid(&ctx));
        CHECK(ctx.precision == 9 * (bits / 32) - 2);
        CHECK(ctx.emax == emax && ctx.emin == 1 - emax);
        CHECK(ctx.round == LMMC_DECIMAL_ROUND_HALF_EVEN && ctx.clamp == 1);
        emax *= 4;
    }
    CHECK(ctx.precision == 142 && ctx.emax == INT64_C(103079215104));
    REJECT(lmmc_decimal_context_ieee(&ctx, 0));
    REJECT(lmmc_decimal_context_ieee(&ctx, -32));
    REJECT(lmmc_decimal_context_ieee(&ctx, 31));
    REJECT(lmmc_decimal_context_ieee(&ctx, 33));
    REJECT(lmmc_decimal_context_ieee(&ctx, 513));
    REJECT(lmmc_decimal_context_ieee(&ctx, 544));
    return 0;
}

static int test_setters(void) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_default(&ctx);
    CHECK(lmmc_decimal_context_set_precision(&ctx, 1));
    CHECK(lmmc_decimal_context_get_precision(&ctx) == 1);
    CHECK(lmmc_decimal_context_set_precision(&ctx, LMMC_DECIMAL_MAX_PRECISION));
    CHECK(lmmc_decimal_context_get_precision(&ctx) == LMMC_DECIMAL_MAX_PRECISION);
    REJECT(lmmc_decimal_context_set_precision(&ctx, 0));
    REJECT(lmmc_decimal_context_set_precision(&ctx, -1));
    REJECT(lmmc_decimal_context_set_precision(&ctx, INT64_MIN));
    REJECT(lmmc_decimal_context_set_precision(&ctx, INT64_MAX));
    REJECT(lmmc_decimal_context_set_precision(&ctx, LMMC_DECIMAL_MAX_PRECISION + 1));

    CHECK(lmmc_decimal_context_set_emax(&ctx, 0));
    CHECK(lmmc_decimal_context_get_emax(&ctx) == 0);
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_set_emax(&ctx, LMMC_DECIMAL_MAX_EMAX));
    CHECK(lmmc_decimal_context_get_emax(&ctx) == LMMC_DECIMAL_MAX_EMAX);
    REJECT(lmmc_decimal_context_set_emax(&ctx, -1));
    REJECT(lmmc_decimal_context_set_emax(&ctx, INT64_MIN));
    REJECT(lmmc_decimal_context_set_emax(&ctx, INT64_MAX));
    REJECT(lmmc_decimal_context_set_emax(&ctx, LMMC_DECIMAL_MAX_EMAX + 1));

    CHECK(lmmc_decimal_context_set_emin(&ctx, 0));
    CHECK(lmmc_decimal_context_get_emin(&ctx) == 0);
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_set_emin(&ctx, LMMC_DECIMAL_MIN_EMIN));
    CHECK(lmmc_decimal_context_get_emin(&ctx) == LMMC_DECIMAL_MIN_EMIN);
    REJECT(lmmc_decimal_context_set_emin(&ctx, 1));
    REJECT(lmmc_decimal_context_set_emin(&ctx, INT64_MIN));
    REJECT(lmmc_decimal_context_set_emin(&ctx, INT64_MAX));
    REJECT(lmmc_decimal_context_set_emin(&ctx, LMMC_DECIMAL_MIN_EMIN - 1));

    const int modes[] = {
        LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN, LMMC_DECIMAL_ROUND_CEILING,
        LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP, LMMC_DECIMAL_ROUND_HALF_DOWN,
        LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP, LMMC_DECIMAL_ROUND_TRUNC
    };
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        CHECK(lmmc_decimal_context_set_round(&ctx, modes[i]));
        CHECK(lmmc_decimal_context_get_round(&ctx) == modes[i]);
        CHECK(lmmc_decimal_context_valid(&ctx));
    }
    REJECT(lmmc_decimal_context_set_round(&ctx, -1));
    REJECT(lmmc_decimal_context_set_round(&ctx, 9));
    for (int value = 0; value <= 1; ++value) {
        CHECK(lmmc_decimal_context_set_clamp(&ctx, value));
        CHECK(lmmc_decimal_context_get_clamp(&ctx) == value);
    }
    REJECT(lmmc_decimal_context_set_clamp(&ctx, -1));
    REJECT(lmmc_decimal_context_set_clamp(&ctx, 2));
    return 0;
}

static int test_validation(void) {
    lmmc_decimal_context_t ctx;
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 14));
    CHECK(lmmc_decimal_context_set_emin(&ctx, -14));
    CHECK(lmmc_decimal_context_valid(&ctx));
    int64_t exponent = 123;
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == -28);
    CHECK(lmmc_decimal_context_etop(&ctx, &exponent) && exponent == 0);
    CHECK(lmmc_decimal_context_set_precision(&ctx, 14));
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_set_emin(&ctx, -13));
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == -26);
    CHECK(lmmc_decimal_context_etop(&ctx, &exponent) && exponent == 1);
    CHECK(lmmc_decimal_context_set_emin(&ctx, -12));
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == -25);
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 0));
    CHECK(lmmc_decimal_context_set_emin(&ctx, 0));
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == -14);
    CHECK(lmmc_decimal_context_etop(&ctx, &exponent) && exponent == -14);

    CHECK(lmmc_decimal_context_init(&ctx, 1));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 1));
    CHECK(lmmc_decimal_context_set_emin(&ctx, 0));
    CHECK(lmmc_decimal_context_valid(&ctx));
    CHECK(lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == 0);
    CHECK(lmmc_decimal_context_etop(&ctx, &exponent) && exponent == 1);

    const lmmc_decimal_context_t valid = ctx;
    ctx.precision = INT64_MIN;
    exponent = 123;
    CHECK(!lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == 123);
    ctx = valid;
    ctx.emax = INT64_MAX;
    CHECK(!lmmc_decimal_context_etop(&ctx, &exponent) && exponent == 123);
    ctx = valid;
    ctx.emin = INT64_MIN;
    CHECK(!lmmc_decimal_context_etiny(&ctx, &exponent) && exponent == 123);
    ctx = valid;
    ctx.round = 9;
    CHECK(!lmmc_decimal_context_valid(&ctx));
    ctx = valid;
    ctx.clamp = 2;
    CHECK(!lmmc_decimal_context_valid(&ctx));
    return 0;
}

static int test_status(void) {
    uint32_t status = LMMC_DECIMAL_CLAMPED;
    CHECK(lmmc_decimal_status_add(&status, LMMC_DECIMAL_ALL_CONDITIONS));
    CHECK(status == LMMC_DECIMAL_ALL_CONDITIONS);
    CHECK(!lmmc_decimal_status_add(&status, UINT32_MAX));
    CHECK(status == LMMC_DECIMAL_ALL_CONDITIONS);
    status = UINT32_MAX;
    CHECK(!lmmc_decimal_status_add(&status, 0));
    CHECK(status == UINT32_MAX);
    status = 0;
    for (unsigned bit = 0; bit < 15; ++bit) {
        const uint32_t flag = UINT32_C(1) << bit;
        CHECK(lmmc_decimal_status_add(&status, flag));
        CHECK(status == (flag | (flag - 1)));
    }
    CHECK(status == LMMC_DECIMAL_ALL_CONDITIONS);
    CHECK(LMMC_DECIMAL_IEEE_INVALID_OPERATION == UINT32_C(0x03ba));
    CHECK(LMMC_DECIMAL_ERRORS == UINT32_C(0x03be));
    CHECK(LMMC_DECIMAL_INSUFFICIENT_STORAGE == LMMC_DECIMAL_MALLOC_ERROR);
    return 0;
}

static int test_null_arguments(void) {
    lmmc_decimal_context_t ctx;
    lmmc_decimal_context_default(&ctx);
    int64_t exponent = 123;
    CHECK(!lmmc_decimal_context_init(NULL, 15));
    CHECK(!lmmc_decimal_context_ieee(NULL, 32));
    CHECK(!lmmc_decimal_context_valid(NULL));
    CHECK(!lmmc_decimal_context_set_precision(NULL, 15));
    CHECK(!lmmc_decimal_context_set_emax(NULL, 99));
    CHECK(!lmmc_decimal_context_set_emin(NULL, -99));
    CHECK(!lmmc_decimal_context_set_round(NULL, LMMC_DECIMAL_ROUND_HALF_EVEN));
    CHECK(!lmmc_decimal_context_set_clamp(NULL, 0));
    CHECK(!lmmc_decimal_status_add(NULL, 0));
    CHECK(!lmmc_decimal_context_etiny(NULL, &exponent) && exponent == 123);
    CHECK(!lmmc_decimal_context_etop(NULL, &exponent) && exponent == 123);
    CHECK(!lmmc_decimal_context_etiny(&ctx, NULL));
    CHECK(!lmmc_decimal_context_etop(&ctx, NULL));
    return 0;
}

int main(void) {
    if (test_constructors() || test_ieee() || test_setters() || test_validation() ||
        test_status() || test_null_arguments()) {
        return 1;
    }
    return 0;
}
