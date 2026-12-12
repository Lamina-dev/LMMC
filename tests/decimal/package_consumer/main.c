#include <lmmc/decimal.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static int cancellation(void) {
    static const char left[] = "1.0000000000000002220446049250313080847263336181640625";
    static const char right[] = "0.9999999999999997779553950749686919152736663818359375";
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    int ok = 0;
    char *text = NULL;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *c = lmmc_decimal_new(NULL, &status);
    if (!a || !b || !c || !lmmc_decimal_context_init(&ctx, 15) ||
        !lmmc_decimal_set_text_exact_q(a, left, sizeof(left) - 1, &status) ||
        !lmmc_decimal_set_text_exact_q(b, right, sizeof(right) - 1, &status) ||
        !lmmc_decimal_set_text_exact_q(c, "-1", 2, &status) || status ||
        !lmmc_decimal_fma_q(a, a, b, c, &ctx, &status) ||
        status != (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED)) goto done;
    text = lmmc_decimal_to_scientific(a, 1, NULL, &status);
    if (!text || strcmp(text, "-4.93038065763132E-32")) goto done;
    printf("single-round FMA p15=%s flags=0x%04" PRIx32 "\n", text, status);
    ok = 1;
done:
    lmmc_decimal_buffer_free(text, NULL);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(c);
    return ok;
}

static void record_trap(lmmc_decimal_context_t *ctx, void *data) {
    *(uint32_t *)data = ctx->newtrap;
}

int main(void) {
    lmmc_decimal_context_t ctx;
    int64_t tiny;
    uint32_t trapped = 0;
    if (!lmmc_decimal_context_init(&ctx, 100) ||
        !lmmc_decimal_context_set_emax(&ctx, 0) ||
        !lmmc_decimal_context_set_emin(&ctx, 0) ||
        !lmmc_decimal_context_etiny(&ctx, &tiny) || tiny != -99 ||
        !lmmc_decimal_context_set_trap_handler(&ctx, record_trap, &trapped) ||
        !lmmc_decimal_context_set_traps(&ctx, LMMC_DECIMAL_INEXACT) ||
        !lmmc_decimal_context_add_status(&ctx, LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED) ||
        trapped != LMMC_DECIMAL_INEXACT ||
        ctx.status != (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED)) return 1;
    printf("precision=%" PRId64 " etiny=%" PRId64 " trapped=%" PRIu32 "\n",
           ctx.precision, tiny, trapped);
    return cancellation() ? 0 : 1;
}
