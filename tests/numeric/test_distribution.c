#include <lmmc/numeric_distribution.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

static lmmc_decimal_t *number(const char *text) {
    uint32_t status = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}

static lmmc_numeric_result_t evaluate(lmmc_numeric_distribution_t family,
    lmmc_numeric_distribution_operation_t operation, const char *x,
    const char *first, const char *second, size_t count, size_t trials,
    size_t iterations, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *argument = x ? number(x) : NULL;
    lmmc_decimal_t *a = first ? number(first) : NULL;
    lmmc_decimal_t *b = second ? number(second) : NULL;
    lmmc_numeric_distribution_request_t request = {family, operation,
        {argument, NULL}, {a, NULL}, {b, NULL}, count, trials, iterations};
    lmmc_numeric_result_t result = lmmc_numeric_distribution_q(&request, context);
    lmmc_decimal_delete(argument);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    return result;
}

static int close_to(const lmmc_decimal_t *value, const char *reference,
    const char *tolerance, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *expected = number(reference), *error = number("0");
    lmmc_decimal_t *bound = number(tolerance);
    uint32_t status = 0;
    int order = 2, ok = value != NULL;
    if (ok) ok = lmmc_decimal_subtract_q(error, value, expected, &context->decimal, &status) &&
        lmmc_decimal_abs_q(error, error, &context->decimal, &status) &&
        lmmc_decimal_abs_q(expected, expected, &context->decimal, &status) &&
        lmmc_decimal_multiply_q(bound, bound, expected, &context->decimal, &status) &&
        lmmc_decimal_order_q(&order, error, bound, &status) && order <= 0;
    lmmc_decimal_delete(expected);
    lmmc_decimal_delete(error);
    lmmc_decimal_delete(bound);
    return ok;
}

static int fixture(lmmc_numeric_distribution_t family,
    lmmc_numeric_distribution_operation_t operation, const char *x,
    const char *a, const char *b, size_t count, size_t trials,
    const char *reference, const char *tolerance, const lmmc_numeric_context_t *context) {
    lmmc_numeric_result_t result = evaluate(family, operation, x, a, b, count, trials, 20000, context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(close_to(result.value, reference, tolerance, context));
    lmmc_decimal_delete(result.value);
    return 1;
}

static int elementary(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        "7", "7", "3", 0, 0, "0.5", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1", "1", NULL, 0, 0, "0.75", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE,
        "3", "2", "2", 0, 0, "0.75", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_DENSITY,
        "3", "2", "2", 0, 0, "0.0625", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "0.25", "2", "3", 0, 0, "0.26171875", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY,
        "0.25", "2", "3", 0, 0, "1.6875", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "0.5", NULL, 5, 10, "0.24609375", "1e-95", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        NULL, "0.5", NULL, 2, 4, "0.6875", "1e-95", &context));
    return 1;
}

static int references(int selected_row, int selected_precision) {
    /* Elementary references use exp and Machin's pi at 150 decimal digits.
       Special-function references use mpmath at 130 decimal digits,
       independently of the owned kernel. */
    static const struct reference {
        lmmc_numeric_distribution_t family;
        lmmc_numeric_distribution_operation_t operation;
        const char *x, *a, *b;
        size_t count;
        const char *value;
    } data[] = {
        {LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_DENSITY, "0", "0", "1", 0,
         "0.398942280401432677939946059934381868475858631164934657665925829670657925899301838501252333907306936430302558862635"},
        {LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE, "-10", "0", "1", 0,
         "7.61985302416052606597334325159930836350403327795696057803535546289661562205964817033415138518280467160816309866e-24"},
        {LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY, "0", "32", NULL, 0,
         "0.39583818969061099804974537855320040269238362695258452782164662881594490936941928189896796400882172599424398008"},
        {LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_CUMULATIVE, "2", "10", NULL, 0,
         "0.96330598261462981719106871529421375664981536265851326458414424291353302613391038642799716315036221041911073962"},
        {LMMC_NUMERIC_DIST_CHI_SQUARED, LMMC_NUMERIC_DIST_DENSITY, "2", "2", NULL, 0,
         "0.18393972058572116079776188508073043372290556551588391725391840084873074787244990167857363717295982187331366263"},
        {LMMC_NUMERIC_DIST_CHI_SQUARED, LMMC_NUMERIC_DIST_CUMULATIVE, "2", "2", NULL, 0,
         "0.63212055882855767840447622983853913255418886896823216549216319830253850425510019664285272565408035625337267472"},
        {LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE, "2", "5", "10", 0,
         "0.83580504910026119125651561990493814055115556453094410355040221575709610528250625349049697844815389091754999225"},
        {LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_DENSITY, "30", "16", "2", 0,
         "0.051217933332267094329740268497082609105248529397351631642850626961692276676853097674618086541991694282159049926"},
        {LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE, "2", "2", "1", 0,
         "0.59399415029016192431800151508254678977710536227127235559552338203777987769553693018870563252802885373476813843"},
        {LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY, "0.4", "16", "20", 0,
         "4.25022619120688758863930146684928"},
        {LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_DENSITY, NULL, "3", NULL, 3,
         "0.22404180765538774340704087042527799484264816484790447005432477422727300478589797569324409906485005036880597893"},
        {LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_CUMULATIVE, NULL, "3", NULL, 2,
         "0.42319008112684351532441053302552510136944653360159733232483568465151567570669617630946107601138342847441129353"}
    };
    lmmc_numeric_context_t context;
    size_t i, pass;
    for (pass = 0; pass < 2; ++pass) {
        if (selected_precision && (pass ? 100 : 15) != selected_precision) continue;
        CHECK(lmmc_numeric_context_init(&context, pass ? 100 : 15));
        for (i = 0; i < sizeof(data) / sizeof(data[0]); ++i) {
            const struct reference *r = data + i;
            if (selected_row >= 0 && i != (size_t)selected_row) continue;
            CHECK(fixture(r->family, r->operation, r->x, r->a, r->b, r->count, 0,
                r->value, pass ? "1e-94" : "2e-14", &context));
        }
    }
    if (selected_precision && selected_precision != 100) return 1;
    CHECK(lmmc_numeric_context_init(&context, 100));
    if (selected_row < 0 || selected_row == 12)
        CHECK(fixture(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
            "100000", "100000", "1", 0, 0,
            "0.50042052211036517669331257904382628614718324196874401026490671619468386537212978958831258780250056711737017258",
            "1e-94", &context));
    if (selected_row < 0 || selected_row == 13)
        CHECK(fixture(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_CUMULATIVE,
            NULL, "100000", NULL, 99999, 0,
            "0.49957947788963482330668742095617371385281675803125598973509328380531613462787021041168741219749943288262982742",
            "1e-94", &context));
    return 1;
}

static int extremes(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "0.5", "1.7976931348623157e308", "1.7976931348623157e308", 0, 0, "0.5", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1", "1.7976931348623157e308", "1.7976931348623157e308", 0, 0, "0.5", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        NULL, "0.5", NULL, 9999999, 19999999, "0.5", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_CUMULATIVE,
        NULL, "40", NULL, SIZE_MAX, 0, "1", "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_DENSITY,
        "1e308", "1e308", "1", 0, 0,
        "3.9894228040143267793994605993438186847585863116493465766592582967065792589930183850125233390730693643030255886e-155",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY,
        "0.5", "1e308", "1e308", 0, 0,
        "1.1283791670955125738961589031215451716881012586579977136881714434212849368829868289734873204042147268860566958e154",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY,
        "1e200", "0.1", NULL, 0, 0,
        "4.1738031371732177540791186878760940183876326285497512696306533356710158175855650291760886736918499899220850271e-222",
        "1e-94", &context));
    /* Phi(1)=erfc(-1/sqrt(2))/2, evaluated wholly at 190 mpmath digits.
       The Student correction at x=1 is O(1/df). */
    CHECK(fixture(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1", "1e308", NULL, 0, 0,
        "0.84134474606854294858523254563203792247791296672660439098739445024299144198720482950088491840563932752827268758661692150472717207117462",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_STUDENT_T, LMMC_NUMERIC_DIST_DENSITY,
        "0", "1e-324", NULL, 0, 0, "5e-163", "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_CHI_SQUARED, LMMC_NUMERIC_DIST_DENSITY,
        "1e-324", "1e-324", NULL, 0, 0, "0.5", "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1", "1e-324", "2e-324", 0, 0,
        "0.66666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666666667",
        "1e-94", &context));
#if SIZE_MAX >= UINT64_C(1000000000000000000)
    CHECK(fixture(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "0.5", NULL, (size_t)UINT64_C(500000000000000000), (size_t)UINT64_C(1000000000000000000),
        "7.9788456080286535568042097966804739800667812488776792349633633816110931770125877906256269831433266441413124669e-10",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "1e18", NULL, (size_t)UINT64_C(1000000000000000000), 0,
        "3.9894228040143267790670086990092914531558167575513003209240989566470634714617224206772705809645595138060872003e-10",
        "1e-94", &context));
#endif
    return 1;
}

static int scaled_tails(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1e308", "-1e308", "1e308", 0, 0,
        "0.97724986805182079279971736283346656252822377629832156601633399986952370964722425165173084792421038507748846282",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_DENSITY,
        "1e308", "-1e308", "1e308", 0, 0,
        "5.3990966513188051950564200410713581739814540446858307468117743394651227426093194207497970886834257478068162786e-310",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        "-30", "0", "1", 0, 0,
        "4.9067139271481870595338092565801904719969849413925105900632341142632301103086401692910281895668052346674624403e-198",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1e10", "0", "1", 0, 0, "1", "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "1e-308", "0.5", "1e308", 0, 0,
        "1.1283791670955125738961589031215451716881012586579977136881714434212849368829868289734873204042147268860566958e-308",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_DENSITY,
        "1", "1e308", "2", 0, 0,
        "0.36787944117144232159552377016146086744581113103176783450783680169746149574489980335714727434591964374662732528",
        "1e-94", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_F, LMMC_NUMERIC_DIST_DENSITY,
        "1", "1e308", "1e308", 0, 0,
        "1.9947114020071633896997302996719093423792931558246732883296291483532896294965091925062616695365346821515127943e153",
        "1e-94", &context));
#if SIZE_MAX == UINT64_MAX
    CHECK(fixture(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "18446744073709551615.5", NULL, SIZE_MAX, 0,
        "9.2885987926608109368536120444699277373806116208212324287731816383262945666682843833837483291014367225601085052e-11",
        "1e-94", &context));
    /* Positive probability below the global Decimal range is diagnosed,
       rather than adopting the historical binary64 underflow-to-zero. */
    result = evaluate(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "0.5", NULL, 0, SIZE_MAX, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_UNDERFLOW));
#else
    (void)result;
#endif
    return 1;
}

static int tiny_binomial(int selected_row) {
#if SIZE_MAX >= UINT64_C(1152921504606846976)
    static const char *const expected[] = {
        "0.36787944117144232143598149442912843166194903280137112625788080938093384324962462114312025180402639887980828062452",
        "0.73575888234288464319104754032292173491468573965717249566502293603340972409761315508132220400173848651345888916781",
        "1.1946054916723434151383249294667580588973244435711109550573817899497266835161505037584582751550086236955250694e-22"
    };
    const size_t counts[] = {0, 1, 4};
    lmmc_numeric_context_t context;
    lmmc_decimal_t *one = number("1"), *denominator = number("1152921504606846976");
    lmmc_decimal_t *other = number("18014398509481984");
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 100));
    for (i = 0; i < 3; ++i) {
        if (selected_row >= 0 && i != (size_t)selected_row) continue;
        lmmc_numeric_distribution_request_t request = {LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_CUMULATIVE,
            {NULL, NULL}, {one, i == 2 ? other : denominator}, {NULL, NULL},
            counts[i], (size_t)UINT64_C(1152921504606846976), 20000};
        lmmc_numeric_result_t result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, expected[i], "1e-94", &context));
        lmmc_decimal_delete(result.value);
    }
    lmmc_decimal_delete(one);
    lmmc_decimal_delete(denominator);
    lmmc_decimal_delete(other);
#else
    if (selected_row >= 0) return 0;
#endif
    return 1;
}

static int inverses(int selected_row, int selected_precision, int selected_part) {
    lmmc_numeric_context_t context;
    size_t pass, i;
    static const struct inverse {
        lmmc_numeric_distribution_t family;
        const char *p, *a, *b, *x;
    } cases[] = {
        {LMMC_NUMERIC_DIST_NORMAL, "0.975", "0", "1",
         "1.9599639845400542355245944305205515279555500778695483984769526463616352741448826677982547094928142060179977831"},
        {LMMC_NUMERIC_DIST_STUDENT_T, "0.75", "1", NULL, "1"},
        {LMMC_NUMERIC_DIST_CHI_SQUARED, "0.75", "2", NULL,
         "2.7725887222397812376689284858327062723020005374410210164827200379735744878787788624234533079856747501680059241"},
        {LMMC_NUMERIC_DIST_F, "0.75", "2", "2", "3"},
        {LMMC_NUMERIC_DIST_GAMMA, "0.75", "1", "2",
         "2.7725887222397812376689284858327062723020005374410210164827200379735744878787788624234533079856747501680059241"},
        {LMMC_NUMERIC_DIST_BETA, "0.25", "2", "1", "0.5"}
    };
    if (selected_part != 1) for (pass = 0; pass < 2; ++pass) {
        if (selected_precision && (pass ? 100 : 15) != selected_precision) continue;
        CHECK(lmmc_numeric_context_init(&context, pass ? 100 : 15));
        for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            const struct inverse *r = cases + i;
            if (selected_row >= 0 && i != (size_t)selected_row) continue;
            CHECK(fixture(r->family, LMMC_NUMERIC_DIST_QUANTILE, r->p, r->a, r->b, 0, 0,
                r->x, pass ? "1e-94" : "2e-12", &context));
        }
    }
    if (selected_part == 0) return 1;
    CHECK(lmmc_numeric_context_init(&context, 100));
    /* Tiny-tail residual uses the returned (rounded) x at the public seam. */
    for (i = 0; i < 6; ++i) {
        if (selected_row >= 0 && i != (size_t)selected_row) continue;
        lmmc_numeric_result_t root = evaluate((lmmc_numeric_distribution_t)i,
            LMMC_NUMERIC_DIST_QUANTILE, "1e-30", i == 0 ? "0" : "2", "1", 0, 0, 20000, &context);
        lmmc_decimal_t *a = number(i == 0 ? "0" : "2"), *b = number("1");
        lmmc_numeric_distribution_request_t request = {(lmmc_numeric_distribution_t)i,
            LMMC_NUMERIC_DIST_CUMULATIVE, {root.value, NULL}, {a, NULL}, {b, NULL}, 0, 0, 20000};
        lmmc_numeric_result_t residual;
        CHECK(root.code == LMMC_NUMERIC_OK && root.value);
        residual = lmmc_numeric_distribution_q(&request, &context);
        CHECK(residual.code == LMMC_NUMERIC_OK && close_to(residual.value, "1e-30", "1e-94", &context));
        lmmc_decimal_delete(root.value);
        lmmc_decimal_delete(residual.value);
        if (i != LMMC_NUMERIC_DIST_NORMAL) {
            lmmc_decimal_t *tail = number("1e-2000");
            request.operation = LMMC_NUMERIC_DIST_QUANTILE;
            request.argument.numerator = tail;
            request.maximum_iterations = 128;
            root = lmmc_numeric_distribution_q(&request, &context);
            lmmc_decimal_delete(tail);
            CHECK(root.code == LMMC_NUMERIC_OK && root.value);
            request.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
            request.argument.numerator = root.value;
            residual = lmmc_numeric_distribution_q(&request, &context);
            CHECK(residual.code == LMMC_NUMERIC_OK && close_to(residual.value, "1e-2000", "1e-94", &context));
            lmmc_decimal_delete(root.value);
            lmmc_decimal_delete(residual.value);
        }
        lmmc_decimal_delete(a);
        lmmc_decimal_delete(b);
    }
    if (selected_row < 0 || selected_row == LMMC_NUMERIC_DIST_BETA) {
        /* B(a,1) has quantile p^(1/a), far from the mean even for moderate p. */
        lmmc_numeric_result_t root = evaluate(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_QUANTILE,
            "0.1", "0.001", "1", 0, 0, 64, &context);
        CHECK(root.code == LMMC_NUMERIC_OK && close_to(root.value, "1e-1000", "1e-94", &context));
        lmmc_decimal_delete(root.value);
    }
    return 1;
}

static int boundaries(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    result = evaluate((lmmc_numeric_distribution_t)99, LMMC_NUMERIC_DIST_DENSITY,
        "0", "0", "1", 0, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, (lmmc_numeric_distribution_operation_t)99,
        "0", "0", "1", 0, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    for (i = LMMC_NUMERIC_DIST_CHI_SQUARED; i <= LMMC_NUMERIC_DIST_BETA; ++i) {
        result = evaluate((lmmc_numeric_distribution_t)i, LMMC_NUMERIC_DIST_DENSITY,
            "0", "0.5", "2", 0, 0, 0, &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK(fixture((lmmc_numeric_distribution_t)i, LMMC_NUMERIC_DIST_DENSITY,
            "-1", "2", "3", 0, 0, "0", "0", &context));
        CHECK(fixture((lmmc_numeric_distribution_t)i, LMMC_NUMERIC_DIST_CUMULATIVE,
            "-1", "2", "3", 0, 0, "0", "0", &context));
    }
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY,
        "0", "1", "3", 0, 0, "3", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_DENSITY,
        "1", "3", "1", 0, 0, "3", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_DENSITY,
        NULL, "1", NULL, SIZE_MAX, SIZE_MAX, "1", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_DIST_POISSON, LMMC_NUMERIC_DIST_CUMULATIVE,
        NULL, "0", NULL, SIZE_MAX, 0, "1", "0", &context));
    result = evaluate(LMMC_NUMERIC_DIST_BINOMIAL, LMMC_NUMERIC_DIST_QUANTILE,
        NULL, "0.5", NULL, 0, 0, 100, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
        "100000", "100000", "1", 0, 0, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.975", "0", "1", 0, 0, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && !result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.99999999999999999999" "99999999999999999999" "99999999999999999997", "-3", "2", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "29.6607791363649", "0", &context));
    lmmc_decimal_delete(result.value);
    CHECK(lmmc_numeric_context_init(&context, 100));
    /* mpmath, sqrt(2)*erfinv(2*p-1), at 520 decimal digits. */
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.99999999999999999999" "99999999999999999999", "0", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_INEXACT));
    CHECK(close_to(result.value,
        "13.31092137142517089002950095670122497774634001460023213993556985279169638685268914025172033050140032",
        "0", &context));
    lmmc_decimal_delete(result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "1e-300", "0", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value,
        "-37.04709629936119923722296250786043684434528843801194292883830683108408196069397541165344778090013002",
        "0", &context));
    lmmc_decimal_delete(result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.975", "0", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value,
        "1.959963984540054235524594430520551527955550077869548398476952646361635274144882667798254709492814206",
        "0", &context));
    lmmc_decimal_delete(result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.50000000000000000000000000000000000001", "0", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value,
        "2.506628274631000502415765284811045253006986740609938316629923576342293654608104468445691212040462110e-38",
        "0", &context));
    lmmc_decimal_delete(result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.8413447460685429485852325456320379224779129667266043909873944502429914419872048295008849184056393275",
        "-1", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value,
        "-1.168434224545215468704546495304290559753584720617422176458710430726693833273119525337738732024659953e-100",
        "0", &context));
    lmmc_decimal_delete(result.value);
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "1e-40", "0", "1", 0, 0, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && !result.value);
    CHECK(lmmc_numeric_context_init(&context, 15));
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.50000000000000000000000000000000000001", "0", "1", 0, 0, 1000, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "2.50662827463100e-38", "0", &context));
    lmmc_decimal_delete(result.value);
    {
        lmmc_decimal_t *n = number("1e80");
        lmmc_decimal_t *d = number("1" "00000000000000000000" "00000000000000000000"
                                     "00000000000000000000" "00000000000000000001");
        lmmc_decimal_t *zero = number("0"), *one = number("1");
        lmmc_numeric_distribution_request_t request = {LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
            {n, d}, {zero, NULL}, {one, NULL}, 0, 0, 1000};
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "18.9916358788202", "0", &context));
        lmmc_decimal_delete(result.value);
        request.argument.numerator = one;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "-18.9916358788202", "0", &context));
        lmmc_decimal_delete(result.value);
        lmmc_decimal_delete(n);
        lmmc_decimal_delete(d);
        lmmc_decimal_delete(zero);
        lmmc_decimal_delete(one);
    }
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_DENSITY,
        "0", "0", "1e-10", 0, 0, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_OVERFLOW));
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_CUMULATIVE,
        "-10", "0", "1", 0, 0, 20000, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_UNDERFLOW));
    /* No p=3 representable root meets the 0.99 tail criterion here. */
    result = evaluate(LMMC_NUMERIC_DIST_NORMAL, LMMC_NUMERIC_DIST_QUANTILE,
        "0.99", "100", "0.001", 0, 0, 20000, &context);
    CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && !result.value);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *value;
    if (++state->calls == state->fail_at) return NULL;
    value = malloc(bytes);
    if (value) ++state->live;
    return value;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) {
        if (!state->live) abort();
        --state->live;
        free(value);
    }
}
typedef struct work { size_t calls, stop_at, steps; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    state->steps += steps;
    return ++state->calls != state->stop_at;
}

static int recovery(void) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *x = number("1.0"), *denominator = number("3");
    lmmc_decimal_t *alpha = number("2"), *beta = number("3");
    const uint64_t before = lmmc_decimal_hash_representation(x);
    const uint64_t before_denominator = lmmc_decimal_hash_representation(denominator);
    lmmc_numeric_distribution_request_t request = {LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_CUMULATIVE,
        {x, denominator}, {alpha, NULL}, {beta, NULL}, 0, 0, 20000};
    lmmc_numeric_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0, 0};
    size_t calls, allocations, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.charge = charge;
    context.work_user = &accounting;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && state.live && accounting.steps);
    /* Beta(2,3) CDF at 1/3 is 11/27. */
    CHECK(close_to(result.value, "0.4074074074074074074074074074074074074074", "2e-14", &context));
    calls = accounting.calls;
    allocations = state.calls;
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    for (i = 1; i <= allocations; i += allocations - i <= 8 ? 1 : (allocations - i - 8) / 8 + 1) {
        state.calls = 0;
        state.fail_at = i;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.value && !state.live);
    }
    state.fail_at = 0;
    for (i = 1; i <= calls; i += calls - i <= 8 ? 1 : (calls - i - 8) / 8 + 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && !state.live);
    }
    accounting.stop_at = 0;
    context.max_coefficient_bits = 8;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value && !state.live);
    context.max_coefficient_bits = SIZE_MAX;
    result = lmmc_numeric_distribution_q(&request, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value);
    lmmc_decimal_delete(result.value);
    CHECK(!state.live && lmmc_decimal_hash_representation(x) == before &&
        lmmc_decimal_hash_representation(denominator) == before_denominator);
    lmmc_decimal_delete(x);
    lmmc_decimal_delete(denominator);
    lmmc_decimal_delete(alpha);
    lmmc_decimal_delete(beta);
    return 1;
}

static int global_ratios(int selected_row) {
    /* x=10^(-1000000000000000999). The corrections to the leading
       square-root identities are below 10^(-10^18), not just binary64. */
    static const char *const probabilities[] = {
        "3.5682482323055422290779327451301651807884058411439069437185476916910615590608615505196985021462146667643881882e-500000000000000500",
        "3.1622776601683793319988935444327185337195551393252168268575048527925944386392382213442481083793002951873472842e-500000000000000500",
        "2.0131684841794814014491012057098575480653784736691259050607850412877807397674995003062044840357232426133535390e-500000000000000500"
    };
    static const char *const densities[] = {
        "1.7841241161527711145389663725650825903942029205719534718592738458455307795304307752598492510731073333821940941e500000000000000499",
        "1.5811388300841896659994467722163592668597775696626084134287524263962972193196191106721240541896501475936736420764e500000000000000499",
        "1.0065842420897407007245506028549287740326892368345629525303925206438903698837497501531022420178616213066767695e500000000000000499"
    };
    static const lmmc_numeric_distribution_t families[] = {
        LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_BETA, LMMC_NUMERIC_DIST_F};
    lmmc_numeric_context_t context;
    lmmc_decimal_t *numerator = number("1e-999999999999999999"), *denominator = number("1e1000");
    lmmc_decimal_t *half = number("0.5"), *one = number("1"), *zero = number("0"), *four = number("4");
    lmmc_numeric_distribution_request_t request = {LMMC_NUMERIC_DIST_GAMMA, LMMC_NUMERIC_DIST_CUMULATIVE,
        {numerator, denominator}, {half, NULL}, {one, NULL}, 0, 0, 20000};
    lmmc_numeric_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 100));
    for (i = 0; i < 3; ++i) {
        if (selected_row >= 0 && selected_row / 2 != (int)i) continue;
        request.distribution = families[i];
        request.first.numerator = i == 2 ? one : half;
        if (selected_row < 0 || selected_row % 2 == 0) {
            request.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
            result = lmmc_numeric_distribution_q(&request, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, probabilities[i], "1e-94", &context));
            lmmc_decimal_delete(result.value);
        }
        if (selected_row < 0 || selected_row % 2 == 1) {
            request.operation = LMMC_NUMERIC_DIST_DENSITY;
            result = lmmc_numeric_distribution_q(&request, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, densities[i], "1e-94", &context));
            lmmc_decimal_delete(result.value);
        }
    }
    request.distribution = LMMC_NUMERIC_DIST_NORMAL;
    request.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
    request.first.numerator = zero;
    request.second.numerator = numerator;
    request.second.denominator = denominator;
    if (selected_row < 0 || selected_row == 6) {
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value,
            "0.84134474606854294858523254563203792247791296672660439098739445024299144198720482950088491840563932752827268758661692150472717207117462",
            "1e-94", &context));
        lmmc_decimal_delete(result.value);
    }
    /* A globally tiny sigma need not make the median unrepresentable.
       Other probabilities must still pass the rounded-root tail residual. */
    request.operation = LMMC_NUMERIC_DIST_QUANTILE;
    request.argument.numerator = half;
    request.argument.denominator = NULL;
    if (selected_row < 0 || selected_row == 7) {
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "0", "1e-99", &context));
        lmmc_decimal_delete(result.value);
    }
    request.first.numerator = one;
    if (selected_row < 0 || selected_row == 8) {
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && close_to(result.value, "1", "1e-99", &context));
        lmmc_decimal_delete(result.value);
    }
    request.argument.numerator = one;
    request.argument.denominator = four;
    if (selected_row < 0 || selected_row == 9) {
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.value == NULL);
    }
    request.first.numerator = zero;
    if (selected_row < 0 || selected_row == 10) {
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && result.value == NULL &&
            (result.status & LMMC_DECIMAL_UNDERFLOW));
    }
    lmmc_decimal_delete(four);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    lmmc_decimal_delete(half);
    lmmc_decimal_delete(one);
    lmmc_decimal_delete(zero);
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    if (argc == 4) {
        const int row = atoi(argv[2]), precision = atoi(argv[3]);
        if (precision != 15 && precision != 100) return 1;
        if (strcmp(argv[1], "references") == 0) {
            if (row < 0 || row > 13 || (row > 11 && precision != 100)) return 1;
            return references(row, precision) ? 0 : 1;
        }
        if (strcmp(argv[1], "inverses") == 0) {
            if (row < 0 || row > 5) return 1;
            return inverses(row, precision, 0) ? 0 : 1;
        }
    }
    if (argc == 3) {
        const int row = atoi(argv[2]);
        if (strcmp(argv[1], "tails") == 0) {
            if (row < 0 || row > 5) return 1;
            return inverses(row, 100, 1) ? 0 : 1;
        }
        if (strcmp(argv[1], "tiny_binomial") == 0) {
            if (row < 0 || row > 2) return 1;
            return tiny_binomial(row) ? 0 : 1;
        }
        if (strcmp(argv[1], "global_ratios") == 0) {
            if (row < 0 || row > 10) return 1;
            return global_ratios(row) ? 0 : 1;
        }
    }
    if (argc == 2) {
        if (strcmp(argv[1], "elementary") == 0) return elementary() ? 0 : 1;
        if (strcmp(argv[1], "extremes") == 0) return extremes() ? 0 : 1;
        if (strcmp(argv[1], "scaled_tails") == 0) return scaled_tails() ? 0 : 1;
        if (strcmp(argv[1], "boundaries") == 0) return boundaries() ? 0 : 1;
        if (strcmp(argv[1], "recovery") == 0) return recovery() ? 0 : 1;
        if (strcmp(argv[1], "global_ratios") == 0) return global_ratios(-1) ? 0 : 1;
    }
    if (argc != 1) return 1;
    return elementary() && references(-1, 0) && extremes() && scaled_tails() && tiny_binomial(-1) &&
        inverses(-1, 0, -1) && boundaries() && recovery() && global_ratios(-1) ? 0 : 1;
}
