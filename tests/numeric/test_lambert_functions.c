#include <lmmc/numeric.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>
#include <lmmc/decimal_quantum.h>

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

static int order(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t status = 0;
    int comparison = 2;
    if (!a || !b || !lmmc_decimal_order_q(&comparison, a, b, &status) || status) abort();
    return comparison;
}

static lmmc_numeric_result_t call(lmmc_numeric_function_t function, const char *n, const char *d,
                                const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *numerator = number(n), *denominator = d ? number(d) : NULL;
    const lmmc_numeric_real_view_t input = {numerator, denominator};
    lmmc_numeric_result_t result = lmmc_numeric_real_q(function, input, context);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return result;
}

/* mpmath 1.3.0, 260-digit arithmetic, exact decimal/ratio inputs; exports have
 * 160 significant digits and are rounded only by the requested test policy.
 * https://mpmath.org/doc/1.3.0/functions/powers.html#lambert-w-function */
static const struct reference {
    lmmc_numeric_function_t function;
    const char *n, *d, *value;
} references[] = {
    {LMMC_NUMERIC_LAMBERT_W, "1", NULL,
     "0.5671432904097838729999686622103555497538157871865125081351310792230457930866845666932194469617522945576380249728667897854523584659400729956085164392899946143116"},
    {LMMC_NUMERIC_LAMBERT_W, "1", "3",
     "0.2576276530497367042829162016260977909096926475032044915339511440663191292752043724596398879341002505828750087619715932491692249024632265109725474177574769036591"},
    {LMMC_NUMERIC_LAMBERT_W, "-1", "3",
     "-0.6190612867359451121523269940209222333014717772629693524598360744929373522550887346110469261882588406588475092970521772616391443541633061898744222478922168492098"},
    {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1", "3",
     "-1.512134551657842473896739678072038704603650385135359454259285473998977160511574827324265488152779835268395719810719320347825951808665347137818943023924763368727"},
    {LMMC_NUMERIC_LAMBERT_W, "-0.1", NULL,
     "-0.1118325591589629648335694568202658422726453622912658633296897727621943319600088273854870109175450158342884320482618189922932026870097969909389865084340420223307"},
    {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.1", NULL,
     "-3.577152063957297218409391963511994880401796257793075923683527755791687236350575462861463655620846808017732465627597059470558844569051750534584923541827063499453"},
    {LMMC_NUMERIC_LAMBERT_W,
     "-0.3678794411714423215955237701614608674458111310317678345078368016974614957448998033571472743459196437", NULL,
     "-0.9999999999999999999999999999999999999999999999999840785546504286142513226974142821991520588472894702493060558806796673826485677043807327293370597876382146226793"},
    {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE,
     "-0.3678794411714423215955237701614608674458111310317678345078368016974614957448998033571472743459196437", NULL,
     "-1.000000000000000000000000000000000000000000000000015921445349571385748677302585717800847941152710529919688892132245869779253249618470087182333595145014968201604"},
    {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1e-1000", NULL,
     "-2310.330238747840545898426886363905573709805545634928491602349108894432387973249626617170529340614351680306059771565902929020867104694222178321452206827063437474"},
    {LMMC_NUMERIC_LAMBERT_W, "1e1000", NULL,
     "2294.846671683506869652792785993616789973426699478802684415757740164730983851156756765183060564976035053352600167921650196643214115237073856063877067295611797875"},
    {LMMC_NUMERIC_LAMBERT_W, "-0.3678794411714423", NULL,
     "-0.9999999891646209649647119729425456037033705420479717041876634490659087357189715708113951970672804350368776547351748908961159702631994615462836802353834669437759"},
    /* Python Decimal, 260 digits: Newton on t-log(t)=N*log(10), and
     * t+log(t)=log(n), respectively. No tiny/huge quotient is formed. */
    {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1e-999999999999999999", "1e1000",
     "-2302585092994048026.58106347487678167106383963918365734163328632704455739687020912629302957909024948766680787406308319501581201692331899725061034276979364631824"},
    {LMMC_NUMERIC_LAMBERT_W, "9.99999999999999999e999999999999999999", "1",
     "2302585092994045641.73742733554358611283625794515214151512883051058297861120459314486851614537421211694206432559244740401080296516957890590343790344703413692926"}
};

static int reference_values(int selected_row, int selected_precision, int selected_mode) {
    static const int precisions[] = {15, 100};
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    lmmc_numeric_context_t context;
    size_t i, p, m;
    for (i = 0; i != sizeof(references) / sizeof(references[0]); ++i) {
        const struct reference *r = &references[i];
        lmmc_decimal_t *reference, *expected;
        if (selected_row >= 0 && i != (size_t)selected_row) continue;
        reference = number(r->value); expected = number("0");
        for (p = 0; p != sizeof(precisions) / sizeof(precisions[0]); ++p) {
            if (selected_precision && precisions[p] != selected_precision) continue;
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            for (m = 0; m != sizeof(modes) / sizeof(modes[0]); ++m) {
                uint32_t status = 0;
                lmmc_numeric_result_t result;
                if (selected_mode >= 0 && m != (size_t)selected_mode) continue;
                context.decimal.round = modes[m];
                CHECK(lmmc_decimal_finalize_q(expected, reference, &context.decimal, &status));
                result = call(r->function, r->n, r->d, &context);
                if (result.code != LMMC_NUMERIC_OK || order(result.value, expected) != 0) {
                    fprintf(stderr, "reference=%zu precision=%d round=%d code=%d\n",
                        i, precisions[p], modes[m], (int)result.code);
                    lmmc_decimal_delete(result.value);
                    return 0;
                }
                CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
                lmmc_decimal_delete(result.value);
            }
        }
        lmmc_decimal_delete(reference);
        lmmc_decimal_delete(expected);
    }
    return 1;
}

static int endpoints(void) {
    static const char *const zeros[] = {"0", "-0"};
    static const char *const invalid[] = {"-1", "-0.3678794411714424",
        "-0.3678794411714423215955237701614608674458111310317678345078368016974614957448998033571472743459196438",
        /* Exact stored value of the retired binary64 -INV_E sentinel. */
        "-0.367879441171442334024277442949824035167694091796875", "Infinity", "NaN"};
    static const lmmc_numeric_function_t branches[] = {LMMC_NUMERIC_LAMBERT_W, LMMC_NUMERIC_LAMBERT_W_MINUS_ONE};
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    size_t i, b;
    CHECK(lmmc_numeric_context_init(&context, 100));
    for (i = 0; i != 2; ++i) {
        result = call(LMMC_NUMERIC_LAMBERT_W, zeros[i], "3", &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0);
        CHECK(lmmc_decimal_is_zero(result.value) && lmmc_decimal_sign(result.value) == (int)i);
        lmmc_decimal_delete(result.value);
        result = call(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, zeros[i], NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    }
    result = call(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "1e-1000", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = call(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "1e-999999999999999999", "1e1000", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value && !result.status);
    for (b = 0; b != 2; ++b) {
        for (i = 0; i != sizeof(invalid) / sizeof(invalid[0]); ++i) {
            result = call(branches[b], invalid[i], NULL, &context);
            CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
        }
        result = call(branches[b], "-1", "0", &context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
        result = call(branches[b], "-9.99999999999999999e999999999999999999", "1", &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value && !result.status);
    }
    return 1;
}

static int tiny_and_range(void) {
    static const char *const inputs[] = {"1e-1000", "-1e-1000"};
    static const int precisions[] = {15, 100};
    static const int modes[] = {LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_HALF_EVEN};
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    size_t i, p, m;
    for (i = 0; i != 2; ++i) {
        lmmc_decimal_t *x = number(inputs[i]), *expected = number("0");
        for (p = 0; p != 2; ++p) {
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            for (m = 0; m != 3; ++m) {
                uint32_t status = 0;
                context.decimal.round = modes[m];
                CHECK(m == 0 ? lmmc_decimal_next_minus_q(expected, x, &context.decimal, &status) :
                    lmmc_decimal_copy_q(expected, x, &status));
                result = call(LMMC_NUMERIC_LAMBERT_W, inputs[i], NULL, &context);
                CHECK(result.code == LMMC_NUMERIC_OK && order(result.value, expected) == 0);
                CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
                lmmc_decimal_delete(result.value);
            }
        }
        lmmc_decimal_delete(x);
        lmmc_decimal_delete(expected);
    }
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = call(LMMC_NUMERIC_LAMBERT_W, "1e1000", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_OVERFLOW));
    result = call(LMMC_NUMERIC_LAMBERT_W, "1e-1000", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && (result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.max_coefficient_bits = 2;
    result = call(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1", "3", &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    for (i = 11; i != 13; ++i) {
        result = call(references[i].function, references[i].n, references[i].d, &context);
        CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 11; i != 13; ++i) {
        result = call(references[i].function, references[i].n, references[i].d, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        lmmc_decimal_delete(result.value);
    }
    return 1;
}

static int extreme_underflow(void) {
    static const char *const inputs[] = {"1e-999999999999999999", "-1e-999999999999999999"};
    static const char *const minima[] = {"1e-1000000000000000013", "-1e-1000000000000000013"};
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    lmmc_numeric_context_t context;
    lmmc_decimal_t *ten = number("10"), *expected = number("0");
    size_t i, m;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i != 2; ++i) {
        lmmc_decimal_t *minimum = number(minima[i]);
        for (m = 0; m != sizeof(modes) / sizeof(modes[0]); ++m) {
            uint32_t status = 0;
            lmmc_numeric_result_t result;
            context.decimal.round = modes[m];
            CHECK(lmmc_decimal_divide_q(expected, minimum, ten, &context.decimal, &status));
            CHECK(status & LMMC_DECIMAL_UNDERFLOW);
            result = call(LMMC_NUMERIC_LAMBERT_W, inputs[i], "1e1000", &context);
            CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value && result.status == status);
        }
        lmmc_decimal_delete(minimum);
    }
    lmmc_decimal_delete(ten);
    lmmc_decimal_delete(expected);
    return 1;
}

/* Check log(|w|)+w against log(|x|), independently of the root iteration.
 * The floor/ceiling pair must straddle x on the selected monotonic branch. */
static int brackets(int selected_row, int selected_precision) {
    static const size_t indices[] = {0, 1, 2, 3, 6, 7, 8, 9, 11, 12};
    static const int precisions[] = {15, 100};
    lmmc_numeric_context_t context, residual_context;
    size_t i, p, side;
    for (i = 0; i != sizeof(indices) / sizeof(indices[0]); ++i) {
        const struct reference *r = &references[indices[i]];
        if (selected_row >= 0 && indices[i] != (size_t)selected_row) continue;
        const int increasing = r->n[0] != '-' || r->function == LMMC_NUMERIC_LAMBERT_W_MINUS_ONE;
        for (p = 0; p != 2; ++p) {
            if (selected_precision && precisions[p] != selected_precision) continue;
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            CHECK(lmmc_numeric_context_init(&residual_context, precisions[p] + 120));
            for (side = 0; side != 2; ++side) {
                lmmc_numeric_result_t w, logarithm, target;
                lmmc_decimal_t *magnitude = number("0"), *value = number("0");
                lmmc_numeric_real_view_t view = {magnitude, NULL};
                const int below = increasing ? side == 0 : side != 0;
                uint32_t status = 0;
                context.decimal.round = side ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
                w = call(r->function, r->n, r->d, &context);
                CHECK(w.code == LMMC_NUMERIC_OK);
                CHECK(lmmc_decimal_abs_q(magnitude, w.value, &residual_context.decimal, &status));
                residual_context.decimal.round = below ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
                logarithm = lmmc_numeric_real_q(LMMC_NUMERIC_LN, view, &residual_context);
                CHECK(logarithm.code == LMMC_NUMERIC_OK);
                CHECK(lmmc_decimal_add_q(value, logarithm.value, w.value, &residual_context.decimal, &status));
                residual_context.decimal.round = below ? LMMC_DECIMAL_ROUND_FLOOR : LMMC_DECIMAL_ROUND_CEILING;
                target = call(LMMC_NUMERIC_LN, r->n[0] == '-' ? r->n + 1 : r->n, NULL, &residual_context);
                CHECK(target.code == LMMC_NUMERIC_OK);
                if (r->d) {
                    lmmc_numeric_result_t denominator;
                    residual_context.decimal.round = below ? LMMC_DECIMAL_ROUND_CEILING : LMMC_DECIMAL_ROUND_FLOOR;
                    denominator = call(LMMC_NUMERIC_LN, r->d, NULL, &residual_context);
                    CHECK(denominator.code == LMMC_NUMERIC_OK);
                    residual_context.decimal.round = below ? LMMC_DECIMAL_ROUND_FLOOR : LMMC_DECIMAL_ROUND_CEILING;
                    CHECK(lmmc_decimal_subtract_q(target.value, target.value, denominator.value,
                        &residual_context.decimal, &status));
                    lmmc_decimal_delete(denominator.value);
                }
                CHECK(below ? order(value, target.value) < 0 : order(value, target.value) > 0);
                lmmc_decimal_delete(w.value);
                lmmc_decimal_delete(logarithm.value);
                lmmc_decimal_delete(target.value);
                lmmc_decimal_delete(magnitude);
                lmmc_decimal_delete(value);
            }
        }
    }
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

static int fault_case(const struct reference *r) {
    lmmc_numeric_context_t context, before;
    lmmc_decimal_t *n = number(r->n), *d = number(r->d), *expected = number(r->value);
    const lmmc_numeric_real_view_t input = {n, d};
    const uint64_t hash_n = lmmc_decimal_hash_representation(n), hash_d = lmmc_decimal_hash_representation(d);
    lmmc_numeric_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0, 0};
    size_t allocations, steps, i;
    uint32_t status = 0;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(lmmc_decimal_finalize_q(expected, expected, &context.decimal, &status));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    memcpy(&before, &context, sizeof(context));
    result = lmmc_numeric_real_q(r->function, input, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && order(result.value, expected) == 0);
    allocations = state.calls;
    steps = accounting.calls;
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0 && allocations && steps && accounting.steps);
    for (i = 1; i <= allocations; i += allocations - i <= 8 ? 1 : (allocations - i - 8) / 7 + 1) {
        state.calls = 0;
        state.fail_at = i;
        result = lmmc_numeric_real_q(r->function, input, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.value && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 1; i <= steps; i += steps - i <= 8 ? 1 : (steps - i - 8) / 7 + 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = lmmc_numeric_real_q(r->function, input, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && state.live == 0);
    }
    accounting.stop_at = 0;
    result = lmmc_numeric_real_q(r->function, input, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && order(result.value, expected) == 0);
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0 && memcmp(&before, &context, sizeof(context)) == 0);
    CHECK(hash_n == lmmc_decimal_hash_representation(n) && hash_d == lmmc_decimal_hash_representation(d));
    lmmc_decimal_delete(n);
    lmmc_decimal_delete(d);
    lmmc_decimal_delete(expected);
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    if (argc == 5 && strcmp(argv[1], "references") == 0) {
        const int row = atoi(argv[2]), precision = atoi(argv[3]), mode = atoi(argv[4]);
        if (row < 0 || row >= (int)(sizeof(references) / sizeof(references[0])) ||
            (precision != 15 && precision != 100) || mode < 0 || mode > 8) return 1;
        return reference_values(row, precision, mode) ? 0 : 1;
    }
    if (argc == 4 && strcmp(argv[1], "brackets") == 0) {
        const int row = atoi(argv[2]), precision = atoi(argv[3]);
        if ((row < 0 || row > 3) && (row < 6 || row > 9) && row != 11 && row != 12) return 1;
        if (precision != 15 && precision != 100) return 1;
        return brackets(row, precision) ? 0 : 1;
    }
    if (argc == 3 && strcmp(argv[1], "fault") == 0) {
        const int row = atoi(argv[2]);
        if (row != 1 && row != 3 && row != 11 && row != 12) return 1;
        return fault_case(&references[row]) ? 0 : 1;
    }
    if (argc == 2) {
        if (strcmp(argv[1], "endpoints") == 0) return endpoints() ? 0 : 1;
        if (strcmp(argv[1], "tiny_and_range") == 0) return tiny_and_range() ? 0 : 1;
        if (strcmp(argv[1], "extreme_underflow") == 0) return extreme_underflow() ? 0 : 1;
    }
    if (argc != 1) return 1;
    return reference_values(-1, 0, -1) && endpoints() && tiny_and_range() && extreme_underflow() && brackets(-1, 0) &&
        fault_case(&references[1]) && fault_case(&references[3]) &&
        fault_case(&references[11]) && fault_case(&references[12]) ? 0 : 1;
}
