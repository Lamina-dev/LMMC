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

static int same(const lmmc_decimal_t *a, const lmmc_decimal_t *b) {
    uint32_t status = 0;
    int order = 2;
    return a && b && lmmc_decimal_order_q(&order, a, b, &status) && !status && !order &&
        lmmc_decimal_sign(a) == lmmc_decimal_sign(b);
}

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    const int result = same(value, expected);
    lmmc_decimal_delete(expected);
    return result;
}

static lmmc_numeric_result_t evaluate(lmmc_numeric_function_t function,
    const char *n, const char *d, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *numerator = number(n), *denominator = d ? number(d) : NULL;
    lmmc_numeric_real_view_t input = {numerator, denominator};
    lmmc_numeric_result_t result = lmmc_numeric_real_q(function, input, context);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return result;
}

static lmmc_numeric_result_t beta(const char *an, const char *ad, const char *bn, const char *bd,
    const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *a = number(an), *b = number(bn);
    lmmc_decimal_t *da = ad ? number(ad) : NULL, *db = bd ? number(bd) : NULL;
    lmmc_numeric_real_view_t left = {a, da}, right = {b, db};
    lmmc_numeric_result_t result = lmmc_numeric_beta_q(left, right, context);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(b);
    lmmc_decimal_delete(da);
    lmmc_decimal_delete(db);
    return result;
}

static int fixture(lmmc_numeric_function_t function, const char *n, const char *d,
    const char *expected, int exact, const lmmc_numeric_context_t *context) {
    lmmc_numeric_result_t result = evaluate(function, n, d, context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, expected));
    CHECK(exact ? !(result.status & LMMC_DECIMAL_INEXACT) :
        result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(result.value);
    return 1;
}

static int beta_fixture(const char *an, const char *ad, const char *bn, const char *bd,
    const char *expected, int exact, const lmmc_numeric_context_t *context) {
    lmmc_numeric_result_t result = beta(an, ad, bn, bd, context);
    lmmc_numeric_result_t swapped = beta(bn, bd, an, ad, context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, expected));
    CHECK(swapped.code == result.code && swapped.status == result.status && same(swapped.value, result.value));
    CHECK(exact ? !(result.status & LMMC_DECIMAL_INEXACT) :
        result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(result.value);
    lmmc_decimal_delete(swapped.value);
    return 1;
}

static int references(int selected_precision) {
    lmmc_numeric_context_t context;
    if (!selected_precision || selected_precision == 15) {
        CHECK(lmmc_numeric_context_init(&context, 15));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "2", "1.77245385090552", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "3", "2.67893853470775", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1", "2", "-3.54490770181103", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1", "3", "-4.06235381827920", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1.25", NULL, "3.92133344788857", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1.00000000000000000001", NULL, "1e20", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "-0.99999999999999999999", NULL, "-1e20", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "1.25", NULL, "0.906402477055477", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "171", NULL, "7.25741561530800e306", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1", "2", "0.572364942924700", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1000", NULL, "5905.22042320918", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", NULL, "-0.577215664901533", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "2", "-1.96351002602142", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "3", "-3.13203378002081", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-1", "2", "0.0364899739785765", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-3", "4", "-2.89412020004293", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-4.00000000000000000000000000000000001", NULL, "1e35", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-3.99999999999999999999999999999999999", NULL, "-1e35", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-1e1000", "3", "2303.30028006961", 0, &context));
        CHECK(beta_fixture("1", "2", "1", "2", "3.14159265358979", 0, &context));
        CHECK(beta_fixture("1", "3", "2", "3", "3.62759872846844", 0, &context));
        CHECK(beta_fixture("2.5", NULL, "3.25", NULL, "0.0430139311708892", 0, &context));
    }
    if (!selected_precision || selected_precision == 100) {
        CHECK(lmmc_numeric_context_init(&context, 100));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "2",
            "1.772453850905516027298167483341145182797549456122387128213807789852911284591032181374950656738544665", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "3",
            "2.678938534707747633655692940974677644128689377957301100950428327590417610167743819540982889041188789", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1", "3",
            "0.9854206469277670691871740369779613917355564963858858542347570100894041189137604476803765983235882606", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", NULL,
            "-0.5772156649015328606065120900824024310421593359399235988057672348848677267776646709369470632917467495", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "3",
            "-3.132033780020806322996419074287268854155428296720418064192751203035170757168755063089433189618374967", 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "-7", "3",
            "2.86033701278484009902623061192631544955720937994375108280570516092438099538617024916612037002225663", 0, &context));
        CHECK(beta_fixture("1", "3", "2", "3",
            "3.627598728468435701188156515284311464568132496185481151139769870776246362252707767368249976424120338", 0, &context));
        CHECK(beta_fixture("2.5", NULL, "3.25", NULL,
            "0.04301393117088918349361322635501494595241703269607584135858080717103142453157207245763984469656479716", 0, &context));
    }
    return 1;
}

static int integrals_and_zeta(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    CHECK(lmmc_numeric_context_init(&context, 25));
    CHECK(fixture(LMMC_NUMERIC_SI, "-0", "3", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SI, "1", NULL, "0.9460830703671830149413533", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SI, "-3", "2", "-1.324683531172119680370473", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SI, "500", NULL, "1.572565882243168703534342", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "0", NULL, "-0.5", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "-12", "3", "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "-1", NULL, "-0.08333333333333333333333333", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "-1", "2", "-0.2078862249773545660173067", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "1", "3", "-0.9733602483507827154688869", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "3", NULL, "1.202056903159594285399738", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_E, "3", "3", "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_E, "2", "3", "1.261185949742605405962796", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_K, "2", "3", "2.028959102748814927649744", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_E, "-7e999999999999999999", "7e999999999999999999",
        "1.910098894513856008952381", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_K, "99999999999999999999999999999999999999999999999999",
        "1e50", "58.95092168597103271928425", 0, &context));
    result = evaluate(LMMC_NUMERIC_ELLIPTIC_K, "7", "7", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_ELLIPTIC_E, "1.000000000000000000000000000001", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_ZETA, "3", "3", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);

    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_SI, "1", NULL,
        "0.9460830703671830149413533138231796578123379547381117904714547735666870365407979180887021330817407112", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "2", NULL,
        "1.644934066848226436472415166646025189218949901206798437735558229370007470403200873833628900619758705", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_E, "-1", NULL,
        "1.910098894513856008952381041085721645954983807323637360540248328373597900607164960533090544725611241", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_K, "-1", NULL,
        "1.311028777146059905232419794945559706841377475715811581408410851900395293535207125115147766480714547", 0, &context));

    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_SI, "1e-1000", NULL, "9.99999999999999e-1001", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_E, "-1", NULL, "1.91009889451385", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ZETA, "1e1000", NULL, "1.00000000000001", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ELLIPTIC_K, "-1", NULL, "1.31102877714606", 0, &context));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    result = evaluate(LMMC_NUMERIC_SI, "-1e-1000", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    result = evaluate(LMMC_NUMERIC_ZETA, "-1e1000", "3", &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_OVERFLOW) && !result.value);
    return 1;
}

static int exact_and_rounding(void) {
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    static const char *const gamma_half[] = {"2", "1", "2", "1", "2", "2", "2", "1", "1"};
    static const char *const psi_one[] = {"-0.6", "-0.5", "-0.5", "-0.6", "-0.6", "-0.6", "-0.6", "-0.6", "-0.5"};
    static const char *const beta_half[] = {"4", "3", "4", "3", "3", "3", "3", "3", "3"};
    lmmc_numeric_context_t context;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", NULL, "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "2", NULL, "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "18", "3", "120", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "21", NULL, "2432902008176640000", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1", NULL, "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "6", "3", "0", 1, &context));
    CHECK(beta_fixture("1", NULL, "1", "3", "3", 1, &context));
    CHECK(beta_fixture("2", NULL, "1", "3", "2.25", 1, &context));
    CHECK(beta_fixture("2", NULL, "2", "3", "0.9", 1, &context));
    CHECK(beta_fixture("2", NULL, "0.25", NULL, "3.2", 1, &context));
    CHECK(beta_fixture("1", NULL, "4", NULL, "0.25", 1, &context));
    CHECK(lmmc_numeric_context_init(&context, 1));
    for (i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        context.decimal.round = modes[i];
        CHECK(fixture(LMMC_NUMERIC_GAMMA, "0.5", NULL, gamma_half[i], 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", NULL, psi_one[i], 0, &context));
        CHECK(beta_fixture("0.5", NULL, "0.5", NULL, beta_half[i], 0, &context));
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "3", "2.67893853470774", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1", "3", "-4.06235381827921", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1e-1000", NULL, "-1.00000000000001e1000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1", "2", "0.572364942924700", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "2", "-1.96351002602143", 0, &context));
    CHECK(beta_fixture("2.5", NULL, "3.25", NULL, "0.0430139311708891", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "3", "2.67893853470775", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1", "3", "-4.06235381827920", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "-1e-1000", NULL, "-1e1000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1", "2", "0.572364942924701", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "2", "-1.96351002602142", 0, &context));
    CHECK(beta_fixture("2.5", NULL, "3.25", NULL, "0.0430139311708892", 0, &context));
    return 1;
}

static int recurrence(void) {
    lmmc_numeric_context_t context, target;
    lmmc_numeric_result_t first, next;
    lmmc_decimal_t *value = number("0"), *factor = number("1.25"), *increment = number("0.8");
    lmmc_decimal_t *a = number("2.5"), *sum = number("5.75");
    uint32_t status = 0;
    CHECK(lmmc_numeric_context_init(&context, 120));
    CHECK(lmmc_numeric_context_init(&target, 100));
    first = evaluate(LMMC_NUMERIC_GAMMA, "1.25", NULL, &context);
    next = evaluate(LMMC_NUMERIC_GAMMA, "2.25", NULL, &target);
    CHECK(first.code == LMMC_NUMERIC_OK && next.code == LMMC_NUMERIC_OK);
    CHECK(lmmc_decimal_multiply_q(value, first.value, factor, &target.decimal, &status));
    CHECK(same(value, next.value));
    lmmc_decimal_delete(first.value);
    lmmc_decimal_delete(next.value);
    first = evaluate(LMMC_NUMERIC_DIGAMMA, "1.25", NULL, &context);
    next = evaluate(LMMC_NUMERIC_DIGAMMA, "2.25", NULL, &target);
    CHECK(first.code == LMMC_NUMERIC_OK && next.code == LMMC_NUMERIC_OK);
    CHECK(lmmc_decimal_add_q(value, first.value, increment, &target.decimal, &status));
    CHECK(same(value, next.value));
    lmmc_decimal_delete(first.value);
    lmmc_decimal_delete(next.value);
    first = beta("2.5", NULL, "3.25", NULL, &context);
    next = beta("3.5", NULL, "3.25", NULL, &target);
    CHECK(first.code == LMMC_NUMERIC_OK && next.code == LMMC_NUMERIC_OK);
    CHECK(lmmc_decimal_multiply_q(value, first.value, a, &context.decimal, &status));
    CHECK(lmmc_decimal_divide_q(value, value, sum, &target.decimal, &status));
    CHECK(same(value, next.value));
    lmmc_decimal_delete(first.value);
    lmmc_decimal_delete(next.value);
    lmmc_decimal_delete(value);
    lmmc_decimal_delete(factor);
    lmmc_decimal_delete(increment);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(sum);
    return 1;
}

typedef struct work { size_t calls, stop_at, steps; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    state->steps += steps;
    return ++state->calls != state->stop_at;
}

static int extremes(void) {
    lmmc_numeric_context_t context;
    work accounting = {0, 0, 0};
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1e300", NULL, "690.775527898214", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1e-1000", NULL, "2302.58509299405", 0, &context));
    CHECK(beta_fixture("0.5", NULL, "1e300", NULL, "1.77245385090552e-150", 0, &context));
    CHECK(beta_fixture("1e-20", NULL, "1e100", NULL, "1e20", 0, &context));
    CHECK(beta_fixture("1e-20", NULL, "1e-30", NULL, "1.00000000010000e30", 0, &context));
    context.max_coefficient_bits = 512;
    context.charge = charge;
    context.work_user = &accounting;
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1e-1000", NULL, "9.99999999999999e999", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", "3e1000", "2.99999999999999e1000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1", "3e1000", "-3.00000000000001e1000", 0, &context));
    CHECK(beta_fixture("1", "3e1000", "1e1000", NULL, "2.99999999999999e1000", 0, &context));
    CHECK(beta_fixture("1e-1000", NULL, "1e-1000", NULL, "1.99999999999999e1000", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1e-1000", NULL, "1e1000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "1e-1000", NULL, "-1e1000", 0, &context));
    CHECK(beta_fixture("1e-1000", NULL, "0.5", NULL, "1.00000000000001e1000", 0, &context));
    CHECK(beta_fixture("1e-1000", NULL, "1e-100", NULL, "1.00000000000001e1000", 0, &context));
    CHECK(accounting.steps > 0 && accounting.steps < 10000000);
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(beta_fixture("0.5", NULL, "1e300", NULL,
        "1.772453850905516027298167483341145182797549456122387128213807789852911284591032181374950656738544665e-150", 0, &context));
    CHECK(beta_fixture("1e-20", NULL, "1e100", NULL,
        "99999999999999999769.16427503569389900402822671079927281068768482398343061147684050343147695645868258", 0, &context));
    return 1;
}

static int extreme_ratios(void) {
    static const int modes[] = {LMMC_DECIMAL_ROUND_HALF_EVEN,
        LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_CEILING};
    static const char *const logarithms[] = {
        "2.30258509299405e18", "2.30258509299404e18", "2.30258509299405e18"};
    static const char *const beta_half[] = {
        "3.23604318759283e-500000000000000000",
        "3.23604318759283e-500000000000000000",
        "3.23604318759284e-500000000000000000"};
    static const char *const beta_ratio_half[] = {
        "1.77245385090552e-500000000000000000",
        "1.77245385090551e-500000000000000000",
        "1.77245385090552e-500000000000000000"};
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        context.decimal.round = modes[i];
        /* 0 < log(x)-psi(x) < 1/x; log(3*10^E)=log(3)+E*log(10).
           log Gamma(x)=-log(x)+log Gamma(1+x), with -2x<last term<0. */
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "3e999999999999999999", NULL,
            logarithms[i], 0, &context));
        CHECK(fixture(LMMC_NUMERIC_DIGAMMA, "9.99999999999999999e999999999999999999", "1",
            logarithms[i], 0, &context));
        CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1e-999999999999999999", "1e1000",
            logarithms[i], 0, &context));
        /* B(1/2,b) lies strictly between sqrt(pi/b) and
           sqrt(pi/b)*exp(9/(4*b)); sqrt(pi/30)=.323604318759283209... . */
        CHECK(beta_fixture("0.5", NULL, "3e999999999999999999", NULL,
            beta_half[i], 0, &context));
        CHECK(beta_fixture("0.5", NULL, "9.99999999999999999e999999999999999999", "1",
            beta_ratio_half[i], 0, &context));
        result = beta("2", NULL, "3e999999999999999999", NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK((result.status & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT |
            LMMC_DECIMAL_ROUNDED)) == (LMMC_DECIMAL_UNDERFLOW |
            LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        CHECK(!(result.status & LMMC_DECIMAL_OVERFLOW));
        result = beta("9.99999999999999999e999999999999999999", "1",
            "9.99999999999999999e999999999999999999", "1", &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK((result.status & LMMC_DECIMAL_UNDERFLOW) && !(result.status & LMMC_DECIMAL_OVERFLOW));
        result = evaluate(LMMC_NUMERIC_GAMMA, "1e-999999999999999999", "1e1000", &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK((result.status & LMMC_DECIMAL_OVERFLOW) && !(result.status & LMMC_DECIMAL_UNDERFLOW));
        result = evaluate(LMMC_NUMERIC_DIGAMMA, "1e-999999999999999999", "1e1000", &context);
        CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
        CHECK((result.status & LMMC_DECIMAL_OVERFLOW) && !(result.status & LMMC_DECIMAL_UNDERFLOW));
    }
    CHECK(lmmc_numeric_context_init(&context, 25));
    CHECK(fixture(LMMC_NUMERIC_LOG_GAMMA, "1e-999999999999999999", "1e1000",
        "2302585092994047984.300499", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 1));
    context.max_coefficient_bits = 32;
    CHECK(beta_fixture("2", NULL, "2", NULL, "0.2", 0, &context));
    CHECK(beta_fixture("2", "1", "2", NULL, "0.2", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.max_coefficient_bits = 128;
    /* B(2,b)=1/[b(b+1)], strictly below b^-2 by less than b^-3. */
    CHECK(beta_fixture("2", NULL, "1e30", NULL, "1e-60", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(beta_fixture("2", NULL, "1e30", NULL, "9.99999999999999e-61", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(beta_fixture("2", NULL, "1e30", NULL, "1e-60", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(beta_fixture("1", "3e999999999999999999", "1", "3e999999999999999999",
        "5.99999999999999e999999999999999999", 0, &context));
    CHECK(beta_fixture("1", "3e999999999999999999", "3e999999999999999999", NULL,
        "2.99999999999999e999999999999999999", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(beta_fixture("1", "3e999999999999999999", "1", "3e999999999999999999",
        "6e999999999999999999", 0, &context));
    CHECK(beta_fixture("1", "3e999999999999999999", "3e999999999999999999", NULL,
        "3e999999999999999999", 0, &context));
    result = beta("1e-999999999999999999", "1e1000", "0.5", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
    CHECK((result.status & LMMC_DECIMAL_OVERFLOW) && !(result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = evaluate(LMMC_NUMERIC_LOG_GAMMA, "1e-999999999999999999", "1e1000", &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.value);
    CHECK((result.status & LMMC_DECIMAL_OVERFLOW) && !(result.status & LMMC_DECIMAL_UNDERFLOW));
    return 1;
}

static int failures(void) {
    static const char *const invalid[] = {"0", "-0", "-1", "Infinity", "NaN"};
    static const lmmc_numeric_function_t functions[] = {LMMC_NUMERIC_GAMMA, LMMC_NUMERIC_LOG_GAMMA, LMMC_NUMERIC_DIGAMMA};
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    size_t i, j;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        for (j = 0; j < sizeof(functions) / sizeof(functions[0]); ++j) {
            result = evaluate(functions[j], invalid[i], NULL, &context);
            CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
        }
        result = beta(invalid[i], NULL, "2", NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
        result = beta("2", NULL, invalid[i], NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    }
    result = evaluate(LMMC_NUMERIC_GAMMA, "-18", "6", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_DIGAMMA, "-18", "6", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = beta("1", "0", "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.value);
    result = beta("1e300", NULL, "1e300", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    result = beta("1e300", NULL, "1e300", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    context.max_coefficient_bits = 2;
    result = evaluate(LMMC_NUMERIC_GAMMA, "1.25", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    result = beta("2.5", NULL, "3.25", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.value);
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = evaluate(LMMC_NUMERIC_GAMMA, "10", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_OVERFLOW) && !result.value);
    result = beta("100", NULL, "100", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW) && !result.value);
    result = beta("1e-1000", NULL, "1e-1000", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_OVERFLOW) && !result.value);
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1.25", NULL, "0.906402477055477", 0, &context));
    CHECK(beta_fixture("2.5", NULL, "3.25", NULL, "0.0430139311708892", 0, &context));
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

static int fault_case(lmmc_numeric_function_t function, int use_beta) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *a = number("1"), *da = number("3"), *b = number("3.25");
    lmmc_numeric_real_view_t left = {a, da}, right = {b, NULL};
    const uint64_t before_a = lmmc_decimal_hash_representation(a);
    const uint64_t before_da = lmmc_decimal_hash_representation(da);
    const uint64_t before_b = lmmc_decimal_hash_representation(b);
    lmmc_numeric_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0, 0};
    size_t allocations, calls, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    result = use_beta ? lmmc_numeric_beta_q(left, right, &context) : lmmc_numeric_real_q(function, left, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && state.live && accounting.steps);
    allocations = state.calls;
    calls = accounting.calls;
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    for (i = 1; i <= allocations; i += allocations - i <= 8 ? 1 : (allocations - i - 8) / 8 + 1) {
        state.calls = 0;
        state.fail_at = i;
        result = use_beta ? lmmc_numeric_beta_q(left, right, &context) : lmmc_numeric_real_q(function, left, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.value && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 1; i <= calls; i += calls - i <= 8 ? 1 : (calls - i - 8) / 8 + 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = use_beta ? lmmc_numeric_beta_q(left, right, &context) : lmmc_numeric_real_q(function, left, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && state.live == 0);
    }
    accounting.stop_at = 0;
    result = use_beta ? lmmc_numeric_beta_q(left, right, &context) : lmmc_numeric_real_q(function, left, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value);
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    CHECK(lmmc_decimal_hash_representation(a) == before_a);
    CHECK(lmmc_decimal_hash_representation(da) == before_da);
    CHECK(lmmc_decimal_hash_representation(b) == before_b);
    lmmc_decimal_delete(a);
    lmmc_decimal_delete(da);
    lmmc_decimal_delete(b);
    return 1;
}

/* mpmath 1.3, 165 decimal digits, rounded once to the requested precision. */
static int exponential_integrals(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_EI, "2", NULL,
        "4.954234356001890163379505130227035275518053562420042054527095254570707913298407190883096971852850163", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_E1, "2", NULL,
        "0.04890051070806111956723983522804952231449218496302311632732287371169292871415219127926896100745164177", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_CI, "2", NULL,
        "0.4229808287748649956985651531982558941357377563061876881101624557656023036996416214224698023378797897", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LI, "2", NULL,
        "1.045163780117492784844588889194613136522615578151201575832909144075013205210359530172717405626383356", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 25));
    CHECK(fixture(LMMC_NUMERIC_EI, "-1", NULL, "-0.2193839343955202736771638", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LI, "1", "2", "-0.3786710430610879767272072", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EI, "0.372507410781366634461991866580119133535689497771654", NULL,
                  "-2.00871963671118695854436e-52", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LI, "1.0000000000000000000000000000000000000000000000000000001", NULL,
                  "-126.064964449770979760383", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_E1, "100", NULL, "3.683597761682032180235193e-46", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_E1, "100000", NULL, "3.562913936526288563559512e-43435", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EI, "100000", NULL, "2.806691427621076953289199e43424", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_CI, "100000", NULL, "3.575879157293513569033318e-7", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_E1, "2", NULL, "0.04890051070806111956723983", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_E1, "2", NULL, "0.04890051070806111956723984", 0, &context));
    result = evaluate(LMMC_NUMERIC_EI, "0", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_E1, "-1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_CI, "-1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_LI, "3", "3", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    result = evaluate(LMMC_NUMERIC_LI, "0", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    if (argc == 3 && strcmp(argv[1], "references") == 0) {
        const int precision = atoi(argv[2]);
        if (precision != 15 && precision != 100) return 1;
        return references(precision) ? 0 : 1;
    }
    if (argc == 3 && strcmp(argv[1], "fault") == 0) {
        const lmmc_numeric_function_t functions[] = {
            LMMC_NUMERIC_GAMMA, LMMC_NUMERIC_LOG_GAMMA, LMMC_NUMERIC_DIGAMMA, LMMC_NUMERIC_GAMMA};
        const int index = atoi(argv[2]);
        if (index < 0 || index > 3) return 1;
        return fault_case(functions[index], index == 3) ? 0 : 1;
    }
    if (argc == 2) {
        if (strcmp(argv[1], "exact_and_rounding") == 0) return exact_and_rounding() ? 0 : 1;
        if (strcmp(argv[1], "integrals_and_zeta") == 0) return integrals_and_zeta() ? 0 : 1;
        if (strcmp(argv[1], "exponential_integrals") == 0) return exponential_integrals() ? 0 : 1;
        if (strcmp(argv[1], "recurrence") == 0) return recurrence() ? 0 : 1;
        if (strcmp(argv[1], "extremes") == 0) return extremes() ? 0 : 1;
        if (strcmp(argv[1], "extreme_ratios") == 0) return extreme_ratios() ? 0 : 1;
        if (strcmp(argv[1], "failures") == 0) return failures() ? 0 : 1;
    }
    if (argc != 1) return 1;
    return references(0) && exact_and_rounding() && integrals_and_zeta() && exponential_integrals() &&
        recurrence() && extremes() && extreme_ratios() && failures() &&
        fault_case(LMMC_NUMERIC_GAMMA, 0) && fault_case(LMMC_NUMERIC_LOG_GAMMA, 0) &&
        fault_case(LMMC_NUMERIC_DIGAMMA, 0) && fault_case(LMMC_NUMERIC_GAMMA, 1) ? 0 : 1;
}
