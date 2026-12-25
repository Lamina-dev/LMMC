#include <lmmc/numeric.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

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

static int equal(const lmmc_decimal_t *value, const char *text) {
    lmmc_decimal_t *expected = number(text);
    uint32_t status = 0;
    int order = 2;
    const int ok = value && lmmc_decimal_order_q(&order, value, expected, &status);
    const int sign = value && lmmc_decimal_sign(value) == lmmc_decimal_sign(expected);
    lmmc_decimal_delete(expected);
    return ok && sign && status == 0 && order == 0;
}

static void release(lmmc_numeric_complex_result_t result) {
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
}

static lmmc_numeric_complex_result_t evaluate(lmmc_numeric_function_t function,
    const char *xn, const char *xd, const char *yn, const char *yd,
    const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *a = number(xn), *b = xd ? number(xd) : NULL;
    lmmc_decimal_t *c = number(yn), *d = yd ? number(yd) : NULL;
    lmmc_numeric_real_view_t x = {a, b}, y = {c, d};
    lmmc_numeric_complex_result_t result = lmmc_numeric_complex_q(function, x, y, context);
    lmmc_decimal_delete(a); lmmc_decimal_delete(b);
    lmmc_decimal_delete(c); lmmc_decimal_delete(d);
    return result;
}

static int fixture(lmmc_numeric_function_t function, const char *xn, const char *xd,
    const char *yn, const char *yd, const char *re, const char *im, int exact,
    const lmmc_numeric_context_t *context) {
    lmmc_numeric_complex_result_t result = evaluate(function, xn, xd, yn, yd, context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(equal(result.real, re) && equal(result.imaginary, im));
    CHECK(exact ? result.status == 0 : result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    release(result);
    return 1;
}

/* Independent 380-digit Python Decimal calculation, rounded once to 200.
 * sin/cos use their factorial series; atan uses its alternating series after
 * a half-angle reduction, with the first omitted term below 1e-370.
 * pi=16 atan(1/5)-4 atan(1/239). Decimal exp/ln/sqrt supply the other
 * real operations. At z=1/3+2i/5, asin uses the two focal distances;
 * atan uses atan(2x/(1-x*x-y*y))/2 and log of the squared-distance ratio/4.
 * None of these fixtures is within 1e-200 of a p15/p100 rounding boundary. */
static const char *const reference[10][2] = {
    {"0.35372114691838037738661242720119996483162833993788853979813703614837011519182762616504786807858815861870529995554315253943455732791806772274450837459141419611289282275716815788144068402604438672252635", "0.38814326348230476881682740988712761798387087976405349211334898618446613554606166739645126151213500678958092699072661358932978050133972449870185607558482338065223073484211405573518039300687571434358317"},
    {"1.0215668472376968552877664014997590339918846657224650962056303682087172612796474276901754652047473701854683450748911271469768586350248075794601051826211659827193086859851312286514388473972161356599213", "-0.13439598269936656224823157408619788534471622251595908742696169676515268811804338724954479724820512946624427694586056891743718075535218203917987583522365726401816201982779615359642642501988412825936439"},
    {"1.2854441674925706142122386175940446727914148351775361696433436557871981920353159097771939140687945937940165853292982679727821295198002685069667678560978939384023472537072800771224732238823404568916982", "0.54347707708238065268036131357391582047917807475004544305809133484917589768995205033615918499104329481192868319353663947513202566305626288479283060385188093288114245131174014614161213028728663429734260"},
    {"-0.65261326901555444162031001843590597101525104055063664217865040190195337750379236591103502985685981307619988596635714334310937954008629126598875474959118344391923810122981158832202136440190385475022389", "0.87605805059819342311404752112834133907534524616033200346065614838499036421440249273777844066131051887577787762989587333911386322836104966685177384879932551761643321562456637965561423934812109809329343"},
    {"-0.28342634155029772513841475165196160780024960417188521748426370733943534850937410945761392134523728558574612009095828704798766470138191340699126301863502555929456343728863579636397122259256542570416495", "0.38046717720171518756023205571910718697875955126094714059990707514027885253092767800112356977115422233484083667444316409986446785980366207459212754140306400598667739568055044967246374953339662956913042"},
    {"0.65345873820021858602613861009767162478747919178938584622916307345252090271448018055629423394490339843817765171669912546402805263544604777746936018016301394158598426724208642236332694334791581470462801", "0.30606370120758926711343464308967029266122208927290283282182480146111740931066478510767508102972327520626857208215351298441498449078873888733331626331848581885250064600389566869879747710351823373491109"},
    {"0.52068331172711029294198151571727342757122034244323755334514958401271903926244847029502887015113365967872677564782715416543096949005541672939724794616228502370971715777506651214743453775924926089276871", "0"},
    {"0.31234425363614150148466076137758148637750266148946122918850023107149197457426346969829434853360400814647715392693290213830592809427465388938973229240558212918413479423047941853476260719725780521889304", "0.40885153794317014660891239970492788360851405327369768800458933704107602614509334046353404244784040954706571898989691422850767281454392738751288391407215826563130691450973561598603724560299626859185521"},
    {"1.2584520731587551177466609302621699557210820381980916812989720650824162285688410296157230641374545258445968893297082511852409942105006372264729474116586584295410072571204898420180172151142166722462979", "-0.40885153794317014660891239970492788360851405327369768800458933704107602614509334046353404244784040954706571898989691422850767281454392738751288391407215826563130691450973561598603724560299626859185521"},
    {"0.37042084263061919165505632339519694563056637677538122646000377332950521944869816286169642917286547992110419678841545496274063771028972406745162819311846660581758263826893269445779738777365841107017121", "0.37018663500339468278943893390995742705724952438742457617376066065781546643020873716691305676143692338457600472398172899614974996946208908851980914774436486739503355839721325791805688507800511467321784"},
};

static int rounded_reference(const lmmc_decimal_t *value, const char *text,
                             const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *expected = number(text);
    lmmc_decimal_context_t target = context->decimal;
    uint32_t status = 0;
    int order = 2;
    CHECK(lmmc_decimal_finalize_q(expected, expected, &target, &status));
    status = 0;
    CHECK(lmmc_decimal_order_q(&order, value, expected, &status));
    CHECK(order == 0 && status == 0 && lmmc_decimal_sign(value) == lmmc_decimal_sign(expected));
    lmmc_decimal_delete(expected);
    return 1;
}

static int references(int selected_precision, int selected_function) {
    static const int precisions[] = {15, 100, 200};
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    lmmc_numeric_context_t context;
    size_t i, j;
    int f;
    for (i = 0; i != 3; ++i) {
        if (selected_precision && precisions[i] != selected_precision) continue;
        CHECK(lmmc_numeric_context_init(&context, precisions[i]));
        for (f = LMMC_NUMERIC_SIN; f <= LMMC_NUMERIC_ATAN; ++f) {
            if (selected_function >= 0 && f != selected_function) continue;
            lmmc_numeric_complex_result_t result = evaluate((lmmc_numeric_function_t)f, "1", "3", "2", "5", &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            CHECK(rounded_reference(result.real, reference[f][0], &context));
            CHECK(rounded_reference(result.imaginary, reference[f][1], &context));
            CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
            release(result);
        }
    }
    if (selected_precision && selected_precision != 1) return 1;
    CHECK(lmmc_numeric_context_init(&context, 1));
    for (j = 0; j != sizeof(modes) / sizeof(modes[0]); ++j) {
        context.decimal.round = modes[j];
        for (f = LMMC_NUMERIC_SIN; f <= LMMC_NUMERIC_ATAN; ++f) {
            if (selected_function >= 0 && f != selected_function) continue;
            lmmc_numeric_complex_result_t result = evaluate((lmmc_numeric_function_t)f, "1", "3", "2", "5", &context);
            CHECK(result.code == LMMC_NUMERIC_OK);
            CHECK(rounded_reference(result.real, reference[f][0], &context));
            CHECK(rounded_reference(result.imaginary, reference[f][1], &context));
            release(result);
        }
        if (selected_function < 0 || selected_function == LMMC_NUMERIC_ABS)
            CHECK(fixture(LMMC_NUMERIC_ABS, "5", "13", "12", "13", "1", "0", 1, &context));
        if (selected_function < 0 || selected_function == LMMC_NUMERIC_SQRT)
            CHECK(fixture(LMMC_NUMERIC_SQRT, "3", NULL, "4", NULL, "2", "1", 1, &context));
    }
    return 1;
}

static int exact_components(void) {
    static const int modes[] = {LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_CEILING,
                               LMMC_DECIMAL_ROUND_HALF_EVEN};
    lmmc_numeric_context_t context;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i != 3; ++i) {
        lmmc_numeric_complex_result_t result;
        context.decimal.round = modes[i];
        CHECK(fixture(LMMC_NUMERIC_ABS, "5", "13", "12", "13", "1", "0", 1, &context));
        CHECK(fixture(LMMC_NUMERIC_SQRT, "3", "25", "4", "25", "0.4", "0.2", 1, &context));
        CHECK(fixture(LMMC_NUMERIC_SQRT, "-3", NULL, "-4", NULL, "1", "-2", 1, &context));
        result = evaluate(LMMC_NUMERIC_LN, "3", "5", "4", "5", &context);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, "0"));
        CHECK(equal(result.imaginary, i == 1 ? "0.927295218001613" : "0.927295218001612"));
        release(result);
        result = evaluate(LMMC_NUMERIC_LOG10, "1", NULL, "3", NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, "0.5"));
        CHECK(equal(result.imaginary, i == 0 ? "0.542453686597146" : "0.542453686597147"));
        release(result);
    }
    CHECK(lmmc_numeric_context_init(&context, 2));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "1", NULL, "1.875", NULL, "1.2", "0.75", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_HALF_UP;
    CHECK(fixture(LMMC_NUMERIC_SQRT, "1", NULL, "1.875", NULL, "1.3", "0.75", 0, &context));
    return 1;
}

static int cuts_and_axes(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "-1", NULL, "-0", NULL, "0", "-1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "-1", NULL, "0", NULL, "0", "1", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "-0", NULL, "-0", NULL, "0", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_LN, "-1", NULL, "-0", NULL, "0", "-3.14159265358979", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LN, "-1", NULL, "0", NULL, "0", "3.14159265358979", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LN, "1", NULL, "-0", NULL, "0", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "2", NULL, "-0", NULL, "1.57079632679490", "-1.31695789692482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "-2", NULL, "0", NULL, "-1.57079632679490", "1.31695789692482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "-2", NULL, "-0", NULL, "3.14159265358979", "1.31695789692482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "1", NULL, "-0", NULL, "0", "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "0", NULL, "2", NULL, "1.57079632679490", "0.549306144334055", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-0", NULL, "2", NULL, "-1.57079632679490", "0.549306144334055", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-0", NULL, "-2", NULL, "-1.57079632679490", "-0.549306144334055", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000", NULL, "2", NULL, "1.57079632679490", "0.549306144334055", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-1e-1000", NULL, "2", NULL, "-1.57079632679490", "0.549306144334055", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "2", NULL, "1e-1000", NULL, "1.57079632679490", "1.31695789692482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "2", NULL, "-1e-1000", NULL, "1.57079632679490", "-1.31695789692482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SIN, "-0", NULL, "-0", NULL, "-0", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_COS, "0", NULL, "0", NULL, "1", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_COS, "-0", NULL, "0", NULL, "1", "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_COS, "-0", NULL, "-0", NULL, "1", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_COS, "4", NULL, "0", NULL, "-0.653643620863612", "0", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SIN, "2", NULL, "0", NULL, "0.909297426825682", "-0", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EXP, "-0", NULL, "-0", NULL, "1", "-0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-0", NULL, "-0", NULL, "-0", "-0", 1, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_SQRT, "-1", NULL, "1e-1000", NULL,
                  "5e-1001", "1.00000000000001", 0, &context));
    return 1;
}

static int scales(void) {
    lmmc_numeric_context_t context;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_ABS, "3e1000000", NULL, "4e1000000", NULL, "5e1000000", "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "3e1000000", NULL, "4e1000000", NULL, "2e500000", "1e500000", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "3e-1000000", NULL, "-4e-1000000", NULL, "2e-500000", "-1e-500000", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "1e-900000000000000000", "1e900000000000000000", "0", NULL,
                  "1e-900000000000000000", "0", 1, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "0", NULL, "1e1000000", NULL, "1.57079632679490", "1e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e1000000", NULL, "1e1000000", NULL,
                  "0.785398163397448", "2302586.13271482", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LN, "1", NULL, "1e-1000000", NULL, "5e-2000001", "1e-1000000", 0, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e-1000000", NULL, "1e-1000000", NULL,
                  "1e-1000000", "1.00000000000001e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000000", NULL, "1e-1000000", NULL,
                  "1.00000000000001e-1000000", "1e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SIN, "1e-1000000", NULL, "1e-1000000", NULL,
                  "1.00000000000001e-1000000", "1e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_COS, "1e-1000000", NULL, "1e-1000000", NULL,
                  "1", "-9.99999999999999e-2000001", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EXP, "1e-1000000", NULL, "1e-1000000", NULL,
                  "1.00000000000001", "1.00000000000001e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LN, "1", NULL, "1e-1000000", NULL,
                  "5e-2000001", "1e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "0", NULL, "1e1000000", NULL,
                  "1.57079632679490", "1.00000000000001e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1", NULL, "1e-1800000000000000000", NULL,
                  "1.57079632679490", "1.00000000000001e-900000000000000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "1", NULL, "1e-1800000000000000000", NULL,
                  "1e-900000000000000000", "-1e-900000000000000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EXP, "5e-2000001", NULL, "1e-1000000", NULL,
                  "1", "1.00000000000001e-1000000", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_EXP, "100", NULL, "1e-1000000000000000015", NULL,
                  "2.68811714181614e43", "2.68811714181614e-999999999999999972", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_SIN, "1e-1000000000000000015", NULL, "100", NULL,
                  "1.34405857090807e-999999999999999972", "1.34405857090807e43", 0, &context));
    return 1;
}

static int failures(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_complex_result_t result;
    int f;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (f = LMMC_NUMERIC_LN; f <= LMMC_NUMERIC_LOG10; ++f) {
        result = evaluate((lmmc_numeric_function_t)f, "0", NULL, "-0", NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    }
    result = evaluate(LMMC_NUMERIC_ATAN, "0", NULL, "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = evaluate(LMMC_NUMERIC_ATAN, "-0", NULL, "-3", "3", &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = evaluate(LMMC_NUMERIC_SIN, "Infinity", NULL, "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = evaluate(LMMC_NUMERIC_SIN, "1", "-1", "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.real && !result.imaginary);
    context.max_coefficient_bits = 1;
    result = evaluate(LMMC_NUMERIC_SQRT, "3", NULL, "4", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.real && !result.imaginary);
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.emax = 20;
    result = evaluate(LMMC_NUMERIC_EXP, "100", NULL, "1", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.real && !result.imaginary);
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.decimal.emin = -20;
    result = evaluate(LMMC_NUMERIC_SQRT, "3e-100", NULL, "4e-100", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.real && !result.imaginary);
    CHECK(lmmc_numeric_context_init(&context, 15));
    result = evaluate(LMMC_NUMERIC_ABS, "8e999999999999999999", NULL,
                      "8e999999999999999999", NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.real && !result.imaginary);
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_SQRT, "3", NULL, "4", NULL, "2", "1", 1, &context));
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

static int fault_case(lmmc_numeric_function_t function) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *a = number("1"), *b = number("3"), *c = number("2"), *d = number("5");
    lmmc_numeric_real_view_t x = {a, b}, y = {c, d};
    uint64_t hashes[4] = {lmmc_decimal_hash_representation(a), lmmc_decimal_hash_representation(b),
                         lmmc_decimal_hash_representation(c), lmmc_decimal_hash_representation(d)};
    lmmc_numeric_complex_result_t result;
    heap state = {0, 0, 0};
    work accounting = {0, 0, 0};
    size_t allocations, steps, i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    result = lmmc_numeric_complex_q(function, x, y, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && state.live && accounting.steps);
    allocations = state.calls; steps = accounting.calls;
    release(result);
    CHECK(state.live == 0);
    for (i = 1; i <= allocations; i += allocations - i <= 16 ? 1 : (allocations - i - 16) / 15 + 1) {
        state.calls = 0; state.fail_at = i;
        result = lmmc_numeric_complex_q(function, x, y, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.real && !result.imaginary && !state.live);
    }
    state.fail_at = 0;
    for (i = 1; i <= steps; i += steps - i <= 16 ? 1 : (steps - i - 16) / 15 + 1) {
        accounting.calls = 0; accounting.stop_at = i;
        result = lmmc_numeric_complex_q(function, x, y, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.real && !result.imaginary && !state.live);
    }
    accounting.stop_at = 0;
    result = lmmc_numeric_complex_q(function, x, y, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(rounded_reference(result.real, reference[function][0], &context));
    CHECK(rounded_reference(result.imaginary, reference[function][1], &context));
    release(result);
    CHECK(!state.live);
    CHECK(hashes[0] == lmmc_decimal_hash_representation(a) && hashes[1] == lmmc_decimal_hash_representation(b));
    CHECK(hashes[2] == lmmc_decimal_hash_representation(c) && hashes[3] == lmmc_decimal_hash_representation(d));
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(c); lmmc_decimal_delete(d);
    return 1;
}

static int arguments(void) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *a = number("1"), *b = number("3"), *c = number("2"), *d = number("5");
    lmmc_numeric_real_view_t x = {a, b}, y = {c, d};
    lmmc_numeric_result_t result;
    int p;
    for (p = 15; p <= 100; p += 85) {
        CHECK(lmmc_numeric_context_init(&context, p));
        result = lmmc_numeric_arg_q(x, y, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && rounded_reference(result.value, reference[3][1], &context));
        CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        lmmc_decimal_delete(result.value);
    }
    {
        const char *inputs[][3] = {
            {"2", "0", "0"}, {"2", "-0", "-0"},
            {"-2", "0", "3.14159265358979"}, {"-2", "-0", "-3.14159265358979"},
            {"0", "2", "1.57079632679490"}, {"0", "-2", "-1.57079632679490"},
            {"1e400", "1e400", "0.785398163397448"}
        };
        size_t i;
        CHECK(lmmc_numeric_context_init(&context, 15));
        for (i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
            lmmc_decimal_t *re = number(inputs[i][0]), *im = number(inputs[i][1]);
            const lmmc_numeric_real_view_t real = {re, NULL}, imaginary = {im, NULL};
            result = lmmc_numeric_arg_q(real, imaginary, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && equal(result.value, inputs[i][2]));
            CHECK(i < 2 ? result.status == 0 : result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
            lmmc_decimal_delete(result.value);
            lmmc_decimal_delete(re); lmmc_decimal_delete(im);
        }
    }
    {
        heap state = {0, 0, 0};
        work accounting = {0, 0, 0};
        size_t allocations, steps, i;
        context.allocator.user = &state;
        context.allocator.allocate = allocate;
        context.allocator.deallocate = deallocate;
        context.work_user = &accounting;
        context.charge = charge;
        result = lmmc_numeric_arg_q(x, y, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && rounded_reference(result.value, reference[3][1], &context));
        allocations = state.calls; steps = accounting.calls;
        lmmc_decimal_delete(result.value);
        CHECK(state.live == 0);
        for (i = 1; i <= allocations; i += allocations - i <= 16 ? 1 : (allocations - i - 16) / 15 + 1) {
            state.calls = 0; state.fail_at = i;
            result = lmmc_numeric_arg_q(x, y, &context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.value && state.live == 0);
        }
        state.fail_at = 0;
        for (i = 1; i <= steps; i += steps - i <= 16 ? 1 : (steps - i - 16) / 15 + 1) {
            accounting.calls = 0; accounting.stop_at = i;
            result = lmmc_numeric_arg_q(x, y, &context);
            CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.value && state.live == 0);
        }
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    {
        lmmc_decimal_t *zero = number("0");
        const lmmc_numeric_real_view_t origin = {zero, NULL};
        result = lmmc_numeric_arg_q(origin, origin, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.value);
        lmmc_decimal_delete(zero);
    }
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(c); lmmc_decimal_delete(d);
    return 1;
}

/* mpmath 1.3 at 165 digits. On cuts use the one-sided limit, not the
 * real-valued PV or the library's choice of bank for an exact real. */
static int special(void) {
    static const struct {
        lmmc_numeric_function_t function;
        const char *x, *y, *real, *imaginary;
    } cases[] = {
        {LMMC_NUMERIC_EI, "1", "1", "1.764625985563854068426738", "2.387769851510522419262792"},
        {LMMC_NUMERIC_E1, "1", "1", "0.000281624451981418325509928", "-0.1793245350393589401452841"},
        {LMMC_NUMERIC_E1, "100", "5", "1.216813036376800401301681e-46", "3.472040791584635844437875e-46"},
        {LMMC_NUMERIC_SI, "0.1", "0.1", "0.1001110444217736072906759", "0.09988882224490285753377896"},
        {LMMC_NUMERIC_SI, "0", "-1", "0", "-1.057250875375728514571842"},
        {LMMC_NUMERIC_SI, "1e-50", "1e-50", "1e-50", "1e-50"},
        {LMMC_NUMERIC_CI, "-1", "1", "0.8821721805559363250506141", "2.85434352006983729893536"},
        {LMMC_NUMERIC_LI, "1", "1", "0.6139116692211955085733606", "2.059584214192577631503059"},
        {LMMC_NUMERIC_GAMMA, "-1", "2", "-0.0323612885501927256868232", "0.01122942423463261735043407"},
        {LMMC_NUMERIC_GAMMA, "-3", "1", "-0.04980156681183560427136911", "0.01549498283018106851249551"},
        {LMMC_NUMERIC_DIGAMMA, "-0.5", "0", "0.03648997397857652055902367", "0"},
        {LMMC_NUMERIC_DIGAMMA, "1", "1", "0.09465032062247697727187848", "1.076674047468581174134051"},
        {LMMC_NUMERIC_DIGAMMA, "-3", "1.5", "1.339056914584561609103153", "2.739255000472569250199354"},
        {LMMC_NUMERIC_ERF, "0", "5", "0", "8298273880.676803516146223"},
        {LMMC_NUMERIC_ERFC, "1", "1", "-0.3161512816979476448802711", "-0.1904534692378346862841089"},
        {LMMC_NUMERIC_ERFC, "0", "-2", "1", "18.56480241457555259870429"},
        {LMMC_NUMERIC_ERFC, "6", "1", "5.307799800608041009456991e-17", "2.277635033369248985669327e-17"},
        {LMMC_NUMERIC_ERFC, "20", "3", "3.110430386730125616093721e-172", "-3.004114330822886180305548e-172"},
        {LMMC_NUMERIC_ZETA, "-1", "2", "0.1689156697708344181419553", "-0.07051598890825442300206597"},
        {LMMC_NUMERIC_ZETA, "1", "1e-9", "0.5772156649015328606113573", "-999999999.9999999999271842"},
        {LMMC_NUMERIC_ZETA, "0.5", "14", "0.0222411426099935892462132", "-0.1032581232664500579023631"},
        {LMMC_NUMERIC_ZETA, "1000", "2", "1", "-9.174240261052402400999321e-302"},
        {LMMC_NUMERIC_LAMBERT_W, "1", "1", "0.6569660692304364058739352", "0.325450339413415029989282"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "1", "1", "-0.9869695732212752341482246", "-3.663857003284791987468304"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.01", "0.001", "-6.467086929211228134752616", "-0.1178969330384858964456675"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "1", "0", "-1.533913319793574507919741", "-4.375185153061898385470907"},
        {LMMC_NUMERIC_LAMBERT_W, "-0.2", "1e-36", "-0.259171101819073745056652", "1.749196760921835835527351e-36"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.2", "1e-36", "-2.542641357773526424293806", "-8.24119405641790449618856e-36"},
        {LMMC_NUMERIC_LAMBERT_W, "-0.2", "-1e-36", "-0.259171101819073745056652", "-1.749196760921835835527351e-36"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.2", "-1e-36", "-3.722320484923165253986991", "-7.387230210574593083003917"},
        {LMMC_NUMERIC_LAMBERT_W, "1000", "1000", "5.535896519267195268837775", "0.6657180720800407811329831"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "1000", "1000", "5.291356682445217850093895", "-4.764712010577528869361782"},
        {LMMC_NUMERIC_LAMBERT_W, "-0.3678794411714423215955237701614608674458111310317678345078368", "1e-66",
            "-1", "2.829646986714923623710884e-35"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.3678794411714423215955237701614608674458111310317678345078368", "1e-66",
            "-1", "-2.829646986714923623710884e-35"},
        {LMMC_NUMERIC_ELLIPTIC_K, "1", "1", "1.509236954051272829268316", "0.6251464152026968842701188"},
        {LMMC_NUMERIC_ELLIPTIC_E, "1", "1", "1.283840957898244583129453", "-0.531784336691518627165908"},
        {LMMC_NUMERIC_ELLIPTIC_K, "1", "1e-40", "47.43799622100080429919429", "0.7853981633974483096156608"},
        {LMMC_NUMERIC_EI, "-1", "0", "-0.2193839343955202736771638", "3.141592653589793238462643"},
        {LMMC_NUMERIC_EI, "-1", "-0", "-0.2193839343955202736771638", "-3.141592653589793238462643"},
        {LMMC_NUMERIC_E1, "-1", "0", "-1.895117816355936755466521", "-3.141592653589793238462643"},
        {LMMC_NUMERIC_E1, "-1", "-0", "-1.895117816355936755466521", "3.141592653589793238462643"},
        {LMMC_NUMERIC_CI, "-1", "-0", "0.3374039229009681346626462", "-3.141592653589793238462643"},
        {LMMC_NUMERIC_LI, "0.5", "0", "-0.3786710430610879767272072", "3.141592653589793238462643"},
        {LMMC_NUMERIC_LI, "-1", "-0", "0.07366791204642548599010097", "-3.422733378777362789592375"},
        {LMMC_NUMERIC_LAMBERT_W, "-1", "-0", "-0.3181315052047641353126543", "-1.337235701430689408901162"},
        {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1", "-0", "-2.062277729598283884978487", "-7.588631178472512622568924"},
        {LMMC_NUMERIC_ELLIPTIC_K, "2", "0", "1.31102877714605990523242", "1.31102877714605990523242"},
        {LMMC_NUMERIC_ELLIPTIC_K, "2", "-0", "1.31102877714605990523242", "-1.31102877714605990523242"},
        {LMMC_NUMERIC_ELLIPTIC_E, "2", "0", "0.5990701173677961037199612", "-0.5990701173677961037199612"},
        {LMMC_NUMERIC_ELLIPTIC_E, "2", "-0", "0.5990701173677961037199612", "0.5990701173677961037199612"}
    };
    static const struct { lmmc_numeric_function_t function; const char *x; } poles[] = {
        {LMMC_NUMERIC_GAMMA, "-2"}, {LMMC_NUMERIC_ZETA, "1"}, {LMMC_NUMERIC_EI, "0"},
        {LMMC_NUMERIC_DIGAMMA, "-3"},
        {LMMC_NUMERIC_E1, "0"}, {LMMC_NUMERIC_CI, "0"}, {LMMC_NUMERIC_LI, "0"},
        {LMMC_NUMERIC_LI, "1"}, {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "0"}, {LMMC_NUMERIC_ELLIPTIC_K, "1"}
    };
    lmmc_numeric_context_t context;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 25));
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        if (!fixture(cases[i].function, cases[i].x, NULL, cases[i].y, NULL,
                     cases[i].real, cases[i].imaginary, 0, &context)) {
            fprintf(stderr, "special case %zu\n", i);
            return 0;
        }
    }
    for (i = 0; i < sizeof(poles) / sizeof(poles[0]); ++i) {
        lmmc_numeric_complex_result_t result = evaluate(poles[i].function, poles[i].x, NULL, "0", NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    }
    for (i = LMMC_NUMERIC_ERF; i <= LMMC_NUMERIC_LI; ++i) {
        if (i == LMMC_NUMERIC_LOG_GAMMA) continue;
        work accounting = {0, 120, 0};
        context.charge = charge;
        context.work_user = &accounting;
        lmmc_numeric_complex_result_t result = evaluate((lmmc_numeric_function_t)i, "1", "3", "2", "5", &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.real && !result.imaginary);
    }
    context.charge = NULL;
    context.work_user = NULL;
    CHECK(fixture(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1", "10", "0", NULL,
                  "-3.577152063957297218409392", "-0", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-1", "10", "-0", NULL,
                  "-4.449098178700889864086716", "-7.307060789217608631014417", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_E1, "1", "3", "2", "3",
                  "0.1118554570953925337090154", "-0.5528931367640526780094287", 0, &context));
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i <= 1; ++i) {
        lmmc_decimal_t *x = number("-0.367879441171442334024277442949824035167694091796875");
        lmmc_numeric_complex_result_t result = lmmc_numeric_real_principal_q(
            i ? LMMC_NUMERIC_LAMBERT_W_MINUS_ONE : LMMC_NUMERIC_LAMBERT_W,
            (lmmc_numeric_real_view_t){x, NULL}, &context);
        lmmc_decimal_delete(x);
        CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, "-1"));
        CHECK(equal(result.imaginary, i ? "-8.22007971483662e-9" : "8.22007971483662e-9"));
        release(result);
    }
    CHECK(lmmc_numeric_context_init(&context, 100));
    CHECK(fixture(LMMC_NUMERIC_SI, "1", NULL, "1", NULL,
        "1.104222658235581739558753969850167529521414121894665247941707952040589743278928710193367016496981375",
        "0.8824538050079177433761240446949484484202730675303232627058793080290918425414783551917728559240516168", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ERF, "1", NULL, "1", NULL,
        "1.316151281697947644880271080243670369027706529252016378147339762622543139210274187678640989140299866",
        "0.1904534692378346862841088619691624424377773097507147313458981700299831323078068298654087440735029141", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_GAMMA, "1", NULL, "1", NULL,
        "0.4980156681183560427136911174621980919529629675876500928926429549984583004359819345078945042826705814",
        "-0.1549498283018106851249551304838866051958796520793249302658802767988608014911385390129513664794630707", 0, &context));
    CHECK(fixture(LMMC_NUMERIC_ZETA, "1", NULL, "1", NULL,
        "0.5821580597520036481994631679142592018779893168265346457211022746866661796063967899266992413081839624",
        "-0.9268485643308070765364243139175007740534548938739434276848714163104334458604080155231113449941313334", 0, &context));
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    int f;
    if (argc == 4 && strcmp(argv[1], "references") == 0) {
        const int precision = atoi(argv[2]), function = atoi(argv[3]);
        if ((precision != 1 && precision != 15 && precision != 100 && precision != 200) ||
            function < LMMC_NUMERIC_SIN || function > LMMC_NUMERIC_ATAN) return 1;
        return references(precision, function) ? 0 : 1;
    }
    if (argc == 3 && strcmp(argv[1], "fault") == 0) {
        f = atoi(argv[2]);
        if (f < LMMC_NUMERIC_SIN || f > LMMC_NUMERIC_ATAN) return 1;
        return fault_case((lmmc_numeric_function_t)f) ? 0 : 1;
    }
    if (argc == 2) {
        if (strcmp(argv[1], "exact_components") == 0) return exact_components() ? 0 : 1;
        if (strcmp(argv[1], "cuts_and_axes") == 0) return cuts_and_axes() ? 0 : 1;
        if (strcmp(argv[1], "scales") == 0) return scales() ? 0 : 1;
        if (strcmp(argv[1], "failures") == 0) return failures() ? 0 : 1;
        if (strcmp(argv[1], "arguments") == 0) return arguments() ? 0 : 1;
        if (strcmp(argv[1], "special") == 0) return special() ? 0 : 1;
    }
    if (argc != 1) return 1;
    if (!references(0, -1) || !exact_components() || !cuts_and_axes() || !scales() ||
        !failures() || !arguments() || !special()) return 1;
    for (f = LMMC_NUMERIC_SIN; f <= LMMC_NUMERIC_ATAN; ++f)
        if (!fault_case((lmmc_numeric_function_t)f)) return 1;
    return 0;
}
