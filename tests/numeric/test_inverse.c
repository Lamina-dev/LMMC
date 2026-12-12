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

static lmmc_numeric_complex_result_t evaluate(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t input, int principal, const lmmc_numeric_context_t *context) {
    if (principal) return lmmc_numeric_real_principal_q(function, input, context);
    {
        lmmc_numeric_result_t value = lmmc_numeric_real_q(function, input, context);
        lmmc_numeric_complex_result_t result = {value.code, value.status, value.value, NULL};
        return result;
    }
}

static lmmc_numeric_complex_result_t inverse(lmmc_numeric_function_t function,
    const char *n, const char *d, int principal, const lmmc_numeric_context_t *context) {
    lmmc_decimal_t *numerator = number(n), *denominator = d ? number(d) : NULL;
    lmmc_numeric_real_view_t input = {numerator, denominator};
    lmmc_numeric_complex_result_t result = evaluate(function, input, principal, context);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return result;
}

static int fixture(lmmc_numeric_function_t function, const char *n, const char *d,
    const char *re, const char *im, const lmmc_numeric_context_t *context) {
    lmmc_numeric_complex_result_t result = inverse(function, n, d, im != NULL, context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, re));
    CHECK(im ? equal(result.imaginary, im) : !result.imaginary);
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    return 1;
}

static int references(void) {
    /* Independent Decimal fixtures at 360 digits (no host binary arithmetic).
     * pi=16*atan(1/5)-4*atan(1/239); atan uses its alternating power series.
     * asin uses t[0]=x, t[n+1]/t[n]=x^2*(2n+1)^2/(2(n+1)(2n+3)).
     * At x=1/3 the omitted tail is <2 times the first omitted term, <2e-350.
     * acos=pi/2-asin; acosh(2)=ln(2+sqrt(3)). Round once to 15/100/200 digits.
     * Near-one fixtures use 2*atan(sqrt(delta/(2-delta))) and
     * ln(1+delta+sqrt(delta*(2+delta))), delta=1e-100. */
    static const int precision[] = {15, 100, 200};
    static const char *const asin_third[] = {
        "0.339836909454122",
        "0.3398369094541219370963925133917640663882446903324580714319239624899158886648484114607657925001976129",
        "0.33983690945412193709639251339176406638824469033245807143192396248991588866484841146076579250019761285212976380740229447415239357568680602568341615726052908549504179057182998948256011154472294760621975"};
    static const char *const acos_third[] = {
        "1.23095941734077",
        "1.230959417340774682134929178247987375710340009355094839055548333663992314478256087853251620170860921",
        "1.2309594173407746821349291782479873757103400093550948390555483336639923144782560878532516201708609211389442794492388588493945287290884850901792635468037114732301002607791392710702197107667515298589712"};
    static const char *const atan_third[] = {
        "0.321750554396642",
        "0.3217505543966421934014046143586613190207552955576561914328030593567562374058105443564084223506413744",
        "0.32175055439664219340140461435866131902075529555765619143280305935675623740581054435640842235064137443900716937712973914826764297076263440245980928208801465864323475951060452874388715516781143321574160"};
    static const char *const half_pi[] = {
        "1.57079632679490",
        "1.570796326794896619231321691639751442098584699687552910487472296153908203143104499314017412671058534",
        "1.5707963267948966192313216916397514420985846996875529104874722961539082031431044993140174126710585339910740432566411533235469223047752911158626797040642405587251420513509692605527798223114744774651910"};
    static const char *const acosh_two[] = {
        "1.31695789692482",
        "1.316957896924816708625046347307968444026981971467516479768472256920460185416443976074219013450101784",
        "1.3169578969248167086250463473079684440269819714675164797684722569204601854164439760742190134501017835564654365656049793198098168621063715327267633457099206769058311287762569581704704373368637119409557"};
    lmmc_numeric_context_t context;
    size_t i;
    char inside[103], outside[103], numerator[101];
    inside[0] = '0'; inside[1] = '.';
    memset(inside + 2, '9', 100); inside[102] = '\0';
    outside[0] = '1'; outside[1] = '.';
    memset(outside + 2, '0', 99); outside[101] = '1'; outside[102] = '\0';
    memset(numerator, '9', 100); numerator[100] = '\0';
    for (i = 0; i != 3; ++i) {
        CHECK(lmmc_numeric_context_init(&context, precision[i]));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "1", "3", asin_third[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ACOS, "1", "3", acos_third[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "1", "3", atan_third[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "1", NULL, half_pi[i], "0", &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "2", NULL, half_pi[i], acosh_two[i], &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "Infinity", NULL, half_pi[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "Infinity", "3", half_pi[i], "0", &context));
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(fixture(LMMC_NUMERIC_ACOS, inside, NULL, "1.41421356237310e-50", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, numerator, "1e100", "1.41421356237310e-50", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, outside, NULL, "1.57079632679490", "1.41421356237310e-50", &context));
    CHECK(lmmc_numeric_context_init(&context, 200));
    CHECK(fixture(LMMC_NUMERIC_ACOS, inside, NULL,
        "1.4142135623730950488016887242096980785696718753769480731766797379907324784621070388503875343276415727467989592506880890982722420909315545340580537919078364412188871491836095799400252742543822347909179e-50", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, outside, NULL, half_pi[2],
        "1.4142135623730950488016887242096980785696718753769480731766797379907324784621070388503875343276415727232287332111365049515774300207699198912301892022920352216075581826714016055715746267479233293302250e-50", &context));
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.max_coefficient_bits = 256;
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e1000000", "3", "1.57079632679490", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-1e900000000000000000", "3", "-1.57079632679490", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000000", NULL, "1e-1000000", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e-1000000", "3", "3.33333333333333e-1000001", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000000", "3", "3.33333333333333e-1000001", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e1000000", NULL, "1.57079632679490", "2302585.78614123", &context));
    return 1;
}

static int branches_and_rounding(void) {
    static const int modes[] = {LMMC_DECIMAL_ROUND_UP, LMMC_DECIMAL_ROUND_DOWN,
        LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_HALF_UP,
        LMMC_DECIMAL_ROUND_HALF_DOWN, LMMC_DECIMAL_ROUND_HALF_EVEN, LMMC_DECIMAL_ROUND_05UP,
        LMMC_DECIMAL_ROUND_TRUNC};
    static const char *const positive[] = {"0.4", "0.3", "0.4", "0.3", "0.3", "0.3", "0.3", "0.3", "0.3"};
    static const char *const negative[] = {"-0.4", "-0.3", "-0.3", "-0.4", "-0.3", "-0.3", "-0.3", "-0.3", "-0.3"};
    static const char *const half_pi[] = {"2", "1", "2", "1", "2", "2", "2", "1", "1"};
    static const char *const acosh_two[] = {"2", "1", "2", "1", "1", "1", "1", "1", "1"};
    static const char *const negative_acosh[] = {"-2", "-1", "-1", "-2", "-1", "-1", "-1", "-1", "-1"};
    lmmc_numeric_context_t context;
    lmmc_numeric_complex_result_t result;
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 1));
    for (i = 0; i != sizeof(modes) / sizeof(modes[0]); ++i) {
        char expected[32];
        context.decimal.round = modes[i];
        CHECK(fixture(LMMC_NUMERIC_ATAN, "1", "3", positive[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "-1", "3", negative[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "1", "3", positive[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "-1", "3", negative[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ACOS, "1", "3", acosh_two[i], NULL, &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "2", NULL, half_pi[i], acosh_two[i], &context));
        CHECK(fixture(LMMC_NUMERIC_ACOS, "2", NULL, "0", negative_acosh[i], &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "Infinity", NULL, half_pi[i], "0", &context));
        CHECK(fixture(LMMC_NUMERIC_ASIN, "-0", "3", "-0", "0", &context));
        CHECK(fixture(LMMC_NUMERIC_ATAN, "-0", NULL, "-0", "0", &context));
        CHECK(fixture(LMMC_NUMERIC_ACOS, "1", NULL, "0", "-0", &context));
        /* The exact answer lies on opposite sides of a decimal half tie;
         * its correction is far below any fixed working guard precision. */
        snprintf(expected, sizeof(expected), "%se-1000000", acosh_two[i]);
        CHECK(fixture(LMMC_NUMERIC_ATAN, "1.5e-1000000", NULL, expected, NULL, &context));
        snprintf(expected, sizeof(expected), "%se-1000000", half_pi[i]);
        CHECK(fixture(LMMC_NUMERIC_ASIN, "1.5e-1000000", NULL, expected, NULL, &context));
    }
    CHECK(lmmc_numeric_context_init(&context, 15));
    /* Historical evaluator: expr_complex_evaluation.cpp creates z(real,+0)
     * and calls std::asin/acos/atan. GCC's complex header delegates to casin
     * and cacos. MinGW's casin.def.h uses -i*casinh(i*z); casinh.def.h restores
     * the real sign with copysign; cacos.def.h negates asin's imaginary part.
     * Thus both cuts have +imag for asin and -imag for acos, not an odd
     * extension of the whole complex value. Source: mingw-w64-crt/complex/
     * at https://github.com/mingw-w64/mingw-w64 . */
    CHECK(fixture(LMMC_NUMERIC_ASIN, "-2", NULL, "-1.57079632679490", "1.31695789692482", &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "-2", NULL, "3.14159265358979", "-1.31695789692482", &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "2", NULL, "0", "-1.31695789692482", &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "-1", NULL, "-1.57079632679490", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "-1", NULL, "3.14159265358979", "-0", &context));
    CHECK(fixture(LMMC_NUMERIC_ACOS, "-0", NULL, "1.57079632679490", "-0", &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "0", NULL, "0", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "0", NULL, "0", "0", &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-Infinity", NULL, "-1.57079632679490", "0", &context));
    context.max_coefficient_bits = 256;
    context.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000000", NULL, "9.99999999999999e-1000001", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "-1e-1000000", NULL, "-1.00000000000001e-1000000", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e1000000", NULL, "1.57079632679489", NULL, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
    CHECK(fixture(LMMC_NUMERIC_ATAN, "-1e-1000000", NULL, "-9.99999999999999e-1000001", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e-1000000", NULL, "1.00000000000001e-1000000", NULL, &context));
    context.decimal.round = LMMC_DECIMAL_ROUND_05UP;
    CHECK(fixture(LMMC_NUMERIC_ATAN, "1e-1000000", NULL, "9.99999999999999e-1000001", NULL, &context));
    CHECK(fixture(LMMC_NUMERIC_ASIN, "1e-1000000", NULL, "1.00000000000001e-1000000", NULL, &context));
    result = inverse(LMMC_NUMERIC_ATAN, "1e-1000000", NULL, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(result.real);
    result = inverse(LMMC_NUMERIC_ACOS, "1", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0 && equal(result.real, "0") && equal(result.imaginary, "-0"));
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    return 1;
}

static int failures(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_complex_result_t result;
    static const char *const invalid[] = {"2", "-2", "Infinity", "NaN"};
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i != sizeof(invalid) / sizeof(invalid[0]); ++i) {
        result = inverse(LMMC_NUMERIC_ASIN, invalid[i], NULL, 0, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
        result = inverse(LMMC_NUMERIC_ACOS, invalid[i], NULL, 0, &context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    }
    result = inverse(LMMC_NUMERIC_ATAN, "NaN", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_SIN, "Infinity", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_ATAN, "Infinity", "0", 1, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_ATAN, "1", "0.5", 0, &context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && !result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_ASIN, "1.0000000000000000000000000000000000000001", NULL, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_ACOS, "-1.0000000000000000000000000000000000000001", NULL, 0, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.real && !result.imaginary);
    context.max_coefficient_bits = 2;
    result = inverse(LMMC_NUMERIC_ASIN, "2", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.real && !result.imaginary);
    CHECK(lmmc_numeric_context_init(&context, 3));
    CHECK(lmmc_decimal_context_set_emin(&context.decimal, -2));
    CHECK(lmmc_decimal_context_set_emax(&context.decimal, 2));
    result = inverse(LMMC_NUMERIC_ATAN, "0.001", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(!result.real && !result.imaginary);
    result = inverse(LMMC_NUMERIC_ACOS, "1.0000000001", NULL, 1, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && (result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(!result.real && !result.imaginary);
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

static int fault_case(lmmc_numeric_function_t function, const char *n, const char *d,
                      const char *re, const char *im, int exhaustive) {
    lmmc_numeric_context_t context;
    lmmc_decimal_t *numerator = number(n), *denominator = d ? number(d) : NULL;
    lmmc_numeric_real_view_t input = {numerator, denominator};
    const uint64_t before_n = lmmc_decimal_hash_representation(numerator);
    const uint64_t before_d = denominator ? lmmc_decimal_hash_representation(denominator) : 0;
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
    result = evaluate(function, input, im != NULL, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && equal(result.real, re));
    CHECK(im ? equal(result.imaginary, im) : !result.imaginary);
    CHECK(state.live != 0 && accounting.steps != 0);
    allocations = state.calls;
    steps = accounting.calls;
    lmmc_decimal_delete(result.real);
    lmmc_decimal_delete(result.imaginary);
    CHECK(state.live == 0);
    /* Sample every adaptive stage and exhaust the last publication checkpoints. */
    for (i = 1; i <= allocations; i += exhaustive || allocations - i <= 16 ? 1 : (allocations - i - 16) / 15 + 1) {
        state.calls = 0;
        state.fail_at = i;
        result = evaluate(function, input, im != NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && (result.status & LMMC_DECIMAL_MALLOC_ERROR));
        CHECK(!result.real && !result.imaginary && state.live == 0);
    }
    state.fail_at = 0;
    for (i = 1; i <= steps; i += exhaustive || steps - i <= 16 ? 1 : (steps - i - 16) / 15 + 1) {
        accounting.calls = 0;
        accounting.stop_at = i;
        result = evaluate(function, input, im != NULL, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.real && !result.imaginary && state.live == 0);
    }
    CHECK(lmmc_decimal_hash_representation(numerator) == before_n);
    CHECK(!denominator || lmmc_decimal_hash_representation(denominator) == before_d);
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    return 1;
}

int main(void) {
    return references() && branches_and_rounding() && failures() &&
        fault_case(LMMC_NUMERIC_ATAN, "1", "3", "0.321750554396642", NULL, 0) &&
        fault_case(LMMC_NUMERIC_ASIN, "2", NULL, "1.57079632679490", "1.31695789692482", 0) &&
        fault_case(LMMC_NUMERIC_ACOS, "1.0000000001", NULL, "0", "-0.0000141421356236131", 0) &&
        fault_case(LMMC_NUMERIC_ACOS, "1", NULL, "0", "-0", 1) ? 0 : 1;
}
