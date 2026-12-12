#include <lmmc/numeric_distribution.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct fixture { lmmc_decimal_t *owned[32]; size_t size; } fixture;
static lmmc_decimal_t *number(fixture *f, const char *text) {
    uint32_t flags = 0;
    lmmc_decimal_t *value = lmmc_decimal_new(NULL, &flags);
    if (!value || f->size == 32 || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &flags) || flags) abort();
    f->owned[f->size++] = value;
    return value;
}
static int near(fixture *f, const lmmc_decimal_t *value, const char *reference, int precision) {
    lmmc_decimal_context_t context;
    uint32_t flags = 0;
    int order = 2;
    lmmc_decimal_t *expected = number(f, reference), *ratio = number(f, "0");
    lmmc_decimal_t *one = number(f, "1"), *bound = number(f, precision == 15 ? "1e-12" : "1e-95");
    if (!lmmc_decimal_context_init(&context, 150) ||
        !lmmc_decimal_divide_q(ratio, value, expected, &context, &flags) ||
        !lmmc_decimal_subtract_q(ratio, ratio, one, &context, &flags) ||
        !lmmc_decimal_copy_abs_q(ratio, ratio, &flags) ||
        !lmmc_decimal_order_q(&order, ratio, bound, &flags)) abort();
    return order < 0;
}
static void clear(fixture *f) {
    size_t i;
    for (i = 0; i < f->size; ++i) lmmc_decimal_delete(f->owned[i]);
}
static int stop(void *user, size_t steps) { (void)user; (void)steps; return 0; }

static int inverse_tails(int selected_row, int selected_precision) {
    /* p=10^(-1000000000000000999). The small-x Gamma(2) CDF is
       x^2/2*(1+O(x)); Chi(4) is x^2/8*(1+O(x)); Beta(2,1) is exactly
       x^2; F(4,2) is (2x/(1+2x))^2. Student(4)'s lower tail is
       3/x^4*(1+O(x^-2)). Corrections are below 10^(-10^17).
       Coefficients below use mpmath 150-digit sqrt/root evaluations. */
    static const struct {
        lmmc_numeric_distribution_t family;
        const char *first, *second, *reference;
    } cases[] = {
        {LMMC_NUMERIC_DIST_GAMMA, "2", "1",
         "4.4721359549995793928183473374625524708812367192230514485417944908210418512756097988288288167575645499390163523015475670085065e-500000000000000500"},
        {LMMC_NUMERIC_DIST_CHI_SQUARED, "4", "1",
         "8.9442719099991587856366946749251049417624734384461028970835889816420837025512195976576576335151290998780327046030951340170131e-500000000000000500"},
        {LMMC_NUMERIC_DIST_F, "4", "2",
         "1.5811388300841896659994467722163592668597775696626084134287524263962972193196191106721240541896501475936736420764200275742744e-500000000000000500"},
        {LMMC_NUMERIC_DIST_BETA, "2", "1",
         "3.1622776601683793319988935444327185337195551393252168268575048527925944386392382213442481083793002951873472841528400551485489e-500000000000000500"},
        {LMMC_NUMERIC_DIST_STUDENT_T, "4", "1",
         "-7.400828044922852505667899661638368192990617913061881183248624059157466865799615262044419519018839867257470565577415538094653e250000000000000249"}
    };
    const int precisions[] = {15, 100};
    size_t p, i;
    for (p = 0; p < 2; ++p) for (i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        if ((selected_row >= 0 && i != (size_t)selected_row) ||
            (selected_precision && precisions[p] != selected_precision)) continue;
        fixture f = {{0}, 0};
        lmmc_numeric_context_t context;
        lmmc_numeric_distribution_request_t request = {0};
        lmmc_numeric_result_t result;
        uint64_t before[2];
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        request.distribution = cases[i].family; request.operation = LMMC_NUMERIC_DIST_QUANTILE;
        request.argument.numerator = number(&f, "1e-999999999999999999");
        request.argument.denominator = number(&f, "1e1000");
        request.first.numerator = number(&f, cases[i].first);
        request.second.numerator = number(&f, cases[i].second);
        request.maximum_iterations = 10000;
        before[0] = lmmc_decimal_hash_representation(request.argument.numerator);
        before[1] = lmmc_decimal_hash_representation(request.argument.denominator);
        context.charge = stop;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.value == NULL);
        context.charge = NULL;
        result = lmmc_numeric_distribution_q(&request, &context);
        if (result.code != LMMC_NUMERIC_OK) fprintf(stderr, "family=%d precision=%d code=%d status=%u\n",
            (int)request.distribution, precisions[p], (int)result.code, result.status);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(near(&f, result.value, cases[i].reference, precisions[p]));
        lmmc_decimal_delete(result.value);
        CHECK(before[0] == lmmc_decimal_hash_representation(request.argument.numerator));
        CHECK(before[1] == lmmc_decimal_hash_representation(request.argument.denominator));
        clear(&f);
    }
    return 1;
}
static int rounded_normal_resolution(int selected_precision) {
    const int precisions[] = {15, 100};
    size_t p;
    for (p = 0; p < 2; ++p) {
        if (selected_precision && precisions[p] != selected_precision) continue;
        fixture f = {{0}, 0};
        lmmc_numeric_context_t context;
        lmmc_numeric_distribution_request_t request = {0};
        lmmc_numeric_result_t result;
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        request.distribution = LMMC_NUMERIC_DIST_NORMAL; request.operation = LMMC_NUMERIC_DIST_QUANTILE;
        request.argument.numerator = number(&f, "1e-999999999999999999");
        request.argument.denominator = number(&f, "1e1000");
        request.first.numerator = number(&f, "0"); request.second.numerator = number(&f, "1");
        request.maximum_iterations = 10000;
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_NONCONVERGENCE && result.value == NULL);
        clear(&f);
    }
    return 1;
}
static int centered_ratios(int selected_precision) {
    const int precisions[] = {15, 100};
    char previous[51], before[51];
    size_t p;
    memset(previous, '9', 50); previous[50] = '\0';
    memcpy(before, previous, sizeof(before)); before[49] = '8';
    for (p = 0; p < 2; ++p) {
        if (selected_precision && precisions[p] != selected_precision) continue;
        fixture f = {{0}, 0};
        lmmc_numeric_context_t context;
        lmmc_numeric_distribution_request_t request = {0};
        lmmc_numeric_result_t result;
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        request.distribution = LMMC_NUMERIC_DIST_NORMAL; request.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
        request.argument.numerator = number(&f, previous); request.argument.denominator = number(&f, "1e50");
        request.first.numerator = number(&f, before); request.first.denominator = request.argument.numerator;
        request.second.numerator = number(&f, "1e-100"); request.maximum_iterations = 10000;
        /* M=10^50: [(M-1)/M-(M-2)/(M-1)]/10^-100=M/(M-1).
           Reference: erfc(-M/(M-1)/sqrt(2))/2, mpmath at 170 digits. */
        result = lmmc_numeric_distribution_q(&request, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        CHECK(near(&f, result.value,
            "0.8413447460685429485852325456320379224779129667266068106946396416764894202891341851074332051253467018906260993634168999952543825509",
            precisions[p]));
        lmmc_decimal_delete(result.value); clear(&f);
    }
    return 1;
}

static int logarithmic_ratios(int selected_precision) {
    const int precisions[] = {15, 100};
    const int modes[] = {LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_CEILING};
    size_t p, r;
    for (p = 0; p < 2; ++p) {
        if (selected_precision && precisions[p] != selected_precision) continue;
        fixture f = {{0}, 0};
        lmmc_numeric_context_t context;
        lmmc_numeric_real_view_t input;
        lmmc_numeric_result_t result;
        lmmc_decimal_t *integer, *expected;
        CHECK(lmmc_numeric_context_init(&context, precisions[p]));
        input.numerator = number(&f, "3e-999999999999999999");
        input.denominator = number(&f, "3e1000");
        result = lmmc_numeric_real_q(LMMC_NUMERIC_LN, input, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.value);
        /* -1000000000000000999*ln(10), mpmath at 170 digits. */
        CHECK(near(&f, result.value,
            "-2302585092994047984.30049935573600254157456471830861636953371504111177566697192554684103427276472605410317566855098629225922578370904519153278222698682",
            precisions[p]));
        lmmc_decimal_delete(result.value);
        integer = number(&f, "-1000000000000000999"); expected = number(&f, "0");
        for (r = 0; r < sizeof(modes) / sizeof(modes[0]); ++r) {
            uint32_t flags = 0, comparison = 0;
            int order = 2;
            context.decimal.round = modes[r];
            CHECK(lmmc_decimal_finalize_q(expected, integer, &context.decimal, &flags));
            result = lmmc_numeric_real_q(LMMC_NUMERIC_LOG10, input, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.value && result.status == flags);
            CHECK(lmmc_decimal_order_q(&order, result.value, expected, &comparison) && !comparison && order == 0);
            lmmc_decimal_delete(result.value);
        }
        clear(&f);
    }
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return EXIT_FAILURE;
    }
    if (argc == 4 && strcmp(argv[1], "inverse_tails") == 0) {
        const int row = atoi(argv[2]), precision = atoi(argv[3]);
        if (row < 0 || row > 4 || (precision != 15 && precision != 100)) return EXIT_FAILURE;
        return inverse_tails(row, precision) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 3) {
        const int precision = atoi(argv[2]);
        if (precision != 15 && precision != 100) return EXIT_FAILURE;
        if (strcmp(argv[1], "logarithmic_ratios") == 0) return logarithmic_ratios(precision) ? EXIT_SUCCESS : EXIT_FAILURE;
        if (strcmp(argv[1], "rounded_normal_resolution") == 0) return rounded_normal_resolution(precision) ? EXIT_SUCCESS : EXIT_FAILURE;
        if (strcmp(argv[1], "centered_ratios") == 0) return centered_ratios(precision) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc != 1) return EXIT_FAILURE;
    return logarithmic_ratios(0) && inverse_tails(-1, 0) && rounded_normal_resolution(0) && centered_ratios(0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
