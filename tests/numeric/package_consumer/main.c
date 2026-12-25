#include <lmmc/numeric.h>
#include <lmmc/numeric_ode.h>
#include <lmmc/numeric_quadrature.h>
#include <lmmc/numeric_root.h>
#include <lmmc/numeric_fft.h>
#include <lmmc/numeric_interpolation.h>
#include <lmmc/numeric_optimize.h>
#include <lmmc/numeric_statistics.h>
#include <lmmc/numeric_distribution.h>
#include <lmmc/numeric_random.h>
#include <lmmc/numeric_svd.h>
#include <lmmc/numeric_eigen.h>
#include <lmmc/numeric_iterative.h>
#include <lmmc/decimal_compare.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; \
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
    int comparison = 2;
    const int ok = lmmc_decimal_order_q(&comparison, value, expected, &status);
    lmmc_decimal_delete(expected);
    return ok && status == 0 && comparison == 0;
}

static lmmc_numeric_code_t exponential_rhs(
    const lmmc_decimal_t *time, const lmmc_decimal_t *const *state,
    lmmc_decimal_t *const *output, size_t dimension, void *user,
    const lmmc_numeric_context_t *context) {
    (void)time; (void)user; (void)context;
    uint32_t status = 0;
    for (size_t i = 0; i < dimension; ++i)
        if (!lmmc_decimal_copy_q(output[i], state[i], &status))
            return LMMC_NUMERIC_ALLOCATION_FAILURE;
    return LMMC_NUMERIC_OK;
}

static lmmc_numeric_code_t scalar_square(const lmmc_decimal_t *x, lmmc_decimal_t *out,
    void *user, const lmmc_numeric_context_t *context, uint32_t *status) {
    (void)user;
    return lmmc_decimal_multiply_q(out, x, x, &context->decimal, status) ?
        LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static lmmc_numeric_code_t scalar_linear(const lmmc_decimal_t *x, lmmc_decimal_t *out,
    void *user, const lmmc_numeric_context_t *context, uint32_t *status) {
    return lmmc_decimal_subtract_q(out, x, (const lmmc_decimal_t *)user, &context->decimal, status) ?
        LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static lmmc_numeric_code_t coupled_linear(
    const lmmc_decimal_t *const *state, size_t dimension,
    lmmc_decimal_t *const *output, size_t output_count, void *user,
    const lmmc_numeric_context_t *context) {
    const lmmc_decimal_t *const *coefficient = user;
    uint32_t status = 0;
    if (dimension != 2 || output_count != 2) return LMMC_NUMERIC_INVALID_ARGUMENT;
    const int ok =
        lmmc_decimal_fma_q(output[0], state[0], coefficient[0], coefficient[2], &context->decimal, &status) &&
        lmmc_decimal_fma_q(output[0], state[1], coefficient[1], output[0], &context->decimal, &status) &&
        lmmc_decimal_subtract_q(output[1], state[0], state[1], &context->decimal, &status) &&
        lmmc_decimal_add_q(output[1], output[1], coefficient[3], &context->decimal, &status);
    return ok ? LMMC_NUMERIC_OK : LMMC_NUMERIC_ALLOCATION_FAILURE;
}

static lmmc_numeric_code_t coupled_jacobian(
    const lmmc_decimal_t *const *state, size_t dimension,
    lmmc_decimal_t *const *output, size_t output_count, void *user,
    const lmmc_numeric_context_t *context) {
    const lmmc_decimal_t *const *coefficient = user;
    const size_t entries[] = {0, 1, 3, 4};
    uint32_t status = 0;
    (void)state; (void)context;
    if (dimension != 2 || output_count != 4) return LMMC_NUMERIC_INVALID_ARGUMENT;
    for (size_t i = 0; i < 4; ++i)
        if (!lmmc_decimal_copy_q(output[i], coefficient[entries[i]], &status))
            return LMMC_NUMERIC_ALLOCATION_FAILURE;
    return LMMC_NUMERIC_OK;
}

int main(void) {
    lmmc_numeric_context_t context;
    REQUIRE(lmmc_numeric_context_init(&context, 100));
    lmmc_numeric_result_t pi = lmmc_numeric_pi_q(&context);
    REQUIRE(pi.code == LMMC_NUMERIC_OK && pi.value);
    REQUIRE(equal(pi.value,
        "3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117068"));
    REQUIRE(pi.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(pi.value);

    REQUIRE(lmmc_numeric_context_init(&context, 15));
    lmmc_decimal_t *inputs[4] = {number("1"), number("2"), number("3"), number("4")};
    lmmc_numeric_real_view_t ar = {inputs[0], NULL};
    lmmc_numeric_real_view_t ai = {inputs[1], NULL};
    lmmc_numeric_real_view_t br = {inputs[2], NULL};
    lmmc_numeric_real_view_t bi = {inputs[3], NULL};
    lmmc_numeric_complex_result_t product = lmmc_numeric_complex_arithmetic_q(
        LMMC_NUMERIC_MULTIPLY, ar, ai, br, bi, &context);
    REQUIRE(product.code == LMMC_NUMERIC_OK && product.real && product.imaginary);
    REQUIRE(product.status == 0 && equal(product.real, "-5") && equal(product.imaginary, "10"));
    lmmc_decimal_delete(product.real);
    lmmc_decimal_delete(product.imaginary);
    for (size_t i = 0; i < 4; ++i) lmmc_decimal_delete(inputs[i]);
    puts("C numeric SDK: p100 pi and exact complex product verified");
    lmmc_decimal_t *negative_two = number("-2");
    lmmc_decimal_t *exponent = number("1.00000000000001");
    lmmc_numeric_real_view_t base = {negative_two, NULL};
    lmmc_numeric_real_view_t power = {exponent, NULL};
    lmmc_numeric_complex_result_t principal = lmmc_numeric_real_power_q(base, power, &context);
    REQUIRE(principal.code == LMMC_NUMERIC_OK && principal.real && principal.imaginary);
    REQUIRE(equal(principal.real, "-2.00000000000001") &&
        equal(principal.imaginary, "-6.28318530717963e-14"));
    lmmc_decimal_delete(principal.real);
    lmmc_decimal_delete(principal.imaginary);
    principal = lmmc_numeric_real_principal_q(LMMC_NUMERIC_ASIN, base, &context);
    REQUIRE(principal.code == LMMC_NUMERIC_OK && principal.real && principal.imaginary);
    REQUIRE(equal(principal.real, "-1.57079632679490") && equal(principal.imaginary, "1.31695789692482"));
    lmmc_decimal_delete(principal.real);
    lmmc_decimal_delete(principal.imaginary);
    lmmc_decimal_delete(negative_two);
    lmmc_decimal_delete(exponent);
    lmmc_decimal_t *numerator = number("1"), *denominator = number("3");
    lmmc_numeric_real_view_t third = {numerator, denominator};
    const lmmc_numeric_function_t functions[] = {LMMC_NUMERIC_ASIN, LMMC_NUMERIC_ACOS, LMMC_NUMERIC_ATAN};
    const char *const expected[] = {"0.339836909454122", "1.23095941734077", "0.321750554396642"};
    for (size_t i = 0; i != 3; ++i) {
        lmmc_numeric_result_t result = lmmc_numeric_real_q(functions[i], third, &context);
        REQUIRE(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, expected[i]));
        lmmc_decimal_delete(result.value);
    }
    lmmc_decimal_delete(numerator);
    lmmc_decimal_delete(denominator);
    lmmc_decimal_t *three = number("3"), *four = number("4");
    lmmc_numeric_real_view_t re = {three, NULL}, im = {four, NULL};
    lmmc_numeric_complex_result_t root = lmmc_numeric_complex_q(LMMC_NUMERIC_SQRT, re, im, &context);
    REQUIRE(root.code == LMMC_NUMERIC_OK && root.real && root.imaginary);
    REQUIRE(root.status == 0 && equal(root.real, "2") && equal(root.imaginary, "1"));
    lmmc_decimal_delete(root.real);
    lmmc_decimal_delete(root.imaginary);
    lmmc_decimal_delete(three);
    lmmc_decimal_delete(four);
    lmmc_decimal_t *one = number("1");
    re.numerator = one;
    im.numerator = one;
    lmmc_numeric_complex_result_t inverse = lmmc_numeric_complex_q(LMMC_NUMERIC_ASIN, re, im, &context);
    REQUIRE(inverse.code == LMMC_NUMERIC_OK && inverse.real && inverse.imaginary);
    REQUIRE(equal(inverse.real, "0.666239432492515") && equal(inverse.imaginary, "1.06127506190504"));
    lmmc_decimal_delete(inverse.real);
    lmmc_decimal_delete(inverse.imaginary);
    lmmc_decimal_delete(one);
    puts("C numeric SDK: complex square-root certificates and principal inverse values verified");
    lmmc_decimal_t *tiny = number("1e-1000"), *large = number("1000000");
    lmmc_numeric_real_view_t small_input = {tiny, NULL}, large_input = {large, NULL};
    const lmmc_numeric_function_t small_functions[] = {LMMC_NUMERIC_EXPM1, LMMC_NUMERIC_LOG1P};
    for (size_t i = 0; i < sizeof small_functions / sizeof *small_functions; ++i) {
        lmmc_numeric_result_t result = lmmc_numeric_real_q(small_functions[i], small_input, &context);
        REQUIRE(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "1e-1000"));
        REQUIRE(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        lmmc_decimal_delete(result.value);
    }
    lmmc_numeric_result_t bounded = lmmc_numeric_real_q(LMMC_NUMERIC_TANH, large_input, &context);
    REQUIRE(bounded.code == LMMC_NUMERIC_OK && bounded.value && equal(bounded.value, "1"));
    REQUIRE(bounded.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(bounded.value);
    lmmc_decimal_delete(tiny);
    lmmc_decimal_delete(large);
    puts("C numeric SDK: cancellation-safe elementary values and bounded hyperbolic ratios verified");
    lmmc_decimal_t *ode_values[] = {number("0"), number("1"), number("0.25"), number("0.5")};
    const lmmc_decimal_t *state[] = {ode_values[1]};
    const lmmc_decimal_t *times[] = {ode_values[0], ode_values[2], ode_values[3]};
    lmmc_numeric_ode_request_t request = {
        LMMC_NUMERIC_ODE_EULER, 1, ode_values[0], state, times, 3,
        {ode_values[2], ode_values[0], NULL, ode_values[0], ode_values[0], NULL, 8, 0},
        exponential_rhs, NULL, NULL, NULL, 0, NULL, 0, 0
    };
    lmmc_numeric_ode_result_t ode = lmmc_numeric_ode_solve_q(&request, &context);
    REQUIRE(ode.code == LMMC_NUMERIC_OK && ode.stop == LMMC_NUMERIC_ODE_COMPLETE);
    REQUIRE(ode.solution && ode.samples == 3 && ode.accepted_steps == 2);
    REQUIRE(equal(lmmc_numeric_ode_sample_time(ode.solution, 1), "0.25"));
    REQUIRE(equal(lmmc_numeric_ode_sample_value(ode.solution, 1, 0), "1.25"));
    REQUIRE(equal(lmmc_numeric_ode_last_time(ode.solution), "0.5"));
    REQUIRE(equal(lmmc_numeric_ode_last_value(ode.solution, 0), "1.5625"));
    lmmc_numeric_ode_solution_delete(ode.solution);
    request.options.maximum_steps = 1;
    ode = lmmc_numeric_ode_solve_q(&request, &context);
    REQUIRE(ode.code == LMMC_NUMERIC_NONCONVERGENCE && ode.stop == LMMC_NUMERIC_ODE_STEP_LIMIT);
    REQUIRE(ode.solution && ode.samples == 2);
    REQUIRE(equal(lmmc_numeric_ode_last_time(ode.solution), "0.25"));
    REQUIRE(equal(lmmc_numeric_ode_last_value(ode.solution, 0), "1.25"));
    lmmc_numeric_ode_solution_delete(ode.solution);
    for (size_t i = 0; i < sizeof ode_values / sizeof *ode_values; ++i)
        lmmc_decimal_delete(ode_values[i]);
    puts("C numeric SDK: sampled Decimal IVP and partial-progress ownership verified");
    lmmc_decimal_t *axis = number("-1"), *below = number("-0");
    const lmmc_numeric_real_view_t negative_axis = {axis, NULL}, lower_side = {below, NULL};
    lmmc_numeric_result_t angle = lmmc_numeric_arg_q(negative_axis, lower_side, &context);
    REQUIRE(angle.code == LMMC_NUMERIC_OK && angle.value && equal(angle.value, "-3.14159265358979"));
    REQUIRE(angle.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(angle.value);
    lmmc_decimal_delete(axis);
    lmmc_decimal_delete(below);
    puts("C numeric SDK: principal argument preserves the signed-zero branch side");
    {
        lmmc_decimal_t *zero = number("0"), *unit = number("1"), *two = number("2");
        lmmc_numeric_quadrature_request_t integral = {0};
        integral.method = LMMC_NUMERIC_QUADRATURE_SIMPSON;
        integral.function = scalar_square;
        integral.lower = zero; integral.upper = unit;
        integral.panels = 2; integral.maximum_evaluations = 3;
        lmmc_numeric_quadrature_result_t estimate = lmmc_numeric_quadrature_q(&integral, &context);
        REQUIRE(estimate.code == LMMC_NUMERIC_OK && estimate.stop == LMMC_NUMERIC_QUADRATURE_COMPLETE);
        REQUIRE(estimate.value && !estimate.absolute_error && equal(estimate.value, "0.333333333333333"));
        lmmc_decimal_delete(estimate.value);
        lmmc_numeric_root_request_t root = {0};
        root.method = LMMC_NUMERIC_ROOT_BISECTION;
        root.function = scalar_linear; root.user = unit;
        root.lower = zero; root.upper = two;
        root.residual_tolerance = root.absolute_step_tolerance = root.relative_step_tolerance = zero;
        root.minimum_derivative = zero; root.maximum_iterations = 8;
        lmmc_numeric_root_result_t found = lmmc_numeric_root_q(&root, &context);
        REQUIRE(found.code == LMMC_NUMERIC_OK && found.stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
        REQUIRE(equal(found.root, "1") && equal(found.function_value, "0") && equal(found.absolute_residual, "0"));
        lmmc_decimal_delete(found.root); lmmc_decimal_delete(found.function_value);
        lmmc_decimal_delete(found.absolute_residual);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(unit); lmmc_decimal_delete(two);
        puts("C numeric SDK: borrowed scalar callbacks, quadrature and root result ownership verified");
    }
    {
        const struct {
            lmmc_numeric_function_t function;
            const char *input, *expected;
        } samples[] = {
            {LMMC_NUMERIC_ERF, "1", "0.842700792949715"},
            {LMMC_NUMERIC_ERFC, "1", "0.157299207050285"},
            {LMMC_NUMERIC_GAMMA, "0.5", "1.77245385090552"},
            {LMMC_NUMERIC_LOG_GAMMA, "0.5", "0.572364942924700"},
            {LMMC_NUMERIC_DIGAMMA, "1", "-0.577215664901533"},
            {LMMC_NUMERIC_LAMBERT_W, "1", "0.567143290409784"},
            {LMMC_NUMERIC_LAMBERT_W_MINUS_ONE, "-0.1", "-3.57715206395730"}
        };
        for (size_t i = 0; i < sizeof samples / sizeof *samples; ++i) {
            lmmc_decimal_t *input = number(samples[i].input);
            const lmmc_numeric_real_view_t view = {input, NULL};
            lmmc_numeric_result_t result = lmmc_numeric_real_q(samples[i].function, view, &context);
            REQUIRE(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, samples[i].expected));
            REQUIRE(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
            lmmc_decimal_delete(result.value);
            lmmc_decimal_delete(input);
        }
        lmmc_decimal_t *one = number("1"), *two = number("2"), *three = number("3");
        const lmmc_numeric_real_view_t left = {two, NULL}, right = {one, three};
        lmmc_numeric_result_t beta = lmmc_numeric_beta_q(left, right, &context);
        REQUIRE(beta.code == LMMC_NUMERIC_OK && beta.value && equal(beta.value, "2.25") && beta.status == 0);
        lmmc_decimal_delete(beta.value);
        lmmc_decimal_delete(one); lmmc_decimal_delete(two); lmmc_decimal_delete(three);
        puts("C numeric SDK: certified special functions and exact borrowed-ratio Beta verified");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 60));
        lmmc_decimal_t *zero = number("0"), *one = number("1"), *two = number("2");
        const lmmc_decimal_t *real[] = {zero, one, zero, zero};
        const lmmc_decimal_t *imaginary[] = {zero, zero, zero, zero};
        lmmc_numeric_array_result_t transform = lmmc_numeric_fft_q(real, imaginary, 4,
            LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_RADIX4, &context);
        REQUIRE(transform.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(transform.array) == 8);
        const char *const expected[] = {"1", "0", "0", "-1", "-1", "0", "0", "1"};
        for (size_t i = 0; i < 8; ++i) REQUIRE(equal(lmmc_numeric_array_get(transform.array, i), expected[i]));
        lmmc_numeric_array_delete(transform.array);
        const lmmc_decimal_t *nodes[] = {zero, one}, *values[] = {zero, two};
        lmmc_decimal_t *half = number("0.5");
        const lmmc_decimal_t *queries[] = {half};
        const lmmc_numeric_interpolation_request_t request = {
            LMMC_NUMERIC_INTERPOLATION_LINEAR,
            {LMMC_NUMERIC_SPLINE_NATURAL, NULL, NULL, NULL, NULL}, nodes, values, 2, queries, 1};
        lmmc_numeric_array_result_t interpolated = lmmc_numeric_interpolate_q(&request, &context);
        REQUIRE(interpolated.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(interpolated.array) == 1);
        REQUIRE(equal(lmmc_numeric_array_get(interpolated.array, 0), "1"));
        lmmc_numeric_array_delete(interpolated.array);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
        lmmc_decimal_delete(two); lmmc_decimal_delete(half);
        puts("C numeric SDK: owned FFT and interpolation arrays preserve independent values");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 60));
        lmmc_decimal_t *zero = number("0"), *tolerance = number("1e-50");
        lmmc_decimal_t *owned[] = {number("2"), number("1"), number("-4"), number("1"), number("-1")};
        const lmmc_decimal_t *coefficients[] = {owned[0], owned[1], owned[2], owned[3], owned[4]};
        const lmmc_decimal_t *initial[] = {zero, zero};
        lmmc_numeric_optimize_request_t request = {0};
        request.dimension = 2;
        request.initial_state = initial;
        request.options.absolute_tolerance = tolerance;
        request.options.relative_tolerance = zero;
        request.options.maximum_iterations = 1;
        request.function = coupled_linear;
        request.user = coefficients;
        for (size_t method = 0; method < 2; ++method) {
            request.method = method ? LMMC_NUMERIC_OPTIMIZE_BROYDEN : LMMC_NUMERIC_OPTIMIZE_NEWTON;
            request.jacobian = method ? NULL : coupled_jacobian;
            lmmc_numeric_optimize_result_t result = lmmc_numeric_optimize_q(&request, &context);
            REQUIRE(result.code == LMMC_NUMERIC_OK && result.stop == LMMC_NUMERIC_OPTIMIZE_CONVERGED);
            REQUIRE(result.solution && result.dimension == 2 && result.iterations == 1);
            REQUIRE(equal(lmmc_numeric_optimize_value(result.solution, 0), "1"));
            REQUIRE(equal(lmmc_numeric_optimize_value(result.solution, 1), "2"));
            REQUIRE(equal(lmmc_numeric_optimize_residual(result.solution), "0"));
            REQUIRE(lmmc_numeric_optimize_objective(result.solution) == NULL);
            REQUIRE(lmmc_numeric_optimize_gradient_norm(result.solution) == NULL);
            lmmc_numeric_optimize_solution_delete(result.solution);
        }
        REQUIRE(equal(zero, "0"));
        for (size_t i = 0; i < 5; ++i) lmmc_decimal_delete(owned[i]);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(tolerance);
        puts("C numeric SDK: coupled Newton/Broyden roots and last-update residuals verified");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 60));
        lmmc_decimal_t *zero = number("0"), *one = number("1"), *two = number("2"), *three = number("3");
        const lmmc_numeric_real_view_t samples[] = {{one, three}, {two, three}, {two, NULL}};
        lmmc_numeric_result_t mean = lmmc_numeric_statistic_q(
            LMMC_NUMERIC_STAT_MEAN, samples, NULL, 3, (lmmc_numeric_real_view_t){NULL, NULL}, &context);
        REQUIRE(mean.code == LMMC_NUMERIC_OK && equal(mean.value, "1"));
        lmmc_decimal_delete(mean.value);
        const lmmc_numeric_real_view_t histogram_values[] = {{zero, NULL}, {one, three}, {two, three}, {one, NULL}};
        lmmc_numeric_array_result_t histogram = lmmc_numeric_histogram_q(histogram_values, 4, 3, &context);
        REQUIRE(histogram.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(histogram.array) == 7);
        REQUIRE(equal(lmmc_numeric_array_get(histogram.array, 4), "1"));
        REQUIRE(equal(lmmc_numeric_array_get(histogram.array, 5), "1"));
        REQUIRE(equal(lmmc_numeric_array_get(histogram.array, 6), "2"));
        lmmc_numeric_array_delete(histogram.array);
        const lmmc_numeric_real_view_t observations[] = {{one, NULL}, {two, NULL}, {two, NULL}, {three, NULL}};
        lmmc_numeric_array_result_t columns = lmmc_numeric_statistics_matrix_q(
            LMMC_NUMERIC_STAT_COLUMN_MEAN, observations, 2, 2, &context);
        REQUIRE(columns.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(columns.array) == 2);
        REQUIRE(equal(lmmc_numeric_array_get(columns.array, 0), "1.5"));
        REQUIRE(equal(lmmc_numeric_array_get(columns.array, 1), "2.5"));
        lmmc_numeric_array_delete(columns.array);
        lmmc_numeric_distribution_request_t request = {0};
        request.distribution = LMMC_NUMERIC_DIST_BETA;
        request.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
        request.argument = (lmmc_numeric_real_view_t){one, two};
        request.first = (lmmc_numeric_real_view_t){two, NULL};
        request.second = (lmmc_numeric_real_view_t){three, NULL};
        request.maximum_iterations = 10000;
        lmmc_numeric_result_t probability = lmmc_numeric_distribution_q(&request, &context);
        REQUIRE(probability.code == LMMC_NUMERIC_OK && equal(probability.value, "0.6875"));
        lmmc_decimal_delete(probability.value);
        REQUIRE(equal(one, "1") && equal(three, "3"));
        lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
        lmmc_decimal_delete(two); lmmc_decimal_delete(three);
        puts("C numeric SDK: exact-ratio statistics, histogram counts and Beta probability verified");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 100));
        const uint64_t seed = UINT64_C(0x0123456789abcdef);
        lmmc_numeric_rng_result_t rng = lmmc_numeric_rng_create_q(seed, &context);
        REQUIRE(rng.code == LMMC_NUMERIC_OK && rng.rng);
        lmmc_numeric_rng_result_t clone = lmmc_numeric_rng_clone_q(rng.rng, &context);
        REQUIRE(clone.code == LMMC_NUMERIC_OK && clone.rng);
        int64_t integer = 0;
        uint64_t word = 0;
        REQUIRE(lmmc_numeric_rng_integer_q(clone.rng, 7, 7, &integer, &context).code == LMMC_NUMERIC_OK && integer == 7);
        REQUIRE(lmmc_numeric_rng_next_u64_q(clone.rng, &word, &context).code == LMMC_NUMERIC_OK &&
            word == UINT64_C(0xa2c2a42038d4ec3d));
        REQUIRE(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK &&
            word == UINT64_C(0xa2c2a42038d4ec3d));
        lmmc_decimal_t *zero = number("0"), *one = number("1");
        lmmc_numeric_result_t sample = lmmc_numeric_rng_uniform_q(rng.rng,
            (lmmc_numeric_real_view_t){zero, NULL}, (lmmc_numeric_real_view_t){one, NULL}, &context);
        /* Independent integer xoshiro arithmetic and Python Decimal rounding. */
        REQUIRE(sample.code == LMMC_NUMERIC_OK && equal(sample.value,
            "0.02337871874947865330616668438008008317445822529986441292743923391921034491344685365415006515419078172"));
        REQUIRE(sample.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
        lmmc_decimal_delete(sample.value);
        REQUIRE(lmmc_numeric_rng_next_u64_q(rng.rng, &word, &context).code == LMMC_NUMERIC_OK &&
            word == UINT64_C(0x80472ee13a970c2a));
        REQUIRE(lmmc_numeric_rng_seed_q(clone.rng, seed, &context).code == LMMC_NUMERIC_OK);
        lmmc_numeric_array_result_t permutation = lmmc_numeric_rng_permutation_q(clone.rng, 5, &context);
        REQUIRE(permutation.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(permutation.array) == 5);
        const char *expected[] = {"1", "0", "4", "3", "2"};
        for (size_t i = 0; i < 5; ++i)
            REQUIRE(equal(lmmc_numeric_array_get(permutation.array, i), expected[i]));
        lmmc_numeric_array_delete(permutation.array);
        REQUIRE(lmmc_numeric_rng_seed_q(rng.rng, seed, &context).code == LMMC_NUMERIC_OK);
        lmmc_decimal_t *two = number("2");
        sample = lmmc_numeric_rng_exponential_q(rng.rng, (lmmc_numeric_real_view_t){two, NULL}, &context);
        REQUIRE(sample.code == LMMC_NUMERIC_OK && equal(sample.value,
            "0.8777764051788378450974435580627949538247740334073828540077365646215736123452040438204468973594981480"));
        lmmc_decimal_delete(sample.value);
        REQUIRE(lmmc_numeric_rng_seed_q(rng.rng, seed, &context).code == LMMC_NUMERIC_OK);
        lmmc_numeric_array_result_t batch = lmmc_numeric_rng_uniform_array_q(rng.rng,
            (lmmc_numeric_real_view_t){zero, NULL}, (lmmc_numeric_real_view_t){one, NULL}, 1, &context);
        REQUIRE(batch.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(batch.array) == 1 &&
            equal(lmmc_numeric_array_get(batch.array, 0),
                "0.6357824877421369180515244456957539702296080209983865059300587796811354191344996187803666949619772998"));
        lmmc_numeric_array_delete(batch.array);
        lmmc_decimal_delete(two);
        lmmc_numeric_rng_delete(clone.rng); lmmc_numeric_rng_delete(rng.rng);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
        puts("C numeric SDK: independent seeded stream, dyadic sampling and permutation verified");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 100));
        lmmc_decimal_t *zero = number("0"), *two = number("2"), *four = number("4");
        const lmmc_numeric_real_view_t entries[4] = {
            {two, NULL}, {zero, NULL}, {zero, NULL}, {four, NULL}};
        const lmmc_numeric_real_view_t tolerance = {zero, NULL};
        lmmc_numeric_svd_result_t svd = lmmc_numeric_svd_q(entries, 2, 2, 100, &context);
        REQUIRE(svd.code == LMMC_NUMERIC_OK && svd.left && svd.right_transpose &&
            equal(lmmc_numeric_array_get(svd.singular, 0), "4") &&
            equal(lmmc_numeric_array_get(svd.singular, 1), "2"));
        lmmc_numeric_svd_result_clear(&svd);
        lmmc_numeric_eigen_result_t eigen = lmmc_numeric_eigen_q(entries, 2, 1, 1, 100, &context);
        REQUIRE(eigen.code == LMMC_NUMERIC_OK && eigen.real_vectors &&
            equal(lmmc_numeric_array_get(eigen.real_values, 0), "2") &&
            equal(lmmc_numeric_array_get(eigen.real_values, 1), "4"));
        lmmc_numeric_eigen_result_clear(&eigen);
        lmmc_numeric_array_result_t inverse = lmmc_numeric_pinv_q(entries, 2, 2, tolerance, 100, &context);
        REQUIRE(inverse.code == LMMC_NUMERIC_OK &&
            equal(lmmc_numeric_array_get(inverse.array, 0), "0.5") &&
            equal(lmmc_numeric_array_get(inverse.array, 3), "0.25"));
        lmmc_numeric_array_delete(inverse.array);
        lmmc_numeric_effective_rank_result_t rank = lmmc_numeric_effective_rank_q(entries, 2, 2, tolerance, 100, &context);
        REQUIRE(rank.code == LMMC_NUMERIC_OK && rank.rank == 2);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(two); lmmc_decimal_delete(four);
        puts("C numeric SDK: p100 SVD, eigenvalues, pseudoinverse and effective rank verified");
    }
    {
        REQUIRE(lmmc_numeric_context_init(&context, 100));
        lmmc_decimal_t *zero = number("0"), *two = number("2"), *four = number("4"), *eight = number("8");
        const size_t offsets[] = {0, 1, 2}, columns[] = {0, 1};
        const lmmc_numeric_real_view_t coefficients[] = {{two, NULL}, {four, NULL}};
        const lmmc_numeric_real_view_t rhs[] = {{two, NULL}, {eight, NULL}};
        const lmmc_numeric_sparse_view_t matrix = {2, 2, 2, offsets, columns, coefficients};
        const lmmc_numeric_iterative_problem_t problem = {
            &matrix, NULL, rhs, NULL,
            {LMMC_NUMERIC_ITERATIVE_CG, {zero, NULL}, {zero, NULL}, 20, 0,
             LMMC_NUMERIC_PRECONDITIONER_JACOBI, {NULL, NULL}, 0}};
        lmmc_numeric_iterative_result_t result = lmmc_numeric_iterative_q(&problem, &context);
        REQUIRE(result.code == LMMC_NUMERIC_OK && result.converged &&
            equal(lmmc_numeric_array_get(result.solution, 0), "1") &&
            equal(lmmc_numeric_array_get(result.solution, 1), "2") &&
            equal(result.final_residual_norm, "0"));
        lmmc_numeric_iterative_result_clear(&result);
        lmmc_decimal_delete(zero); lmmc_decimal_delete(two);
        lmmc_decimal_delete(four); lmmc_decimal_delete(eight);
        puts("C numeric SDK: canonical CSR, p100 Jacobi CG and returned-point residual verified");
    }
    return 0;
}
