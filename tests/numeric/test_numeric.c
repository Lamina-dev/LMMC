#include <lmmc/numeric.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_inspect.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef struct heap {
    size_t calls;
    size_t fail_at;
    size_t live;
} heap;

static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *value;
    ++state->calls;
    if (state->fail_at && state->calls == state->fail_at) return NULL;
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


static lmmc_numeric_complex_result_t execute(unsigned task, lmmc_decimal_t *const inputs[4],
                                            const lmmc_numeric_context_t *context) {
    lmmc_numeric_real_view_t a = {inputs[0], NULL};
    lmmc_numeric_real_view_t b = {inputs[1], NULL};
    lmmc_numeric_real_view_t c = {inputs[2], NULL};
    lmmc_numeric_real_view_t d = {inputs[3], NULL};
    if (task == 0) {
        const lmmc_numeric_result_t result = lmmc_numeric_real_q(LMMC_NUMERIC_SIN, a, context);
        lmmc_numeric_complex_result_t converted = {result.code, result.status, result.value, NULL};
        return converted;
    }
    if (task == 3) return lmmc_numeric_real_principal_q(LMMC_NUMERIC_LN, a, context);
    return lmmc_numeric_complex_arithmetic_q(task == 1 ? LMMC_NUMERIC_MULTIPLY : LMMC_NUMERIC_DIVIDE,
                                            a, b, c, d, context);
}

static int ownership_and_faults(void) {
    lmmc_decimal_t *inputs[4] = {number("1"), number("2"), number("3"), number("4")};
    lmmc_numeric_context_t context;
    heap state = {0, 0, 0};
    unsigned task;
    size_t checkpoints = 0;
    CHECK(lmmc_numeric_context_init(&context, 7));
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    for (task = 0; task != 4; ++task) {
        size_t count, fail_at;
        lmmc_numeric_complex_result_t result;
        if (task == 3) {
            uint32_t status = 0;
            CHECK(lmmc_decimal_set_i64_exact_q(inputs[0], -1, &status) && status == 0);
        }
        state.calls = 0;
        result = execute(task, inputs, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.real);
        CHECK(equal(result.real, task == 0 ? "0.8414710" : task == 1 ? "-5" : task == 2 ? "0.44" : "0"));
        if (task) CHECK(result.imaginary &&
            equal(result.imaginary, task == 1 ? "10" : task == 2 ? "0.08" : "3.141593"));
        else CHECK(result.imaginary == NULL);
        count = state.calls;
        CHECK(count != 0);
        lmmc_decimal_delete(result.real);
        lmmc_decimal_delete(result.imaginary);
        CHECK(state.live == 0);
        for (fail_at = 1; fail_at <= count; ++fail_at) {
            state.calls = 0;
            state.fail_at = fail_at;
            result = execute(task, inputs, &context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE);
            CHECK((result.status & LMMC_DECIMAL_MALLOC_ERROR) != 0);
            CHECK(result.real == NULL && result.imaginary == NULL && state.live == 0);
            ++checkpoints;
        }
        state.fail_at = 0;
        CHECK(equal(inputs[0], task == 3 ? "-1" : "1") && equal(inputs[1], "2") &&
              equal(inputs[2], "3") && equal(inputs[3], "4"));
    }
    for (task = 0; task != 4; ++task) lmmc_decimal_delete(inputs[task]);
    printf("allocation failure checkpoints: %zu\n", checkpoints);
    return 1;
}

static int denominator_allocator(void) {
    heap input = {0}, execution = {0};
    lmmc_decimal_allocator_t allocator = {&input, allocate, deallocate};
    lmmc_numeric_context_t context;
    lmmc_numeric_real_view_t view;
    lmmc_numeric_result_t result;
    lmmc_decimal_t *numerator = number("8"), *denominator, *saved;
    char text[203];
    uint32_t status = 0;
    size_t calls, allocations, live, fail;
    text[0] = '2'; text[1] = '.';
    memset(text + 2, '0', 200); text[202] = '\0';
    denominator = lmmc_decimal_new(&allocator, &status);
    CHECK(denominator && lmmc_decimal_set_text_exact_q(denominator, text, strlen(text), &status));
    CHECK(status == 0 && lmmc_decimal_exponent(denominator) == -200);
    saved = number(text);
    CHECK(lmmc_numeric_context_init(&context, 15));
    context.allocator.user = &execution;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    view.numerator = numerator; view.denominator = denominator;
    calls = input.calls; input.fail_at = calls + 1;
    result = lmmc_numeric_real_q(LMMC_NUMERIC_SQRT, view, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.status == 0 && equal(result.value, "2"));
    CHECK(input.calls == calls && lmmc_decimal_same_representation(denominator, saved));
    allocations = execution.calls; live = execution.live;
    CHECK(allocations != 0);
    for (fail = 1; fail <= allocations; ++fail) {
        lmmc_numeric_result_t failure;
        execution.calls = 0; execution.fail_at = fail;
        failure = lmmc_numeric_real_q(LMMC_NUMERIC_SQRT, view, &context);
        CHECK(failure.code == LMMC_NUMERIC_ALLOCATION_FAILURE && failure.value == NULL);
        CHECK((failure.status & LMMC_DECIMAL_MALLOC_ERROR) && execution.live == live);
        CHECK(input.calls == calls && lmmc_decimal_same_representation(denominator, saved));
        CHECK(equal(numerator, "8") && equal(result.value, "2"));
    }
    lmmc_decimal_delete(result.value);
    CHECK(execution.live == 0);
    lmmc_decimal_delete(denominator);
    CHECK(input.live == 0);
    lmmc_decimal_delete(saved);
    lmmc_decimal_delete(numerator);
    return 1;
}

typedef struct work {
    size_t calls;
    size_t stop_at;
} work;

static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    (void)steps;
    return ++state->calls != state->stop_at;
}

static int context_and_interrupts(void) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t result;
    lmmc_decimal_t *one = number("1");
    lmmc_numeric_real_view_t input = {one, NULL};
    heap state = {0, 0, 0};
    work accounting = {0, 12};
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(!lmmc_numeric_context_init(&context, 0) && context.decimal.precision == 15);
    context.allocator.user = &state;
    context.allocator.allocate = allocate;
    context.allocator.deallocate = deallocate;
    context.work_user = &accounting;
    context.charge = charge;
    result = lmmc_numeric_real_q(LMMC_NUMERIC_SIN, input, &context);
    CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && result.value == NULL && result.status == 0);
    CHECK(accounting.calls == accounting.stop_at && state.live == 0 && equal(one, "1"));
    context.charge = NULL;
    context.max_coefficient_bits = 64;
    CHECK(lmmc_decimal_context_set_precision(&context.decimal, 100));
    result = lmmc_numeric_pi_q(&context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && result.value == NULL && state.live == 0);
    context.max_coefficient_bits = SIZE_MAX;
    CHECK(lmmc_decimal_context_set_precision(&context.decimal, 15));
    result = lmmc_numeric_pi_q(&context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, "3.14159265358979"));
    CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
    lmmc_decimal_delete(result.value);
    CHECK(state.live == 0);
    lmmc_decimal_delete(one);
    return 1;
}

static int charge_budget(void *user, size_t steps) {
    size_t *remaining = (size_t *)user;
    if (steps > *remaining) return 0;
    *remaining -= steps;
    return 1;
}

static int rational_root_boundaries(void) {
    char above[2002], below[2001], upper[102], lower[103];
    lmmc_decimal_t *inputs[2], *denominator = number("1e2000");
    const int64_t precisions[] = {15, 100};
    const int rounds[] = {LMMC_DECIMAL_ROUND_FLOOR, LMMC_DECIMAL_ROUND_CEILING, LMMC_DECIMAL_ROUND_HALF_EVEN};
    size_t p, side, mode;
    above[0] = '1';
    memset(above + 1, '0', 1999);
    above[2000] = '1';
    above[2001] = '\0';
    memset(below, '9', 2000);
    below[2000] = '\0';
    inputs[0] = number(above);
    inputs[1] = number(below);
    for (p = 0; p < sizeof(precisions) / sizeof(precisions[0]); ++p) {
        const size_t precision = (size_t)precisions[p];
        upper[0] = '1'; upper[1] = '.';
        memset(upper + 2, '0', precision - 2);
        upper[precision] = '1'; upper[precision + 1] = '\0';
        lower[0] = '0'; lower[1] = '.';
        memset(lower + 2, '9', precision);
        lower[precision + 2] = '\0';
        for (side = 0; side < 2; ++side) for (mode = 0; mode < sizeof(rounds) / sizeof(rounds[0]); ++mode) {
            lmmc_numeric_context_t context;
            lmmc_numeric_real_view_t input = {inputs[side], denominator};
            lmmc_numeric_result_t result;
            size_t remaining = 10000000;
            const char *expected = side == 0 && rounds[mode] == LMMC_DECIMAL_ROUND_CEILING ? upper :
                side == 1 && rounds[mode] == LMMC_DECIMAL_ROUND_FLOOR ? lower : "1";
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            context.decimal.round = rounds[mode];
            context.work_user = &remaining;
            context.charge = charge_budget;
            result = lmmc_numeric_real_q(LMMC_NUMERIC_SQRT, input, &context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.value && equal(result.value, expected));
            CHECK(result.status == (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED));
            lmmc_decimal_delete(result.value);
        }
    }
    lmmc_decimal_delete(inputs[0]);
    lmmc_decimal_delete(inputs[1]);
    lmmc_decimal_delete(denominator);
    return 1;
}

static int invalid_enums(void) {
    const int invalid[] = {-1, LMMC_NUMERIC_LI + 1, 99};
    lmmc_numeric_context_t context;
    lmmc_decimal_t *one = number("1");
    lmmc_numeric_real_view_t input = {one, NULL};
    size_t i;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        lmmc_numeric_result_t real;
        lmmc_numeric_complex_result_t complex;
        real = lmmc_numeric_real_q((lmmc_numeric_function_t)invalid[i], input, &context);
        CHECK(real.code == LMMC_NUMERIC_INVALID_ARGUMENT && !real.value);
        complex = lmmc_numeric_real_principal_q((lmmc_numeric_function_t)invalid[i], input, &context);
        CHECK(complex.code == LMMC_NUMERIC_INVALID_ARGUMENT && !complex.real && !complex.imaginary);
        complex = lmmc_numeric_complex_q((lmmc_numeric_function_t)invalid[i], input, input, &context);
        CHECK(complex.code == LMMC_NUMERIC_INVALID_ARGUMENT && !complex.real && !complex.imaginary);
        complex = lmmc_numeric_complex_arithmetic_q((lmmc_numeric_binary_t)invalid[i],
            input, input, input, input, &context);
        CHECK(complex.code == LMMC_NUMERIC_INVALID_ARGUMENT && !complex.real && !complex.imaginary);
    }
    lmmc_decimal_delete(one);
    return 1;
}

int main(void) {
    return denominator_allocator() && ownership_and_faults() && context_and_interrupts() &&
        rational_root_boundaries() && invalid_enums() ? 0 : 1;
}
