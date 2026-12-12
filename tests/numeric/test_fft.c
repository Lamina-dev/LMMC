#include <lmmc/numeric_fft.h>
#include <lmmc/decimal_compare.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef lmmc_decimal_t D;

static D *number(const char *text) {
    uint32_t status = 0;
    D *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}
static D *integer(int64_t value) {
    uint32_t status = 0;
    lmmc_decimal_context_t policy;
    D *result = number("0");
    if (!lmmc_decimal_context_init(&policy, 20) ||
        !lmmc_decimal_set_i64_q(result, value, &policy, &status) || status) abort();
    return result;
}
static int equal(const D *a, const D *b) {
    uint32_t status = 0;
    int comparison = 2;
    return lmmc_decimal_order_q(&comparison, a, b, &status) && !status && !comparison;
}
static int near(const D *a, const D *b, const char *tolerance) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    int comparison = 2;
    D *delta = number("0"), *limit = number(tolerance);
    int ok = lmmc_decimal_context_init(&policy, 160) &&
        lmmc_decimal_subtract_q(delta, a, b, &policy, &status) &&
        lmmc_decimal_abs_q(delta, delta, &policy, &status) &&
        lmmc_decimal_order_q(&comparison, delta, limit, &status);
    lmmc_decimal_delete(delta);
    lmmc_decimal_delete(limit);
    return ok && !(status & LMMC_DECIMAL_ERRORS) && comparison < 0;
}

/* Reuse independently computed 140-digit roots in the direct O(n^2) DFT. */
static int reference_phases(D **cosines, D **sines, size_t n) {
    lmmc_numeric_context_t context;
    lmmc_numeric_result_t pi;
    uint32_t status = 0;
    D *phase = number("0"), *ratio = number("0"), *denominator = integer((int64_t)n);
    size_t j;
    CHECK(lmmc_numeric_context_init(&context, 140));
    pi = lmmc_numeric_pi_q(&context);
    CHECK(pi.code == LMMC_NUMERIC_OK && pi.value);
    for (j = 0; j < n; ++j) {
        lmmc_numeric_result_t cosine, sine;
        CHECK(lmmc_decimal_set_i64_q(ratio, (int64_t)(2 * j), &context.decimal, &status));
        CHECK(lmmc_decimal_divide_q(ratio, ratio, denominator, &context.decimal, &status));
        CHECK(lmmc_decimal_multiply_q(phase, pi.value, ratio, &context.decimal, &status));
        cosine = lmmc_numeric_real_q(LMMC_NUMERIC_COS, (lmmc_numeric_real_view_t){phase, NULL}, &context);
        sine = lmmc_numeric_real_q(LMMC_NUMERIC_SIN, (lmmc_numeric_real_view_t){phase, NULL}, &context);
        CHECK(cosine.code == LMMC_NUMERIC_OK && sine.code == LMMC_NUMERIC_OK);
        cosines[j] = cosine.value;
        sines[j] = sine.value;
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    lmmc_decimal_delete(pi.value);
    lmmc_decimal_delete(phase);
    lmmc_decimal_delete(ratio);
    lmmc_decimal_delete(denominator);
    return 1;
}

static int direct_bin(D *real, D *imaginary, const D *const *ar, const D *const *ai,
    D *const *cosines, D *const *sines, size_t n, size_t k, int inverse) {
    lmmc_numeric_context_t context;
    uint32_t status = 0;
    D *denominator = integer((int64_t)n), *t = number("0"), *u = number("0");
    size_t j;
    CHECK(lmmc_numeric_context_init(&context, 140));
    for (j = 0; j < n; ++j) {
        const size_t phase = (j * k) % n;
        CHECK(lmmc_decimal_multiply_q(t, ar[j], cosines[phase], &context.decimal, &status));
        CHECK(lmmc_decimal_multiply_q(u, ai[j], sines[phase], &context.decimal, &status));
        CHECK(inverse ? lmmc_decimal_subtract_q(t, t, u, &context.decimal, &status)
                      : lmmc_decimal_add_q(t, t, u, &context.decimal, &status));
        CHECK(lmmc_decimal_add_q(real, real, t, &context.decimal, &status));
        CHECK(lmmc_decimal_multiply_q(t, ar[j], sines[phase], &context.decimal, &status));
        CHECK(lmmc_decimal_multiply_q(u, ai[j], cosines[phase], &context.decimal, &status));
        CHECK(inverse ? lmmc_decimal_add_q(t, t, u, &context.decimal, &status)
                      : lmmc_decimal_subtract_q(t, u, t, &context.decimal, &status));
        CHECK(lmmc_decimal_add_q(imaginary, imaginary, t, &context.decimal, &status));
    }
    if (inverse) {
        CHECK(lmmc_decimal_divide_q(real, real, denominator, &context.decimal, &status));
        CHECK(lmmc_decimal_divide_q(imaginary, imaginary, denominator, &context.decimal, &status));
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    lmmc_decimal_delete(denominator);
    lmmc_decimal_delete(t);
    lmmc_decimal_delete(u);
    return 1;
}

static int direct_and_inverse(size_t selected_length, int64_t selected_precision) {
    static const size_t lengths[] = {1, 2, 3, 5, 6, 7, 8, 9, 16};
    const int64_t precisions[] = {15, 100};
    size_t p, l;
    int matched = 0;
    for (l = 0; l < sizeof(lengths) / sizeof(lengths[0]); ++l) {
        const size_t n = lengths[l];
        const D *ar[16], *ai[16], *br[16], *bi[16];
        D *owned[32], *cosines[16], *sines[16];
        size_t j;
        if (selected_length && n != selected_length) continue;
        CHECK(reference_phases(cosines, sines, n));
        for (j = 0; j < n; ++j) {
            owned[2 * j] = integer((int64_t)((7 * j + 3) % 11) - 5);
            owned[2 * j + 1] = integer((int64_t)((3 * j + 1) % 7) - 3);
            ar[j] = owned[2 * j]; ai[j] = owned[2 * j + 1];
        }
        for (p = 0; p < sizeof(precisions) / sizeof(precisions[0]); ++p) {
            lmmc_numeric_context_t context;
            lmmc_numeric_array_result_t forward, inverse, direct_inverse;
            size_t k;
            if (selected_precision && precisions[p] != selected_precision) continue;
            matched = 1;
            CHECK(lmmc_numeric_context_init(&context, precisions[p]));
            forward = lmmc_numeric_fft_q(ar, ai, n, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
            direct_inverse = lmmc_numeric_fft_q(ar, ai, n, LMMC_NUMERIC_FFT_INVERSE, LMMC_NUMERIC_FFT_AUTO, &context);
            CHECK(forward.code == LMMC_NUMERIC_OK && direct_inverse.code == LMMC_NUMERIC_OK);
            CHECK(lmmc_numeric_array_size(forward.array) == 2 * n);
            for (k = 0; k < n; ++k) {
                D *re = number("0"), *im = number("0");
                const char *bound = precisions[p] == 15 ? "1e-11" : "1e-95";
                CHECK(direct_bin(re, im, ar, ai, cosines, sines, n, k, 0));
                br[k] = lmmc_numeric_array_get(forward.array, 2 * k);
                bi[k] = lmmc_numeric_array_get(forward.array, 2 * k + 1);
                CHECK(near(br[k], re, bound) && near(bi[k], im, bound));
                lmmc_decimal_delete(re); lmmc_decimal_delete(im);
                re = number("0"); im = number("0");
                CHECK(direct_bin(re, im, ar, ai, cosines, sines, n, k, 1));
                CHECK(near(lmmc_numeric_array_get(direct_inverse.array, 2 * k), re, bound));
                CHECK(near(lmmc_numeric_array_get(direct_inverse.array, 2 * k + 1), im, bound));
                lmmc_decimal_delete(re); lmmc_decimal_delete(im);
            }
            inverse = lmmc_numeric_fft_q(br, bi, n, LMMC_NUMERIC_FFT_INVERSE, LMMC_NUMERIC_FFT_AUTO, &context);
            CHECK(inverse.code == LMMC_NUMERIC_OK);
            for (k = 0; k < n; ++k) {
                CHECK(near(lmmc_numeric_array_get(inverse.array, 2 * k), ar[k], precisions[p] == 15 ? "1e-12" : "1e-96"));
                CHECK(near(lmmc_numeric_array_get(inverse.array, 2 * k + 1), ai[k], precisions[p] == 15 ? "1e-12" : "1e-96"));
            }
            lmmc_numeric_array_delete(forward.array);
            lmmc_numeric_array_delete(inverse.array);
            lmmc_numeric_array_delete(direct_inverse.array);
        }
        for (j = 0; j < n; ++j) {
            lmmc_decimal_delete(cosines[j]);
            lmmc_decimal_delete(sines[j]);
            lmmc_decimal_delete(owned[2 * j]);
            lmmc_decimal_delete(owned[2 * j + 1]);
        }
    }
    return matched;
}

static int phase_radix4_parseval(void) {
    D *zero = number("0"), *one = number("1"), *minus = number("-1"), *four = number("4");
    const D *ar[4] = {one, zero, minus, zero}, *ai[4] = {zero, one, zero, minus};
    lmmc_numeric_context_t context;
    lmmc_numeric_array_result_t result;
    D *energy = number("0"), *square = number("0"), *sixteen = number("16");
    uint32_t status = 0;
    size_t k;
    CHECK(lmmc_numeric_context_init(&context, 100));
    result = lmmc_numeric_fft_q(ar, ai, 4, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_RADIX4, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    for (k = 0; k < 8; ++k) {
        const D *value = lmmc_numeric_array_get(result.array, k);
        CHECK(equal(value, k == 2 ? four : zero));
        CHECK(lmmc_decimal_multiply_q(square, value, value, &context.decimal, &status));
        CHECK(lmmc_decimal_add_q(energy, energy, square, &context.decimal, &status));
    }
    CHECK(equal(energy, sixteen));
    CHECK(!status);
    lmmc_numeric_array_delete(result.array);
    result = lmmc_numeric_fft_q(ar, ai, 4, LMMC_NUMERIC_FFT_INVERSE, LMMC_NUMERIC_FFT_RADIX4, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    for (k = 0; k < 8; ++k) CHECK(equal(lmmc_numeric_array_get(result.array, k), k == 6 ? one : zero));
    lmmc_numeric_array_delete(result.array);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(minus);
    lmmc_decimal_delete(four); lmmc_decimal_delete(energy); lmmc_decimal_delete(square); lmmc_decimal_delete(sixteen);
    return 1;
}

static int historical_lengths(size_t selected_length) {
    static const size_t lengths[] = {4, 16, 31, 32, 64, 127, 128, 256, 257, 512, 1024, 1999, 2039, 2048};
    D *zero = number("0"), *one = number("1");
    const D *ar[2048], *ai[2048];
    lmmc_numeric_context_t context;
    size_t l, k;
    int matched = 0;
    CHECK(lmmc_numeric_context_init(&context, 15));
    for (k = 0; k < 2048; ++k) { ar[k] = k ? zero : one; ai[k] = zero; }
    for (l = 0; l < sizeof(lengths) / sizeof(lengths[0]); ++l) {
        const size_t n = lengths[l];
        const int radix4 = n == 4 || n == 16 || n == 64 || n == 256 || n == 1024;
        lmmc_numeric_array_result_t result;
        if (selected_length && n != selected_length) continue;
        matched = 1;
        result = lmmc_numeric_fft_q(ar, ai, n, LMMC_NUMERIC_FFT_FORWARD,
            radix4 ? LMMC_NUMERIC_FFT_RADIX4 : LMMC_NUMERIC_FFT_AUTO, &context);
        CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 2 * n);
        for (k = 0; k < n; ++k) {
            CHECK(near(lmmc_numeric_array_get(result.array, 2 * k), one, "1e-12"));
            CHECK(near(lmmc_numeric_array_get(result.array, 2 * k + 1), zero, "1e-12"));
        }
        lmmc_numeric_array_delete(result.array);
    }
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
    return matched;
}

static int payload_padding_and_range(void) {
    D *x = number("10000000000000000000000000000000000000001");
    D *y = number("-10000000000000000000000000000000000000000");
    D *zero = number("-0"), *one = number("1");
    const D *ar[3] = {x, y, one}, *ai[3] = {zero, zero, zero};
    lmmc_numeric_context_t context;
    lmmc_numeric_array_result_t result;
    lmmc_numeric_fft_size_result_t size;
    CHECK(lmmc_numeric_context_init(&context, 3));
    result = lmmc_numeric_fft_q(ar, ai, 2, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    CHECK(equal(lmmc_numeric_array_get(result.array, 0), one));
    lmmc_numeric_array_delete(result.array);
    result = lmmc_numeric_fft_radix4_pad_q(ar, ai, 3, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && lmmc_numeric_array_size(result.array) == 8);
    CHECK(equal(lmmc_numeric_array_get(result.array, 0), x));
    CHECK(equal(lmmc_numeric_array_get(result.array, 2), y));
    CHECK(lmmc_decimal_sign(lmmc_numeric_array_get(result.array, 1)));
    CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.array, 6)));
    CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.array, 7)));
    lmmc_numeric_array_delete(result.array);
    size = lmmc_numeric_fft_radix4_next_size_q(10, &context);
    CHECK(size.code == LMMC_NUMERIC_OK && size.size == 16);
    size = lmmc_numeric_fft_radix4_next_size_q(16, &context);
    CHECK(size.code == LMMC_NUMERIC_OK && size.size == 16);
    size = lmmc_numeric_fft_radix4_next_size_q(1, &context);
    CHECK(size.code == LMMC_NUMERIC_OK && size.size == 1);
    size = lmmc_numeric_fft_radix4_next_size_q(SIZE_MAX, &context);
    CHECK(size.code == LMMC_NUMERIC_RESOURCE_LIMIT && !size.size);
    CHECK(lmmc_numeric_fft_radix4_next_size_q(0, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    context.decimal.emax = 2;
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_RANGE && !result.array);
    ar[0] = one;
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    lmmc_numeric_array_delete(result.array);
    context.decimal.emin = -2;
    ar[0] = x;
    CHECK(lmmc_decimal_set_text_exact_q(x, "1e-1000", 7, &(uint32_t){0}));
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.array, 0)));
    lmmc_numeric_array_delete(result.array);
    CHECK(lmmc_decimal_set_text_exact_q(x, "1e-3", 4, &(uint32_t){0}));
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_SUBNORMAL));
    CHECK(!(result.status & LMMC_DECIMAL_UNDERFLOW));
    CHECK(equal(lmmc_numeric_array_get(result.array, 0), x));
    lmmc_numeric_array_delete(result.array);
    CHECK(lmmc_decimal_set_text_exact_q(x, "1.234e-3", 8, &(uint32_t){0}));
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK && (result.status & LMMC_DECIMAL_SUBNORMAL));
    CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
    CHECK(!lmmc_decimal_is_zero(lmmc_numeric_array_get(result.array, 0)));
    lmmc_numeric_array_delete(result.array);
    lmmc_decimal_delete(x); lmmc_decimal_delete(y); lmmc_decimal_delete(zero); lmmc_decimal_delete(one);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *result;
    if (++state->calls == state->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++state->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) { if (!state->live) abort(); --state->live; free(value); }
}
typedef struct work { size_t remaining; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    if (steps > state->remaining) return 0;
    state->remaining -= steps;
    return 1;
}
static int failures_and_recovery(void) {
    D *zero = number("0"), *one = number("1"), *nan = number("NaN");
    const D *ar[4] = {one, zero, one, zero}, *ai[4] = {zero, one, zero, one};
    lmmc_numeric_context_t context;
    lmmc_numeric_array_result_t result;
    heap memory = {0, 0, 0};
    work budget = {0};
    size_t calls, fail;
    CHECK(lmmc_numeric_context_init(&context, 15));
    CHECK(lmmc_numeric_fft_q(ar, ai, 0, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_fft_q(NULL, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_RADIX4, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_fft_q(ar, ai, SIZE_MAX, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    CHECK(lmmc_numeric_fft_q(ar, ai, 1, (lmmc_numeric_fft_direction_t)17, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    CHECK(lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, (lmmc_numeric_fft_algorithm_t)17, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    ar[0] = nan;
    result = lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_DOMAIN && !result.array);
    ar[0] = one;
    context.decimal.precision = 0;
    CHECK(lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_INVALID_ARGUMENT);
    context.decimal.precision = LMMC_DECIMAL_MAX_PRECISION;
    CHECK(lmmc_numeric_fft_q(ar, ai, 1, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context).code == LMMC_NUMERIC_RESOURCE_LIMIT);
    context.decimal.precision = 15;
    context.max_coefficient_bits = 16;
    result = lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_RESOURCE_LIMIT && !result.array);
    context.max_coefficient_bits = SIZE_MAX;
    context.allocator = (lmmc_decimal_allocator_t){&memory, allocate, deallocate};
    result = lmmc_numeric_fft_q(ar, ai, 4, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_RADIX4, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    calls = memory.calls;
    lmmc_numeric_array_delete(result.array);
    CHECK(!memory.live);
    for (fail = 1; fail <= calls; ++fail) {
        memory.calls = 0; memory.fail_at = fail;
        result = lmmc_numeric_fft_q(ar, ai, 4, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_RADIX4, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.array && !memory.live);
    }
    memory.fail_at = 0;
    context.charge = charge; context.work_user = &budget;
    budget.remaining = SIZE_MAX;
    memory.calls = 0;
    result = lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    calls = memory.calls;
    lmmc_numeric_array_delete(result.array);
    CHECK(!memory.live);
    {
        const size_t steps = SIZE_MAX - budget.remaining;
        const size_t stops[] = {0, 1, steps / 4, steps / 2, steps - 1};
        for (fail = 0; fail < sizeof(stops) / sizeof(stops[0]); ++fail) {
            budget.remaining = stops[fail];
            result = lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
            CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && !result.array && !memory.live);
        }
    }
    context.charge = NULL;
    {
        const size_t failures[] = {1, 2, calls / 4, calls / 2, calls - 1, calls};
        for (fail = 0; fail < sizeof(failures) / sizeof(failures[0]); ++fail) {
            memory.calls = 0; memory.fail_at = failures[fail];
            result = lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
            CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.array && !memory.live);
        }
    }
    memory.fail_at = 0;
    result = lmmc_numeric_fft_q(ar, ai, 3, LMMC_NUMERIC_FFT_FORWARD, LMMC_NUMERIC_FFT_AUTO, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    lmmc_numeric_array_delete(result.array);
    CHECK(!memory.live);
    memory.calls = 0;
    result = lmmc_numeric_fft_radix4_pad_q(ar, ai, 3, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    calls = memory.calls;
    lmmc_numeric_array_delete(result.array);
    CHECK(!memory.live);
    for (fail = 1; fail <= calls; ++fail) {
        memory.calls = 0; memory.fail_at = fail;
        result = lmmc_numeric_fft_radix4_pad_q(ar, ai, 3, &context);
        CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && !result.array && !memory.live);
    }
    memory.fail_at = 0;
    result = lmmc_numeric_fft_radix4_pad_q(ar, ai, 3, &context);
    CHECK(result.code == LMMC_NUMERIC_OK);
    lmmc_numeric_array_delete(result.array);
    CHECK(!memory.live);
    lmmc_decimal_delete(zero); lmmc_decimal_delete(one); lmmc_decimal_delete(nan);
    return 1;
}

int main(int argc, char **argv) {
    int argument;
    for (argument = 2; argument < argc; ++argument) {
        const size_t size = strlen(argv[argument]);
        if (!size || size > 4 || strspn(argv[argument], "0123456789") != size) return 1;
    }
    if (argc == 4 && strcmp(argv[1], "direct") == 0) {
        const size_t length = (size_t)strtoul(argv[2], NULL, 10);
        const int64_t precision = strtoll(argv[3], NULL, 10);
        if (!length || (precision != 15 && precision != 100)) return 1;
        return direct_and_inverse(length, precision) ? 0 : 1;
    }
    if (argc == 3 && strcmp(argv[1], "historical") == 0) {
        const size_t length = (size_t)strtoul(argv[2], NULL, 10);
        if (!length) return 1;
        return historical_lengths(length) ? 0 : 1;
    }
    if (argc == 2) {
        if (strcmp(argv[1], "phase") == 0) return phase_radix4_parseval() ? 0 : 1;
        if (strcmp(argv[1], "payload") == 0) return payload_padding_and_range() ? 0 : 1;
        if (strcmp(argv[1], "failures") == 0) return failures_and_recovery() ? 0 : 1;
    }
    if (argc != 1) return 1;
    return direct_and_inverse(0, 0) && phase_radix4_parseval() && historical_lengths(0) &&
        payload_padding_and_range() && failures_and_recovery() ? 0 : 1;
}
