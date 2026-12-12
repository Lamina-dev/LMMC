#include <lmmc/decimal_arithmetic.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

#define RI (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT)
#define INVALID LMMC_DECIMAL_INVALID_OPERATION
#define A "123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901"
#define B "987654321098765432109876543210987654321098765432109876543210987654321098765432109876543210987654321098765432109"
#define C "314159265331415926533141592653314159265331415926533141592653314159265331415926533141592653314159265331415926535"
#define D "271828182827182818282718281828271828182827182818282718281828271828182827182818282718281828271828182827182818284"

typedef struct test_heap {
    size_t calls;
    size_t fail_at;
    size_t live;
    size_t bound;
    size_t largest;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
    if (bytes > heap->largest) heap->largest = bytes;
    if (heap->calls == heap->fail_at || bytes > heap->bound) return NULL;
    p = malloc(bytes);
    if (p) ++heap->live;
    return p;
}

static void test_deallocate(void *user, void *p) {
    test_heap *heap = user;
    if (p) {
        --heap->live;
        free(p);
    }
}

static int set(lmmc_decimal_t *a, const char *text) {
    uint32_t status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(a, text, strlen(text), &status));
    CHECK(status == 0);
    return 1;
}

static int equals(const lmmc_decimal_t *a, const char *expected) {
    uint32_t status = 0;
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    char *actual, *wanted;
    int match;
    CHECK(b && set(b, expected));
    actual = lmmc_decimal_to_scientific(a, 1, NULL, &status);
    wanted = lmmc_decimal_to_scientific(b, 1, NULL, &status);
    CHECK(actual && wanted && status == 0);
    match = strcmp(actual, wanted) == 0;
    if (!match) fprintf(stderr, "expected %s, got %s\n", wanted, actual);
    lmmc_decimal_buffer_free(wanted, NULL);
    lmmc_decimal_buffer_free(actual, NULL);
    lmmc_decimal_delete(b);
    CHECK(match);
    return 1;
}

static int sum_case(const char *a, const char *b, const char *c, const char *d,
                    int subtract, const char *expected, uint32_t flags,
                    const lmmc_decimal_context_t *ctx,
                    const lmmc_decimal_allocator_t *alloc) {
    const char *texts[] = {a, b, c, d, "-7.00"};
    lmmc_decimal_t *v[5];
    lmmc_decimal_context_t saved;
    uint32_t status = 0;
    int i, alias;
    memcpy(&saved, ctx, sizeof saved);
    for (i = 0; i < 5; ++i) {
        v[i] = lmmc_decimal_new(alloc, &status);
        CHECK(v[i] && status == 0);
    }
    for (alias = 0; alias < 5; ++alias) {
        for (i = 0; i < 5; ++i) CHECK(set(v[i], texts[i]));
        status = LMMC_DECIMAL_FPU_ERROR;
        CHECK(lmmc_decimal_sum_products_q(v[alias], v[0], v[1], v[2], v[3],
                                          subtract, ctx, &status));
        CHECK(status == (flags | LMMC_DECIMAL_FPU_ERROR));
        CHECK(equals(v[alias], expected));
        CHECK(memcmp(&saved, ctx, sizeof saved) == 0);
        for (i = 0; i < 5; ++i) {
            if (i != alias) CHECK(equals(v[i], texts[i]));
        }
    }
    for (i = 0; i < 5; ++i) lmmc_decimal_delete(v[i]);
    return 1;
}

static int fixtures(void) {
    /* Independent integer reference: N=A*B +/- C*D, quantum=-220.
     * For k=digits(abs(N))-p, divmod(abs(N),10^k) gives q,r; increment
     * q iff 2*r>10^k or (2*r==10^k and q odd). No Decimal arithmetic
     * generates these fixtures. The four fixed 111-digit integers are above. */
    static const struct {
        int precision;
        const char *sum;
        const char *difference;
    } cases[] = {
        {15, "207329973350383e-13", "365352889236602e-14"},
        {100,
         "2073299733503833605080033723680968408685393344500268984813199863517637282855395457935902718758626589e-98",
         "3653528892366022994436669309963673632048368033310036870341523693735204370043625637071373083713838360e-99"},
        {200,
         "20732997335038336050800337236809684086853933445002689848131998635176372828553954579359027187586265891723662906525664315442916068371326570519836153420253964978852431461567946642525065013889333536352616e-198",
         "36535288923660229944366693099636736320483680333100368703415236937352043700436256370713730837138383603720539411125005714712433560951236655043122995399112232529391216551887120985083512031497831196448731e-199"}
    };
    lmmc_decimal_context_t ctx;
    char a[256], b[256], c[256], midpoint[256], expected[256];
    size_t i;
    int p;
    for (i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        p = cases[i].precision;
        CHECK(lmmc_decimal_context_init(&ctx, p));
        CHECK(sum_case(A "e-110", B "e-110", C "e-110", D "e-110", 0,
                       cases[i].sum, RI, &ctx, NULL));
        CHECK(sum_case(A "e-110", B "e-110", C "e-110", D "e-110", 1,
                       cases[i].difference, RI, &ctx, NULL));
        /* (10^p+1)(10^p-1) - 10^p*10^p = -1. */
        a[0] = c[0] = '1';
        memset(a + 1, '0', (size_t)p);
        memset(c + 1, '0', (size_t)p);
        a[p] = '1';
        a[p + 1] = c[p + 1] = '\0';
        memset(b, '9', (size_t)p);
        b[p] = '\0';
        CHECK(sum_case(a, b, c, c, 1, "-1", 0, &ctx, NULL));
        /* Halfway above 1 with an even retained digit, then a tiny tail. */
        midpoint[0] = expected[0] = '1';
        midpoint[1] = expected[1] = '.';
        memset(midpoint + 2, '0', (size_t)p - 1);
        memset(expected + 2, '0', (size_t)p - 1);
        midpoint[p + 1] = '5';
        midpoint[p + 2] = '\0';
        expected[p + 1] = '\0';
        CHECK(sum_case(midpoint, "1", "0", "1", 0, expected, RI, &ctx, NULL));
        expected[p] = '1';
        CHECK(sum_case(midpoint, "1", "1e-1000", "1e-1000", 0,
                       expected, RI, &ctx, NULL));
    }
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(sum_case("1.23456789012345", "9.87654321098765", "3.14159265358979",
                   "2.71828182845904", 0, "207329973363756e-13", RI, &ctx, NULL));
    CHECK(sum_case("1.23456789012345e100", "9.87654321098765e100", "3.14159265358979e100",
                   "2.71828182845904e100", 1, "365352889102857e186", RI, &ctx, NULL));
    CHECK(sum_case("1.23456789012345e-100", "9.87654321098765e-100", "3.14159265358979e-100",
                   "2.71828182845904e-100", 0, "207329973363756e-213", RI, &ctx, NULL));
    CHECK(sum_case("1.20", "2.0", "3.00", "4", 0, "14.400", 0, &ctx, NULL));
    CHECK(lmmc_decimal_context_set_precision(&ctx, 2));
    CHECK(sum_case("10", "10", "0", "1", 0, "1.0e2", LMMC_DECIMAL_ROUNDED, &ctx, NULL));
    return 1;
}

static int rounding(void) {
    static const char *positive[] = {"1.3", "1.2", "1.3", "1.2", "1.3", "1.2", "1.2", "1.2", "1.2"};
    static const char *negative[] = {"-1.3", "-1.2", "-1.2", "-1.3", "-1.3", "-1.2", "-1.2", "-1.2", "-1.2"};
    lmmc_decimal_context_t ctx;
    int mode;
    CHECK(lmmc_decimal_context_init(&ctx, 2));
    for (mode = LMMC_DECIMAL_ROUND_UP; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        const char *zero = mode == LMMC_DECIMAL_ROUND_FLOOR ? "-0.000" : "0.000";
        CHECK(lmmc_decimal_context_set_round(&ctx, mode));
        CHECK(sum_case("1.5", "1.5", "1", "1", 1, positive[mode], RI, &ctx, NULL));
        CHECK(sum_case("1", "1", "1.5", "1.5", 1, negative[mode], RI, &ctx, NULL));
        CHECK(sum_case("1.20", "2.0", "1.2", "2", 1, zero, 0, &ctx, NULL));
        CHECK(sum_case("-0.00", "2.0", "0.0", "-3", 0, "-0.000", 0, &ctx, NULL));
        CHECK(sum_case("-0.00", "-2.0", "0.0", "3", 0, "0.000", 0, &ctx, NULL));
        CHECK(sum_case("-0.00", "2.0", "0.0", "-3", -7, zero, 0, &ctx, NULL));
    }
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_05UP));
    CHECK(sum_case("1", "1", "1e-1000", "1e-1000", 0, "1.1", RI, &ctx, NULL));
    CHECK(sum_case("-1", "1", "1e-1000", "1e-1000", 1, "-1.1", RI, &ctx, NULL));
    return 1;
}

static int specials(void) {
    lmmc_decimal_context_t ctx;
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    CHECK(sum_case("NaN11", "sNaN22", "-sNaN33", "sNaN44", 1, "NaN22", INVALID, &ctx, NULL));
    CHECK(sum_case("NaN11", "2", "NaN33", "-sNaN12345", 1, "-NaN345", INVALID, &ctx, NULL));
    CHECK(sum_case("-NaN11", "NaN22", "NaN33", "NaN44", 1, "-NaN11", 0, &ctx, NULL));
    CHECK(sum_case("1", "2", "3", "-NaN12345", 1, "-NaN345", 0, &ctx, NULL));
    CHECK(sum_case("Infinity", "0", "NaN33", "1", 0, "NaN", INVALID, &ctx, NULL));
    CHECK(sum_case("NaN11", "1", "0", "-Infinity", 0, "NaN", INVALID, &ctx, NULL));
    CHECK(sum_case("Infinity", "0", "1", "-sNaN44", 0, "-NaN44", INVALID, &ctx, NULL));
    CHECK(sum_case("-sNaN11", "1", "0", "Infinity", 0, "-NaN11", INVALID, &ctx, NULL));
    CHECK(sum_case("Infinity", "2", "Infinity", "3", 1, "NaN", INVALID, &ctx, NULL));
    CHECK(sum_case("Infinity", "-2", "-Infinity", "3", 0, "-Infinity", 0, &ctx, NULL));
    CHECK(sum_case("Infinity", "-2", "-Infinity", "-3", 1, "-Infinity", 0, &ctx, NULL));
    CHECK(sum_case("1", "2", "Infinity", "-3", 1, "Infinity", 0, &ctx, NULL));
    CHECK(sum_case("1", "2", "NaN33", "Infinity", 0, "NaN33", 0, &ctx, NULL));
    ctx.precision = 0;
    CHECK(sum_case("sNaN11", "1", "0", "Infinity", 0, "NaN", LMMC_DECIMAL_INVALID_CONTEXT, &ctx, NULL));
    return 1;
}

static int extreme(void) {
    test_heap heap = {0, 0, 0, 4096, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx;
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(sum_case("1e250000000000000000", "1e250000000000000000",
                   "1e-250000000000000000", "1e-250000000000000000", 0,
                   "1.00000000000000e500000000000000000", RI, &ctx, &alloc));
    CHECK(lmmc_decimal_context_set_round(&ctx, LMMC_DECIMAL_ROUND_DOWN));
    CHECK(sum_case("1e250000000000000000", "1e250000000000000000",
                   "1e-250000000000000000", "1e-250000000000000000", 1,
                   "9.99999999999999e499999999999999999", RI, &ctx, &alloc));
    CHECK(sum_case("1e-250000000000000000", "1e-250000000000000000",
                   "1e250000000000000000", "1e250000000000000000", 1,
                   "-9.99999999999999e499999999999999999", RI, &ctx, &alloc));
    CHECK(lmmc_decimal_context_init(&ctx, 3));
    CHECK(sum_case("1e900000000000000000", "1e900000000000000000",
                   "1e900000000000000000", "1e900000000000000000", 1,
                   "0e999999999999999999", LMMC_DECIMAL_CLAMPED, &ctx, &alloc));
    CHECK(sum_case("1e-900000000000000000", "1e-900000000000000000",
                   "1e-900000000000000000", "1e-900000000000000000", 1,
                   "0e-1000000000000000001", LMMC_DECIMAL_CLAMPED, &ctx, &alloc));
    CHECK(sum_case("1e900000000000000000", "1e900000000000000000",
                   "1e-900000000000000000", "1e-900000000000000000", 0,
                   "Infinity", RI | LMMC_DECIMAL_OVERFLOW, &ctx, &alloc));
    CHECK(sum_case("1e-900000000000000000", "1e-900000000000000000", "0", "1", 0,
                   "0e-1000000000000000001", RI | LMMC_DECIMAL_SUBNORMAL |
                   LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_CLAMPED, &ctx, &alloc));
    CHECK(lmmc_decimal_context_set_emax(&ctx, 9));
    CHECK(lmmc_decimal_context_set_emin(&ctx, -9));
    CHECK(sum_case("1e9", "10", "9999999999", "1", 1, "1", 0, &ctx, &alloc));
    CHECK(sum_case("1e-6", "1e-6", "1e-6", "4e-6", 0, "0e-11",
                   RI | LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_CLAMPED,
                   &ctx, &alloc));
    CHECK(sum_case("1e-6", "1e-6", "1e-6", "9e-6", 0, "1e-11",
                   LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_SUBNORMAL, &ctx, &alloc));
    CHECK(lmmc_decimal_context_set_clamp(&ctx, LMMC_DECIMAL_CLAMP_IEEE_754));
    CHECK(sum_case("1e4", "1e4", "0e4", "1e4", 0, "1.0e8", LMMC_DECIMAL_CLAMPED, &ctx, &alloc));
    CHECK(heap.live == 0 && heap.largest <= heap.bound);
    return 1;
}



static int status_accumulation(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    CHECK(a && out && lmmc_decimal_context_init(&ctx, 2));
    CHECK(set(a, "1.25"));
    status = INVALID;
    CHECK(lmmc_decimal_sum_products_q(out, a, a, a, a, 0, &ctx, &status));
    CHECK(equals(out, "3.1") && status == (INVALID | RI));
    status = 0;
    CHECK(lmmc_decimal_sum_products_q(a, a, a, a, a, 1, &ctx, &status));
    CHECK(equals(a, "0.0000") && !status);
    CHECK(set(a, "-sNaN7"));
    CHECK(lmmc_decimal_sum_products_q(a, a, a, a, a, 1, &ctx, &status));
    CHECK(equals(a, "-NaN7") && status == INVALID);
    lmmc_decimal_delete(out);
    lmmc_decimal_delete(a);
    return 1;
}

static int allocation_failures(void) {
    static const char *texts[][5] = {
        {A "e-110", B "e-110", C "e-110", D "e-110", "-7.00"},
        {A "e-110", B "e-110", C "e-110", D "e-110", "-7.00"},
        {A "e-110", B "e-110", C "e-110", D "e-110", "-7.00"},
        {"-sNaN" A B, "1", "2", "3", "-7.00"},
        {"1e500000000000000000", "1", "1e-500000000000000000", "1", "-7.00"},
        {A, B, A, B, "-7.00"}
    };
    test_heap heap = {0, 0, 0, SIZE_MAX, 0};
    lmmc_decimal_allocator_t alloc = {&heap, test_allocate, test_deallocate};
    lmmc_decimal_context_t ctx, saved;
    lmmc_decimal_t *v[5], *expected;
    uint32_t status = 0, expected_status = 0;
    size_t op, ordinal, allocations, live;
    int i, alias, ret, subtract;
    CHECK(lmmc_decimal_context_init(&ctx, 100));
    for (i = 0; i < 5; ++i) {
        v[i] = lmmc_decimal_new(&alloc, &status);
        CHECK(v[i] && !status);
    }
    expected = lmmc_decimal_new(NULL, &status);
    CHECK(expected && !status);
    for (op = 0; op < sizeof texts / sizeof texts[0]; ++op) {
        subtract = op != 0;
        for (alias = 0; alias < 5; ++alias) {
            allocations = 0;
            for (ordinal = 0; ordinal <= allocations + 1; ++ordinal) {
                heap.fail_at = 0;
                for (i = 0; i < 5; ++i) CHECK(set(v[i], texts[op][i]));
                live = heap.live;
                heap.calls = 0;
                heap.fail_at = ordinal;
                status = LMMC_DECIMAL_DIVISION_BY_ZERO;
                memcpy(&saved, &ctx, sizeof saved);
                ret = lmmc_decimal_sum_products_q(v[alias], v[0], op == 2 ? v[0] : v[1],
                                                  v[2], op == 2 ? v[2] : v[3], subtract, &ctx, &status);
                heap.fail_at = 0;
                CHECK(memcmp(&saved, &ctx, sizeof saved) == 0);
                if (!ordinal) {
                    CHECK(ret);
                    allocations = heap.calls;
                    expected_status = status;
                    CHECK(lmmc_decimal_copy_q(expected, v[alias], &status));
                } else if (ordinal <= allocations) {
                    CHECK(!ret && (status & LMMC_DECIMAL_MALLOC_ERROR));
                    CHECK(status & LMMC_DECIMAL_DIVISION_BY_ZERO);
                    if (op == 3) CHECK(status & INVALID);
                    CHECK(heap.live == live);
                    for (i = 0; i < 5; ++i) CHECK(equals(v[i], texts[op][i]));
                    status = LMMC_DECIMAL_DIVISION_BY_ZERO;
                    CHECK(lmmc_decimal_sum_products_q(v[alias], v[0], op == 2 ? v[0] : v[1],
                                                       v[2], op == 2 ? v[2] : v[3], subtract, &ctx, &status));
                } else {
                    CHECK(ret);
                }
                CHECK(status == expected_status);
                {
                    char *text = lmmc_decimal_to_scientific(expected, 1, NULL, &status);
                    CHECK(text && equals(v[alias], text));
                    lmmc_decimal_buffer_free(text, NULL);
                }
            }
        }
    }
    for (i = 0; i < 5; ++i) CHECK(set(v[i], texts[0][i]));
    heap.calls = 0;
    heap.fail_at = 1;
    status = LMMC_DECIMAL_DIVISION_BY_ZERO;
    CHECK(!lmmc_decimal_sum_products_q(v[4], v[0], v[1], v[2], v[3], 0, &ctx, &status));
    CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | LMMC_DECIMAL_MALLOC_ERROR));
    heap.fail_at = 0;
    CHECK(equals(v[4], "-7.00"));
    status = 0;
    CHECK(lmmc_decimal_sum_products_q(v[4], v[0], v[1], v[2], v[3], 0, &ctx, &status));
    lmmc_decimal_delete(expected);
    for (i = 0; i < 5; ++i) lmmc_decimal_delete(v[i]);
    CHECK(heap.live == 0);
    return 1;
}

int main(void) {
    return fixtures() && rounding() && specials() && extreme() &&
           status_accumulation() && allocation_failures() ? EXIT_SUCCESS : EXIT_FAILURE;
}
