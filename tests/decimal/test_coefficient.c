#include "decimal_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

typedef struct test_heap {
    size_t fail_after;
    size_t calls;
    size_t live;
} test_heap;

static void *test_allocate(void *user, size_t bytes) {
    test_heap *heap = user;
    void *p;
    ++heap->calls;
    if (heap->fail_after != SIZE_MAX) {
        if (!heap->fail_after) return NULL;
        --heap->fail_after;
    }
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

static int valid(const dec_nat *a) {
    return a->limbs && a->cap >= 2 && a->len <= a->cap &&
        (a->limbs != a->small || a->cap == 2) &&
        (!a->len || a->limbs[a->len - 1] != 0);
}

static int parse(dec_nat *a, const char *text, const dec_allocator *alloc) {
    CHECK(dec_nat_from_digits(a, text, strlen(text), alloc));
    CHECK(valid(a));
    return 1;
}

static int equals(const dec_nat *a, const char *text, const dec_allocator *alloc) {
    dec_nat expected;
    dec_nat_init(&expected);
    CHECK(parse(&expected, text, alloc));
    CHECK(valid(a) && dec_nat_cmp(a, &expected) == 0);
    dec_nat_free(&expected, alloc);
    return 1;
}

static int digit_boundaries(const dec_allocator *alloc) {
    const size_t large[] = {100, 128, 256, 1000, 4096};
    char text[4098];
    size_t i, n, digits;
    dec_nat a;
    dec_nat_init(&a);
    CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == 1);
    for (i = 0; i < 81 + sizeof(large) / sizeof(*large); ++i) {
        n = i <= 80 ? i : large[i - 81];
        memset(text, '0', n + 1);
        text[0] = '1';
        text[n + 1] = '\0';
        CHECK(parse(&a, text, alloc));
        CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == n + 1);
        text[n] = n ? '1' : '2';
        CHECK(parse(&a, text, alloc));
        CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == n + 1);
        memset(text, '9', n ? n : 1);
        if (!n) text[0] = '0';
        text[n ? n : 1] = '\0';
        CHECK(parse(&a, text, alloc));
        CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == (n ? n : 1));
    }
    CHECK(dec_nat_set_u64(&a, UINT64_MAX));
    CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == 20);
    /* Independent binary boundaries, not coefficients produced by power10. */
    CHECK(parse(&a, "18446744073709551616", alloc));
    CHECK(a.len == 2 && a.limbs[0] == 0 && a.limbs[1] == 1);
    CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == 20);
    CHECK(parse(&a, "340282366920938463463374607431768211455", alloc));
    CHECK(a.len == 2 && a.limbs[0] == UINT64_MAX && a.limbs[1] == UINT64_MAX);
    CHECK(dec_nat_decimal_digits(&a, &digits, alloc) && digits == 39);
    dec_nat_free(&a, alloc);
    return 1;
}

static int multiplication(const dec_allocator *alloc) {
    const uint64_t powers[] = {0, 1, 15, 19, 20, 38, 39, 100, 257, 1000};
    const char *coefficient = "123456789012345678901234567890123456789";
    char expected[1040];
    size_t i, alias, len = strlen(coefficient);
    dec_nat a, out;
    dec_nat_init(&a);
    dec_nat_init(&out);
    for (alias = 0; alias < 2; ++alias) {
        for (i = 0; i < sizeof(powers) / sizeof(*powers); ++i) {
            size_t power = (size_t)powers[i];
            CHECK(parse(&a, coefficient, alloc));
            memcpy(expected, coefficient, len);
            memset(expected + len, '0', power);
            expected[len + power] = '\0';
            CHECK(dec_nat_mul_pow10(alias ? &a : &out, &a, powers[i], alloc));
            CHECK(equals(alias ? &a : &out, expected, alloc));
            if (!alias) CHECK(equals(&a, coefficient, alloc));
        }
    }
    CHECK(dec_nat_set_u64(&a, 0));
    CHECK(dec_nat_mul_pow10(&out, &a, UINT64_MAX, alloc) && out.len == 0);
    CHECK(dec_nat_mul_pow10(&a, &a, UINT64_MAX, alloc) && a.len == 0);
    dec_nat_free(&a, alloc);
    dec_nat_free(&out, alloc);
    return 1;
}

static int division(const dec_allocator *alloc) {
    static const struct {
        const char *a;
        uint64_t power;
        const char *q;
        int nonzero, half;
    } cases[] = {
        {"0", 0, "0", 0, -1},
        {"123456789012345678901234567890", 0, "123456789012345678901234567890", 0, -1},
        {"0", UINT64_MAX, "0", 0, -1},
        {"1", UINT64_MAX, "0", 1, -1},
        {"12345678901234567890123456789012345678901234567890", UINT64_MAX, "0", 1, -1},
        {"1234500", 2, "12345", 0, -1},
        {"1234501", 2, "12345", 1, -1},
        {"1234549", 2, "12345", 1, -1},
        {"1234550", 2, "12345", 1, 0},
        {"1234551", 2, "12345", 1, 1},
        {"9999999999999999999", 19, "0", 1, 1},
        {"4999999999999999999", 19, "0", 1, -1},
        {"5000000000000000000", 19, "0", 1, 0},
        {"5000000000000000001", 19, "0", 1, 1},
        {"49999999999999999999", 20, "0", 1, -1},
        {"50000000000000000000", 20, "0", 1, 0},
        {"50000000000000000001", 20, "0", 1, 1},
        {"12345" "5" "00000" "00000" "00000" "00000", 21, "12345", 1, 0},
        {"12345" "5" "00000" "00000" "00000" "00001", 21, "12345", 1, 1},
        {"12345" "4" "99999" "99999" "99999" "99999", 21, "12345", 1, -1}
    };
    dec_nat a, q;
    char text[106];
    size_t i, alias;
    int nonzero, half;
    dec_nat_init(&a);
    dec_nat_init(&q);
    for (alias = 0; alias < 2; ++alias) {
        for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
            CHECK(parse(&a, cases[i].a, alloc));
            nonzero = half = 73;
            CHECK(dec_nat_div_pow10(alias ? &a : &q, &a, cases[i].power,
                                   &nonzero, &half, alloc));
            CHECK(equals(alias ? &a : &q, cases[i].q, alloc));
            CHECK(nonzero == cases[i].nonzero && half == cases[i].half);
            if (!alias) CHECK(equals(&a, cases[i].a, alloc));
        }
        /* A hundred discarded digits: a tie and a tail below the low limb. */
        memcpy(text, "123455", 6);
        memset(text + 6, '0', 99);
        text[105] = '\0';
        CHECK(parse(&a, text, alloc));
        CHECK(dec_nat_div_pow10(alias ? &a : &q, &a, 100, &nonzero, &half, alloc));
        CHECK(equals(alias ? &a : &q, "12345", alloc) && nonzero == 1 && half == 0);
        text[104] = '1';
        CHECK(parse(&a, text, alloc));
        CHECK(dec_nat_div_pow10(alias ? &a : &q, &a, 100, &nonzero, &half, alloc));
        CHECK(equals(alias ? &a : &q, "12345", alloc) && nonzero == 1 && half == 1);
    }
    dec_nat_free(&a, alloc);
    dec_nat_free(&q, alloc);
    return 1;
}

static int comparisons(const dec_allocator *alloc) {
    static const struct {
        const char *a, *b;
        int64_t ae, be;
        int order;
    } cases[] = {
        {"0", "0", INT64_MAX, INT64_MIN, 0},
        {"0", "1", INT64_MAX, INT64_MIN, -1},
        {"1", "1", INT64_MAX, INT64_MIN, 1},
        {"1", "99999999999999999999999999999999999999999999999999", INT64_MIN, INT64_MAX, -1},
        {"1", "10", INT64_MAX, INT64_MAX - 1, 0},
        {"10", "1", INT64_MIN, INT64_MIN + 1, 0},
        {"99", "100", INT64_MAX, INT64_MAX, -1},
        {"99", "100", INT64_MAX, INT64_MAX - 1, 1},
        {"9", "100", INT64_MIN + 1, INT64_MIN, -1},
        {"12345", "12345" "0000000000" "0000000000" "0000000000" "0000000000", 44, 4, 0},
        {"12345", "12345" "0000000000" "0000000000" "0000000000" "0000000001", 44, 4, -1},
        {"12345", "12344" "9999999999" "9999999999" "9999999999" "9999999999", 44, 4, 1},
        {"100000000000001", "100000000000000", -14, -14, 1},
        {"1234500", "12345", -2, 0, 0}
    };
    dec_nat a, b;
    size_t i;
    int order;
    dec_nat_init(&a);
    dec_nat_init(&b);
    for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(parse(&a, cases[i].a, alloc) && parse(&b, cases[i].b, alloc));
        CHECK(dec_nat_compare_scaled(&a, cases[i].ae, &b, cases[i].be, &order, alloc));
        CHECK(order == cases[i].order);
        CHECK(dec_nat_compare_scaled(&b, cases[i].be, &a, cases[i].ae, &order, alloc));
        CHECK(order == -cases[i].order);
        CHECK(dec_nat_compare_scaled(&a, cases[i].ae, &a, cases[i].ae, &order, alloc));
        CHECK(order == 0);
    }
    CHECK(dec_nat_set_u64(&a, 1));
    CHECK(dec_nat_compare_scaled(&a, INT64_MIN, &a, INT64_MAX, &order, alloc));
    CHECK(order == -1);
    dec_nat_free(&a, alloc);
    dec_nat_free(&b, alloc);
    return 1;
}

typedef struct snapshot {
    mp_limb_t *ptr;
    size_t len, cap;
    mp_limb_t limbs[32];
} snapshot;

static void save(snapshot *s, const dec_nat *a) {
    s->ptr = a->limbs;
    s->len = a->len;
    s->cap = a->cap;
    if (a->len) memcpy(s->limbs, a->limbs, a->len * sizeof(*a->limbs));
}

static int unchanged(const snapshot *s, const dec_nat *a) {
    return s->ptr == a->limbs && s->len == a->len && s->cap == a->cap &&
        (!a->len || memcmp(s->limbs, a->limbs, a->len * sizeof(*a->limbs)) == 0);
}

static int operation(unsigned op, dec_nat *a, dec_nat *b, dec_nat *out,
                     size_t *digits, int *nonzero, int *half, int *order,
                     const dec_allocator *alloc) {
    switch (op) {
    case 0: return dec_nat_decimal_digits(a, digits, alloc);
    case 1: return dec_nat_mul_pow10(out, a, 200, alloc);
    case 2: return dec_nat_mul_pow10(a, a, 200, alloc);
    case 3: return dec_nat_div_pow10(out, a, 100, nonzero, half, alloc);
    case 4: return dec_nat_div_pow10(a, a, 100, nonzero, half, alloc);
    case 5: return dec_nat_compare_scaled(a, -100, b, 100, order, alloc);
    case 6: return dec_nat_compare_scaled(b, 100, a, -100, order, alloc);
    case 7: return dec_nat_div_pow10(out, a, 0, nonzero, half, alloc);
    case 8: return dec_nat_div_pow10(out, a, 15, nonzero, half, alloc);
    case 9: return dec_nat_div_pow10(a, a, 15, nonzero, half, alloc);
    case 10: return dec_nat_mul_pow10(out, a, 15, alloc);
    case 11: return dec_nat_mul_pow10(a, a, 15, alloc);
    case 12: return dec_nat_mul_pow10(out, a, 0, alloc);
    case 13: return dec_nat_div_pow10(out, a, 300, nonzero, half, alloc);
    case 14: return dec_nat_div_pow10(a, a, 300, nonzero, half, alloc);
    case 15: return dec_nat_decimal_digits(a, digits, alloc);
    case 16: return dec_nat_div_pow10(out, a, UINT64_MAX, nonzero, half, alloc);
    case 17: return dec_nat_div_pow10(a, a, UINT64_MAX, nonzero, half, alloc);
    case 18: return dec_nat_mul_pow10(a, a, 0, alloc);
    case 19: return dec_nat_div_pow10(a, a, 0, nonzero, half, alloc);
    case 20: return dec_nat_pow_u32(out, 5, 1074, alloc);
    case 21: return dec_nat_pow_u32(out, 10, 300, alloc);
    case 22: return dec_nat_pow_u32(a, 5, 1074, alloc);
    default: return dec_nat_pow_u32(a, 10, 300, alloc);
    }
}

static int allocation_failures(void) {
    unsigned op;
    char text[301];
    memset(text, '9', 300);
    text[300] = '\0';
    for (op = 0; op < 24; ++op) {
        size_t fault = 0;
        int reached_success = 0;
        do {
            test_heap heap = {SIZE_MAX, 0, 0};
            dec_allocator alloc = {&heap, test_allocate, test_deallocate};
            dec_nat a, b, out;
            snapshot sa, sb, so;
            size_t digits = 91, live;
            int nonzero = 92, half = 93, order = 94, ok;
            dec_nat_init(&a);
            dec_nat_init(&b);
            dec_nat_init(&out);
            CHECK(parse(&a, text, &alloc));
            CHECK(dec_nat_from_digits(&b, text, 100, &alloc));
            if (op == 15) {
                CHECK(dec_nat_set_u64(&out, 1));
                CHECK(dec_nat_add(&a, &a, &out, &alloc));
            }
            CHECK(dec_nat_set_u64(&out, 73));
            save(&sa, &a);
            save(&sb, &b);
            save(&so, &out);
            live = heap.live;
            heap.fail_after = fault;
            heap.calls = 0;
            ok = operation(op, &a, &b, &out, &digits, &nonzero, &half, &order, &alloc);
            heap.fail_after = SIZE_MAX;
            if (!ok) {
                CHECK(heap.calls == fault + 1);
                CHECK(unchanged(&sa, &a) && unchanged(&sb, &b) && unchanged(&so, &out));
                CHECK(digits == 91 && nonzero == 92 && half == 93 && order == 94);
                CHECK(heap.live == live);
            } else reached_success = 1;
            CHECK(valid(&a) && valid(&b) && valid(&out));
            if (ok && op == 0) CHECK(digits == 300);
            if (ok && op == 15) CHECK(digits == 301);
            if (ok && (op == 16 || op == 17)) CHECK(nonzero == 1 && half == -1 && (op == 16 ? out.len : a.len) == 0);
            if (ok && (op == 3 || op == 4 || op == 8 || op == 9)) CHECK(nonzero == 1 && half == 1);
            if (ok && (op == 13 || op == 14)) CHECK(nonzero == 1 && half == 1 && (op == 13 ? out.len : a.len) == 0);
            if (ok && op == 5) CHECK(order == 1);
            if (ok && op == 6) CHECK(order == -1);
            dec_nat_free(&a, &alloc);
            dec_nat_free(&b, &alloc);
            dec_nat_free(&out, &alloc);
            CHECK(heap.live == 0);
            ++fault;
        } while (!reached_success);
    }
    return 1;
}

static int inline_arithmetic(void) {
    test_heap heap = {0, 0, 0};
    dec_allocator alloc = {&heap, test_allocate, test_deallocate};
    dec_nat a, b, out;
    size_t digits;
    int nonzero, half, order;
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&out);
    CHECK(dec_nat_set_u64(&a, UINT64_C(123456789012345)));
    CHECK(dec_nat_decimal_digits(&a, &digits, &alloc) && digits == 15);
    CHECK(dec_nat_mul_pow10(&out, &a, 15, &alloc));
    CHECK(dec_nat_div_pow10(&out, &out, 15, &nonzero, &half, &alloc));
    CHECK(dec_nat_cmp(&out, &a) == 0 && nonzero == 0 && half == -1);
    CHECK(dec_nat_set_u64(&b, UINT64_C(1234567890123450)));
    CHECK(dec_nat_compare_scaled(&a, 1, &b, 0, &order, &alloc) && order == 0);
    CHECK(dec_nat_div_pow10(&a, &a, UINT64_MAX, &nonzero, &half, &alloc));
    CHECK(a.len == 0 && nonzero == 1 && half == -1);
    CHECK(dec_nat_mul_pow10(&a, &a, UINT64_MAX, &alloc));
    CHECK(dec_nat_pow_u32(&a, 0, 0, &alloc) && a.len == 1 && a.limbs[0] == 1);
    CHECK(dec_nat_pow_u32(&a, 0, UINT64_MAX, &alloc) && a.len == 0);
    CHECK(dec_nat_pow_u32(&a, 1, UINT64_MAX, &alloc) && a.len == 1 && a.limbs[0] == 1);
    CHECK(dec_nat_pow_u32(&a, 5, 27, &alloc) && a.len == 1 && a.limbs[0] == UINT64_C(7450580596923828125));
    CHECK(heap.calls == 0 && heap.live == 0);
    dec_nat_free(&a, &alloc);
    dec_nat_free(&b, &alloc);
    dec_nat_free(&out, &alloc);
    return 1;
}

static int small_base_powers(const dec_allocator *alloc) {
    static const struct {
        uint32_t base;
        uint64_t power;
        const char *expected;
    } cases[] = {
        {0, 0, "1"}, {0, 1, "0"}, {1, UINT64_MAX, "1"},
        {5, 0, "1"}, {5, 1, "5"}, {5, 15, "30517578125"},
        {5, 27, "7450580596923828125"},
        {5, 28, "37252902984619140625"},
        {5, 50, "88817841970012523233890533447265625"},
        {10, 19, "10000000000000000000"},
        {10, 20, "100000000000000000000"},
        {UINT32_MAX, 1, "4294967295"},
        {UINT32_MAX, 2, "18446744065119617025"}
    };
    dec_nat a, b, product;
    char expected[1076];
    size_t i;
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&product);
    for (i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        CHECK(dec_nat_pow_u32(&a, cases[i].base, cases[i].power, alloc));
        CHECK(equals(&a, cases[i].expected, alloc));
    }
    CHECK(dec_nat_pow_u32(&a, 5, 1074, alloc));
    CHECK(dec_nat_pow_u32(&b, 2, 1074, alloc));
    CHECK(dec_nat_mul(&product, &a, &b, alloc));
    expected[0] = '1';
    memset(expected + 1, '0', 1074);
    expected[1075] = '\0';
    CHECK(equals(&product, expected, alloc));
    CHECK(dec_nat_pow_u32(&a, 10, 1074, alloc));
    CHECK(equals(&a, expected, alloc));
    dec_nat_free(&a, alloc);
    dec_nat_free(&b, alloc);
    dec_nat_free(&product, alloc);
    return 1;
}

int main(void) {
    test_heap heap = {SIZE_MAX, 0, 0};
    dec_allocator alloc = {&heap, test_allocate, test_deallocate};
    if (!digit_boundaries(&alloc) || !multiplication(&alloc) ||
        !division(&alloc) || !comparisons(&alloc) || !small_base_powers(&alloc) ||
        !allocation_failures() || !inline_arithmetic()) return 1;
    if (heap.live) {
        fprintf(stderr, "coefficient allocation leak: %zu\n", heap.live);
        return 1;
    }
    return 0;
}
