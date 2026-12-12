#include "natural.h"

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

static int equals(const dec_nat *a, const char *expected, const dec_allocator *alloc) {
    char *text = NULL;
    size_t n = 0;
    int match;
    CHECK(valid(a));
    CHECK(dec_nat_to_digits(a, &text, &n, alloc));
    match = n == strlen(expected) && strcmp(text, expected) == 0;
    if (!match) fprintf(stderr, "expected %s, got %s\n", expected, text);
    alloc->deallocate(alloc->user, text);
    CHECK(match);
    return 1;
}

static int words(dec_nat *a, const mp_limb_t *p, size_t n, const dec_allocator *alloc) {
    CHECK(dec_nat_reserve(a, n, alloc));
    if (n) memcpy(a->limbs, p, n * sizeof(*p));
    a->len = n;
    CHECK(valid(a));
    return 1;
}

static int basic(const dec_allocator *alloc) {
    dec_nat a, b, c, q, r;
    size_t i;
    const mp_limb_t carry[] = {0, 0, 1};
    const mp_limb_t ones[] = {UINT64_MAX, UINT64_MAX};
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&c);
    dec_nat_init(&q);
    dec_nat_init(&r);
    CHECK(equals(&a, "0", alloc));
    CHECK(dec_nat_cmp(&a, &b) == 0);
    CHECK(dec_nat_add(&a, &a, &b, alloc));
    CHECK(dec_nat_sub(&a, &a, &b, alloc));
    CHECK(dec_nat_mul(&a, &a, &b, alloc));
    CHECK(a.len == 0);
    CHECK(dec_nat_set_u64(&b, UINT64_MAX));
    CHECK(dec_nat_set_u64(&a, 1));
    CHECK(dec_nat_add(&a, &a, &b, alloc));
    CHECK(equals(&a, "18446744073709551616", alloc));
    CHECK(dec_nat_sub(&a, &a, &b, alloc));
    CHECK(equals(&a, "1", alloc));
    CHECK(words(&a, ones, 2, alloc));
    CHECK(dec_nat_set_u64(&b, 1));
    CHECK(dec_nat_add(&b, &a, &b, alloc));
    CHECK(b.len == 3 && memcmp(b.limbs, carry, sizeof(carry)) == 0);
    CHECK(dec_nat_sub(&a, &b, &a, alloc));
    CHECK(equals(&a, "1", alloc));
    CHECK(dec_nat_sub(&b, &b, &b, alloc));
    CHECK(b.len == 0);
    CHECK(dec_nat_square(&b, &b, alloc));
    CHECK(b.len == 0);
    CHECK(dec_nat_set_u64(&b, UINT64_MAX));
    CHECK(dec_nat_square(&b, &b, alloc));
    CHECK(equals(&b, "340282366920938463426481119284349108225", alloc));
    CHECK(dec_nat_set_u64(&a, UINT64_MAX));
    CHECK(dec_nat_divmod(&q, &r, &b, &a, alloc));
    CHECK(equals(&q, "18446744073709551615", alloc));
    CHECK(r.len == 0);
    CHECK(parse(&a, "18446744073709551617", alloc));
    CHECK(parse(&b, "340282366920938463463374607431768211455", alloc));
    CHECK(dec_nat_divmod(&a, &b, &b, &a, alloc));
    CHECK(equals(&a, "18446744073709551615", alloc));
    CHECK(b.len == 0);
    {
        const mp_limb_t dividend[] = {0, 0, 1};
        const mp_limb_t denominator[] = {1, 1};
        CHECK(words(&a, dividend, 3, alloc));
        CHECK(words(&b, denominator, 2, alloc));
        CHECK(dec_nat_divmod(&a, &b, &a, &b, alloc));
        CHECK(a.len == 1 && a.limbs[0] == UINT64_MAX);
        CHECK(b.len == 1 && b.limbs[0] == 1);
    }
    CHECK(dec_nat_set_u64(&a, 23));
    CHECK(dec_nat_set_u64(&b, 100));
    CHECK(dec_nat_divmod(&a, &b, &a, &b, alloc));
    CHECK(a.len == 0);
    CHECK(equals(&b, "23", alloc));
    CHECK(dec_nat_set_u64(&a, 77));
    CHECK(dec_nat_divmod(&a, &b, &a, &a, alloc));
    CHECK(equals(&a, "1", alloc) && b.len == 0);
    for (i = 0; i < 200; ++i) {
        uint64_t x = (uint64_t)i * UINT64_C(123456789012345) + 17;
        uint64_t y = (uint64_t)i * 39 + 1;
        char expected[32];
        CHECK(dec_nat_set_u64(&a, x));
        CHECK(dec_nat_set_u64(&b, y));
        CHECK(dec_nat_add(&c, &a, &b, alloc));
        snprintf(expected, sizeof(expected), "%llu", (unsigned long long)(x + y));
        CHECK(equals(&c, expected, alloc));
        CHECK(dec_nat_sub(&c, &a, &b, alloc));
        snprintf(expected, sizeof(expected), "%llu", (unsigned long long)(x - y));
        CHECK(equals(&c, expected, alloc));
        CHECK(dec_nat_divmod(&q, &r, &a, &b, alloc));
        CHECK(q.len <= 1 && r.len <= 1);
        CHECK((q.len ? q.limbs[0] : 0) == x / y);
        CHECK((r.len ? r.limbs[0] : 0) == x % y);
    }
    CHECK(parse(&a, "000000000000000000000001234500", alloc));
    CHECK(equals(&a, "1234500", alloc));
    CHECK(!dec_nat_from_digits(&a, "12x", 3, alloc));
    CHECK(!dec_nat_from_digits(&a, "", 0, alloc));
    CHECK(!dec_nat_from_digits(&a, "-1", 2, alloc));
    CHECK(equals(&a, "1234500", alloc));
    CHECK(parse(&a, "000000", alloc));
    CHECK(a.len == 0);
    dec_nat_move(&c, &a, alloc);
    CHECK(c.len == 0 && a.len == 0 && a.limbs == a.small);
    CHECK(dec_nat_set_u64(&a, 123));
    dec_nat_move(&c, &a, alloc);
    CHECK(equals(&c, "123", alloc) && a.len == 0);
    dec_nat_move(&c, &c, alloc);
    CHECK(equals(&c, "123", alloc));
    dec_nat_free(&a, alloc);
    dec_nat_free(&b, alloc);
    dec_nat_free(&c, alloc);
    dec_nat_free(&q, alloc);
    dec_nat_free(&r, alloc);
    return 1;
}

static int large(const dec_allocator *alloc) {
    dec_nat a, b, c, q, r;
    char nines[121], square[241], divisor[62], quotient[61];
    size_t i;
    mp_limb_t input[] = {0, 0, 0, 0, 0, 0, 1};
    mp_limb_t div[] = {1, 0, 0, 1};
    const mp_limb_t want[] = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&c);
    dec_nat_init(&q);
    dec_nat_init(&r);
    memset(nines, '9', 120);
    nines[120] = '\0';
    memset(square, '9', 119);
    square[119] = '8';
    memset(square + 120, '0', 119);
    square[239] = '1';
    square[240] = '\0';
    memset(divisor, '0', 61);
    divisor[0] = divisor[60] = '1';
    divisor[61] = '\0';
    memset(quotient, '9', 60);
    quotient[60] = '\0';
    CHECK(parse(&a, nines, alloc));
    CHECK(equals(&a, nines, alloc));
    CHECK(dec_nat_square(&c, &a, alloc));
    CHECK(equals(&c, square, alloc));
    CHECK(dec_nat_copy(&b, &a, alloc));
    CHECK(dec_nat_mul(&b, &a, &b, alloc));
    CHECK(equals(&b, square, alloc));
    CHECK(dec_nat_square(&a, &a, alloc));
    CHECK(equals(&a, square, alloc));
    CHECK(parse(&b, nines, alloc));
    CHECK(dec_nat_divmod(&a, &b, &a, &b, alloc));
    CHECK(equals(&a, nines, alloc) && b.len == 0);
    CHECK(parse(&b, divisor, alloc));
    CHECK(dec_nat_divmod(&q, &r, &a, &b, alloc));
    CHECK(equals(&q, quotient, alloc) && r.len == 0);
    /* (B^6)/(B^3+1) = B^3-1, remainder 1. Top divisor bit
     * positions exercise every normalization shift, including zero. */
    for (i = 0; i < 64; ++i) {
        input[6] = UINT64_C(1) << i;
        div[3] = UINT64_C(1) << i;
        CHECK(words(&a, input, 7, alloc));
        CHECK(words(&b, div, 4, alloc));
        CHECK(dec_nat_divmod(&q, &r, &a, &b, alloc));
        CHECK(q.len == 3 && memcmp(q.limbs, want, sizeof(want)) == 0);
        /* For scaled leading terms: remainder (2^i-1)*B^3+1. */
        CHECK(r.limbs[0] == 1);
        if (!i) CHECK(r.len == 1);
        else CHECK(r.len == 4 && r.limbs[1] == 0 && r.limbs[2] == 0 &&
                   r.limbs[3] == (UINT64_C(1) << i) - 1);
        CHECK(dec_nat_cmp(&r, &b) < 0);
    }
    CHECK(dec_nat_divmod(&b, &a, &a, &b, alloc));
    CHECK(b.len == 3 && memcmp(b.limbs, want, sizeof(want)) == 0);
    CHECK(a.len == 4 && a.limbs[3] == (UINT64_C(1) << 63) - 1);
    CHECK(dec_nat_copy(&c, &a, alloc));
    CHECK(dec_nat_divmod(&a, &r, &a, &a, alloc));
    CHECK(equals(&a, "1", alloc) && r.len == 0);
    dec_nat_move(&a, &c, alloc);
    CHECK(a.len == 4 && c.len == 0 && c.limbs == c.small);
    dec_nat_free(&a, alloc);
    dec_nat_free(&b, alloc);
    dec_nat_free(&c, alloc);
    dec_nat_free(&q, alloc);
    dec_nat_free(&r, alloc);
    return 1;
}

typedef struct snapshot {
    mp_limb_t *ptr;
    size_t len, cap;
    mp_limb_t limbs[16];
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

static int operation(unsigned op, dec_nat *a, dec_nat *b, dec_nat *q, dec_nat *r,
                     char **text, size_t *len, const char *digits,
                     const dec_allocator *alloc) {
    switch (op) {
    case 0: return dec_nat_reserve(q, 20, alloc);
    case 1: return dec_nat_copy(q, a, alloc);
    case 2: return dec_nat_add(q, a, a, alloc);
    case 3: return dec_nat_add(a, a, a, alloc);
    case 4: return dec_nat_sub(q, a, b, alloc);
    case 5: return dec_nat_sub(b, a, b, alloc);
    case 6: return dec_nat_mul(q, a, b, alloc);
    case 7: return dec_nat_mul(a, a, b, alloc);
    case 8: return dec_nat_square(q, a, alloc);
    case 9: return dec_nat_square(a, a, alloc);
    case 10: return dec_nat_divmod(q, r, a, b, alloc);
    case 11: return dec_nat_divmod(b, a, a, b, alloc);
    case 12: return dec_nat_from_digits(q, digits, strlen(digits), alloc);
    case 13: return dec_nat_to_digits(a, text, len, alloc);
    case 14: return dec_nat_divmod(q, r, a, b, alloc);
    case 15: return dec_nat_divmod(q, r, a, b, alloc);
    case 16: return dec_nat_mul(q, a, b, alloc);
    case 17: return dec_nat_divmod(q, r, b, a, alloc);
    case 18: return dec_nat_mul(a, a, b, alloc);
    case 19: return dec_nat_mul(b, a, b, alloc);
    default: return 0;
    }
}

static int allocation_failures(void) {
    unsigned op;
    char digits[121];
    memset(digits, '9', 120);
    digits[120] = '\0';
    for (op = 0; op < 20; ++op) {
        size_t fault;
        int reached_success = 0;
        for (fault = 0; fault < 16; ++fault) {
            test_heap heap = {SIZE_MAX, 0, 0};
            dec_allocator alloc = {&heap, test_allocate, test_deallocate};
            dec_nat a, b, q, r;
            snapshot sa, sb, sq, sr;
            char *text = NULL;
            size_t len = 91, live;
            int ok;
            dec_nat_init(&a);
            dec_nat_init(&b);
            dec_nat_init(&q);
            dec_nat_init(&r);
            CHECK(parse(&a, digits, &alloc));
            if (op == 14 || op == 16 || op == 18 || op == 19)
                CHECK(dec_nat_set_u64(&b, 17));
            else if (op == 15) CHECK(parse(&b, "18446744073709551617", &alloc));
            else CHECK(parse(&b, "1000000000000000000000000000000000000000000000000000000000001", &alloc));
            CHECK(dec_nat_set_u64(&q, 31));
            CHECK(dec_nat_set_u64(&r, 47));
            save(&sa, &a);
            save(&sb, &b);
            save(&sq, &q);
            save(&sr, &r);
            live = heap.live;
            heap.fail_after = fault;
            heap.calls = 0;
            ok = operation(op, &a, &b, &q, &r, &text, &len, digits, &alloc);
            heap.fail_after = SIZE_MAX;
            if (!ok) {
                CHECK(unchanged(&sa, &a) && unchanged(&sb, &b));
                CHECK(unchanged(&sq, &q) && unchanged(&sr, &r));
                CHECK(text == NULL && len == 91 && heap.live == live);
                CHECK(operation(op, &a, &b, &q, &r, &text, &len, digits, &alloc));
            } else reached_success = 1;
            CHECK(valid(&a) && valid(&b) && valid(&q) && valid(&r));
            if (op == 1 || op == 12) CHECK(equals(&q, digits, &alloc));
            if (op == 13) CHECK(strcmp(text, digits) == 0 && len == strlen(digits));
            if (op == 10) {
                char want[61];
                memset(want, '9', 60);
                want[60] = '\0';
                CHECK(equals(&q, want, &alloc) && r.len == 0);
            }
            if (text) alloc.deallocate(alloc.user, text);
            dec_nat_free(&a, &alloc);
            dec_nat_free(&b, &alloc);
            dec_nat_free(&q, &alloc);
            dec_nat_free(&r, &alloc);
            CHECK(heap.live == 0);
            if (reached_success) break;
        }
        CHECK(reached_success);
    }
    return 1;
}

static int inline_arithmetic(void) {
    test_heap heap = {0, 0, 0};
    dec_allocator alloc = {&heap, test_allocate, test_deallocate};
    dec_nat a, b, q, r;
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&q);
    dec_nat_init(&r);
    CHECK(dec_nat_set_u64(&a, UINT64_C(999999999999999)));
    CHECK(dec_nat_set_u64(&b, 1));
    CHECK(dec_nat_add(&q, &a, &b, &alloc));
    CHECK(q.len == 1 && q.limbs[0] == UINT64_C(1000000000000000));
    CHECK(dec_nat_sub(&q, &q, &b, &alloc));
    CHECK(dec_nat_cmp(&q, &a) == 0);
    CHECK(dec_nat_square(&q, &a, &alloc));
    CHECK(q.len == 2);
    CHECK(dec_nat_divmod(&q, &r, &q, &a, &alloc));
    CHECK(dec_nat_cmp(&q, &a) == 0 && r.len == 0);
    CHECK(dec_nat_copy(&b, &a, &alloc));
    CHECK(dec_nat_mul(&b, &b, &a, &alloc));
    CHECK(dec_nat_divmod(&q, &r, &b, &b, &alloc));
    CHECK(q.len == 1 && q.limbs[0] == 1 && r.len == 0);
    CHECK(heap.calls == 0 && heap.live == 0);
    dec_nat_free(&a, &alloc);
    dec_nat_free(&b, &alloc);
    dec_nat_free(&q, &alloc);
    dec_nat_free(&r, &alloc);
    return 1;
}

static int count_overflow(void) {
    test_heap heap = {SIZE_MAX, 0, 0};
    dec_allocator alloc = {&heap, test_allocate, test_deallocate};
    dec_nat a, b, out;
    snapshot old;
    char *text = NULL;
    size_t len = 7;
    dec_nat_init(&a);
    dec_nat_init(&b);
    dec_nat_init(&out);
    CHECK(dec_nat_set_u64(&out, 42));
    save(&old, &out);
    CHECK(!dec_nat_reserve(&out, SIZE_MAX, &alloc));
    CHECK(!dec_nat_reserve(&out, SIZE_MAX / sizeof(mp_limb_t) + 1, &alloc));
    /* Synthetic counts are used only on paths that reject before limb reads. */
    a.len = SIZE_MAX;
    b.len = 2;
    CHECK(!dec_nat_add(&out, &a, &b, &alloc));
    CHECK(!dec_nat_mul(&out, &a, &b, &alloc));
    CHECK(!dec_nat_square(&out, &a, &alloc));
    CHECK(!dec_nat_to_digits(&a, &text, &len, &alloc));
    CHECK(unchanged(&old, &out) && text == NULL && len == 7);
    CHECK(heap.calls == 0 && heap.live == 0);
    a.len = b.len = 0;
    dec_nat_free(&a, &alloc);
    dec_nat_free(&b, &alloc);
    dec_nat_free(&out, &alloc);
    return 1;
}

int main(void) {
    test_heap heap = {SIZE_MAX, 0, 0};
    dec_allocator alloc = {&heap, test_allocate, test_deallocate};
    if (!basic(&alloc) || !large(&alloc) || !allocation_failures() ||
        !inline_arithmetic() ||
        !count_overflow()) return EXIT_FAILURE;
    if (heap.live) {
        fprintf(stderr, "leaked %zu coefficient blocks\n", heap.live);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
