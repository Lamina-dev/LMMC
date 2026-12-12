#include <lmmc/decimal_convert.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)

typedef struct test_heap { size_t calls, fail_at, live; } test_heap;
static void *allocate(void *user, size_t bytes) {
    test_heap *h = user;
    void *p;
    if (++h->calls == h->fail_at) return NULL;
    p = malloc(bytes);
    if (p) ++h->live;
    return p;
}
static void deallocate(void *user, void *p) {
    test_heap *h = user;
    if (p) { --h->live; free(p); }
}

static int buffers(void) {
    test_heap heap = {0, 0, 0};
    lmmc_decimal_allocator_t alloc = {&heap, allocate, deallocate};
    uint32_t status = 0;
    void *p, *old;
    size_t cap = 8, i, calls;
    CHECK(!lmmc_decimal_buffer_allocate(0, 8, 1, &alloc, &status));
    CHECK(!lmmc_decimal_buffer_allocate(8, 0, 1, &alloc, &status));
    CHECK(status == 0 && heap.calls == 0);
    CHECK(!lmmc_decimal_buffer_allocate(SIZE_MAX, 8, 0, &alloc, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.calls == 0);
    status = 0;
    heap.fail_at = 1;
    CHECK(!lmmc_decimal_buffer_allocate(8, 4, 0, &alloc, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == 0);
    heap.fail_at = 0;
    status = 0;
    p = lmmc_decimal_buffer_allocate(cap, 4, 1, &alloc, &status);
    CHECK(p && status == 0 && heap.live == 1);
    for (i = 0; i < cap * 4; ++i) CHECK(((unsigned char *)p)[i] == 0);
    memset(p, 0x5a, cap * 4);
    old = p;
    heap.fail_at = heap.calls + 1;
    CHECK(!lmmc_decimal_buffer_resize(&p, &cap, 40, 4, 1, &alloc, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && p == old && cap == 8 && heap.live == 1);
    for (i = 0; i < cap * 4; ++i) CHECK(((unsigned char *)p)[i] == 0x5a);
    heap.fail_at = 0;
    status = 0;
    CHECK(!lmmc_decimal_buffer_resize(&p, &cap, SIZE_MAX, 4, 1, &alloc, &status));
    CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && p == old && cap == 8 && heap.live == 1);
    status = 0;
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 40, 4, 1, &alloc, &status));
    CHECK(status == 0 && cap == 40 && heap.live == 1);
    for (i = 0; i < cap * 4; ++i) CHECK(((unsigned char *)p)[i] == (i < 32 ? 0x5a : 0));
    calls = heap.calls;
    old = p;
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 40, 4, 1, &alloc, &status));
    CHECK(p == old && heap.calls == calls);
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 2, 4, 0, &alloc, &status));
    CHECK(cap == 2 && heap.live == 1);
    for (i = 0; i < 8; ++i) CHECK(((unsigned char *)p)[i] == 0x5a);
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 0, 4, 0, &alloc, &status));
    CHECK(p == NULL && cap == 0 && heap.live == 0);
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 3, 4, 1, &alloc, &status));
    CHECK(p && cap == 3 && heap.live == 1);
    CHECK(lmmc_decimal_buffer_resize(&p, &cap, 5, 0, 0, &alloc, &status));
    CHECK(p == NULL && cap == 0 && heap.live == 0 && status == 0);
    lmmc_decimal_buffer_free(NULL, &alloc);
    p = lmmc_decimal_buffer_allocate(3, 4, 1, NULL, &status);
    CHECK(p && status == 0);
    lmmc_decimal_buffer_free(p, NULL);
    return 1;
}

static int same(const lmmc_decimal_triple_t *a, const lmmc_decimal_triple_t *b) {
    return a->kind == b->kind && a->sign == b->sign && a->hi == b->hi &&
           a->lo == b->lo && a->exponent == b->exponent;
}

static int reserve(void) {
    size_t fail, calls;
    int kind;
    for (fail = 1; fail <= 3; ++fail) {
        test_heap heap = {0, fail, 0};
        lmmc_decimal_allocator_t alloc = {&heap, allocate, deallocate};
        uint32_t status = 0;
        lmmc_decimal_t *a = lmmc_decimal_new_with_capacity(200, &alloc, &status);
        if (fail < 3) CHECK(!a && status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == 0);
        else {
            CHECK(a && status == 0 && heap.calls == 2);
            CHECK(lmmc_decimal_is_zero(a) && !lmmc_decimal_sign(a));
            CHECK(lmmc_decimal_exponent(a) == 0);
            lmmc_decimal_delete(a);
            CHECK(heap.live == 0);
        }
    }
    for (kind = LMMC_DECIMAL_FINITE; kind <= LMMC_DECIMAL_SIGNALING_NAN; ++kind) {
        test_heap heap = {0, 0, 0};
        lmmc_decimal_allocator_t alloc = {&heap, allocate, deallocate};
        lmmc_decimal_triple_t t = {(lmmc_decimal_kind_t)kind, 1, 0, 0, 0}, got;
        uint32_t status = 0;
        lmmc_decimal_t *a = lmmc_decimal_new_with_capacity(0, &alloc, &status);
        CHECK(a);
        if (kind != LMMC_DECIMAL_INFINITY) t.lo = 123400;
        if (kind == LMMC_DECIMAL_FINITE) t.exponent = -3;
        CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
        calls = heap.calls;
        CHECK(lmmc_decimal_reserve_decimal_digits(a, 0, &status));
        CHECK(lmmc_decimal_reserve_decimal_digits(a, 15, &status));
        CHECK(heap.calls == calls);
        heap.fail_at = heap.calls + 1;
        CHECK(!lmmc_decimal_reserve_decimal_digits(a, 200, &status));
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR && heap.live == 1);
        CHECK(lmmc_decimal_to_triple_q(&got, a, &status) && same(&got, &t));
        heap.fail_at = 0;
        status = 0;
        CHECK(lmmc_decimal_reserve_decimal_digits(a, 200, &status));
        CHECK(status == 0 && heap.live == 2);
        CHECK(lmmc_decimal_to_triple_q(&got, a, &status) && same(&got, &t));
        calls = heap.calls;
        CHECK(lmmc_decimal_reserve_decimal_digits(a, 100, &status));
        CHECK(heap.calls == calls);
        CHECK(!lmmc_decimal_reserve_decimal_digits(a, SIZE_MAX, &status));
        CHECK(status == LMMC_DECIMAL_MALLOC_ERROR);
        CHECK(lmmc_decimal_to_triple_q(&got, a, &status) && same(&got, &t));
        lmmc_decimal_delete(a);
        CHECK(heap.live == 0);
    }
    return 1;
}

typedef struct arena {
    union { max_align_t alignment; unsigned char bytes[65536]; } storage;
    size_t used, allocated, freed;
} arena;

static void *arena_allocate(void *user, size_t bytes) {
    arena *a = user;
    size_t alignment = _Alignof(max_align_t);
    size_t padding = (alignment - a->used % alignment) % alignment;
    void *p;
    if (padding > sizeof(a->storage.bytes) - a->used) return NULL;
    if (bytes > sizeof(a->storage.bytes) - a->used - padding) return NULL;
    a->used += padding;
    p = a->storage.bytes + a->used;
    a->used += bytes;
    ++a->allocated;
    return p;
}
static void arena_deallocate(void *user, void *p) {
    arena *a = user;
    if (p) ++a->freed;
}

static int static_storage(void) {
    static arena storage;
    lmmc_decimal_allocator_t alloc = {&storage, arena_allocate, arena_deallocate};
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new_with_capacity(200, &alloc, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    const lmmc_decimal_t *borrow = a;
    lmmc_decimal_triple_t t = {LMMC_DECIMAL_FINITE, 1, UINT64_MAX, UINT64_MAX, -12}, got;
    uint32_t *data = NULL;
    size_t capacity = 0;
    lmmc_decimal_context_t ctx;
    CHECK(a && b && status == 0);
    CHECK(lmmc_decimal_from_triple_q(a, &t, &status));
    CHECK(lmmc_decimal_to_triple_q(&got, borrow, &status) && same(&got, &t));
    CHECK(lmmc_decimal_copy_q(b, borrow, &status));
    CHECK(lmmc_decimal_copy_q(a, a, &status));
    CHECK(lmmc_decimal_to_triple_q(&got, b, &status) && same(&got, &t));
    CHECK(lmmc_decimal_context_init(&ctx, 200));
    CHECK(lmmc_decimal_set_text_exact_q(a, "1e100", 5, &status));
    CHECK(lmmc_decimal_export_u32_q(&data, &capacity, 10, borrow, &alloc, &status) == 101);
    CHECK(data[100] == 1 && data[0] == 0);
    CHECK(lmmc_decimal_import_u32_q(a, data, 101, 0, 10, &ctx, &status));
    CHECK(lmmc_decimal_digits(a) == 101 && lmmc_decimal_exponent(a) == 0);
    lmmc_decimal_buffer_free(data, &alloc);
    lmmc_decimal_delete(a);
    CHECK(storage.allocated == storage.freed);
    CHECK(lmmc_decimal_to_triple_q(&got, b, &status) && same(&got, &t));
    CHECK(status == 0);
    lmmc_decimal_delete(b);
    return 1;
}

int main(void) {
    return buffers() && reserve() && static_storage() ? 0 : 1;
}
