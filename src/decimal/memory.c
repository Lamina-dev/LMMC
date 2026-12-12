#include <lmmc/decimal_memory.h>
#include "decimal_internal.h"

#include <stdlib.h>
#include <string.h>

static void *decimal_allocate(void *user, size_t bytes) {
    (void)user;
    return malloc(bytes);
}

static void decimal_deallocate(void *user, void *block) {
    (void)user;
    free(block);
}

lmmc_decimal_allocator_t lmmc_decimal_allocator_default(void) {
    lmmc_decimal_allocator_t allocator = {NULL, decimal_allocate, decimal_deallocate};
    return allocator;
}

void lmmc_decimal_buffer_free(void *block, const lmmc_decimal_allocator_t *allocator) {
    lmmc_decimal_allocator_t alloc;
    if (!block) return;
    alloc = allocator ? *allocator : lmmc_decimal_allocator_default();
    alloc.deallocate(alloc.user, block);
}

void *lmmc_decimal_buffer_allocate(size_t count, size_t item_size, int zero,
                                  const lmmc_decimal_allocator_t *allocator,
                                  uint32_t *status) {
    dec_allocator alloc = allocator ? *allocator : lmmc_decimal_allocator_default();
    void *block;
    size_t bytes;
    if (!count || !item_size) return NULL;
    if (count > SIZE_MAX / item_size) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return NULL;
    }
    bytes = count * item_size;
    block = alloc.allocate(alloc.user, bytes);
    if (!block) *status |= LMMC_DECIMAL_MALLOC_ERROR;
    else if (zero) memset(block, 0, bytes);
    return block;
}

int lmmc_decimal_buffer_resize(void **block, size_t *capacity, size_t count,
                               size_t item_size, int zero,
                               const lmmc_decimal_allocator_t *allocator,
                               uint32_t *status) {
    void *next;
    size_t kept;
    if (!count || !item_size) {
        lmmc_decimal_buffer_free(*block, allocator);
        *block = NULL;
        *capacity = 0;
        return 1;
    }
    if (*capacity > SIZE_MAX / item_size || count > SIZE_MAX / item_size) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    if (count == *capacity) return 1;
    next = lmmc_decimal_buffer_allocate(count, item_size, 0, allocator, status);
    if (!next) return 0;
    kept = count < *capacity ? count : *capacity;
    if (kept) memcpy(next, *block, kept * item_size);
    if (zero && count > kept)
        memset((unsigned char *)next + kept * item_size, 0, (count - kept) * item_size);
    lmmc_decimal_buffer_free(*block, allocator);
    *block = next;
    *capacity = count;
    return 1;
}

int lmmc_decimal_reserve_decimal_digits(lmmc_decimal_t *value, size_t digits,
                                        uint32_t *status) {
    /* 10^19 < 2^64: each group of 19 decimal places fits one limb. */
    size_t count = digits / 19 + (digits % 19 != 0);
    if ((uint64_t)digits > (uint64_t)LMMC_DECIMAL_MAX_PRECISION ||
        !dec_nat_reserve(&value->coefficient, count, &value->allocator)) {
        *status |= LMMC_DECIMAL_MALLOC_ERROR;
        return 0;
    }
    return 1;
}

lmmc_decimal_t *lmmc_decimal_new_with_capacity(
    size_t digits, const lmmc_decimal_allocator_t *allocator, uint32_t *status) {
    lmmc_decimal_t *value = lmmc_decimal_new(allocator, status);
    if (value && !lmmc_decimal_reserve_decimal_digits(value, digits, status)) {
        lmmc_decimal_delete(value);
        return NULL;
    }
    return value;
}
