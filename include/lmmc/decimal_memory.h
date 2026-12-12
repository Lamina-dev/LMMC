#ifndef LMMC_DECIMAL_MEMORY_H
#define LMMC_DECIMAL_MEMORY_H

#include <stddef.h>
#include <lmmc/decimal_context.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Copied into each owning value. Callback data outlives every allocation made
 * through it. Both callbacks are required; allocate returns NULL on exhaustion.
 * NULL allocator arguments select the process C allocator. */
typedef struct lmmc_decimal_allocator {
    void *user;
    void *(*allocate)(void *user, size_t bytes);
    void (*deallocate)(void *user, void *block);
} lmmc_decimal_allocator_t;

/* Inline coefficient storage replaces static-data flags. A per-object allocator
 * may supply aligned static/arena storage; its deallocator may defer reclamation
 * until the arena is reset. Const borrows replace shared/const-data flags: they
 * do not transfer ownership and must not outlive the owner. No global minalloc
 * or allocator settings are used. */
struct lmmc_decimal;
LMMC_DECIMAL_API struct lmmc_decimal *lmmc_decimal_new_with_capacity(
    size_t digits, const lmmc_decimal_allocator_t *allocator, uint32_t *status);
/* Reserves coefficient space without changing sign, kind, digits or quantum.
 * This is a capacity hint, not a promise that later operations will not allocate.
 * Zero is a no-op. Failure preserves the value and adds MALLOC_ERROR. */
LMMC_DECIMAL_API int lmmc_decimal_reserve_decimal_digits(
    struct lmmc_decimal *value, size_t digits, uint32_t *status);

LMMC_DECIMAL_API lmmc_decimal_allocator_t lmmc_decimal_allocator_default(void);
LMMC_DECIMAL_API void lmmc_decimal_buffer_free(void *block,
                                             const lmmc_decimal_allocator_t *allocator);

/* Checked count*item_size allocation; zero requests return NULL without an
 * error or callback. zero initializes every byte when nonzero. */
LMMC_DECIMAL_API void *lmmc_decimal_buffer_allocate(
    size_t count, size_t item_size, int zero,
    const lmmc_decimal_allocator_t *allocator, uint32_t *status);
/* *block is NULL with *capacity==0, or owns *capacity items from this allocator.
 * Resize preserves min(old,new) items, optionally zeroes the added bytes, and
 * publishes pointer/capacity together. Overflow/exhaustion leaves pointer,
 * capacity and contents unchanged and adds MALLOC_ERROR. A zero-sized request
 * frees the block and publishes NULL/0. Never pass borrowed or stack storage. */
LMMC_DECIMAL_API int lmmc_decimal_buffer_resize(
    void **block, size_t *capacity, size_t count, size_t item_size, int zero,
    const lmmc_decimal_allocator_t *allocator, uint32_t *status);

#ifdef __cplusplus
}
#endif
#endif
