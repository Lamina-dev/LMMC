#ifndef LMMC_NUMERIC_ARRAY_H
#define LMMC_NUMERIC_ARRAY_H

#include <lmmc/numeric.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lmmc_numeric_array lmmc_numeric_array_t;

/* Success transfers the array to the caller. Its Decimal values and storage
 * use the request allocator, whose user data must outlive the array.
 * Failure returns a NULL array. Each task documents its value layout and
 * rounding contract; status records that task's Decimal conditions. */
typedef struct lmmc_numeric_array_result {
    lmmc_numeric_code_t code;
    uint32_t status;
    lmmc_numeric_array_t *array;
} lmmc_numeric_array_result_t;

LMMC_NUMERIC_API void lmmc_numeric_array_delete(lmmc_numeric_array_t *array);
/* Borrowed views remain valid until deletion. NULL has size zero;
 * an invalid index returns NULL. */
LMMC_NUMERIC_API size_t lmmc_numeric_array_size(const lmmc_numeric_array_t *array);
LMMC_NUMERIC_API const lmmc_decimal_t *lmmc_numeric_array_get(
    const lmmc_numeric_array_t *array, size_t index);

#ifdef __cplusplus
}
#endif
#endif
