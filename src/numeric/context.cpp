#include <lmmc/numeric.h>

#include <limits>

int lmmc_numeric_context_init(lmmc_numeric_context_t *context, int64_t precision) {
    if (!context) return 0;
    lmmc_numeric_context_t value{};
    if (!lmmc_decimal_context_init(&value.decimal, precision)) return 0;
    value.allocator = lmmc_decimal_allocator_default();
    value.max_coefficient_bits = std::numeric_limits<size_t>::max();
    *context = value;
    return 1;
}
