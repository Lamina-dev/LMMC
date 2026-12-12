#include "numeric_array_internal.hpp"

namespace lmmc::numeric {
Array make_array(Arithmetic &arithmetic, std::size_t size) {
    arithmetic.execution.step();
    const auto &allocator = arithmetic.context().allocator;
    std::uint32_t status = 0;
    auto *storage = lmmc_decimal_buffer_allocate(1, sizeof(lmmc_numeric_array_t), 0, &allocator, &status);
    decimal_checked(storage != nullptr, status);
    try {
        return Array(new (storage) lmmc_numeric_array_t(arithmetic, size));
    } catch (...) {
        lmmc_decimal_buffer_free(storage, &allocator);
        throw;
    }
}
} // namespace lmmc::numeric

extern "C" void lmmc_numeric_array_delete(lmmc_numeric_array_t *array) {
    if (!array) return;
    const auto allocator = array->allocator;
    array->~lmmc_numeric_array();
    lmmc_decimal_buffer_free(array, &allocator);
}
extern "C" size_t lmmc_numeric_array_size(const lmmc_numeric_array_t *array) {
    return array ? array->values.size() : 0;
}
extern "C" const lmmc_decimal_t *lmmc_numeric_array_get(const lmmc_numeric_array_t *array, size_t index) {
    return array && index < array->values.size() ? array->values[index] : nullptr;
}
