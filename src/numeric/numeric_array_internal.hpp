#pragma once

#include <lmmc/numeric_array.h>
#include "decimal_arithmetic.hpp"

struct lmmc_numeric_array {
    lmmc_decimal_allocator_t allocator;
    lmmc::numeric::Values values;

    lmmc_numeric_array(lmmc::numeric::Arithmetic &arithmetic, std::size_t size)
        : allocator(arithmetic.context().allocator), values(arithmetic, size) {}
};

namespace lmmc::numeric {
struct DeleteArray {
    void operator()(lmmc_numeric_array_t *value) const noexcept { lmmc_numeric_array_delete(value); }
};
using Array = std::unique_ptr<lmmc_numeric_array_t, DeleteArray>;
Array make_array(Arithmetic &arithmetic, std::size_t size);
} // namespace lmmc::numeric
