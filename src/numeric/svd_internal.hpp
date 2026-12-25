#pragma once

#include "numeric_array_internal.hpp"

namespace lmmc::numeric {

// U and V have min(rows, columns) columns. Only the first rank columns
// participate in numerical projections; null spaces are not completed.
struct ThinSVD {
    Array u, sigma, v;
    std::size_t rank = 0;
};

ThinSVD thin_svd(const lmmc_numeric_real_view_t *entries, std::size_t rows,
    std::size_t columns, std::size_t maximum_sweeps, const lmmc_numeric_context_t &context);

} // namespace lmmc::numeric
