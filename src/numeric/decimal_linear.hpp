#pragma once

#include "decimal_arithmetic.hpp"
#include <array>

namespace lmmc::numeric {

/* Partial-pivoted Decimal LU reuses its factorization for multiple right-hand
 * sides. Stored zero pivots report singularity; iterative callers own their
 * residual and convergence criteria. */
class LinearSystem {
public:
    LinearSystem(Arithmetic &arithmetic, std::size_t dimension);
    bool factor(const Values &matrix);
    void solve(const Values &rhs, Values &solution);
private:
    Arithmetic &arithmetic_;
    std::size_t dimension_;
    Values lu_;
    std::vector<std::size_t, Allocator<std::size_t>> pivots_;
    std::array<Decimal, 3> scratch_;
};

} // namespace lmmc::numeric
