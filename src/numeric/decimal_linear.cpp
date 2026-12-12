#include "decimal_linear.hpp"

#include <limits>

namespace lmmc::numeric {
namespace {
std::size_t square(std::size_t value) {
    if (value && value > std::numeric_limits<std::size_t>::max() / value)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return value * value;
}
} // namespace

LinearSystem::LinearSystem(Arithmetic &arithmetic, std::size_t dimension)
    : arithmetic_(arithmetic), dimension_(dimension), lu_(arithmetic, square(dimension)),
      pivots_(dimension, 0, Allocator<std::size_t>(arithmetic.context().allocator)) {
    for (auto &value : scratch_) value = arithmetic.make();
}

bool LinearSystem::factor(const Values &matrix) {
    auto &a = arithmetic_;
    const auto n = dimension_;
    lu_.copy(matrix, a);
    auto *largest = scratch_[0].get(), *candidate = scratch_[1].get(), *product = scratch_[2].get();
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        a.abs(largest, lu_[column * n + column]);
        for (std::size_t row = column + 1; row < n; ++row) {
            a.abs(candidate, lu_[row * n + column]);
            if (a.compare(candidate, largest) > 0) {
                pivot = row;
                a.copy(largest, candidate);
            }
        }
        if (Arithmetic::zero(largest)) return false;
        pivots_[column] = pivot;
        if (pivot != column)
            for (std::size_t j = 0; j < n; ++j) lu_.swap_elements(column * n + j, pivot * n + j);
        for (std::size_t row = column + 1; row < n; ++row) {
            a.divide(lu_[row * n + column], lu_[row * n + column], lu_[column * n + column]);
            a.negate(product, lu_[row * n + column]);
            for (std::size_t j = column + 1; j < n; ++j) {
                a.fma(lu_[row * n + j], product, lu_[column * n + j], lu_[row * n + j]);
            }
        }
    }
    return true;
}

void LinearSystem::solve(const Values &rhs, Values &solution) {
    auto &a = arithmetic_;
    const auto n = dimension_;
    solution.copy(rhs, a);
    auto *negative = scratch_[2].get();
    for (std::size_t column = 0; column < n; ++column) {
        if (pivots_[column] != column) solution.swap_elements(column, pivots_[column]);
    }
    for (std::size_t row = 0; row < n; ++row)
        for (std::size_t column = 0; column < row; ++column) {
            a.negate(negative, lu_[row * n + column]);
            a.fma(solution[row], negative, solution[column], solution[row]);
        }
    for (std::size_t row = n; row-- > 0;) {
        for (std::size_t column = row + 1; column < n; ++column) {
            a.negate(negative, lu_[row * n + column]);
            a.fma(solution[row], negative, solution[column], solution[row]);
        }
        a.divide(solution[row], solution[row], lu_[row * n + row]);
    }
}

} // namespace lmmc::numeric
