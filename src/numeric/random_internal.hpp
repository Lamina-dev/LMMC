#pragma once

#include <lmmc/numeric_random.h>
#include "decimal_arithmetic.hpp"
#include <array>

namespace lmmc::numeric::random {
using State = std::array<std::uint64_t, 4>;

State seeded(std::uint64_t seed) noexcept;
std::uint64_t next(State &state, const Execution &execution);
std::uint64_t bounded(State &state, std::uint64_t bound, const Execution &execution);
} // namespace lmmc::numeric::random

struct lmmc_numeric_rng {
    lmmc_decimal_allocator_t allocator;
    lmmc::numeric::random::State state;
};
