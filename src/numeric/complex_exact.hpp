#pragma once

#include "execution.hpp"
#include <optional>

namespace lmmc::numeric {

bool exact_complex_component(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_decimal_t *candidate, bool imaginary_component, Execution &execution,
    std::int64_t scale = 0);

bool exact_linear_square_zero(lmmc_numeric_real_view_t real,
    lmmc_numeric_real_view_t imaginary, std::int64_t multiplier, Execution &execution);

std::optional<lmmc_numeric_result_t> exact_beta_integer_shape(
    lmmc_numeric_real_view_t left, lmmc_numeric_real_view_t right,
    std::int64_t working_precision, Execution &execution);

} // namespace lmmc::numeric
