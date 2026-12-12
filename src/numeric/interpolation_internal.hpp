#pragma once

#include <lmmc/numeric_interpolation.h>
#include "numeric_array_internal.hpp"

namespace lmmc::numeric::interpolation {
using Inputs = const D *const *;

lmmc_numeric_context_t working_context(const lmmc_numeric_context_t &context, std::size_t count);
void finite(Arithmetic &a, const D *value);
void values(Arithmetic &a, Inputs input, std::size_t count);
void axis(Arithmetic &a, Inputs input, std::size_t count);
void nonnegative(Arithmetic &a, const D *value);
std::size_t interval(Arithmetic &a, Inputs x, std::size_t n, const D *query);
void weights(Arithmetic &a, Inputs x, std::size_t n, Values &out, Values &scratch, std::size_t offset = 0);
void basis(Arithmetic &a, Inputs x, std::size_t n, const Values &weights,
    std::size_t offset, const D *query, Values &out, Values &scratch);
void spline(Arithmetic &a, const lmmc_numeric_interpolation_request_t &request,
    const Values &h, const Values &slopes, Values &b, Values &c, Values &d);
void shape(Arithmetic &a, const lmmc_numeric_interpolation_request_t &request,
    const Values &h, const Values &slopes, Values &b, Values &c, Values &d);
} // namespace lmmc::numeric::interpolation
