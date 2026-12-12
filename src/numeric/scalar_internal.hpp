#pragma once

#include "decimal_arithmetic.hpp"
#include <lmmc/numeric_scalar.h>

namespace lmmc::numeric {

class ScalarFunction {
public:
    ScalarFunction(Arithmetic &arithmetic, lmmc_numeric_scalar_callback_t callback,
                   void *user, std::size_t &evaluations)
        : arithmetic_(arithmetic), callback_(callback), user_(user),
          evaluations_(evaluations), poison_(arithmetic.make()) {
        if (!callback_) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_set_text_exact_q(poison_.get(), "NaN", 3, &flags);
        arithmetic_.check(ok, flags);
    }

    void operator()(D *output, const D *argument) {
        auto &a = arithmetic_;
        a.execution.step();
        a.finite(argument);
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_copy_q(output, poison_.get(), &flags);
        a.check(ok, flags);
        if (evaluations_ == std::numeric_limits<std::size_t>::max())
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        ++evaluations_;
        flags = 0;
        const auto code = callback_(argument, output, user_, &a.context(), &flags);
        const auto value = enum_value(code);
        if (value > LMMC_NUMERIC_INTERNAL_INVARIANT)
            throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT, flags};
        if (code != LMMC_NUMERIC_OK) throw Failure{code, flags};
        a.check(1, flags, output);
        a.execution.step(0);
    }

private:
    Arithmetic &arithmetic_;
    lmmc_numeric_scalar_callback_t callback_;
    void *user_;
    std::size_t &evaluations_;
    Decimal poison_;
};

} // namespace lmmc::numeric
