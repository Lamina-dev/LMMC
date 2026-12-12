#pragma once

#include "random_internal.hpp"
#include "distribution_internal.hpp"
#include <initializer_list>

namespace lmmc::numeric::random {

class Sampler {
public:
    Sampler(State &state, const lmmc_numeric_context_t &target,
        std::initializer_list<lmmc_numeric_real_view_t> parameters);
    State &state;
    const lmmc_numeric_context_t &target;
    distribution::Kernel k;
    std::uint32_t status = 0;

    void unit(D *out);
    void positive(lmmc_numeric_real_view_t value);
    Decimal finish(const D *value);
    Decimal exponential_result(const D *logarithm, bool negative = false);
private:
    std::size_t places_;
    Decimal coefficient_, word_, radix_, shift_;
};

Decimal normal(Sampler &s, lmmc_numeric_real_view_t mean, lmmc_numeric_real_view_t scale);
Decimal exponential(Sampler &s, lmmc_numeric_real_view_t rate);
Decimal gamma(Sampler &s, lmmc_numeric_real_view_t shape, lmmc_numeric_real_view_t scale);
Decimal beta(Sampler &s, lmmc_numeric_real_view_t alpha, lmmc_numeric_real_view_t beta);
Decimal chi_squared(Sampler &s, lmmc_numeric_real_view_t df);
Decimal student_t(Sampler &s, lmmc_numeric_real_view_t df);
Decimal fisher_f(Sampler &s, lmmc_numeric_real_view_t first, lmmc_numeric_real_view_t second);
std::size_t poisson(Sampler &s, lmmc_numeric_real_view_t rate);
std::size_t binomial(Sampler &s, std::size_t trials, lmmc_numeric_real_view_t probability);

} // namespace lmmc::numeric::random
