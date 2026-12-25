#pragma once

#include "decimal_arithmetic.hpp"
#include "certified_real.hpp"
#include <lmmc/numeric_distribution.h>
#include <array>

namespace lmmc::numeric::distribution {

// Series target p+12 digits; p+32 working digits absorb recurrence rounding.
// These are relative-error algorithms, not a correct-rounding certificate.
// Stirling terms use the certified positive-real remainder. Fractions require
// repeated convergent agreement; exhausting the caller cap is a failure.
class Kernel {
public:
    Kernel(const lmmc_numeric_context_t &context, std::int64_t precision,
        std::size_t iterations);
    lmmc_numeric_context_t context;
    std::uint32_t flags = 0;
    Arithmetic a;
    std::int64_t target;
    std::size_t iterations;
    Decimal zero, one, two, half, epsilon, log_root_tau, error, bound;
    Decimal gamma_argument, gamma_log_value, beta_left, beta_right, beta_log_value;
    struct Correction { Decimal argument, value; };
    std::array<Correction, 3> corrections;
    std::size_t next_correction = 0;

    void function(D *out, lmmc_numeric_function_t function, const D *input);
    void logarithm(D *out, const D *input);
    void exponential(D *out, const D *input);
    void log_ratio(D *out, lmmc_numeric_real_view_t input);
    void log_probability(D *out, const D *x, const D *complement);
    void ratio(D *out, lmmc_numeric_real_view_t value);
    void complement(D *out, lmmc_numeric_real_view_t value);
    void constant();
    void stirling(D *out, const D *x);
    void deviance(D *out, const D *x, const D *mean);
    bool small(const D *term, const D *sum);
    void probability(D *value);
};

void gamma_kernel(Kernel &k, D *out, const D *shape, const D *x);
void gamma_tail(Kernel &k, D *out, const D *shape, const D *x, bool upper, bool logarithm = false);
void normal_probability(Kernel &k, D *out, D *density, const D *z, bool centered);
void gamma_log_argument(Kernel &k, D *out, const D *log_x, const D *shape,
    const D *log_scale, bool density, bool logarithm = false);
void beta_log(Kernel &k, D *out, const D *a, const D *b);
void beta_kernel(Kernel &k, D *out, const D *x, const D *y, const D *a, const D *b, bool density);
void beta_tail(Kernel &k, D *out, const D *x, const D *y, const D *a, const D *b,
    bool upper, bool logarithm = false);
void beta_log_argument(Kernel &k, D *out, const D *log_x, const D *a, const D *b,
    const D *log_divisor, bool density, bool upper = false, bool logarithm = false);
void continuous(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    const D *x, const D *first, const D *second, bool density, bool upper = false,
    const D *complement = nullptr);
void continuous_log_tail(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    const D *x, const D *first, const D *second, bool upper, const D *complement = nullptr,
    const D *log_argument = nullptr);
bool has_parameter_limits(const lmmc_numeric_distribution_request_t &request, std::int64_t precision);
bool parameter_limits(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    const lmmc_numeric_context_t &target, std::uint32_t &status);
void normal_forward(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    bool upper = false, bool logarithm = false);
void normal_affine(Kernel &k, D *out, const D *standardized,
    const lmmc_numeric_distribution_request_t &request);
void parameter_log_tail(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    const D *log_x, bool upper);
void log_quantile(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    const D *log_probability, bool upper, const lmmc_numeric_context_t &target, std::uint32_t &status);
void quantile(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    lmmc_numeric_real_view_t p, lmmc_numeric_real_view_t q, const D *first, const D *second,
    const lmmc_numeric_context_t &target, std::uint32_t &status);

} // namespace lmmc::numeric::distribution
