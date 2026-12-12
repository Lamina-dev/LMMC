#pragma once

#include "scalar_internal.hpp"
#include <lmmc/numeric_quadrature.h>

namespace lmmc::numeric::quadrature {

struct Stopped { lmmc_numeric_quadrature_stop_t reason; };

struct Estimate {
    Decimal value, error;
    bool complete = false, compared = false;
};

class Problem {
public:
    Problem(Arithmetic &arithmetic, const lmmc_numeric_quadrature_request_t &request,
            lmmc_numeric_quadrature_result_t &result, Estimate &estimate, int direction);
    Arithmetic &a;
    const lmmc_numeric_quadrature_request_t &request;
    lmmc_numeric_quadrature_result_t &result;
    ScalarFunction function;
    const D *lower, *upper;
    Values constants;
    const D *zero() const { return constants[0]; }
    const D *one() const { return constants[1]; }
    const D *two() const { return constants[2]; }
    const D *half() const { return constants[3]; }
    void sample(D *out, const D *x);
    void room(std::size_t count) const;
    void publish(const D *value, const D *error = nullptr);
    bool converged(const D *value, const D *error);
    // Destinations are scratch values and must not alias either bound.
    void midpoint(D *out, const D *left, const D *right, Arithmetic &work);
    void half_width(D *out, const D *left, const D *right, Arithmetic &work);
    void midpoint(D *out, const D *left, const D *right) { midpoint(out, left, right, a); }
    void half_width(D *out, const D *left, const D *right) { half_width(out, left, right, a); }
private:
    Estimate &estimate_;
    int direction_;
    Decimal next_value_, next_error_, tolerance_;
};

lmmc_numeric_context_t guarded_context(Arithmetic &a, std::int64_t multiplier,
                                       std::int64_t extra);
void fixed(Problem &problem);
void gaussian(Problem &problem);
void adaptive(Problem &problem);
void romberg(Problem &problem);
void tanh_sinh(Problem &problem);

} // namespace lmmc::numeric::quadrature
