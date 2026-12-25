#pragma once

#include "decimal_linear.hpp"
#include <lmmc/numeric_ode.h>
#include <array>
#include <vector>

namespace lmmc::numeric::ode {
struct Stopped { lmmc_numeric_ode_stop_t reason; };

class Problem {
public:
    Problem(const lmmc_numeric_ode_request_t &request, const lmmc_numeric_context_t *context,
            lmmc_numeric_ode_result_t &result);
    Arithmetic arithmetic;
    const lmmc_numeric_ode_request_t &request;
    lmmc_numeric_ode_result_t &result;
    std::size_t dimension() const noexcept { return request.dimension; }
    Arithmetic aligned(const D *base, const D *offset, const D *factor = nullptr);
    void update(D *out, const D *state, const D *increment, const D *scale = nullptr);
    void check_increment(const D *before, const D *after, const D *increment);
    void rhs(const D *time, const Values &state, Values &output);
    void event(const D *time, const Values &state, Values &output) {
        evaluate(request.event, time, state, output, result.event_evaluations);
    }
    void jacobian(const D *time, const Values &state, const Values &base_rhs, Values &output);
    void time_derivative(const D *time, const Values &state, const Values &base_rhs, Values &output);
    /* False denotes positive error with zero relative-only scale. */
    bool norm(D *output, const Values &error, const Values &old_state, const Values &new_state);
private:
    void evaluate(lmmc_numeric_ode_callback_t callback, const D *time,
                  const Values &state, Values &output, std::size_t &counter);
    void difference_step(D *out, const D *value);
    lmmc_numeric_context_t clock_context_;
    std::vector<const D *, Allocator<const D *>> inputs_;
    std::vector<D *, Allocator<D *>> outputs_;
    Decimal poison_;
    std::unique_ptr<Values> difference_values_;
    std::unique_ptr<Values> difference_rhs_;
    std::array<Decimal, 4> difference_scalars_;
    Decimal difference_epsilon_;
    std::array<Decimal, 6> norm_scalars_;
};

class Stepper {
public:
    virtual ~Stepper() = default;
    virtual const Values *initial_rhs() const { return nullptr; }
    /* Writes a complete candidate and (for adaptive methods) local error.
     * A failed stage leaves the accepted inputs unchanged. */
    virtual lmmc_numeric_ode_stop_t advance(const D *time, const Values &state, const D *step,
                                           const D *end, Values &next, Values &error) = 0;
};
std::unique_ptr<Stepper> explicit_stepper(Problem &problem);
std::unique_ptr<Stepper> implicit_stepper(Problem &problem);

} // namespace lmmc::numeric::ode
