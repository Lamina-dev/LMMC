#include "ode_internal.hpp"

namespace lmmc::numeric::ode {
namespace {

struct fraction {
    std::int64_t numerator = 0;
    std::int64_t denominator = 1;
};

class explicit_method final : public Stepper {
public:
    explicit explicit_method(Problem &problem)
        : problem_(problem), arithmetic_(problem.arithmetic),
          stages_(problem.request.method == LMMC_NUMERIC_ODE_EULER ? 1 :
                  problem.request.method == LMMC_NUMERIC_ODE_RK4 ? 4 : 6),
          adaptive_(problem.request.method == LMMC_NUMERIC_ODE_CASH_KARP),
          coefficients_(arithmetic_, stages_ * (stages_ - 1) / 2), nodes_(arithmetic_, stages_),
          weights_(arithmetic_, stages_), errors_(arithmetic_, adaptive_ ? stages_ : 0),
          derivatives_(Allocator<Values>(arithmetic_.context().allocator)),
          stage_(arithmetic_, stages_ == 1 ? 0 : problem.dimension()), time_(arithmetic_.make()),
          sum_(arithmetic_.make()), increment_(arithmetic_.make()) {
        derivatives_.reserve(stages_);
        for (std::size_t i = 0; i < stages_; ++i)
            derivatives_.emplace_back(arithmetic_, problem.dimension());

        if (stages_ == 1) {
            arithmetic_.integer(nodes_[0], 0);
            arithmetic_.integer(weights_[0], 1);
        } else if (stages_ == 4) {
            for (std::size_t i = 0; i < 4; ++i) {
                arithmetic_.rational(nodes_[i], i == 0 ? 0 : i == 3 ? 2 : 1, 2);
                arithmetic_.rational(weights_[i], i == 0 || i == 3 ? 1 : 2, 6);
                for (std::size_t j = 0; j < i; ++j)
                    arithmetic_.rational(coefficients_[i * (i - 1) / 2 + j],
                        j + 1 == i ? 1 : 0, i == 3 ? 1 : 2);
            }
        } else {
            static constexpr fraction nodes[] = {{0, 1}, {1, 5}, {3, 10},
                {3, 5}, {1, 1}, {7, 8}};
            static constexpr fraction coefficients[6][6] = {
                {},
                {{1, 5}},
                {{3, 40}, {9, 40}},
                {{3, 10}, {-9, 10}, {6, 5}},
                {{-11, 54}, {5, 2}, {-70, 27}, {35, 27}},
                {{1631, 55296}, {175, 512}, {575, 13824},
                    {44275, 110592}, {253, 4096}}
            };
            // Cash–Karp: advance with order five, estimate fifth minus fourth.
            static constexpr fraction fourth[] = {{2825, 27648}, {0, 1},
                {18575, 48384}, {13525, 55296}, {277, 14336}, {1, 4}};
            static constexpr fraction fifth[] = {{37, 378}, {0, 1},
                {250, 621}, {125, 594}, {0, 1}, {512, 1771}};
            for (std::size_t i = 0; i < 6; ++i) {
                arithmetic_.rational(nodes_[i], nodes[i].numerator, nodes[i].denominator);
                arithmetic_.rational(weights_[i], fifth[i].numerator, fifth[i].denominator);
                arithmetic_.rational(errors_[i],
                    fifth[i].numerator * fourth[i].denominator -
                        fourth[i].numerator * fifth[i].denominator,
                    fifth[i].denominator * fourth[i].denominator);
                for (std::size_t j = 0; j < i; ++j)
                    arithmetic_.rational(coefficients_[i * (i - 1) / 2 + j],
                        coefficients[i][j].numerator, coefficients[i][j].denominator);
            }
        }
    }

    bool advance(const D *time, const Values &state, const D *step,
                 const D *end, Values &next, Values &error) override {
        problem_.rhs(time, state, derivatives_[0]);
        for (std::size_t i = 1; i < stages_; ++i) {
            for (std::size_t component = 0; component < state.size(); ++component) {
                arithmetic_.integer(sum_.get(), 0);
                for (std::size_t j = 0; j < i; ++j) {
                    const D *coefficient = coefficients_[i * (i - 1) / 2 + j];
                    if (!Arithmetic::zero(coefficient))
                        arithmetic_.fma(sum_.get(), coefficient,
                            derivatives_[j][component], sum_.get());
                }
                arithmetic_.fma(stage_[component], step, sum_.get(), state[component]);
            }
            // The clipped endpoint may have more digits than working precision.
            const bool endpoint = (stages_ == 4 && i == 3) || (stages_ == 6 && i == 4);
            if (!endpoint) arithmetic_.fma(time_.get(), nodes_[i], step, time);
            problem_.rhs(endpoint ? end : time_.get(), stage_, derivatives_[i]);
        }

        bool changed = false;
        bool nonzero_increment = false;
        for (std::size_t component = 0; component < state.size(); ++component) {
            arithmetic_.integer(sum_.get(), 0);
            for (std::size_t i = 0; i < stages_; ++i) {
                if (!Arithmetic::zero(weights_[i]))
                    arithmetic_.fma(sum_.get(), weights_[i], derivatives_[i][component], sum_.get());
            }
            arithmetic_.multiply(increment_.get(), step, sum_.get());
            nonzero_increment |= !Arithmetic::zero(increment_.get());
            arithmetic_.add(next[component], state[component], increment_.get());
            changed |= arithmetic_.compare(next[component], state[component]) != 0;
            if (adaptive_) {
                arithmetic_.integer(sum_.get(), 0);
                for (std::size_t i = 0; i < stages_; ++i) {
                    if (!Arithmetic::zero(errors_[i]))
                        arithmetic_.fma(sum_.get(), errors_[i], derivatives_[i][component], sum_.get());
                }
                arithmetic_.multiply(error[component], step, sum_.get());
            }
        }
        if (!changed && nonzero_increment)
            throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
        return true;
    }

private:
    Problem &problem_;
    Arithmetic &arithmetic_;
    std::size_t stages_;
    bool adaptive_;
    Values coefficients_;
    Values nodes_;
    Values weights_;
    Values errors_;
    std::vector<Values, Allocator<Values>> derivatives_;
    Values stage_;
    Decimal time_;
    Decimal sum_;
    Decimal increment_;
};

} // namespace

std::unique_ptr<Stepper> explicit_stepper(Problem &problem) {
    return std::make_unique<explicit_method>(problem);
}

} // namespace lmmc::numeric::ode
