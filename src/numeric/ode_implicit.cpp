#include "ode_internal.hpp"

namespace lmmc::numeric::ode {
namespace {

bool factor_matrix(Arithmetic &a, LinearSystem &lu, Values &matrix,
                   const Values &jacobian, std::size_t n, const D *negative_scale,
                   const D *one) {
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const auto k = i * n + j;
            if (i == j) a.fma(matrix[k], negative_scale, jacobian[k], one);
            else a.multiply(matrix[k], negative_scale, jacobian[k]);
        }
    }
    return lu.factor(matrix);
}

class implicit final : public Stepper {
public:
    explicit implicit(Problem &problem)
        : p_(problem), a_(problem.arithmetic), n_(problem.dimension()),
          sdirk_(problem.request.method == LMMC_NUMERIC_ODE_SDIRK4),
          trapezoidal_(problem.request.method == LMMC_NUMERIC_ODE_TRAPEZOIDAL),
          lu_(a_, n_), jacobian_(a_, n_ * n_), matrix_(a_, n_ * n_),
          base_(a_, n_), stage_(a_, n_), f_(a_, n_), initial_f_(a_, trapezoidal_ ? n_ : 0),
          residual_(a_, n_), correction_(a_, n_),
          k_{Values(a_, sdirk_ ? n_ : 0), Values(a_, sdirk_ ? n_ : 0),
             Values(a_, sdirk_ ? n_ : 0), Values(a_, sdirk_ ? n_ : 0),
             Values(a_, sdirk_ ? n_ : 0)},
          tableau_(a_, sdirk_ ? 25 : 0), nodes_(a_, sdirk_ ? 5 : 0),
          weights_(a_, sdirk_ ? 5 : 0), scalars_(a_, 10) {
        a_.integer(one(), 1);
        a_.rational(eta(), 1, 1000);
        a_.rational(gamma(), 1, sdirk_ ? 4 : trapezoidal_ ? 2 : 1);
        if (sdirk_) {
            // Hairer-Wanner five-stage, stiffly accurate SDIRK4(3).
            static constexpr std::int64_t numerators[25] = {
                1, 0, 0, 0, 0,
                1, 1, 0, 0, 0,
                17, -1, 1, 0, 0,
                371, -137, 15, 1, 0,
                25, -49, 125, -85, 1
            };
            static constexpr std::int64_t denominators[25] = {
                4, 1, 1, 1, 1,
                2, 4, 1, 1, 1,
                50, 25, 4, 1, 1,
                1360, 2720, 544, 4, 1,
                24, 48, 16, 12, 4
            };
            for (std::size_t i = 0; i < 25; ++i)
                a_.rational(tableau_[i], numerators[i], denominators[i]);
            a_.rational(nodes_[0], 1, 4);
            a_.rational(nodes_[1], 3, 4);
            a_.rational(nodes_[2], 11, 20);
            a_.rational(nodes_[3], 1, 2);
            a_.integer(nodes_[4], 1);
            // b - bhat; the embedded formula is third order.
            a_.rational(weights_[0], -3, 16);
            a_.rational(weights_[1], -27, 32);
            a_.rational(weights_[2], 25, 32);
            a_.integer(weights_[3], 0);
            a_.rational(weights_[4], 1, 4);
        }
    }

    const Values *initial_rhs() const override { return trapezoidal_ ? &initial_f_ : nullptr; }

    lmmc_numeric_ode_stop_t advance(const D *time, const Values &state, const D *step,
                                    const D *end, Values &next, Values &error) override {
        a_.multiply(scale(), step, gamma());
        if (Arithmetic::zero(scale())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
        if (!sdirk_) {
            base_.copy(state, a_);
            if (trapezoidal_) {
                p_.rhs(time, state, initial_f_);
                for (std::size_t i = 0; i < n_; ++i)
                    if (!Arithmetic::zero(initial_f_[i])) a_.fma(base_[i], scale(), initial_f_[i], state[i]);
            }
            const auto stop = solve_stage(end, state, next);
            if (stop != LMMC_NUMERIC_ODE_COMPLETE) return stop;
            next.copy(stage_, a_);
            for (std::size_t i = 0; i < n_; ++i) {
                if (trapezoidal_) a_.add(tmp(), f_[i], initial_f_[i]);
                else a_.copy(tmp(), f_[i]);
                p_.check_increment(state[i], next[i], tmp());
            }
            return LMMC_NUMERIC_ODE_COMPLETE;
        }

        for (std::size_t stage = 0; stage < 5; ++stage) {
            for (std::size_t i = 0; i < n_; ++i) {
                a_.integer(tmp(), 0);
                for (std::size_t j = 0; j < stage; ++j)
                    a_.fma(tmp(), tableau_[stage * 5 + j], k_[j][i], tmp());
                p_.update(base_[i], state[i], tmp());
            }
            if (stage == 4) a_.copy(stage_time(), end);
            else p_.aligned(time, step, nodes_[stage]).fma(stage_time(), nodes_[stage], step, time);
            const auto stop = solve_stage(stage_time(), state, next);
            if (stop != LMMC_NUMERIC_ODE_COMPLETE) return stop;
            for (std::size_t i = 0; i < n_; ++i)
                a_.multiply(k_[stage][i], step, f_[i]);
        }
        next.copy(stage_, a_);
        for (std::size_t i = 0; i < n_; ++i) {
            a_.integer(tmp(), 0);
            a_.integer(residual_[i], 0);
            for (std::size_t j = 0; j < 5; ++j) {
                a_.fma(tmp(), tableau_[20 + j], k_[j][i], tmp());
                if (!Arithmetic::zero(weights_[j]))
                    a_.fma(residual_[i], weights_[j], k_[j][i], residual_[i]);
            }
            p_.check_increment(state[i], next[i], tmp());
        }
        // Stiff error smoothing uses the endpoint Jacobian, not a stale stage LU.
        p_.jacobian(end, next, f_, jacobian_);
        if (!factor_matrix(a_, lu_, matrix_, jacobian_, n_, negative_scale(), one()))
            return LMMC_NUMERIC_ODE_SINGULAR_JACOBIAN;
        lu_.solve(residual_, error);
        return LMMC_NUMERIC_ODE_COMPLETE;
    }

private:
    D *one() { return scalars_[0]; }
    D *eta() { return scalars_[1]; }
    D *gamma() { return scalars_[2]; }
    D *scale() { return scalars_[3]; }
    D *tmp() { return scalars_[4]; }
    D *stage_time() { return scalars_[5]; }
    D *residual_norm() { return scalars_[6]; }
    D *correction_norm() { return scalars_[7]; }
    D *negative_scale() { return scalars_[8]; }
    D *updated() { return scalars_[9]; }

    lmmc_numeric_ode_stop_t solve_stage(const D *time, const Values &old_state, Values &checkpoint) {
        stage_.copy(base_, a_);
        a_.negate(negative_scale(), scale());
        bool stalled = false;
        for (std::size_t iterations = 0;; ++iterations) {
            p_.rhs(time, stage_, f_);
            bool zero = true;
            for (std::size_t i = 0; i < n_; ++i) {
                a_.subtract(residual_[i], stage_[i], base_[i]);
                a_.fma(residual_[i], negative_scale(), f_[i], residual_[i]);
                zero = zero && Arithmetic::zero(residual_[i]);
            }
            if (zero) return LMMC_NUMERIC_ODE_COMPLETE;
            if (iterations != 0) {
                const bool residual_finite = p_.norm(residual_norm(), residual_, old_state, stage_);
                const bool correction_finite = p_.norm(correction_norm(), correction_, old_state, stage_);
                // Rounding can exhaust the stricter Newton target while the requested tolerance is met.
                const auto *threshold = stalled ? one() : eta();
                if (residual_finite && correction_finite &&
                    a_.compare(residual_norm(), threshold) <= 0 &&
                    a_.compare(correction_norm(), threshold) <= 0) return LMMC_NUMERIC_ODE_COMPLETE;
                if (stalled) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            }
            if (iterations == p_.request.options.maximum_newton_iterations) return LMMC_NUMERIC_ODE_NEWTON_LIMIT;
            p_.jacobian(time, stage_, f_, jacobian_);
            if (!factor_matrix(a_, lu_, matrix_, jacobian_, n_, negative_scale(), one()))
                return LMMC_NUMERIC_ODE_SINGULAR_JACOBIAN;
            lu_.solve(residual_, correction_);
            // Detect periodic Newton iterates without retaining the full history.
            if (!iterations || (iterations >= 2 && !(iterations & (iterations - 1))))
                checkpoint.copy(stage_, a_);
            stalled = true;
            bool cycle = iterations != 0;
            for (std::size_t i = 0; i < n_; ++i) {
                if (Arithmetic::zero(correction_[i])) a_.copy(updated(), stage_[i]);
                else a_.subtract(updated(), stage_[i], correction_[i]);
                if (cycle && a_.compare(updated(), checkpoint[i])) cycle = false;
                stalled = (a_.compare(updated(), stage_[i]) == 0) && stalled;
                a_.copy(stage_[i], updated());
            }
            if (cycle && !stalled) return LMMC_NUMERIC_ODE_STAGNATION;
        }
    }

    Problem &p_;
    Arithmetic &a_;
    std::size_t n_;
    bool sdirk_, trapezoidal_;
    LinearSystem lu_;
    Values jacobian_, matrix_, base_, stage_, f_, initial_f_, residual_, correction_;
    std::array<Values, 5> k_;
    Values tableau_, nodes_, weights_, scalars_;
};

class rosenbrock final : public Stepper {
public:
    explicit rosenbrock(Problem &problem)
        : p_(problem), a_(problem.arithmetic), n_(problem.dimension()), lu_(a_, n_),
          jacobian_(a_, n_ * n_), matrix_(a_, n_ * n_), stage_(a_, n_),
          f_(a_, n_), ft_(a_, n_), rhs_(a_, n_),
          k_{Values(a_, n_), Values(a_, n_), Values(a_, n_), Values(a_, n_)},
          coefficients_(a_, 21), scalars_(a_, 9) {
        // Exact completion of the GRK4T design via PETSc TSRosWRegisterRos4:
        // g=231/1000, c2=2g, c3=c4=169/192, b3=0, A4=A3, E4=-B4.
        // Fractions are A*Gamma^-1, -Gamma^-1 (strict lower), b*Gamma^-1,
        // (b-bhat)*Gamma^-1 and Gamma*1, respectively. No binary64 seeds.
        // A(89.3-degree)-stable, not L-stable: |R(infinity)| is about 0.454.
        // https://petsc.org/release/src/ts/impls/rosw/rosw.c.html
        static constexpr const char *fractions[21][2] = {
            {"2", "1"},
            {"59486375", "13147008"},
            {"625901046875", "150329462976"},
            {"-359668", "70917"},
            {"321391696709813679625", "53385970621685796864"},
            {"17056890717462171875", "106771941243371593728"},
            {"-252789206816050800858125", "136175869742786361556992"},
            {"-1886364227778959703125", "221784804141345865728"},
            {"-333625", "160083"},
            {"4722387069119774000", "1193274187833240513"},
            {"4260910875355354250000", "921299463329402694537"},
            {"1049493504000", "1699647202253"},
            {"28311552000", "22073340289"},
            {"50422170263696590176253000", "21902157517019708146467249"},
            {"51975621374933704203625000000", "16910150384486677743545521401"},
            {"-27243277123584000000", "31196468612718678269"},
            {"-28311552000", "22073340289"},
            {"231", "1000"},
            {"-3041577", "76750000"},
            {"3605228739225527", "6545690984448000"},
            {"-1000188582599081", "18069932998656000"}
        };
        for (std::size_t i = 0; i < 21; ++i) {
            a_.text(coefficients_[i], fractions[i][0]);
            a_.text(tmp(), fractions[i][1]);
            a_.divide(coefficients_[i], coefficients_[i], tmp());
        }
        a_.integer(one(), 1);
        a_.rational(gamma(), 231, 1000);
        a_.rational(c2(), 231, 500);
        a_.rational(c3(), 169, 192);
    }

    lmmc_numeric_ode_stop_t advance(const D *time, const Values &state, const D *step,
                                    const D *, Values &next, Values &error) override {
        p_.rhs(time, state, f_);
        p_.jacobian(time, state, f_, jacobian_);
        p_.time_derivative(time, state, f_, ft_);
        a_.multiply(scale(), step, gamma());
        if (Arithmetic::zero(scale())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
        a_.multiply(time_scale(), step, scale());
        a_.negate(tmp2(), scale());
        if (!factor_matrix(a_, lu_, matrix_, jacobian_, n_, tmp2(), one()))
            return LMMC_NUMERIC_ODE_SINGULAR_JACOBIAN;
        for (std::size_t stage = 0; stage < 4; ++stage) {
            // A4=A3: the last two stages share the RHS, but not their coupling.
            if (stage == 1 || stage == 2) {
                for (std::size_t i = 0; i < n_; ++i) {
                    a_.multiply(tmp(), coefficients_[stage == 1 ? 0 : 1], k_[0][i]);
                    if (stage == 2)
                        a_.fma(tmp(), coefficients_[2], k_[1][i], tmp());
                    p_.update(stage_[i], state[i], tmp());
                }
                const auto *node = stage == 1 ? c2() : c3();
                p_.aligned(time, step, node).fma(stage_time(), node, step, time);
                p_.rhs(stage_time(), stage_, f_);
            }
            a_.multiply(tmp2(), time_scale(), coefficients_[17 + stage]);
            const std::size_t offset = stage < 2 ? 3 : stage == 2 ? 4 : 6;
            for (std::size_t i = 0; i < n_; ++i) {
                a_.integer(tmp(), 0);
                for (std::size_t j = 0; j < stage; ++j)
                    a_.fma(tmp(), coefficients_[offset + j], k_[j][i], tmp());
                a_.multiply(rhs_[i], gamma(), tmp());
                a_.fma(rhs_[i], scale(), f_[i], rhs_[i]);
                // Scaled legacy solve: (I-h*g*J)k = h*g*f + g*C*k + h*h*g*d*f_t.
                a_.fma(rhs_[i], tmp2(), ft_[i], rhs_[i]);
            }
            lu_.solve(rhs_, k_[stage]);
        }
        for (std::size_t i = 0; i < n_; ++i) {
            a_.integer(tmp(), 0);
            a_.integer(error[i], 0);
            for (std::size_t stage = 0; stage < 4; ++stage) {
                a_.fma(tmp(), coefficients_[9 + stage], k_[stage][i], tmp());
                a_.fma(error[i], coefficients_[13 + stage], k_[stage][i], error[i]);
            }
            p_.update(next[i], state[i], tmp());
            p_.check_increment(state[i], next[i], tmp());
        }
        return LMMC_NUMERIC_ODE_COMPLETE;
    }

private:
    D *one() { return scalars_[0]; }
    D *gamma() { return scalars_[1]; }
    D *c2() { return scalars_[2]; }
    D *c3() { return scalars_[3]; }
    D *scale() { return scalars_[4]; }
    D *time_scale() { return scalars_[5]; }
    D *stage_time() { return scalars_[6]; }
    D *tmp() { return scalars_[7]; }
    D *tmp2() { return scalars_[8]; }

    Problem &p_;
    Arithmetic &a_;
    std::size_t n_;
    LinearSystem lu_;
    Values jacobian_, matrix_, stage_, f_, ft_, rhs_;
    std::array<Values, 4> k_;
    Values coefficients_, scalars_;
};

} // namespace

std::unique_ptr<Stepper> implicit_stepper(Problem &problem) {
    if (problem.request.method == LMMC_NUMERIC_ODE_GRK4T)
        return std::make_unique<rosenbrock>(problem);
    return std::make_unique<implicit>(problem);
}

} // namespace lmmc::numeric::ode
