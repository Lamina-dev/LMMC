#include <lmmc/numeric_root.h>
#include "scalar_internal.hpp"

#include <optional>

namespace lmmc::numeric {
namespace {

struct estimate {
    Decimal x, f, residual;
    bool present = false;
};

class root {
public:
    root(const lmmc_numeric_root_request_t &request, Arithmetic &arithmetic,
         lmmc_numeric_root_result_t &result, estimate &estimate)
        : q(request), a(arithmetic), out(result), last(estimate),
          function(a, q.function, q.user, out.function_evaluations),
          x(a.make()), f(a.make()), residual(a.make()),
          lower(a.make()), upper(a.make()), f_lower(a.make()),
          previous(a.make()), f_previous(a.make()), derivative(a.make()),
          t(a.make()), u(a.make()), v(a.make()), step(a.make()), tolerance(a.make()),
          zero(a.make()), one(a.make()), half(a.make()) {
        last.x = a.make(); last.f = a.make(); last.residual = a.make();
        a.integer(zero.get(), 0);
        a.integer(one.get(), 1);
        a.text(half.get(), "0.5");
        if (enum_value(q.method) == LMMC_NUMERIC_ROOT_NEWTON && q.derivative)
            derivative_function.emplace(a, q.derivative, q.user, out.derivative_evaluations);
    }

    void solve() {
        validate();
        if (bracketed) {
            a.copy(lower.get(), q.lower); a.copy(upper.get(), q.upper);
            evaluate(lower.get());
            if (Arithmetic::zero(last.f.get())) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
            if (a.compare(lower.get(), upper.get()) == 0) {
                if (residual_met()) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
                throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            }
            a.copy(f_lower.get(), last.f.get());
            evaluate(upper.get());
            if (Arithmetic::zero(last.f.get())) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
            if (sign(f_lower.get()) == sign(last.f.get()))
                throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
        if (q.method != LMMC_NUMERIC_ROOT_BISECTION) {
            evaluate(q.initial);
            if (q.relative_residual) {
                residual_limit = a.make();
                a.multiply(residual_limit.get(), q.residual_tolerance, last.residual.get());
            }
            if (residual_met()) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
            if (q.method == LMMC_NUMERIC_ROOT_SECANT) {
                a.copy(previous.get(), last.x.get());
                a.copy(f_previous.get(), last.f.get());
                evaluate(q.second_initial);
                if (residual_met()) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
            } else if (bracketed) tighten();
            if (!bracketed) checkpoint();
        }
        while (out.iterations < q.maximum_iterations) {
            a.execution.step();
            ++out.iterations;
            if (q.method == LMMC_NUMERIC_ROOT_BISECTION) {
                midpoint();
                if (!interior(x.get())) return finish(LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT);
            } else if (q.method == LMMC_NUMERIC_ROOT_NEWTON) {
                const auto stop = newton();
                if (stop != LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE) return finish(stop);
            } else if (!secant()) return finish(LMMC_NUMERIC_ROOT_SECANT_LIMIT);
            if (a.compare(x.get(), last.x.get()) == 0)
                return finish(LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT);
            if (q.method != LMMC_NUMERIC_ROOT_BISECTION) a.copy(previous.get(), last.x.get());
            if (q.method == LMMC_NUMERIC_ROOT_SECANT) a.copy(f_previous.get(), last.f.get());
            evaluate(x.get());
            if (residual_met()) return finish(LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE);
            step_tolerance();
            if (bracketed) {
                // Bound the distance to either endpoint without forming the full width.
                a.subtract(t.get(), last.x.get(), lower.get());
                a.subtract(u.get(), upper.get(), last.x.get());
                if (a.compare(t.get(), tolerance.get()) <= 0 &&
                    a.compare(u.get(), tolerance.get()) <= 0)
                    return finish(LMMC_NUMERIC_ROOT_BRACKET_TOLERANCE);
            }
            if (q.method != LMMC_NUMERIC_ROOT_BISECTION) {
                a.subtract(step.get(), last.x.get(), previous.get());
                a.abs(step.get(), step.get());
                if (Arithmetic::zero(step.get())) return finish(LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT);
                if (a.compare(step.get(), tolerance.get()) <= 0)
                    return finish(LMMC_NUMERIC_ROOT_STEP_TOLERANCE);
                if (q.minimum_step && a.compare(step.get(), q.minimum_step) < 0)
                    return finish(LMMC_NUMERIC_ROOT_STEP_SIZE_LIMIT);
            }
            if (bracketed) tighten();
            else {
                if (a.compare(last.x.get(), lower.get()) == 0 &&
                    (q.method != LMMC_NUMERIC_ROOT_SECANT || a.compare(previous.get(), upper.get()) == 0))
                    return finish(LMMC_NUMERIC_ROOT_STAGNATION);
                if (out.iterations >= 2 && !(out.iterations & (out.iterations - 1))) checkpoint();
            }
        }
        finish(LMMC_NUMERIC_ROOT_ITERATION_LIMIT);
    }

private:
    const lmmc_numeric_root_request_t &q;
    Arithmetic &a;
    lmmc_numeric_root_result_t &out;
    estimate &last;
    ScalarFunction function;
    std::optional<ScalarFunction> derivative_function;
    Decimal x, f, residual, lower, upper, f_lower, previous, f_previous, derivative;
    Decimal t, u, v, step, tolerance, zero, one, half;
    Decimal residual_limit;
    bool bracketed = false;

    int sign(const D *value) { return a.compare(value, zero.get()); }

    void input(const D *value) {
        if (!value || lmmc_decimal_kind(value) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        a.finite(value);
    }

    void magnitude(const D *value) {
        input(value);
        if (sign(value) < 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }

    void validate() {
        const auto method = enum_value(q.method);
        if (method > LMMC_NUMERIC_ROOT_SECANT)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        magnitude(q.residual_tolerance); magnitude(q.absolute_step_tolerance);
        magnitude(q.relative_step_tolerance); magnitude(q.minimum_derivative);
        if (q.minimum_step) magnitude(q.minimum_step);
        const auto step_tolerance = enum_value(q.step_tolerance);
        if (step_tolerance != LMMC_NUMERIC_ROOT_STEP_MAXIMUM &&
            step_tolerance != LMMC_NUMERIC_ROOT_STEP_SUM_WITH_UNIT_SCALE)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        bracketed = q.method == LMMC_NUMERIC_ROOT_BISECTION ||
            (q.method == LMMC_NUMERIC_ROOT_NEWTON && (q.lower || q.upper));
        if (bracketed) {
            input(q.lower); input(q.upper);
            if (a.compare(q.lower, q.upper) > 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
        if (q.method != LMMC_NUMERIC_ROOT_BISECTION) input(q.initial);
        if (q.method == LMMC_NUMERIC_ROOT_NEWTON) {
            if (bracketed && (a.compare(q.initial, q.lower) < 0 || a.compare(q.initial, q.upper) > 0))
                throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            if (!q.derivative) {
                magnitude(q.derivative_step);
                if (Arithmetic::zero(q.derivative_step)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            }
        }
        if (q.method == LMMC_NUMERIC_ROOT_SECANT) {
            input(q.second_initial);
            if (a.compare(q.initial, q.second_initial) == 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
    }

    void evaluate(const D *argument) {
        if (argument != x.get()) a.copy(x.get(), argument);
        function(f.get(), x.get());
        a.abs(residual.get(), f.get());
        // Publish the completed point through non-throwing swaps.
        last.x.swap(x); last.f.swap(f); last.residual.swap(residual);
        last.present = true;
    }

    bool residual_met() {
        return a.compare(last.residual.get(), residual_limit.get() ? residual_limit.get() : q.residual_tolerance) <= 0;
    }

    void finish(lmmc_numeric_root_stop_t stop) {
        out.stop = stop;
        out.code = stop == LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE || stop == LMMC_NUMERIC_ROOT_BRACKET_TOLERANCE
            ? LMMC_NUMERIC_OK : LMMC_NUMERIC_NONCONVERGENCE;
    }

    void step_tolerance() {
        a.abs(t.get(), last.x.get());
        if (q.step_tolerance == LMMC_NUMERIC_ROOT_STEP_SUM_WITH_UNIT_SCALE &&
            a.compare(t.get(), one.get()) < 0)
            a.copy(t.get(), one.get());
        a.multiply(tolerance.get(), q.relative_step_tolerance, t.get());
        if (q.step_tolerance == LMMC_NUMERIC_ROOT_STEP_SUM_WITH_UNIT_SCALE)
            a.add(tolerance.get(), tolerance.get(), q.absolute_step_tolerance);
        else if (a.compare(tolerance.get(), q.absolute_step_tolerance) < 0)
            a.copy(tolerance.get(), q.absolute_step_tolerance);
    }

    bool interior(const D *value) {
        return a.compare(value, lower.get()) > 0 && a.compare(value, upper.get()) < 0;
    }

    void midpoint() {
        if (sign(lower.get()) != sign(upper.get())) {
            a.multiply(t.get(), lower.get(), half.get());
            a.fma(x.get(), upper.get(), half.get(), t.get());
        } else {
            a.subtract(t.get(), upper.get(), lower.get());
            a.fma(x.get(), t.get(), half.get(), lower.get());
        }
    }

    void tighten() {
        if (sign(last.f.get()) == sign(f_lower.get())) {
            a.copy(lower.get(), last.x.get());
            a.copy(f_lower.get(), last.f.get());
        } else a.copy(upper.get(), last.x.get());
    }

    // Unbracketed methods reuse the bounds for Brent's power-of-two cycle test.
    void checkpoint() {
        a.copy(lower.get(), last.x.get());
        if (q.method == LMMC_NUMERIC_ROOT_SECANT) a.copy(upper.get(), previous.get());
    }

    lmmc_numeric_root_stop_t newton() {
        auto stop = LMMC_NUMERIC_ROOT_DERIVATIVE_LIMIT;
        bool usable = true;
        if (derivative_function) {
            (*derivative_function)(derivative.get(), last.x.get());
        } else {
            try {
                a.abs(t.get(), last.x.get());
                if (a.compare(t.get(), one.get()) < 0) a.copy(t.get(), one.get());
                a.multiply(step.get(), q.derivative_step, t.get());
                a.add(u.get(), last.x.get(), step.get());
                a.subtract(v.get(), last.x.get(), step.get());
                usable = a.compare(u.get(), last.x.get()) > 0 && a.compare(v.get(), last.x.get()) < 0;
                if (usable && bracketed)
                    // Tightening puts the current iterate at one end of the live bracket.
                    usable = a.compare(v.get(), q.lower) >= 0 && a.compare(u.get(), q.upper) <= 0;
            } catch (const Failure &failure) {
                if (!bracketed || failure.code != LMMC_NUMERIC_RANGE) throw;
                usable = false;
            }
            if (usable) {
                function(t.get(), u.get());
                function(derivative.get(), v.get());
                try {
                    a.subtract(derivative.get(), t.get(), derivative.get());
                    a.subtract(t.get(), u.get(), v.get());
                    a.divide(derivative.get(), derivative.get(), t.get());
                } catch (const Failure &failure) {
                    if (!bracketed || failure.code != LMMC_NUMERIC_RANGE) throw;
                    usable = false;
                }
            } else stop = LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT;
        }
        if (usable) {
            a.abs(t.get(), derivative.get());
            usable = !Arithmetic::zero(t.get()) && a.compare(t.get(), q.minimum_derivative) >= 0;
        }
        if (usable) {
            try {
                a.divide(step.get(), last.f.get(), derivative.get());
                a.subtract(x.get(), last.x.get(), step.get());
                usable = a.compare(x.get(), last.x.get()) != 0;
                stop = LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT;
                if (bracketed) usable = usable && interior(x.get());
            } catch (const Failure &failure) {
                if (!bracketed || failure.code != LMMC_NUMERIC_RANGE) throw;
                usable = false;
            }
        }
        if (!usable && bracketed) {
            midpoint();
            usable = interior(x.get()) && a.compare(x.get(), last.x.get()) != 0;
            stop = LMMC_NUMERIC_ROOT_ROUNDOFF_LIMIT;
        }
        return usable ? LMMC_NUMERIC_ROOT_RESIDUAL_TOLERANCE : stop;
    }

    bool secant() {
        a.abs(t.get(), f_previous.get());
        a.abs(u.get(), last.f.get());
        // For nearby ordinates, normalizing before subtraction loses the slope.
        if (sign(f_previous.get()) == sign(last.f.get()) && sign(previous.get()) == sign(last.x.get())) {
            a.subtract(derivative.get(), f_previous.get(), last.f.get());
            if (Arithmetic::zero(derivative.get())) return false;
            const bool first = a.compare(t.get(), u.get()) < 0;
            a.divide(t.get(), first ? f_previous.get() : last.f.get(), derivative.get());
            a.subtract(u.get(), last.x.get(), previous.get());
            a.fma(x.get(), u.get(), t.get(), first ? previous.get() : last.x.get());
            return true;
        }
        if (a.compare(t.get(), u.get()) < 0) a.copy(t.get(), u.get());
        a.divide(u.get(), f_previous.get(), t.get());
        a.divide(v.get(), last.f.get(), t.get());
        a.subtract(derivative.get(), v.get(), u.get());
        if (Arithmetic::zero(derivative.get())) return false;
        if (sign(u.get()) != sign(v.get())) {
            a.abs(u.get(), u.get()); a.abs(v.get(), v.get());
            a.add(t.get(), u.get(), v.get());
            a.divide(u.get(), u.get(), t.get());
            a.divide(v.get(), v.get(), t.get());
            a.multiply(t.get(), u.get(), last.x.get());
            a.fma(x.get(), v.get(), previous.get(), t.get());
        } else {
            a.multiply(t.get(), last.x.get(), u.get());
            a.negate(t.get(), t.get());
            a.fma(x.get(), previous.get(), v.get(), t.get());
            a.divide(x.get(), x.get(), derivative.get());
        }
        return true;
    }
};

} // namespace
} // namespace lmmc::numeric

extern "C" lmmc_numeric_root_result_t lmmc_numeric_root_q(
    const lmmc_numeric_root_request_t *request, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    lmmc_numeric_root_result_t result{};
    result.stop = LMMC_NUMERIC_ROOT_EXECUTION_FAILURE;
    estimate estimate;
    try {
        if (!request) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        Arithmetic arithmetic(context, result.status);
        root root(*request, arithmetic, result, estimate);
        root.solve();
    } catch (const Failure &failure) {
        result.code = failure.code;
        result.status |= failure.status;
        result.stop = LMMC_NUMERIC_ROOT_EXECUTION_FAILURE;
    } catch (const std::bad_alloc &) {
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status |= LMMC_DECIMAL_MALLOC_ERROR;
        result.stop = LMMC_NUMERIC_ROOT_EXECUTION_FAILURE;
    } catch (const std::length_error &) {
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        result.stop = LMMC_NUMERIC_ROOT_EXECUTION_FAILURE;
    } catch (...) {
        result.code = LMMC_NUMERIC_INTERNAL_INVARIANT;
        result.stop = LMMC_NUMERIC_ROOT_EXECUTION_FAILURE;
    }
    if (estimate.present) {
        result.root = estimate.x.release();
        result.function_value = estimate.f.release();
        result.absolute_residual = estimate.residual.release();
    }
    return result;
}
