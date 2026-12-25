#include "ode_internal.hpp"

#include <algorithm>
#include <optional>

using namespace lmmc::numeric;
using namespace lmmc::numeric::ode;

struct lmmc_numeric_ode_solution {
    lmmc_decimal_allocator_t allocator;
    Decimal time, local_error_norm;
    Values state;
    struct Frame {
        Decimal time;
        Values state;
        Frame(Arithmetic &a, const D *t, const Values &y) : time(a.make()), state(a, y.size()) {
            a.copy(time.get(), t);
            state.copy(y, a);
        }
    };
    std::vector<Frame, Allocator<Frame>> samples, events;

    lmmc_numeric_ode_solution(Arithmetic &a, const lmmc_numeric_ode_request_t &request)
        : allocator(a.context().allocator), time(a.make()), state(a, request.dimension),
          samples(Allocator<Frame>(allocator)), events(Allocator<Frame>(allocator)) {
        samples.reserve(request.time_count);
        a.copy(time.get(), request.initial_time);
        for (std::size_t i = 0; i < request.dimension; ++i) a.copy(state[i], request.initial_state[i]);
    }
};

namespace {
bool adaptive(lmmc_numeric_ode_method_t method) {
    return method == LMMC_NUMERIC_ODE_CASH_KARP || method == LMMC_NUMERIC_ODE_SDIRK4 ||
        method == LMMC_NUMERIC_ODE_GRK4T;
}
bool implicit(lmmc_numeric_ode_method_t method) { return method >= LMMC_NUMERIC_ODE_IMPLICIT_EULER; }
void invalid(bool condition) { if (condition) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT}; }
void positive(const D *value, Arithmetic &a, bool zero_allowed = false) {
    a.finite(value);
    invalid((lmmc_decimal_sign(value) && !Arithmetic::zero(value)) || (!zero_allowed && Arithmetic::zero(value)));
}
int validate(const lmmc_numeric_ode_request_t *request, Arithmetic &a) {
    invalid(!request);
    const auto &r = *request;
    const auto method = enum_value(r.method);
    invalid(method > LMMC_NUMERIC_ODE_GRK4T ||
        !r.dimension || !r.initial_state || !r.rhs || (r.time_count && !r.times));
    invalid(r.event_direction < -1 || r.event_direction > 1 || (!r.event && (r.event_direction || r.terminal)));
    const auto &o = r.options;
    invalid(!o.maximum_steps || (implicit(r.method) && !o.maximum_newton_iterations));
    const auto extent = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (r.dimension > extent / sizeof(Decimal) || r.time_count > extent / sizeof(lmmc_numeric_ode_solution::Frame) ||
        (implicit(r.method) && r.dimension > extent / sizeof(Decimal) / r.dimension))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    positive(o.initial_step, a);
    positive(o.minimum_step, a, true);
    positive(o.absolute_tolerance, a, true);
    positive(o.relative_tolerance, a, true);
    invalid(adaptive(r.method) && Arithmetic::zero(o.absolute_tolerance) && Arithmetic::zero(o.relative_tolerance));
    if (o.maximum_step) {
        positive(o.maximum_step, a);
        invalid(a.compare(o.minimum_step, o.maximum_step) > 0);
    }
    if (o.safety) {
        positive(o.safety, a);
        auto one = a.make();
        a.integer(one.get(), 1);
        invalid(a.compare(o.safety, one.get()) > 0);
    }
    a.finite(r.initial_time);
    for (std::size_t i = 0; i < r.dimension; ++i) a.finite(r.initial_state[i]);
    int direction = 0;
    auto previous = r.initial_time;
    for (std::size_t i = 0; i < r.time_count; ++i) {
        a.finite(r.times[i]);
        const auto order = a.compare(r.times[i], previous);
        if (order) {
            invalid(direction && direction != order);
            direction = order;
        }
        previous = r.times[i];
    }
    return direction;
}
lmmc_numeric_ode_solution_t *create_solution(Arithmetic &a, const lmmc_numeric_ode_request_t &request) {
    std::uint32_t flags = 0;
    void *memory = lmmc_decimal_buffer_allocate(1, sizeof(lmmc_numeric_ode_solution_t), 0,
        &a.context().allocator, &flags);
    a.check(memory != nullptr, flags);
    try { return new (memory) lmmc_numeric_ode_solution_t(a, request); }
    catch (...) { lmmc_decimal_buffer_free(memory, &a.context().allocator); throw; }
}
void bound_step(D *step, const lmmc_numeric_ode_options_t &options, Arithmetic &a) {
    if (a.compare(step, options.minimum_step) < 0) a.copy(step, options.minimum_step);
    if (options.maximum_step && a.compare(step, options.maximum_step) > 0) a.copy(step, options.maximum_step);
}
// On a signed step h, write the Hermite polynomial as a correction to
// the secant. Only steps with an interior query need endpoint derivatives.
class DenseStep {
    Problem &problem;
    Arithmetic &a;
    const lmmc_numeric_ode_solution_t &start;
    const Values &finish;
    const D *h, *end_time;
    Values delta, left, right, state;
    Decimal one, u, v, term, time;

    void interpolate(const D *s, const D *t = nullptr) {
        a.subtract(v.get(), one.get(), s);
        const bool backward = a.compare(s, v.get()) > 0;
        if (backward && t) {
            // An interior time may be closer than one working ulp of s to the end.
            problem.aligned(end_time, t).subtract(v.get(), end_time, t);
            a.divide(v.get(), v.get(), h);
        }
        const auto &base = backward ? finish : start.state;
        for (std::size_t i = 0; i < state.size(); ++i) {
            if (left.size()) {
                a.multiply(term.get(), left[i], v.get());
                a.fma(term.get(), right[i], s, term.get());
                if (backward) a.negate(term.get(), term.get());
                a.fma(term.get(), term.get(), backward ? s : v.get(), delta[i]);
            } else a.copy(term.get(), delta[i]);
            if (backward) a.negate(term.get(), term.get());
            problem.update(state[i], base[i], term.get(), backward ? v.get() : s);
        }
    }

public:
    DenseStep(Problem &p, const Stepper &stepper, const lmmc_numeric_ode_solution_t &from,
              const D *step, const D *end, const Values &next)
        : problem(p), a(p.arithmetic), start(from), finish(next), h(step), end_time(end), delta(a, next.size()),
          left(a, p.request.method == LMMC_NUMERIC_ODE_EULER ||
              p.request.method == LMMC_NUMERIC_ODE_IMPLICIT_EULER ? 0 : next.size()),
          right(a, left.size()), state(a, next.size()), one(a.make()), u(a.make()),
          v(a.make()), term(a.make()), time(a.make()) {
        a.integer(one.get(), 1);
        const auto *slope = stepper.initial_rhs();
        if (left.size()) {
            if (!slope) {
                p.rhs(from.time.get(), from.state, left);
                slope = &left;
            }
            p.rhs(end, next, right);
        }
        for (std::size_t i = 0; i < next.size(); ++i) {
            a.subtract(delta[i], next[i], from.state[i]);
            if (left.size()) {
                a.multiply(left[i], (*slope)[i], h);
                a.subtract(left[i], left[i], delta[i]);
                a.multiply(right[i], right[i], h);
                a.subtract(right[i], delta[i], right[i]);
            }
        }
    }

    const Values &at(const D *t) {
        problem.aligned(t, start.time.get()).subtract(u.get(), t, start.time.get());
        a.divide(u.get(), u.get(), h);
        interpolate(u.get(), t);
        return state;
    }

    const Values &point(const D *s) {
        if (Arithmetic::zero(s)) {
            a.copy(time.get(), start.time.get());
            return start.state;
        }
        if (a.compare(s, one.get()) == 0) {
            a.copy(time.get(), end_time);
            return finish;
        }
        problem.aligned(start.time.get(), h, s).fma(time.get(), h, s, start.time.get());
        interpolate(s);
        return state;
    }

    void evaluate(const D *s, Values &value) {
        const auto &y = point(s);
        problem.event(time.get(), y, value);
    }

    bool record(lmmc_numeric_ode_solution_t &solution, const D *s) {
        const auto &y = point(s);
        if (!solution.events.empty() && !a.compare(solution.events.back().time.get(), time.get())) return false;
        solution.events.emplace_back(a, time.get(), y);
        ++problem.result.events;
        return problem.request.terminal;
    }

    bool crossing(lmmc_numeric_ode_solution_t &solution, const D *x, const D *before,
                  const D *y, const D *after) {
        const int direction = problem.request.event_direction;
        if (direction && direction != a.compare(after, before)) return false;
        // Alternate secants with bisection in normalized step coordinates.
        auto lo = a.make(), hi = a.make(), fl = a.make(), fh = a.make(), width = a.make();
        Values value(a, 1);
        auto half = a.make();
        a.text(half.get(), "0.5");
        a.copy(lo.get(), x);
        a.copy(hi.get(), y);
        a.copy(fl.get(), before);
        a.copy(fh.get(), after);
        bool bisect = false;
        for (;;) {
            a.subtract(width.get(), hi.get(), lo.get());
            if (!bisect) {
                a.subtract(term.get(), fl.get(), fh.get());
                a.divide(term.get(), fl.get(), term.get());
                a.fma(u.get(), term.get(), width.get(), lo.get());
            }
            if (bisect || a.compare(u.get(), lo.get()) <= 0 || a.compare(u.get(), hi.get()) >= 0)
                a.fma(u.get(), half.get(), width.get(), lo.get());
            evaluate(u.get(), value);
            if (Arithmetic::zero(value[0]) || a.compare(u.get(), lo.get()) <= 0 ||
                a.compare(u.get(), hi.get()) >= 0) break;
            a.add(term.get(), one.get(), width.get());
            if (a.compare(term.get(), one.get()) == 0) break;
            const bool lower = lmmc_decimal_sign(value[0]) == lmmc_decimal_sign(fl.get());
            a.copy(lower ? lo.get() : hi.get(), u.get());
            a.copy(lower ? fl.get() : fh.get(), value[0]);
            bisect = !bisect;
        }
        return record(solution, u.get());
    }

    // Three same-sign samples. A quadratic vertex can reveal a pair of
    // crossings even when both lie between adjacent probes.
    bool extremum(lmmc_numeric_ode_solution_t &solution, const D *x, const D *fx,
                  const D *m, const D *fm, const D *y, const D *fy, int sign) {
        auto left_drop = a.make(), right_drop = a.make(), curvature = a.make();
        a.subtract(left_drop.get(), fx, fm);
        a.subtract(right_drop.get(), fy, fm);
        a.add(curvature.get(), left_drop.get(), right_drop.get());
        if (Arithmetic::zero(curvature.get()) || lmmc_decimal_sign(curvature.get()) != (sign < 0))
            return false;
        auto half = a.make(), trial = a.make(), width = a.make();
        a.text(half.get(), "0.5");
        a.subtract(term.get(), left_drop.get(), right_drop.get());
        a.divide(term.get(), term.get(), curvature.get());
        a.subtract(width.get(), y, m);
        a.multiply(width.get(), width.get(), half.get());
        a.fma(trial.get(), width.get(), term.get(), m);
        if (a.compare(trial.get(), x) <= 0 || a.compare(trial.get(), y) >= 0) return false;

        auto lo = a.make(), mid = a.make(), hi = a.make(), best = a.make();
        auto fl = a.make(), fh = a.make();
        a.copy(lo.get(), x);
        a.copy(mid.get(), m);
        a.copy(hi.get(), y);
        a.copy(fl.get(), fx);
        a.copy(fh.get(), fy);
        a.copy(best.get(), fm);
        Values value(a, 1);
        for (;;) {
            const int side = a.compare(trial.get(), mid.get());
            if (side) {
                evaluate(trial.get(), value);
                if (Arithmetic::zero(value[0]))
                    return !problem.request.event_direction && record(solution, trial.get());
                if (lmmc_decimal_sign(value[0]) != (sign < 0))
                    return crossing(solution, x, fx, trial.get(), value[0]) ||
                           crossing(solution, trial.get(), value[0], y, fy);
                if (sign * a.compare(value[0], best.get()) < 0) {
                    a.copy(side < 0 ? hi.get() : lo.get(), mid.get());
                    a.copy(side < 0 ? fh.get() : fl.get(), best.get());
                    a.copy(mid.get(), trial.get());
                    a.copy(best.get(), value[0]);
                } else {
                    a.copy(side < 0 ? lo.get() : hi.get(), trial.get());
                    a.copy(side < 0 ? fl.get() : fh.get(), value[0]);
                }
            }
            const int left_order = sign * a.compare(fl.get(), best.get());
            const int right_order = sign * a.compare(fh.get(), best.get());
            if (left_order < 0 || right_order < 0 || (!left_order && !right_order)) return false;
            // Bisect the longer side of the minimum bracket. Never accept
            // a merely small positive minimum at ordinary solver tolerance.
            a.subtract(left_drop.get(), mid.get(), lo.get());
            a.subtract(right_drop.get(), hi.get(), mid.get());
            const bool left_side = a.compare(left_drop.get(), right_drop.get()) > 0;
            auto *span = left_side ? left_drop.get() : right_drop.get();
            a.add(term.get(), one.get(), span);
            if (!a.compare(term.get(), one.get())) break;
            if (left_side) a.negate(span, span);
            a.fma(trial.get(), half.get(), span, mid.get());
            if (!a.compare(trial.get(), mid.get()) || a.compare(trial.get(), lo.get()) <= 0 ||
                a.compare(trial.get(), hi.get()) >= 0) break;
        }
        // At working resolution a double zero can fall between representable
        // coordinates. Its residual must fit within the local variation,
        // independent of the units or overall magnitude of the event.
        if (problem.request.event_direction) return false;
        const auto *outer = sign * a.compare(fl.get(), fh.get()) > 0 ? fl.get() : fh.get();
        a.subtract(term.get(), outer, best.get());
        return sign * a.compare(term.get(), best.get()) >= 0 && record(solution, mid.get());
    }

    bool scan(lmmc_numeric_ode_solution_t &solution, Values &previous, int &incoming) {
        const auto &request = problem.request;
        auto x = a.make(), m = a.make(), y = a.make();
        a.integer(m.get(), 0);
        Values older(a, 1), current(a, 1);
        const auto sign = [](const D *v) {
            return Arithmetic::zero(v) ? 0 : lmmc_decimal_sign(v) ? -1 : 1;
        };
        int first = 0, middle = sign(previous[0]);
        constexpr int intervals = 16;
        for (int i = 1; i <= intervals; ++i) {
            a.rational(y.get(), i, intervals);
            if (a.compare(y.get(), m.get()) <= 0) continue;
            evaluate(y.get(), current);
            const int last = sign(current[0]);
            if (!middle) {
                // A directed zero at a shared boundary needs the sign on
                // the next accepted step. At the initial time use departure.
                if (request.event_direction && last == request.event_direction &&
                    (incoming == -last || (!problem.result.accepted_steps && Arithmetic::zero(m.get()))) &&
                    record(solution, m.get())) return true;
            } else if (!last) {
                const bool final = i == intervals && !a.compare(end_time, request.times[request.time_count - 1]);
                if ((!request.event_direction || (final && request.event_direction == -middle)) &&
                    record(solution, y.get())) return true;
            } else if (middle != last) {
                if (crossing(solution, m.get(), previous[0], y.get(), current[0])) return true;
            } else if (first == middle) {
                const int before = middle * a.compare(older[0], previous[0]);
                const int after = middle * a.compare(current[0], previous[0]);
                // Break ties toward the later probe. Include one-sided
                // minima near either end of the accepted step.
                if (((before >= 0 && after > 0) || (i == 2 && before < 0 && after > 0) ||
                     (i == intervals && before > 0 && after <= 0)) &&
                    extremum(solution, x.get(), older[0], m.get(), previous[0], y.get(), current[0], middle))
                    return true;
            }
            incoming = middle;
            first = middle;
            middle = last;
            x.swap(m);
            m.swap(y);
            older.swap(previous);
            previous.swap(current);
        }
        return false;
    }
};

void integrate(Problem &problem, lmmc_numeric_ode_solution_t &solution, int direction) {
    auto &a = problem.arithmetic;
    const auto &request = problem.request;
    auto &result = problem.result;
    while (result.samples < request.time_count && a.compare(request.times[result.samples], solution.time.get()) == 0) {
        a.execution.step();
        solution.samples.emplace_back(a, solution.time.get(), solution.state);
        ++result.samples;
    }
    Values previous(a, request.event ? 1 : 0);
    int incoming = 0;
    if (request.event) {
        problem.event(solution.time.get(), solution.state, previous);
        if (!request.event_direction && Arithmetic::zero(previous[0])) {
            solution.events.emplace_back(a, solution.time.get(), solution.state);
            ++result.events;
            if (request.terminal) {
                result.stop = LMMC_NUMERIC_ODE_EVENT;
                return;
            }
        }
    }
    if (!direction) return;
    const bool controlled = adaptive(request.method);
    auto stepper = implicit(request.method) ? implicit_stepper(problem) : explicit_stepper(problem);
    Values next(a, request.dimension), error(a, controlled ? request.dimension : 0);
    auto magnitude = a.make(), step = a.make(), end = a.make(), remainder = a.make();
    auto absolute_step = a.make(), following = a.make();
    a.copy(magnitude.get(), request.options.initial_step);
    bound_step(magnitude.get(), request.options, a);
    std::array<Decimal, 5> control;
    if (controlled) {
        solution.local_error_norm = a.make();
        for (auto &value : control) value = a.make();
        a.text(control[1].get(), "0.2");
        a.integer(control[2].get(), 5);
        a.text(control[3].get(), request.method == LMMC_NUMERIC_ODE_CASH_KARP ? "-0.2" : "-0.25");
        if (request.options.safety) a.copy(control[4].get(), request.options.safety);
        else a.text(control[4].get(), "0.9");
    }
    auto one = a.make();
    a.integer(one.get(), 1);
    std::size_t attempts = 0;
    while (result.samples < request.time_count) {
        const auto *target = request.times[request.dense_output ? request.time_count - 1 : result.samples];
        while (a.compare(solution.time.get(), target) != 0) {
            a.execution.step();
            if (attempts >= request.options.maximum_steps) throw Stopped{LMMC_NUMERIC_ODE_STEP_LIMIT};
            problem.aligned(target, solution.time.get()).subtract(remainder.get(), target, solution.time.get());
            a.abs(absolute_step.get(), remainder.get());
            if (Arithmetic::zero(absolute_step.get())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            if (a.compare(magnitude.get(), absolute_step.get()) >= 0) {
                a.copy(step.get(), remainder.get());
                a.copy(end.get(), target);
            } else {
                if (direction < 0) a.negate(step.get(), magnitude.get());
                else a.copy(step.get(), magnitude.get());
                problem.aligned(solution.time.get(), step.get()).add(end.get(), solution.time.get(), step.get());
            }
            if (direction * a.compare(end.get(), solution.time.get()) <= 0)
                throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            a.abs(absolute_step.get(), step.get());
            ++attempts;
            result.local_error_norm = nullptr;
            const auto stage = stepper->advance(solution.time.get(), solution.state,
                step.get(), end.get(), next, error);
            const bool converged = stage == LMMC_NUMERIC_ODE_COMPLETE;
            bool norm_finite = false;
            bool accepted = converged;
            if (controlled && converged) {
                auto *norm = solution.local_error_norm.get();
                norm_finite = problem.norm(norm, error, solution.state, next);
                if (norm_finite) result.local_error_norm = norm;
                accepted = norm_finite && a.compare(norm, one.get()) <= 0;
            }
            if (accepted) {
                for (std::size_t i = 0; i < next.size(); ++i) a.finite(next[i]);
                std::optional<DenseStep> dense;
                auto segment = [&]() -> DenseStep & {
                    if (!dense) dense.emplace(problem, *stepper, solution, step.get(), end.get(), next);
                    return *dense;
                };
                const bool terminal = request.event && segment().scan(solution, previous, incoming);
                if (terminal && !a.compare(solution.events.back().time.get(), solution.time.get())) {
                    result.stop = LMMC_NUMERIC_ODE_EVENT;
                    return;
                }
                const auto *limit = terminal ? solution.events.back().time.get() : end.get();
                while (result.samples < request.time_count) {
                    const auto *t = request.times[result.samples];
                    const int order = direction * a.compare(t, limit);
                    if (order > 0) break;
                    a.execution.step();
                    const auto &values = order ? segment().at(t) : terminal ? solution.events.back().state : next;
                    solution.samples.emplace_back(a, t, values);
                    ++result.samples;
                }
                if (terminal) {
                    solution.state.copy(solution.events.back().state, a);
                    a.copy(solution.time.get(), limit);
                    ++result.accepted_steps;
                    result.stop = LMMC_NUMERIC_ODE_EVENT;
                    return;
                }
                solution.state.swap(next);
                solution.time.swap(end);
                ++result.accepted_steps;
                if (result.samples == request.time_count) return;
            } else {
                ++result.rejected_steps;
                if (!controlled) throw Stopped{stage};
            }
            if (!controlled) continue;
            auto *factor = control[0].get();
            if (!converged) a.text(factor, "0.5");
            else if (!norm_finite) a.copy(factor, control[1].get());
            else if (Arithmetic::zero(result.local_error_norm)) a.copy(factor, control[2].get());
            else {
                a.power(factor, result.local_error_norm, control[3].get());
                a.multiply(factor, factor, control[4].get());
                if (a.compare(factor, control[1].get()) < 0) a.copy(factor, control[1].get());
                if (a.compare(factor, control[2].get()) > 0) a.copy(factor, control[2].get());
            }
            a.multiply(following.get(), absolute_step.get(), factor);
            bound_step(following.get(), request.options, a);
            if (!accepted && a.compare(following.get(), absolute_step.get()) >= 0) {
                if (a.compare(absolute_step.get(), request.options.minimum_step) <= 0)
                    throw Stopped{converged ? LMMC_NUMERIC_ODE_STEP_SIZE_LIMIT : stage};
                a.text(factor, "0.5");
                a.multiply(following.get(), absolute_step.get(), factor);
                bound_step(following.get(), request.options, a);
                if (a.compare(following.get(), absolute_step.get()) >= 0)
                    throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            }
            if (Arithmetic::zero(following.get())) throw Stopped{LMMC_NUMERIC_ODE_ROUNDOFF_LIMIT};
            magnitude.swap(following);
        }
    }
}
}

extern "C" {
lmmc_numeric_ode_result_t lmmc_numeric_ode_solve_q(
    const lmmc_numeric_ode_request_t *request, const lmmc_numeric_context_t *context) {
    lmmc_numeric_ode_result_t result{};
    try {
        Arithmetic arithmetic(context, result.status);
        const int direction = validate(request, arithmetic);
        result.solution = create_solution(arithmetic, *request);
        result.dimension = request->dimension;
        Problem problem(*request, context, result);
        integrate(problem, *result.solution, direction);
    } catch (const Stopped &stopped) {
        result.code = LMMC_NUMERIC_NONCONVERGENCE;
        result.stop = stopped.reason;
    } catch (const Failure &failure) {
        result.code = failure.code;
        result.status |= failure.status;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (const std::bad_alloc &) {
        result.code = LMMC_NUMERIC_ALLOCATION_FAILURE;
        result.status |= LMMC_DECIMAL_MALLOC_ERROR;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (const std::length_error &) {
        result.code = LMMC_NUMERIC_RESOURCE_LIMIT;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    } catch (...) {
        result.code = LMMC_NUMERIC_INTERNAL_INVARIANT;
        result.stop = LMMC_NUMERIC_ODE_EXECUTION_FAILURE;
    }
    return result;
}
void lmmc_numeric_ode_solution_delete(lmmc_numeric_ode_solution_t *solution) {
    if (!solution) return;
    const auto allocator = solution->allocator;
    solution->~lmmc_numeric_ode_solution();
    lmmc_decimal_buffer_free(solution, &allocator);
}
const D *lmmc_numeric_ode_sample_time(const lmmc_numeric_ode_solution_t *solution, std::size_t sample) {
    return solution && sample < solution->samples.size() ? solution->samples[sample].time.get() : nullptr;
}
const D *lmmc_numeric_ode_sample_value(const lmmc_numeric_ode_solution_t *solution, std::size_t sample,
                                     std::size_t component) {
    return solution && sample < solution->samples.size() && component < solution->state.size() ?
        solution->samples[sample].state[component] : nullptr;
}
const D *lmmc_numeric_ode_event_time(const lmmc_numeric_ode_solution_t *solution, std::size_t event) {
    return solution && event < solution->events.size() ? solution->events[event].time.get() : nullptr;
}
const D *lmmc_numeric_ode_event_value(const lmmc_numeric_ode_solution_t *solution, std::size_t event,
                                     std::size_t component) {
    return solution && event < solution->events.size() && component < solution->state.size() ?
        solution->events[event].state[component] : nullptr;
}
const D *lmmc_numeric_ode_last_time(const lmmc_numeric_ode_solution_t *solution) {
    return solution ? solution->time.get() : nullptr;
}
const D *lmmc_numeric_ode_last_value(const lmmc_numeric_ode_solution_t *solution, std::size_t component) {
    return solution && component < solution->state.size() ? solution->state[component] : nullptr;
}
}
