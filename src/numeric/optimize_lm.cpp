#include "optimize_internal.hpp"
#include "svd_internal.hpp"

#include <algorithm>
#include <cstdio>

namespace lmmc::numeric::optimize {
namespace {

// Keep the callbacks, iterates and reported diagnostics at caller precision.
// Rotations and differences of reductions need guard digits before rounding.
lmmc_numeric_context_t model_context(const Problem &p) {
    auto work = p.a.context();
    std::int64_t guard = 12;
    for (auto k = std::max(p.result.residual_count, p.size()); k; k /= 10) ++guard;
    if (work.decimal.precision > LMMC_DECIMAL_MAX_PRECISION - guard)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    work.decimal.precision += guard;
    p.a.execution.digits(static_cast<std::size_t>(work.decimal.precision));
    work.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    work.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    work.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    work.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    return work;
}

struct Model {
    Problem &p;
    Arithmetic &a;
    const std::size_t m, n;
    Values jacobian, gradient, scale, scaled_gradient, direction;
    Values qr, rhs, triangular, row, transformed, scratch;
    std::vector<std::size_t, Allocator<std::size_t>> free;
    ThinSVD svd;
    Decimal cutoff, rank_tolerance, half;

    Model(Problem &problem, Arithmetic &work)
        : p(problem), a(work), m(p.result.residual_count), n(p.size()),
          jacobian(a, m * n), gradient(a, n), scale(a, n), scaled_gradient(a, n), direction(a, n),
          qr(a), rhs(a, m), triangular(a), row(a, n), transformed(a, std::min(m, n)), scratch(a, 9),
          free(Allocator<std::size_t>(a.context().allocator)), cutoff(a.make()),
          rank_tolerance(a.make()), half(a.make()) {
        free.reserve(n);
        for (std::size_t j = 0; j < n; ++j) a.integer(scale[j], 0);
        char text[48];
        std::snprintf(text, sizeof(text), "1e-%lld", static_cast<long long>(p.a.context().decimal.precision / 2));
        a.text(cutoff.get(), text);
        // A difference quotient loses roughly half the significant digits.
        // Keep analytic columns in scaled QR down to their own precision.
        if (p.request.jacobian) {
            std::snprintf(text, sizeof(text), "1e-%lld",
                static_cast<long long>(p.a.context().decimal.precision - 1));
            a.text(rank_tolerance.get(), text);
        } else a.copy(rank_tolerance.get(), cutoff.get());
        a.unsigned_integer(scratch[0], std::max(m, n));
        a.multiply(rank_tolerance.get(), rank_tolerance.get(), scratch[0]);
        a.text(half.get(), "0.5");
    }

    void norm(D *out, const Values &v) {
        scaled_norm(a, out, v, 0, v.size(), 1, scratch[6], scratch[7], scratch[8]);
    }

    void linearize(const Values &x, const Values &r) {
        p.jacobian(x, r, jacobian);
        free.clear();
        for (std::size_t j = 0; j < n; ++j) {
            a.integer(gradient[j], 0);
            for (std::size_t i = 0; i < m; ++i)
                a.fma(gradient[j], jacobian[i * n + j], r[i], gradient[j]);
            const auto lower = p.request.lower_bounds, upper = p.request.upper_bounds;
            const bool active = (lower && !a.compare(x[j], lower[j]) && !lmmc_decimal_sign(gradient[j])) ||
                                (upper && !a.compare(x[j], upper[j]) && lmmc_decimal_sign(gradient[j]));
            scaled_norm(a, scratch[0], jacobian, j, m, n, scratch[6], scratch[7], scratch[8]);
            if (active || Arithmetic::zero(scratch[0])) {
                a.integer(gradient[j], 0);
                a.integer(scaled_gradient[j], 0);
                continue;
            }
            if (a.compare(scratch[0], scale[j]) > 0) a.copy(scale[j], scratch[0]);
            a.divide(scaled_gradient[j], gradient[j], scale[j]);
            free.push_back(j);
        }
    }

    // Eliminate y by rotating the rows of [J | -r] or [R | Q^T(-r)].
    void rotation(D *x, const D *y) {
        auto c = scratch[0], s = scratch[1], h = scratch[2];
        a.multiply(h, x, x);
        a.fma(h, y, y, h);
        a.sqrt(h, h);
        a.divide(c, x, h);
        a.divide(s, y, h);
        a.copy(x, h);
    }

    void rotate(D *x, D *y) {
        auto c = scratch[0], s = scratch[1], t = scratch[2];
        a.multiply(t, c, x);
        a.fma(t, s, y, t);
        a.multiply(x, s, x);
        a.negate(x, x);
        a.fma(y, c, y, x);
        a.copy(x, t);
    }

    void grow(Values &v, std::size_t count) {
        v.reserve(count);
        while (v.size() < count) v.append(a.make());
    }

    bool factor_qr(const Values &r) {
        const auto k = free.size();
        if (m < k) return false;
        grow(qr, m * k);
        for (std::size_t i = 0; i < m; ++i) {
            a.negate(rhs[i], r[i]);
            for (std::size_t j = 0; j < k; ++j)
                a.divide(qr[i * k + j], jacobian[i * n + free[j]], scale[free[j]]);
        }
        for (std::size_t j = 0; j < k; ++j) {
            auto pivot = j;
            for (std::size_t col = j; col < k; ++col) {
                scaled_norm(a, scratch[3], qr, j * k + col, m - j, k, scratch[6], scratch[7], scratch[8]);
                if (col == j || a.compare(scratch[3], scratch[4]) > 0) {
                    pivot = col;
                    a.copy(scratch[4], scratch[3]);
                }
            }
            if (Arithmetic::zero(scratch[4]) ||
                (j && a.compare(scratch[4], rank_tolerance.get()) <= 0)) return false;
            if (pivot != j) {
                for (std::size_t i = 0; i < m; ++i) qr.swap_elements(i * k + j, i * k + pivot);
                std::swap(free[j], free[pivot]);
            }
            for (std::size_t i = j + 1; i < m; ++i) {
                if (Arithmetic::zero(qr[i * k + j])) continue;
                rotation(qr[j * k + j], qr[i * k + j]);
                for (std::size_t col = j + 1; col < k; ++col)
                    rotate(qr[j * k + col], qr[i * k + col]);
                rotate(rhs[j], rhs[i]);
            }
        }
        return true;
    }

    void factor(const Values &r) {
        svd = {};
        const auto k = free.size();
        if (factor_qr(r)) {
            p.result.step_rank = k;
            return;
        }
        // A common scale preserves the Euclidean minimum-norm correction
        // when the model has a null space. Never form the normal equations.
        std::vector<lmmc_numeric_real_view_t, Allocator<lmmc_numeric_real_view_t>> entries(
            Allocator<lmmc_numeric_real_view_t>(a.context().allocator));
        entries.reserve(m * k);
        for (std::size_t i = 0; i < m; ++i)
            for (const auto j : free) entries.push_back({jacobian[i * n + j], nullptr});
        const auto width = std::min(m, k);
        try {
            svd = thin_svd(entries.data(), m, k, std::max<std::size_t>(30, 6 * width), p.a.context());
        } catch (const Failure &failure) {
            if (failure.code == LMMC_NUMERIC_NONCONVERGENCE)
                throw Stopped{LMMC_NUMERIC_OPTIMIZE_NUMERICAL_FAILURE};
            throw;
        }
        if (!p.request.jacobian && svd.rank > 1) {
            a.multiply(scratch[0], rank_tolerance.get(), svd.sigma->values[0]);
            while (svd.rank > 1 && a.compare(svd.sigma->values[svd.rank - 1], scratch[0]) <= 0)
                --svd.rank;
        }
        p.result.step_rank = svd.rank;
        if (!svd.rank) throw Stopped{LMMC_NUMERIC_OPTIMIZE_STAGNATION};
        const auto largest = svd.sigma->values[0];
        for (const auto j : free) {
            a.copy(scale[j], largest);
            a.divide(scaled_gradient[j], gradient[j], largest);
        }
        for (std::size_t j = 0; j < svd.rank; ++j) {
            a.integer(rhs[j], 0);
            for (std::size_t i = 0; i < m; ++i)
                a.fma(rhs[j], svd.u->values[i * width + j], r[i], rhs[j]);
            a.negate(rhs[j], rhs[j]);
        }
        for (std::size_t j = svd.rank; j-- > 0;)
            a.divide(svd.sigma->values[j], svd.sigma->values[j], largest);
    }

    void solve(const D *damping) {
        const auto k = free.size();
        for (std::size_t j = 0; j < n; ++j) a.integer(direction[j], 0);
        if (svd.rank) {
            const auto width = std::min(m, k);
            for (std::size_t i = 0; i < svd.rank; ++i) {
                const auto s = svd.sigma->values[i];
                a.fma(scratch[0], s, s, damping);
                a.multiply(scratch[1], s, rhs[i]);
                a.divide(scratch[1], scratch[1], scratch[0]);
                for (std::size_t j = 0; j < k; ++j)
                    a.fma(direction[free[j]], scratch[1], svd.v->values[j * width + i], direction[free[j]]);
            }
            return;
        }
        // Insert sqrt(lambda) I below R one row at a time. Rejected steps
        // reuse the pivoted QR and transformed right-hand side.
        const bool damped = !Arithmetic::zero(damping);
        if (damped) {
            grow(triangular, k * k);
            a.sqrt(scratch[3], damping);
            for (std::size_t i = 0; i < k; ++i) {
                a.copy(transformed[i], rhs[i]);
                for (std::size_t j = i; j < k; ++j) a.copy(triangular[i * k + j], qr[i * k + j]);
            }
            for (std::size_t i = 0; i < k; ++i) {
                a.copy(row[i], scratch[3]);
                for (std::size_t j = i + 1; j < k; ++j) a.integer(row[j], 0);
                a.integer(scratch[4], 0);
                for (std::size_t j = i; j < k; ++j) {
                    if (Arithmetic::zero(row[j])) continue;
                    rotation(triangular[j * k + j], row[j]);
                    for (std::size_t col = j + 1; col < k; ++col)
                        rotate(triangular[j * k + col], row[col]);
                    rotate(transformed[j], scratch[4]);
                }
            }
        }
        const auto &upper = damped ? triangular : qr;
        for (std::size_t i = k; i-- > 0;) {
            a.negate(scratch[0], damped ? transformed[i] : rhs[i]);
            for (std::size_t j = i + 1; j < k; ++j)
                a.fma(scratch[0], upper[i * k + j], direction[free[j]], scratch[0]);
            a.negate(scratch[0], scratch[0]);
            a.divide(direction[free[i]], scratch[0], upper[i * k + i]);
        }
    }

    void square_product(D *out, const Values &d) {
        a.integer(out, 0);
        for (std::size_t i = 0; i < m; ++i) {
            a.integer(scratch[5], 0);
            for (const auto j : free) a.fma(scratch[5], jacobian[i * n + j], d[j], scratch[5]);
            a.fma(out, scratch[5], scratch[5], out);
        }
    }
};

struct Trial {
    Model &model;
    Arithmetic &a;
    const Values &x;
    Values state, candidate, delta, scaled;
    Decimal prediction, length, reduction, term;
    bool changed = false;

    Trial(Model &model, const Values &x)
        : model(model), a(model.a), x(x), state(a, model.n), candidate(a, model.n),
          delta(a, model.n), scaled(a, model.n), prediction(a.make()), length(a.make()),
          reduction(a.make()), term(a.make()) {}

    bool consider(bool reflect) {
        auto &output = model.p.a;
        const auto &request = model.p.request;
        bool hit = false;
        a.integer(reduction.get(), 0);
        for (std::size_t j = 0; j < model.n; ++j) {
            if (Arithmetic::zero(model.direction[j])) {
                a.copy(candidate[j], x[j]);
                a.integer(delta[j], 0);
                a.integer(scaled[j], 0);
                continue;
            }
            a.divide(term.get(), model.direction[j], model.scale[j]);
            output.round(term.get(), term.get());
            output.add(candidate[j], x[j], term.get());
            const auto lower = request.lower_bounds ? request.lower_bounds[j] : nullptr;
            const auto upper = request.upper_bounds ? request.upper_bounds[j] : nullptr;
            const auto bound = lower && a.compare(candidate[j], lower) < 0 ? lower :
                               upper && a.compare(candidate[j], upper) > 0 ? upper : nullptr;
            if (bound) {
                hit = true;
                if (reflect) {
                    a.subtract(term.get(), bound, candidate[j]);
                    output.add(candidate[j], bound, term.get());
                    if (lower && a.compare(candidate[j], lower) < 0) a.copy(candidate[j], lower);
                    if (upper && a.compare(candidate[j], upper) > 0) a.copy(candidate[j], upper);
                } else a.copy(candidate[j], bound);
            }
            a.subtract(delta[j], candidate[j], x[j]);
            if (!Arithmetic::zero(delta[j])) changed = true;
            a.multiply(scaled[j], delta[j], model.scale[j]);
            a.fma(reduction.get(), model.gradient[j], delta[j], reduction.get());
        }
        model.square_product(term.get(), delta);
        a.fma(reduction.get(), model.half.get(), term.get(), reduction.get());
        a.negate(reduction.get(), reduction.get());
        if (a.compare(reduction.get(), prediction.get()) > 0) {
            state.swap(candidate);
            prediction.swap(reduction);
            model.norm(length.get(), scaled);
        }
        return hit;
    }

    void choose(const D *radius, const D *gradient_norm) {
        a.integer(prediction.get(), 0);
        changed = false;
        model.norm(term.get(), model.direction);
        const bool truncated = a.compare(term.get(), radius) > 0;
        if (truncated) {
            a.divide(term.get(), radius, term.get());
            for (const auto j : model.free) a.multiply(model.direction[j], model.direction[j], term.get());
        }
        const bool hit = consider(false);
        if (hit) consider(true);
        if (truncated || hit || Arithmetic::zero(prediction.get())) {
            // Safeguard the truncated and reflected steps by the projected
            // Cauchy decrease in the same scaled trust region.
            for (const auto j : model.free) a.divide(delta[j], model.scaled_gradient[j], model.scale[j]);
            model.square_product(term.get(), delta);
            a.divide(reduction.get(), radius, gradient_norm);
            if (!Arithmetic::zero(term.get())) {
                a.multiply(model.scratch[0], gradient_norm, gradient_norm);
                a.divide(term.get(), model.scratch[0], term.get());
                if (a.compare(term.get(), reduction.get()) < 0) term.swap(reduction);
            }
            a.negate(reduction.get(), reduction.get());
            for (const auto j : model.free)
                a.multiply(model.direction[j], model.scaled_gradient[j], reduction.get());
            consider(false);
        }
        if (Arithmetic::zero(prediction.get()))
            throw Stopped{changed ? LMMC_NUMERIC_OPTIMIZE_STAGNATION : LMMC_NUMERIC_OPTIMIZE_ROUNDOFF_LIMIT};
    }
};

} // namespace

void least_squares(Problem &p, lmmc_numeric_optimize_solution_t &solution) {
    auto work = model_context(p);
    Arithmetic a(&work, p.result.status);
    Model model(p, a);
    Trial trial(model, solution.state);
    Values value(a, model.m), next(a, model.m);
    auto initial = a.make(), initial_gradient = a.make(), initial_scaled = a.make(),
        scaled_gradient = a.make(), gradient = a.make(), norm = a.make(), objective = a.make(),
        radius = a.make(), damping = a.make(), ratio = a.make(), actual = a.make(),
        difference = a.make(), sum = a.make(), quarter = a.make(), good = a.make(),
        accept = a.make(), one = a.make();
    a.integer(one.get(), 1);
    a.text(quarter.get(), "0.25");
    a.text(good.get(), "0.75");
    a.text(accept.get(), "0.0001");
    a.copy(damping.get(), p.request.options.initial_damping);
    const auto cost = [&](D *out, const Values &r) {
        a.integer(out, 0);
        for (std::size_t i = 0; i < model.m; ++i) a.fma(out, r[i], r[i], out);
        p.a.multiply(out, out, model.half.get());
    };
    p.function(solution.state, value);
    p.norm(solution.residual.get(), value);
    solution.has_residual = true;
    cost(solution.objective.get(), value);
    solution.has_objective = true;
    a.copy(initial.get(), solution.residual.get());
    a.copy(radius.get(), a.compare(initial.get(), one.get()) > 0 ? initial.get() : one.get());
    for (;;) {
        model.linearize(solution.state, value);
        model.norm(gradient.get(), model.gradient);
        p.a.round(gradient.get(), gradient.get());
        solution.gradient_norm.swap(gradient);
        solution.has_gradient = true;
        model.norm(scaled_gradient.get(), model.scaled_gradient);
        if (!p.result.iterations) {
            a.copy(initial_gradient.get(), solution.gradient_norm.get());
            a.copy(initial_scaled.get(), scaled_gradient.get());
        }
        if (p.converged(solution.residual.get(), initial.get()) ||
            (p.converged(solution.gradient_norm.get(), initial_gradient.get()) &&
             p.converged(scaled_gradient.get(), initial_scaled.get()))) return;
        p.limit();
        model.factor(value);
        if (model.svd.rank) model.norm(scaled_gradient.get(), model.scaled_gradient);
        bool accepted = false;
        for (std::size_t attempt = 0; attempt < p.request.options.maximum_trials; ++attempt) {
            model.solve(damping.get());
            trial.choose(radius.get(), scaled_gradient.get());
            p.function(trial.state, next);
            // Difference of squares avoids subtracting two rounded costs
            // when a nonzero residual is almost stationary.
            a.integer(actual.get(), 0);
            for (std::size_t i = 0; i < model.m; ++i) {
                a.subtract(difference.get(), value[i], next[i]);
                a.add(sum.get(), value[i], next[i]);
                a.fma(actual.get(), difference.get(), sum.get(), actual.get());
            }
            a.multiply(actual.get(), actual.get(), model.half.get());
            a.divide(ratio.get(), actual.get(), trial.prediction.get());
            if (a.compare(ratio.get(), quarter.get()) < 0) {
                a.multiply(radius.get(), trial.length.get(), quarter.get());
                a.divide(damping.get(), scaled_gradient.get(), radius.get());
            } else if (a.compare(ratio.get(), good.get()) >= 0) {
                a.add(sum.get(), trial.length.get(), trial.length.get());
                if (a.compare(sum.get(), radius.get()) > 0) radius.swap(sum);
                a.integer(damping.get(), 0);
            } else a.multiply(damping.get(), damping.get(), model.half.get());
            if (a.compare(ratio.get(), accept.get()) > 0) {
                p.norm(norm.get(), next);
                cost(objective.get(), next);
                accepted = true;
                break;
            }
            if (p.result.rejected_trials == std::numeric_limits<std::size_t>::max())
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            ++p.result.rejected_trials;
            a.multiply(sum.get(), model.cutoff.get(), model.cutoff.get());
            a.multiply(sum.get(), sum.get(), solution.objective.get());
            if (a.compare(trial.prediction.get(), sum.get()) <= 0)
                throw Stopped{LMMC_NUMERIC_OPTIMIZE_STAGNATION};
        }
        if (!accepted) throw Stopped{LMMC_NUMERIC_OPTIMIZE_LINE_SEARCH_FAILED};
        solution.state.swap(trial.state);
        value.swap(next);
        solution.residual.swap(norm);
        solution.objective.swap(objective);
        solution.has_gradient = false;
        ++p.result.iterations;
    }
}
} // namespace lmmc::numeric::optimize
