#include "iterative_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::iterative {

void Work::cg() {
    Values p(a, n), z(a, n), q(a, n), s(a, 4);
    auto *rho = s[0], *next = s[1], *alpha = s[2], *beta = s[3];
    preconditioner.apply(r, z);
    dot(rho, r, z);
    if (a.zero(rho) || lmmc_decimal_sign(rho)) throw Failure{LMMC_NUMERIC_DOMAIN};
    p.copy(z, a);
    while (iterations < problem.options.maximum_iterations) {
        apply(p, q);
        dot(alpha, p, q);
        if (a.zero(alpha) || lmmc_decimal_sign(alpha)) throw Failure{LMMC_NUMERIC_DOMAIN};
        a.divide(alpha, rho, alpha);
        const bool changed = update(alpha, p);
        ++iterations;
        if (residual() || iterations == problem.options.maximum_iterations) return;
        if (!changed) {
            termination = LMMC_NUMERIC_ITERATIVE_STAGNATION;
            return;
        }
        preconditioner.apply(r, z);
        dot(next, r, z);
        if (a.zero(next) || lmmc_decimal_sign(next)) throw Failure{LMMC_NUMERIC_DOMAIN};
        a.divide(beta, next, rho);
        for (std::size_t i = 0; i < n; ++i) a.fma(p[i], beta, p[i], z[i]);
        a.copy(rho, next);
        range();
    }
}

void Work::bicgstab() {
    Values shadow(a, n), p(a, n), v(a, n), z(a, n), t(a, n), s(a, 7);
    auto *rho = s[0], *previous = s[1], *alpha = s[2], *omega = s[3];
    auto *beta = s[4], *temp = s[5], *denominator = s[6];
    shadow.copy(r, a);
    a.integer(previous, 1);
    a.integer(alpha, 1);
    a.integer(omega, 1);
    for (std::size_t i = 0; i < n; ++i) { a.integer(p[i], 0); a.integer(v[i], 0); }
    while (iterations < problem.options.maximum_iterations) {
        dot(rho, shadow, r);
        if (a.zero(rho) || a.zero(omega)) return;
        a.divide(beta, rho, previous);
        a.divide(temp, alpha, omega);
        a.multiply(beta, beta, temp);
        a.negate(temp, omega);
        for (std::size_t i = 0; i < n; ++i) {
            a.fma(p[i], temp, v[i], p[i]);
            a.fma(p[i], beta, p[i], r[i]);
        }
        preconditioner.apply(p, z);
        apply(z, v);
        dot(denominator, shadow, v);
        if (a.zero(denominator)) return;
        a.divide(alpha, rho, denominator);
        const bool changed = update(alpha, z);
        ++iterations;
        if (residual()) return;
        // Recompute the intermediate residual as well: its recursive value can
        // vanish before the actual alpha update solves the system.
        preconditioner.apply(r, z);
        apply(z, t);
        dot(denominator, t, t);
        if (a.zero(denominator)) return;
        dot(omega, t, r);
        a.divide(omega, omega, denominator);
        if (a.zero(omega)) return;
        if (!update(omega, z) && !changed) {
            termination = LMMC_NUMERIC_ITERATIVE_STAGNATION;
            return;
        }
        if (residual()) return;
        a.copy(previous, rho);
    }
}

void Work::gmres() {
    const auto restart = std::min({problem.options.restart, n, problem.options.maximum_iterations});
    const auto stride = restart + 1;
    Values basis(a, product(n, stride)), directions(a, product(n, restart));
    Values h(a, product(stride, restart)), cs(a, restart), sn(a, restart);
    Values g(a, stride), y(a, restart), base(a, n), v(a, n), z(a, n), w(a, n), s(a, 4);
    auto *coefficient = s[0], *temp = s[1], *rho = s[2], *next_norm = s[3];
    while (iterations < problem.options.maximum_iterations) {
        base.copy(x, a);
        for (std::size_t i = 0; i < n; ++i) a.divide(basis[i], r[i], constants[4]);
        for (std::size_t i = 0; i < stride; ++i) a.integer(g[i], 0);
        a.copy(g[0], constants[4]);
        for (std::size_t j = 0; j < restart && iterations < problem.options.maximum_iterations; ++j) {
            for (std::size_t i = 0; i < n; ++i) a.copy(v[i], basis[j * n + i]);
            preconditioner.apply(v, z);
            for (std::size_t i = 0; i < n; ++i) a.copy(directions[j * n + i], z[i]);
            apply(z, w);
            for (std::size_t i = 0; i <= j + 1; ++i) a.integer(h[j * stride + i], 0);
            // Twice-modified Gram-Schmidt keeps the residual certificate useful
            // when the next Krylov direction is nearly dependent.
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t k = 0; k <= j; ++k) {
                    a.integer(coefficient, 0);
                    for (std::size_t i = 0; i < n; ++i)
                        a.fma(coefficient, basis[k * n + i], w[i], coefficient);
                    a.add(h[j * stride + k], h[j * stride + k], coefficient);
                    a.negate(coefficient, coefficient);
                    for (std::size_t i = 0; i < n; ++i)
                        a.fma(w[i], coefficient, basis[k * n + i], w[i]);
                }
            }
            norm(next_norm, w);
            a.copy(h[j * stride + j + 1], next_norm);
            const bool exhausted = a.zero(next_norm);
            if (!exhausted) for (std::size_t i = 0; i < n; ++i)
                a.divide(basis[(j + 1) * n + i], w[i], next_norm);
            for (std::size_t k = 0; k < j; ++k) {
                auto *upper = h[j * stride + k], *lower = h[j * stride + k + 1];
                a.multiply(temp, cs[k], upper);
                a.fma(temp, sn[k], lower, temp);
                a.multiply(lower, cs[k], lower);
                a.negate(coefficient, sn[k]);
                a.fma(lower, coefficient, upper, lower);
                a.copy(upper, temp);
            }
            auto *diagonal = h[j * stride + j], *subdiagonal = h[j * stride + j + 1];
            hypot(rho, diagonal, subdiagonal);
            range();
            if (a.zero(rho)) return;
            a.divide(cs[j], diagonal, rho);
            a.divide(sn[j], subdiagonal, rho);
            a.copy(diagonal, rho);
            a.integer(subdiagonal, 0);
            a.multiply(g[j + 1], sn[j], g[j]);
            a.negate(g[j + 1], g[j + 1]);
            a.multiply(g[j], cs[j], g[j]);
            for (auto k = j + 1; k-- > 0;) {
                a.copy(y[k], g[k]);
                for (std::size_t l = k + 1; l <= j; ++l) {
                    a.negate(temp, h[l * stride + k]);
                    a.fma(y[k], temp, y[l], y[k]);
                }
                if (a.zero(h[k * stride + k])) return;
                a.divide(y[k], y[k], h[k * stride + k]);
            }
            x.copy(base, a);
            for (std::size_t k = 0; k <= j; ++k)
                for (std::size_t i = 0; i < n; ++i)
                    a.fma(x[i], y[k], directions[k * n + i], x[i]);
            ++iterations;
            if (residual() || exhausted) return;
        }
        std::size_t i = 0;
        while (i < n && !a.compare(x[i], base[i])) ++i;
        if (i == n) {
            termination = LMMC_NUMERIC_ITERATIVE_STAGNATION;
            return;
        }
    }
}

void Work::minres() {
    Values previous(a, n), current(a, n), y(a, n), v(a, n), next(a, n);
    Values w2(a, n), w1(a, n), w(a, n), s(a, 16);
    auto *beta = s[0], *old_beta = s[1], *next_beta = s[2], *alpha = s[3];
    auto *dbar = s[4], *eps = s[5], *cs = s[6], *sn = s[7], *phibar = s[8];
    auto *oldeps = s[9], *delta = s[10], *gbar = s[11], *gamma = s[12];
    auto *phi = s[13], *scale = s[14], *temp = s[15];
    for (std::size_t i = 0; i < s.size(); ++i) a.integer(s[i], 0);
    for (std::size_t i = 0; i < n; ++i) {
        a.integer(previous[i], 0); a.integer(w1[i], 0); a.integer(w2[i], 0);
    }
    current.copy(r, a);
    preconditioner.apply(current, y);
    dot(beta, current, y);
    if (a.zero(beta) || lmmc_decimal_sign(beta)) throw Failure{LMMC_NUMERIC_DOMAIN};
    a.sqrt(beta, beta);
    a.copy(phibar, beta);
    a.integer(cs, -1);
    while (iterations < problem.options.maximum_iterations) {
        divide(v, y, beta);
        apply(v, next);
        if (!a.zero(old_beta)) {
            a.divide(scale, beta, old_beta);
            a.negate(scale, scale);
            axpy(next, scale, previous);
        }
        dot(alpha, v, next);
        a.divide(scale, alpha, beta);
        a.negate(scale, scale);
        axpy(next, scale, current);
        previous.swap(current);
        current.swap(next);
        preconditioner.apply(current, y);
        dot(next_beta, current, y);
        if (lmmc_decimal_sign(next_beta) && !a.zero(next_beta)) throw Failure{LMMC_NUMERIC_DOMAIN};
        a.sqrt(next_beta, next_beta);
        a.copy(oldeps, eps);
        a.multiply(delta, cs, dbar);
        a.fma(delta, sn, alpha, delta);
        a.multiply(gbar, sn, dbar);
        a.negate(temp, cs);
        a.fma(gbar, temp, alpha, gbar);
        a.multiply(eps, sn, next_beta);
        a.multiply(dbar, temp, next_beta);
        hypot(gamma, gbar, next_beta);
        if (a.zero(gamma)) return;
        a.divide(cs, gbar, gamma);
        a.divide(sn, next_beta, gamma);
        a.multiply(phi, cs, phibar);
        a.multiply(phibar, sn, phibar);
        a.negate(oldeps, oldeps);
        a.negate(delta, delta);
        for (std::size_t i = 0; i < n; ++i) {
            a.fma(w[i], oldeps, w2[i], v[i]);
            a.fma(w[i], delta, w1[i], w[i]);
            a.divide(w[i], w[i], gamma);
        }
        axpy(x, phi, w);
        w2.swap(w1);
        w1.swap(w);
        ++iterations;
        if (residual() || a.zero(next_beta)) return;
        a.copy(old_beta, beta);
        a.copy(beta, next_beta);
    }
}

void Work::least_squares() {
    const bool lsmr = problem.options.method == LMMC_NUMERIC_ITERATIVE_LSMR;
    Values u(a, m), v(a, n), w(a, n), hbar(a, lsmr ? n : 0), s(a, lsmr ? 20 : 15);
    auto *alpha = s[0], *beta = s[1], *diagonal = s[2], *rhs = s[3];
    auto *rho = s[4], *cs = s[5], *sn = s[6], *theta = s[7];
    auto *scale = s[8], *temp = s[9], *inverse = s[10], *anorm = s[11];
    auto *condition = s[12], *best_r = s[13], *best_ar = s[14];
    divide(u, r, constants[4]);
    divide(v, gradient, constants[6]);
    a.divide(alpha, constants[6], constants[4]);
    w.copy(v, a);
    a.copy(diagonal, alpha);
    a.copy(rhs, lsmr ? constants[6] : constants[4]);
    a.integer(inverse, 0);
    a.copy(best_r, constants[4]);
    a.copy(best_ar, constants[6]);
    std::size_t stalled = 0;
    while (iterations < problem.options.maximum_iterations) {
        // Golub-Kahan bidiagonalization. Reuse the residual workspaces between checks.
        apply(v, ax);
        a.negate(scale, alpha);
        axpy(ax, scale, u);
        norm(beta, ax);
        hypot(anorm, constants[5], alpha);
        hypot(anorm, anorm, beta);
        a.integer(alpha, 0);
        if (!a.zero(beta)) {
            divide(u, ax, beta);
            apply(u, gradient, true);
            a.negate(scale, beta);
            axpy(gradient, scale, v);
            norm(alpha, gradient);
            if (!a.zero(alpha)) divide(v, gradient, alpha);
        }

        // Paige-Saunders: QR of B and ||B||_F ||R^-1||_F from w/rho.
        hypot(rho, diagonal, beta);
        if (a.zero(rho)) return;
        a.divide(cs, diagonal, rho);
        a.divide(sn, beta, rho);
        a.multiply(theta, sn, alpha);
        a.multiply(diagonal, cs, alpha);
        norm(temp, w);
        a.divide(temp, temp, rho);
        hypot(inverse, inverse, temp);
        a.multiply(condition, anorm, inverse);
        a.divide(temp, constants[7], condition);
        a.add(temp, constants[7], temp);
        if (!a.compare(temp, constants[7])) {
            termination = LMMC_NUMERIC_ITERATIVE_PRECISION_LIMIT;
            return;
        }

        if (lsmr) {
            // Fong-Saunders: a second QR on R^T minimizes ||A^T r||.
            auto *previous = s[15];
            auto *cbar = s[16], *sbar = s[17], *rhobar = s[18], *pivot = s[19];
            if (!iterations) {
                hbar.copy(w, a);
                a.copy(pivot, rho);
            } else {
                a.divide(scale, rho, previous);
                a.multiply(scale, scale, sbar);
                a.divide(temp, rho, rhobar);
                a.multiply(scale, scale, temp);
                a.negate(scale, scale);
                for (std::size_t i = 0; i < n; ++i) a.fma(hbar[i], scale, hbar[i], w[i]);
                a.multiply(pivot, cbar, rho);
            }
            hypot(rhobar, pivot, theta);
            if (a.zero(rhobar)) return;
            a.divide(cbar, pivot, rhobar);
            a.divide(sbar, theta, rhobar);
            a.multiply(scale, cbar, rhs);
            a.divide(scale, scale, rhobar);
            a.multiply(rhs, sbar, rhs);
            a.copy(previous, rho);
        } else {
            a.multiply(scale, cs, rhs);
            a.multiply(rhs, sn, rhs);
        }
        a.negate(rhs, rhs);
        a.divide(scale, scale, rho);
        const bool changed = update(scale, lsmr ? hbar : w);
        a.copy(constants[5], anorm);
        a.copy(constants[8], condition);
        ++iterations;
        if (residual() || iterations == problem.options.maximum_iterations) return;
        if (a.zero(alpha) || a.zero(beta)) {
            // An exhausted bidiagonalization would be stationary in exact arithmetic.
            termination = LMMC_NUMERIC_ITERATIVE_PRECISION_LIMIT;
            return;
        }

        // A flat primal residual alone is common on inconsistent systems.
        ++stalled;
        if (a.compare(constants[4], best_r) < 0) {
            a.copy(best_r, constants[4]);
            stalled = 0;
        }
        if (a.compare(constants[6], best_ar) < 0) {
            a.copy(best_ar, constants[6]);
            stalled = 0;
        }
        if (!changed || stalled >= std::min(m, n)) {
            termination = LMMC_NUMERIC_ITERATIVE_STAGNATION;
            return;
        }
        a.divide(scale, theta, rho);
        a.negate(scale, scale);
        for (std::size_t i = 0; i < n; ++i) a.fma(w[i], scale, w[i], v[i]);
    }
}

} // namespace lmmc::numeric::iterative
