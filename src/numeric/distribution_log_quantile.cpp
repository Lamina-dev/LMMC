#include "distribution_internal.hpp"
#include <lmmc/decimal_quantum.h>

#include <algorithm>

namespace lmmc::numeric::distribution {

void log_quantile(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &request,
    const D *log_probability, bool upper, const lmmc_numeric_context_t &target, std::uint32_t &status) {
    auto &a = k.a;
    Values v(a, 27);
    auto *first = v[0], *second = v[1], *shape = v[2], *log_scale = v[3];
    auto *lo = v[4], *hi = v[5], *flo = v[6], *fhi = v[7], *point = v[8], *image = v[9];
    auto *step = v[10], *delta = v[11], *scratch = v[12], *complement = v[13];
    auto *minimum = v[14], *maximum = v[15], *tolerance = v[16];
    auto *negative_tolerance = v[17], *positive_tolerance = v[18];
    auto *error = v[19], *previous_error = v[20], *previous_point = v[21];
    auto *candidate = v[22], *width = v[23], *left_error = v[24], *right_error = v[25];
    auto *log_output = v[26];
    const auto family = request.distribution;
    const bool symmetric = family == LMMC_NUMERIC_DIST_NORMAL || family == LMMC_NUMERIC_DIST_STUDENT_T;
    const bool reflected_beta = family == LMMC_NUMERIC_DIST_BETA && upper;
    const bool reflect = symmetric ? !upper : reflected_beta;
    const bool tail_upper = symmetric || (family != LMMC_NUMERIC_DIST_BETA && upper);
    const bool limited = family != LMMC_NUMERIC_DIST_NORMAL &&
        has_parameter_limits(request, k.context.decimal.precision);
    auto reduced = request;
    if (reflected_beta) std::swap(reduced.first, reduced.second);
    auto normalized = family;
    a.integer(first, 1); a.integer(second, 1);
    if (!limited && family != LMMC_NUMERIC_DIST_NORMAL) {
        k.ratio(first, request.first);
        if (family == LMMC_NUMERIC_DIST_F || family == LMMC_NUMERIC_DIST_BETA)
            k.ratio(second, request.second);
    }
    const D *alpha = first, *beta = second;
    a.integer(log_scale, 0);
    if (family == LMMC_NUMERIC_DIST_NORMAL) { alpha = k.zero.get(); beta = k.one.get(); }
    if (!limited && family == LMMC_NUMERIC_DIST_GAMMA) k.log_ratio(log_scale, request.second);
    if (!limited && family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        normalized = LMMC_NUMERIC_DIST_GAMMA;
        a.multiply(shape, first, k.half.get()); alpha = shape; beta = k.one.get();
        k.logarithm(log_scale, k.two.get());
    }
    if (reflected_beta) { alpha = second; beta = first; }

    const auto digits = std::max<std::int64_t>(1, k.target - 3);
    lmmc_decimal_triple_t triple{LMMC_DECIMAL_FINITE, 0, 0, 1, -digits};
    std::uint32_t flags = 0;
    auto ok = lmmc_decimal_from_triple_q(tolerance, &triple, &flags);
    a.check(ok, flags, tolerance);
    k.function(positive_tolerance, LMMC_NUMERIC_LOG1P, tolerance);
    a.negate(scratch, tolerance);
    k.function(negative_tolerance, LMMC_NUMERIC_LOG1P, scratch);
    auto finish = [&] {
        std::uint32_t final_flags = 0;
        Arithmetic final(&target, final_flags);
        final.round(out, out);
        if (final_flags & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW))
            throw Failure{LMMC_NUMERIC_RANGE, final_flags};
        if (family == LMMC_NUMERIC_DIST_BETA &&
            (Arithmetic::zero(out) || a.compare(out, k.one.get()) == 0))
            throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        if (family == LMMC_NUMERIC_DIST_NORMAL) {
            auto evaluated = request;
            evaluated.operation = LMMC_NUMERIC_DIST_CUMULATIVE;
            evaluated.argument = {out, nullptr};
            normal_forward(k, image, evaluated, upper, true);
        } else if (limited) {
            a.abs(log_output, out); k.logarithm(log_output, log_output);
            parameter_log_tail(k, image, request, log_output, symmetric ? true : upper);
        } else if (normalized == LMMC_NUMERIC_DIST_GAMMA) {
            k.logarithm(log_output, out); a.subtract(log_output, log_output, log_scale);
            continuous_log_tail(k, image, normalized, nullptr, alpha, beta, upper, nullptr, log_output);
        } else continuous_log_tail(k, image, family, out, first, second, upper);
        a.subtract(error, image, log_probability);
        if (a.compare(error, negative_tolerance) < 0 || a.compare(error, positive_tolerance) > 0)
            throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        status = final_flags;
    };
    if (family == LMMC_NUMERIC_DIST_NORMAL) {
        const D *denominator = request.argument.denominator ? request.argument.denominator : k.one.get();
        a.subtract(scratch, denominator, request.argument.numerator);
        if (a.compare(scratch, request.argument.numerator) == 0) {
            normal_affine(k, out, k.zero.get(), request);
            finish();
            return;
        }
    }

    // Bounds are expressed in the returned value's range. Gamma's scale is
    // applied in logarithms, so its intermediate root can cross that range.
    auto range = k.context.decimal;
    if (!symmetric && family != LMMC_NUMERIC_DIST_BETA) {
        range.emin = target.decimal.emin; range.emax = target.decimal.emax;
    }
    flags = 0;
    ok = lmmc_decimal_next_plus_q(scratch, k.zero.get(), &range, &flags);
    a.check(ok, flags, scratch); k.logarithm(minimum, scratch);
    triple = {LMMC_DECIMAL_INFINITY, 0, 0, 0, 0};
    flags = 0;
    ok = lmmc_decimal_from_triple_q(scratch, &triple, &flags);
    a.check(ok, flags);
    flags = 0;
    ok = lmmc_decimal_next_minus_q(scratch, scratch, &range, &flags);
    a.check(ok, flags, scratch); k.logarithm(maximum, scratch);
    if (normalized == LMMC_NUMERIC_DIST_GAMMA) {
        a.subtract(minimum, minimum, log_scale); a.subtract(maximum, maximum, log_scale);
    }
    if (family == LMMC_NUMERIC_DIST_BETA) a.integer(maximum, 0);

    a.integer(point, 0);
    if (normalized == LMMC_NUMERIC_DIST_GAMMA && a.compare(alpha, k.one.get()) > 0)
        k.logarithm(point, alpha);
    if (family == LMMC_NUMERIC_DIST_BETA) {
        k.logarithm(point, alpha); k.logarithm(scratch, beta); a.subtract(point, point, scratch);
        k.logarithm(scratch, k.half.get());
        if (a.compare(point, scratch) > 0) a.copy(point, scratch);
    }
    if (limited) {
        if (family == LMMC_NUMERIC_DIST_GAMMA || family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
            k.log_ratio(point, request.first);
            if (family == LMMC_NUMERIC_DIST_GAMMA) {
                k.log_ratio(scratch, request.second); a.add(point, point, scratch);
            }
        } else if (family == LMMC_NUMERIC_DIST_BETA || family == LMMC_NUMERIC_DIST_F) {
            k.log_ratio(point, reduced.first); k.log_ratio(scratch, reduced.second);
            if (family == LMMC_NUMERIC_DIST_F) a.subtract(point, scratch, point);
            else {
                a.subtract(point, point, scratch); k.logarithm(scratch, k.half.get());
                if (a.compare(point, scratch) > 0) a.copy(point, scratch);
            }
        }
    }
    if (a.compare(point, minimum) < 0) a.copy(point, minimum);
    if (a.compare(point, maximum) > 0) a.copy(point, maximum);
    auto evaluate = [&](D *result, const D *coordinate) {
        if (limited) {
            parameter_log_tail(k, result, reduced, coordinate, tail_upper);
            return;
        }
        const D *other = nullptr;
        if (family == LMMC_NUMERIC_DIST_BETA) {
            k.function(complement, LMMC_NUMERIC_EXPM1, coordinate);
            a.negate(complement, complement); other = complement;
        }
        continuous_log_tail(k, result, normalized, nullptr, alpha, beta, tail_upper, other, coordinate);
    };
    auto below_root = [&](const D *value) {
        const int order = a.compare(value, log_probability);
        return tail_upper ? order > 0 : order < 0;
    };
    evaluate(image, point);
    bool bracketed = a.compare(image, log_probability) == 0;
    if (limited && bracketed) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    const bool search_right = below_root(image);
    a.copy(search_right ? lo : hi, point); a.copy(search_right ? flo : fhi, image);
    a.integer(step, 1);
    for (std::size_t n = 0; !bracketed && n < k.iterations; ++n) {
        a.execution.step();
        if (search_right) a.add(candidate, point, step);
        else a.subtract(candidate, point, step);
        if (a.compare(candidate, minimum) < 0) a.copy(candidate, minimum);
        if (a.compare(candidate, maximum) > 0) a.copy(candidate, maximum);
        if (a.compare(candidate, point) == 0) {
            if (reflected_beta) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
            throw Failure{LMMC_NUMERIC_RANGE, search_right ? LMMC_DECIMAL_OVERFLOW : LMMC_DECIMAL_UNDERFLOW};
        }
        evaluate(image, candidate); a.copy(point, candidate);
        const bool below = below_root(image);
        a.copy(below ? lo : hi, point); a.copy(below ? flo : fhi, image);
        bracketed = below != search_right || a.compare(image, log_probability) == 0;
        if (!bracketed) a.multiply(step, step, k.two.get());
    }
    if (!bracketed) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};

    bool converged = false, previous = false, previous_below = false;
    for (std::size_t n = 0; n < k.iterations; ++n) {
        a.execution.step();
        a.subtract(error, image, log_probability);
        const bool residual = a.compare(error, negative_tolerance) >= 0 && a.compare(error, positive_tolerance) <= 0;
        if (Arithmetic::zero(error)) { converged = true; break; }
        if (previous && residual) {
            a.subtract(step, point, previous_point); a.abs(step, step);
            a.copy(scratch, tolerance);
            if (reflected_beta) {
                a.abs(delta, point);
                if (a.compare(delta, k.one.get()) < 0) a.multiply(scratch, scratch, delta);
            }
            if (a.compare(step, scratch) <= 0) { converged = true; break; }
        }
        a.abs(error, error);
        bool bisect = false;
        if (previous) {
            a.multiply(scratch, previous_error, k.half.get());
            bisect = a.compare(error, scratch) >= 0;
        }
        const bool below = below_root(image);
        if (previous && below == previous_below) {
            // Illinois weighting moves a stale endpoint's residual toward
            // zero, accelerating false position while retaining the bracket.
            auto *opposite = below ? fhi : flo;
            a.subtract(scratch, opposite, log_probability);
            a.multiply(scratch, scratch, k.half.get());
            a.add(opposite, log_probability, scratch);
        }
        a.copy(below ? lo : hi, point); a.copy(below ? flo : fhi, image);
        a.subtract(width, hi, lo);
        if (bisect) {
            a.multiply(candidate, width, k.half.get()); a.add(candidate, lo, candidate);
        } else {
            // Anchor the secant at the nearer tail value. This retains a root
            // near zero when the other logarithmic endpoint is very distant.
            a.subtract(delta, fhi, flo);
            a.subtract(left_error, log_probability, flo); a.abs(scratch, left_error);
            a.subtract(right_error, fhi, log_probability); a.abs(step, right_error);
            const bool left = a.compare(scratch, step) <= 0;
            a.divide(candidate, left ? left_error : right_error, delta);
            a.multiply(candidate, candidate, width);
            if (left) a.add(candidate, lo, candidate);
            else a.subtract(candidate, hi, candidate);
        }
        if (a.compare(candidate, lo) <= 0 || a.compare(candidate, hi) >= 0) {
            a.multiply(candidate, width, k.half.get()); a.add(candidate, lo, candidate);
        }
        if (a.compare(candidate, point) == 0 || a.compare(candidate, lo) == 0 || a.compare(candidate, hi) == 0) {
            if (residual) { converged = true; break; }
            throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        }
        a.copy(previous_error, error); a.copy(previous_point, point); previous = true;
        previous_below = below;
        a.copy(point, candidate); evaluate(image, point);
    }
    if (!converged) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
    if (normalized == LMMC_NUMERIC_DIST_GAMMA) {
        a.add(log_output, point, log_scale); k.exponential(out, log_output);
    } else if (reflected_beta) {
        k.function(out, LMMC_NUMERIC_EXPM1, point); a.negate(out, out);
    } else if (family == LMMC_NUMERIC_DIST_NORMAL) {
        k.exponential(candidate, point);
        if (reflect) a.negate(candidate, candidate);
        normal_affine(k, out, candidate, request);
    } else {
        k.exponential(out, point);
        if (reflect) a.negate(out, out);
    }
    finish();
}

} // namespace lmmc::numeric::distribution
