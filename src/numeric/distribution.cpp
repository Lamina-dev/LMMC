#include "distribution_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::distribution {
namespace {
std::int64_t precision_for(const lmmc_numeric_distribution_request_t &r,
    const Execution &execution, Decimal &complement) {
    const auto &context = execution.context();
    Decimal scratch;
    auto significant_digits = [&](const D *value) {
        const auto digits = lmmc_decimal_digits(value);
        if (digits < 2) return digits;
        const auto words = 1 + digits / 19;
        if (digits > std::numeric_limits<std::size_t>::max() / words)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        execution.step(digits * words);
        // Inspect through caller-owned scratch so allocation failures remain
        // within this operation's allocator and borrowed cohorts stay intact.
        if (!scratch) scratch = execution.make();
        std::uint32_t flags = 0;
        const int copied = lmmc_decimal_copy_q(scratch.get(), value, &flags);
        decimal_checked(copied, flags);
        std::size_t zeros = 0;
        const int inspected = lmmc_decimal_trailing_zeros_q(&zeros, scratch.get(), &flags);
        decimal_checked(inspected, flags);
        return digits - zeros;
    };
    std::int64_t precision = context.decimal.precision;
    auto retain_digits = [&](std::size_t digits) {
        // Retain distances from support boundaries and central probabilities.
        // Normal centering subtracts two normalized ratios, so it needs two widths.
        const std::int64_t widths = r.distribution == LMMC_NUMERIC_DIST_NORMAL ? 2 : 1;
        if (digits > static_cast<std::uint64_t>(
                (LMMC_DECIMAL_MAX_PRECISION - context.decimal.precision) / widths))
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        precision = std::max(precision,
            context.decimal.precision + widths * static_cast<std::int64_t>(digits));
    };
    auto retain = [&](lmmc_numeric_real_view_t v) {
        auto digits = significant_digits(v.numerator);
        if (v.denominator) digits = std::max(digits, significant_digits(v.denominator));
        retain_digits(digits);
    };
    retain(r.first);
    if (r.distribution == LMMC_NUMERIC_DIST_NORMAL || r.distribution == LMMC_NUMERIC_DIST_F ||
        r.distribution == LMMC_NUMERIC_DIST_GAMMA || r.distribution == LMMC_NUMERIC_DIST_BETA) retain(r.second);
    if (r.distribution == LMMC_NUMERIC_DIST_NORMAL && r.operation == LMMC_NUMERIC_DIST_QUANTILE) {
        auto p = r.argument;
        const auto scale = certified::ratio_scale(p);
        // Only adjacent adjusted exponents can put p in the upper half.
        // Form d-n before division, at input width, not at the solver precision.
        if (scale == -1 || scale == 0) {
            const auto width = std::max(significant_digits(p.numerator),
                p.denominator ? significant_digits(p.denominator) : std::size_t{1});
            auto work = context;
            if (width >= LMMC_DECIMAL_MAX_PRECISION ||
                !lmmc_decimal_context_init(&work.decimal, static_cast<std::int64_t>(width) + 1))
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            execution.digits(width + 1);
            std::uint32_t flags = 0;
            Arithmetic a(&work, flags);
            complement = a.make();
            if (!p.denominator) a.integer(complement.get(), 1);
            a.subtract(complement.get(), p.denominator ? p.denominator : complement.get(), p.numerator);
            if (a.compare(complement.get(), p.numerator) < 0) p.numerator = complement.get();
        }
        // The centered integral uses an exact numerator difference. Extra
        // input width is still needed if location cancels the scaled root
        // or an extreme scale requires the logarithmic solver.
        if (!Arithmetic::zero(r.first.numerator) || has_parameter_limits(r, precision + 32)) {
            auto denominator_digits = p.denominator ? significant_digits(p.denominator) : 1;
            const auto tail_scale = certified::ratio_scale(p);
            if (tail_scale < 0) {
                const auto shift = static_cast<std::uint64_t>(-tail_scale);
                denominator_digits = shift < denominator_digits ? denominator_digits - static_cast<std::size_t>(shift) : 0;
            }
            retain_digits(std::max(significant_digits(p.numerator), denominator_digits));
        }
    } else if (r.distribution < LMMC_NUMERIC_DIST_BINOMIAL) retain(r.argument);
    if (precision > LMMC_DECIMAL_MAX_PRECISION - 32) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    // When a beta shape is tiny, the opposite tail can be O(shape).
    // Retain its digits through log-normalizer cancellation and expm1.
    if (r.operation != LMMC_NUMERIC_DIST_DENSITY && !has_parameter_limits(r, precision + 32) &&
        (r.distribution == LMMC_NUMERIC_DIST_BETA || r.distribution == LMMC_NUMERIC_DIST_F)) {
        const auto scale = std::min({certified::ratio_scale(r.first),
            certified::ratio_scale(r.second), std::int64_t{0}});
        if (scale >= LMMC_DECIMAL_MIN_EMIN + precision + 32) {
            if (-scale > LMMC_DECIMAL_MAX_PRECISION - precision - 32)
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            precision -= scale;
        }
    }
    return precision + 32;
}
void validate(const lmmc_numeric_distribution_request_t *r, const Execution &execution) {
    if (!r || enum_value(r->distribution) > LMMC_NUMERIC_DIST_POISSON ||
        enum_value(r->operation) > LMMC_NUMERIC_DIST_QUANTILE ||
        (r->operation != LMMC_NUMERIC_DIST_DENSITY && !r->maximum_iterations) ||
        (r->distribution >= LMMC_NUMERIC_DIST_BINOMIAL && r->operation == LMMC_NUMERIC_DIST_QUANTILE))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    validate_view(r->first, execution);
    if (r->distribution == LMMC_NUMERIC_DIST_NORMAL || r->distribution == LMMC_NUMERIC_DIST_F ||
        r->distribution == LMMC_NUMERIC_DIST_GAMMA || r->distribution == LMMC_NUMERIC_DIST_BETA)
        validate_view(r->second, execution);
    if (r->distribution < LMMC_NUMERIC_DIST_BINOMIAL) validate_view(r->argument, execution);
}
}

Kernel::Kernel(const lmmc_numeric_context_t &source, std::int64_t precision, std::size_t cap)
    : context(source), a(&context, flags), target(source.decimal.precision), iterations(cap) {
    if (!lmmc_decimal_context_init(&context.decimal, precision)) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    a.execution.digits(static_cast<std::size_t>(precision));
    zero = a.make(); one = a.make(); two = a.make(); half = a.make(); epsilon = a.make();
    log_root_tau = a.make();
    error = a.make(); bound = a.make();
    a.integer(zero.get(), 0); a.integer(one.get(), 1); a.integer(two.get(), 2);
    a.rational(half.get(), 1, 2);
    lmmc_decimal_triple_t t{LMMC_DECIMAL_FINITE, 0, 0, 1, 20 - precision};
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_from_triple_q(epsilon.get(), &t, &status);
    a.check(ok, status, epsilon.get());
}
void Kernel::function(D *out, lmmc_numeric_function_t operation, const D *input) {
    if (operation == LMMC_NUMERIC_LOG_GAMMA && gamma_log_value &&
        a.compare(input, gamma_argument.get()) == 0) {
        a.copy(out, gamma_log_value.get()); return;
    }
    if (operation == LMMC_NUMERIC_EXP && Arithmetic::zero(input)) {
        a.integer(out, 1); return;
    }
    certified::Unary scalar = nullptr;
    if (lmmc_decimal_kind(input) == LMMC_DECIMAL_FINITE) {
        if (operation == LMMC_NUMERIC_EXP) scalar = lmmc_decimal_exp_q;
        else if (operation == LMMC_NUMERIC_LN &&
            !lmmc_decimal_sign(input) && !Arithmetic::zero(input)) {
            if (a.compare(input, one.get()) == 0) { a.integer(out, 0); return; }
            scalar = lmmc_decimal_ln_q;
        }
    }
    if (scalar) {
        // Decimal already certifies these scalar operations under this policy.
        a.execution.coefficient(input);
        const auto digits = std::max(lmmc_decimal_digits(input),
            static_cast<std::size_t>(context.decimal.precision));
        const auto words = 1 + digits / 19;
        if (digits > std::numeric_limits<std::size_t>::max() / words / words)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        a.execution.step(digits * words * words);
        std::uint32_t status = 0;
        const int ok = scalar(out, input, &context.decimal, &status);
        decimal_checked(ok, status);
        if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
            throw Failure{LMMC_NUMERIC_RANGE, status};
        a.execution.coefficient(out);
        if (lmmc_decimal_kind(out) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_RANGE, status};
        return;
    }
    auto result = lmmc_numeric_real_q(operation, {input, nullptr}, &context);
    Decimal owned(result.value);
    if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
    if (operation == LMMC_NUMERIC_LOG_GAMMA) {
        if (!gamma_argument) { gamma_argument = a.make(); gamma_log_value = a.make(); }
        a.copy(gamma_argument.get(), input); a.copy(gamma_log_value.get(), owned.get());
    }
    a.copy(out, owned.get());
}
void Kernel::logarithm(D *out, const D *input) { function(out, LMMC_NUMERIC_LN, input); }
void Kernel::exponential(D *out, const D *input) { function(out, LMMC_NUMERIC_EXP, input); }
void Kernel::log_ratio(D *out, lmmc_numeric_real_view_t input) {
    auto result = lmmc_numeric_real_q(LMMC_NUMERIC_LN, input, &context);
    Decimal owned(result.value);
    if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
    a.copy(out, owned.get());
}
void Kernel::log_probability(D *out, const D *x, const D *complement) {
    if (a.compare(x, half.get()) <= 0) logarithm(out, x);
    else {
        a.negate(out, complement);
        function(out, LMMC_NUMERIC_LOG1P, out);
    }
}
void Kernel::ratio(D *out, lmmc_numeric_real_view_t value) {
    if (value.denominator) a.divide(out, value.numerator, value.denominator);
    else a.copy(out, value.numerator);
}
void Kernel::complement(D *out, lmmc_numeric_real_view_t value) {
    const D *denominator = value.denominator ? value.denominator : one.get();
    a.subtract(out, denominator, value.numerator);
    if (value.denominator) a.divide(out, out, denominator);
}
bool Kernel::small(const D *term, const D *sum) {
    a.abs(error.get(), term); a.abs(bound.get(), sum);
    a.multiply(bound.get(), bound.get(), epsilon.get());
    return a.compare(error.get(), bound.get()) <= 0;
}
void Kernel::probability(D *value) {
    if (a.compare(value, zero.get()) < 0 || a.compare(value, one.get()) > 0)
        throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}
void Kernel::constant() {
    if (!Arithmetic::zero(log_root_tau.get())) return;
    auto result = lmmc_numeric_pi_q(&context);
    Decimal pi(result.value);
    if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
    a.multiply(pi.get(), pi.get(), two.get());
    logarithm(log_root_tau.get(), pi.get());
    a.multiply(log_root_tau.get(), log_root_tau.get(), half.get());
}
void Kernel::stirling(D *out, const D *x) {
    for (const auto &cached : corrections) {
        if (cached.value && a.compare(x, cached.argument.get()) == 0) {
            a.copy(out, cached.value.get()); return;
        }
    }
    Values v(a, 3);
    constant();
    a.integer(v[0], context.decimal.precision + 8);
    if (a.compare(x, v[0]) >= 0) {
        certified::Work work(context.decimal.precision, a.execution);
        auto correction = certified::gamma_stirling_correction(work, work.point(x));
        a.add(out, correction.lo.get(), correction.hi.get());
        a.multiply(out, out, half.get());
    } else {
        function(v[0], LMMC_NUMERIC_LOG_GAMMA, x);
        logarithm(v[1], x);
        a.subtract(v[2], x, half.get());
        a.multiply(v[1], v[1], v[2]);
        a.subtract(out, v[0], v[1]);
        a.add(out, out, x);
        a.subtract(out, out, log_root_tau.get());
    }
    auto &cached = corrections[next_correction];
    if (!cached.argument) { cached.argument = a.make(); cached.value = a.make(); }
    a.copy(cached.argument.get(), x); a.copy(cached.value.get(), out);
    next_correction = (next_correction + 1) % corrections.size();
}
void Kernel::deviance(D *out, const D *x, const D *mean) {
    if (a.compare(x, mean) == 0) { a.integer(out, 0); return; }
    if (Arithmetic::zero(x)) { a.copy(out, mean); return; }
    Values v(a, 8);
    a.subtract(v[0], x, mean);
    a.add(v[1], x, mean);
    a.divide(v[2], v[0], v[1]);
    a.abs(v[3], v[2]);
    if (a.compare(v[3], half.get()) > 0) {
        a.divide(v[1], x, mean);
        logarithm(v[1], v[1]);
        a.multiply(out, x, v[1]);
        a.subtract(out, out, v[0]);
        return;
    }
    // x log(x/m)+m-x, with r=(x-m)/(x+m). The remaining
    // atanh series is positive after its leading quadratic term.
    a.multiply(out, v[0], v[2]);
    a.multiply(v[3], v[2], v[2]);
    a.multiply(v[4], x, v[2]);
    a.multiply(v[4], v[4], two.get());
    const auto cap = static_cast<std::uint64_t>(context.decimal.precision) * 4 + 32;
    for (std::uint64_t n = 1; n <= cap; ++n) {
        a.execution.step();
        a.multiply(v[4], v[4], v[3]);
        a.unsigned_integer(v[5], 2 * n + 1);
        a.divide(v[6], v[4], v[5]);
        a.add(out, out, v[6]);
        a.subtract(v[7], one.get(), v[3]);
        a.divide(v[6], v[6], v[7]);
        if (small(v[6], out)) return;
    }
    throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
}

void continuous(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    const D *x, const D *first, const D *second, bool density, bool upper, const D *complement) {
    auto &a = k.a;
    const std::size_t scratch = family == LMMC_NUMERIC_DIST_NORMAL ? 3 :
        family == LMMC_NUMERIC_DIST_STUDENT_T ? 8 :
        (family == LMMC_NUMERIC_DIST_GAMMA || family == LMMC_NUMERIC_DIST_CHI_SQUARED) ? 4 : 9;
    Values v(a, scratch);
    const int sign = a.compare(x, k.zero.get());
    if (family == LMMC_NUMERIC_DIST_NORMAL) {
        a.subtract(v[0], x, first); a.divide(v[0], v[0], second);
        if (density) {
            a.multiply(v[1], v[0], v[0]); a.multiply(v[1], v[1], k.half.get());
            k.constant();
            k.logarithm(v[2], second);
            a.add(v[1], v[1], v[2]); a.add(v[1], v[1], k.log_root_tau.get());
            a.negate(v[1], v[1]); k.exponential(out, v[1]);
        } else {
            const bool complement_tail = (a.compare(v[0], k.zero.get()) > 0) != upper;
            a.abs(v[0], v[0]);
            if (complement_tail) {
                // Q(z) <= exp(-z^2/2)/2; avoid underflow in a negligible complement.
                a.integer(v[1], k.context.decimal.precision);
                if (a.compare(v[0], v[1]) >= 0) { a.integer(out, 1); return; }
            }
            normal_probability(k, out, v[1], v[0], false);
            if (complement_tail) a.subtract(out, k.one.get(), out);
        }
        return;
    }
    if (family == LMMC_NUMERIC_DIST_STUDENT_T) {
        if (!density && sign == 0) { a.copy(out, k.half.get()); return; }
        a.multiply(v[0], first, k.half.get());
        if (sign != 0) {
            a.abs(v[1], x); k.logarithm(v[1], v[1]); a.multiply(v[1], v[1], k.two.get());
            k.logarithm(v[2], first); a.subtract(v[1], v[1], v[2]);
            a.add(v[3], v[0], k.one.get()); a.multiply(v[3], v[3], k.two.get());
            k.logarithm(v[3], v[3]); a.subtract(v[3], v[3], v[1]);
            k.logarithm(v[4], k.epsilon.get());
            if (a.compare(v[3], v[4]) < 0) {
                // r=df/x^2. Replacing log(1+r) by zero changes the PDF
                // logarithm by <(a+1)r. In the beta integral the additional
                // log error is <r for r<1/2. This bound also avoids forming
                // x^2 or r outside the full Decimal exponent range.
                beta_log(k, v[5], v[0], k.half.get());
                if (density) {
                    a.add(v[6], v[0], k.half.get()); a.multiply(v[6], v[6], v[1]);
                    a.multiply(v[2], v[2], k.half.get()); a.add(v[6], v[6], v[2]);
                    a.add(v[6], v[6], v[5]); a.negate(v[6], v[6]); k.exponential(out, v[6]);
                } else {
                    a.multiply(v[6], v[0], v[1]); k.logarithm(v[7], v[0]);
                    a.add(v[6], v[6], v[7]); a.add(v[6], v[6], v[5]);
                    k.logarithm(v[7], k.two.get()); a.add(v[6], v[6], v[7]);
                    a.negate(v[6], v[6]);
                    if ((sign > 0) != upper) {
                        k.function(out, LMMC_NUMERIC_EXPM1, v[6]); a.negate(out, out);
                    } else k.exponential(out, v[6]);
                }
                return;
            }
        }
        a.multiply(v[1], x, x); a.add(v[2], first, v[1]);
        a.divide(v[3], first, v[2]); a.divide(v[4], v[1], v[2]);
        if (density) {
            beta_log(k, v[5], v[0], k.half.get());
            k.logarithm(v[6], first); a.multiply(v[6], v[6], k.half.get());
            a.add(v[5], v[5], v[6]);
            a.divide(v[6], v[1], first); k.function(v[6], LMMC_NUMERIC_LOG1P, v[6]);
            a.add(v[7], v[0], k.half.get()); a.multiply(v[6], v[6], v[7]);
            a.add(v[5], v[5], v[6]); a.negate(v[5], v[5]); k.exponential(out, v[5]);
        } else {
            const bool complement_tail = (sign > 0) != upper;
            beta_tail(k, out, v[3], v[4], v[0], k.half.get(), complement_tail);
            a.multiply(out, out, k.half.get());
            if (complement_tail) a.add(out, out, k.half.get());
        }
        return;
    }
    if (family == LMMC_NUMERIC_DIST_GAMMA || family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        const D *shape = first, *scale = second;
        if (family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
            a.multiply(v[0], first, k.half.get()); shape = v[0]; scale = k.two.get();
        }
        if (sign <= 0) {
            if (!density) a.integer(out, upper ? 1 : 0);
            else if (sign < 0 || a.compare(shape, k.one.get()) > 0) a.integer(out, 0);
            else if (a.compare(shape, k.one.get()) == 0) a.divide(out, k.one.get(), scale);
            else throw Failure{LMMC_NUMERIC_RANGE};
            return;
        }
        a.divide(v[1], x, scale);
        if (!density) gamma_tail(k, out, shape, v[1], upper);
        else {
            gamma_kernel(k, v[2], shape, v[1]);
            k.logarithm(v[3], x); a.subtract(v[2], v[2], v[3]); k.exponential(out, v[2]);
        }
        return;
    }
    const D *alpha = first, *beta = second;
    if (family == LMMC_NUMERIC_DIST_F) {
        a.multiply(v[0], first, k.half.get()); alpha = v[0];
        a.multiply(v[1], second, k.half.get()); beta = v[1];
    }
    if (sign <= 0 || (family == LMMC_NUMERIC_DIST_BETA && a.compare(x, k.one.get()) >= 0)) {
        const bool right = sign > 0;
        if (!density) a.integer(out, right != upper ? 1 : 0);
        else if (sign < 0 || (right && a.compare(x, k.one.get()) > 0)) a.integer(out, 0);
        else {
            const D *shape = right ? beta : alpha;
            const int order = a.compare(shape, k.one.get());
            if (order < 0) throw Failure{LMMC_NUMERIC_RANGE};
            if (order > 0) a.integer(out, 0);
            else if (family == LMMC_NUMERIC_DIST_F) a.integer(out, 1);
            else a.copy(out, right ? alpha : beta);
        }
        return;
    }
    if (family == LMMC_NUMERIC_DIST_F) {
        a.multiply(v[2], first, x); a.add(v[3], v[2], second);
        a.divide(v[4], v[2], v[3]); a.divide(v[5], second, v[3]);
    } else {
        a.copy(v[4], x);
        if (complement) a.copy(v[5], complement);
        else a.subtract(v[5], k.one.get(), x);
    }
    if (!density) beta_tail(k, out, v[4], v[5], alpha, beta, upper);
    else {
        beta_kernel(k, v[6], v[4], v[5], alpha, beta, family == LMMC_NUMERIC_DIST_BETA);
        if (family == LMMC_NUMERIC_DIST_F) {
            k.logarithm(v[7], x); a.subtract(v[6], v[6], v[7]);
        }
        k.exponential(out, v[6]);
    }
}

void continuous_log_tail(Kernel &k, D *out, lmmc_numeric_distribution_t family,
    const D *x, const D *first, const D *second, bool upper, const D *complement, const D *log_argument) {
    auto &a = k.a;
    Values v(a, 9);
    if (log_argument && family < LMMC_NUMERIC_DIST_CHI_SQUARED) {
        k.exponential(v[7], log_argument); x = v[7];
    }
    const int sign = log_argument ? 1 : a.compare(x, k.zero.get());
    auto complement_log = [&] {
        k.exponential(v[8], out); a.negate(v[8], v[8]);
        k.function(out, LMMC_NUMERIC_LOG1P, v[8]);
    };
    if (family == LMMC_NUMERIC_DIST_NORMAL) {
        a.subtract(v[0], x, first); a.divide(v[0], v[0], second);
        const bool positive = a.compare(v[0], k.zero.get()) > 0;
        a.multiply(v[1], v[0], v[0]); a.multiply(v[1], v[1], k.half.get());
        gamma_tail(k, out, k.half.get(), v[1], true, true);
        k.logarithm(v[2], k.two.get()); a.subtract(out, out, v[2]);
        if (positive != upper) complement_log();
        return;
    }
    if (family == LMMC_NUMERIC_DIST_STUDENT_T) {
        if (!sign) { k.logarithm(out, k.half.get()); return; }
        a.multiply(v[0], first, k.half.get());
        a.abs(v[1], x); k.logarithm(v[1], v[1]); a.multiply(v[1], v[1], k.two.get());
        k.logarithm(v[2], first); a.subtract(v[1], v[1], v[2]);
        a.add(v[3], v[0], k.one.get()); a.multiply(v[3], v[3], k.two.get());
        k.logarithm(v[3], v[3]); a.subtract(v[3], v[3], v[1]);
        k.logarithm(v[4], k.epsilon.get());
        if (a.compare(v[3], v[4]) < 0) {
            beta_log(k, v[5], v[0], k.half.get());
            a.multiply(v[6], v[0], v[1]); k.logarithm(v[7], v[0]);
            a.add(v[6], v[6], v[7]); a.add(v[6], v[6], v[5]); a.negate(out, v[6]);
        } else {
            a.multiply(v[1], x, x); a.add(v[2], first, v[1]);
            a.divide(v[3], first, v[2]); a.divide(v[4], v[1], v[2]);
            beta_tail(k, out, v[3], v[4], v[0], k.half.get(), false, true);
        }
        k.logarithm(v[2], k.two.get()); a.subtract(out, out, v[2]);
        if ((sign > 0) != upper) complement_log();
        return;
    }
    if (sign <= 0) {
        if (!upper) throw Failure{LMMC_NUMERIC_RANGE};
        a.integer(out, 0); return;
    }
    if (family == LMMC_NUMERIC_DIST_GAMMA || family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        const D *shape = first, *scale = second;
        if (family == LMMC_NUMERIC_DIST_CHI_SQUARED) {
            a.multiply(v[0], first, k.half.get()); shape = v[0]; scale = k.two.get();
        }
        k.logarithm(v[2], scale);
        if (log_argument) a.copy(v[1], log_argument);
        else k.logarithm(v[1], x);
        a.subtract(v[3], v[1], v[2]); k.logarithm(v[4], k.epsilon.get());
        if (a.compare(v[3], v[4]) < 0) {
            gamma_log_argument(k, out, v[1], shape, v[2], false, true);
            if (upper) complement_log();
        } else {
            k.exponential(v[1], v[3]); gamma_tail(k, out, shape, v[1], upper, true);
        }
        return;
    }
    if (family == LMMC_NUMERIC_DIST_BETA) {
        if (log_argument) {
            k.logarithm(v[1], k.epsilon.get());
            if (a.compare(log_argument, v[1]) < 0) {
                beta_log_argument(k, out, log_argument, first, second, log_argument, false, upper, true);
                return;
            }
            k.exponential(v[6], log_argument); x = v[6];
        }
        const int order = a.compare(x, k.one.get());
        if (order > 0 || (order == 0 && (!complement || Arithmetic::zero(complement)))) {
            if (upper) throw Failure{LMMC_NUMERIC_RANGE};
            a.integer(out, 0); return;
        }
        if (complement) a.copy(v[0], complement);
        else a.subtract(v[0], k.one.get(), x);
        beta_tail(k, out, x, v[0], first, second, upper, true);
        return;
    }
    a.multiply(v[0], first, k.half.get()); a.multiply(v[1], second, k.half.get());
    if (log_argument) a.copy(v[2], log_argument);
    else k.logarithm(v[2], x);
    k.logarithm(v[3], first); a.add(v[3], v[3], v[2]);
    k.logarithm(v[4], second); a.subtract(v[3], v[3], v[4]);
    const bool positive = a.compare(v[3], k.zero.get()) > 0;
    a.abs(v[4], v[3]); a.negate(v[4], v[4]); k.logarithm(v[5], k.epsilon.get());
    if (a.compare(v[4], v[5]) < 0) {
        beta_log_argument(k, out, v[4], positive ? v[1] : v[0], positive ? v[0] : v[1],
            v[2], false, positive ? !upper : upper, true);
    } else {
        k.exponential(v[4], v[4]); a.add(v[5], k.one.get(), v[4]);
        a.divide(v[6], v[4], v[5]); a.divide(v[7], k.one.get(), v[5]);
        beta_tail(k, out, positive ? v[7] : v[6], positive ? v[6] : v[7], v[0], v[1], upper, true);
    }
}

namespace {
std::int64_t normalized_ratio(Kernel &k, D *out, lmmc_numeric_real_view_t value) {
    auto &a = k.a;
    if (Arithmetic::zero(value.numerator)) { a.integer(out, 0); return 0; }
    Values v(a, 3);
    const auto ns = certified::ratio_scale({value.numerator, nullptr});
    const auto ds = value.denominator ? certified::ratio_scale({value.denominator, nullptr}) : 0;
    auto shifted = [&](D *result, const D *source, std::int64_t exponent) {
        a.integer(v[0], exponent);
        std::uint32_t flags = 0;
        a.execution.step();
        const int ok = lmmc_decimal_scaleb_q(result, source, v[0], &k.context.decimal, &flags);
        a.check(ok, flags, result);
    };
    shifted(v[1], value.numerator, -ns);
    if (value.denominator) {
        shifted(v[2], value.denominator, -ds); a.divide(out, v[1], v[2]);
    } else a.copy(out, v[1]);
    return ns - ds;
}

} // namespace

void normal_forward(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r,
    bool upper, bool log_output) {
    auto &a = k.a;
    if (Arithmetic::zero(r.second.numerator) || lmmc_decimal_sign(r.second.numerator))
        throw Failure{LMMC_NUMERIC_DOMAIN};
    Values v(a, 9);
    auto xe = normalized_ratio(k, v[0], r.argument);
    auto me = normalized_ratio(k, v[1], r.first);
    const auto se = normalized_ratio(k, v[2], r.second);
    if (Arithmetic::zero(v[0])) xe = me;
    if (Arithmetic::zero(v[1])) me = xe;
    const auto exponent = std::max(xe, me);
    auto align = [&](D *value, std::int64_t shift) {
        if (-shift > k.context.decimal.precision + 32) { a.integer(value, 0); return; }
        a.integer(v[3], shift);
        std::uint32_t flags = 0;
        a.execution.step();
        const int ok = lmmc_decimal_scaleb_q(value, value, v[3], &k.context.decimal, &flags);
        a.check(ok, flags, value);
    };
    align(v[0], xe - exponent); align(v[1], me - exponent);
    a.subtract(v[0], v[0], v[1]); a.divide(v[0], v[0], v[2]);
    const bool negative = lmmc_decimal_sign(v[0]) != 0;
    const bool density = r.operation == LMMC_NUMERIC_DIST_DENSITY;
    if (density) k.log_ratio(v[4], r.second);
    else a.integer(v[4], 0);
    if (Arithmetic::zero(v[0])) {
        if (!density) {
            if (log_output) k.logarithm(out, k.half.get());
            else a.copy(out, k.half.get());
            return;
        }
        a.integer(v[5], 0);
    } else {
        a.abs(v[0], v[0]); k.logarithm(v[0], v[0]);
        a.integer(v[1], exponent - se); a.integer(v[2], 10); k.logarithm(v[2], v[2]);
        a.fma(v[0], v[1], v[2], v[0]);
        k.logarithm(v[3], k.epsilon.get());
        if (density) a.multiply(v[3], v[3], k.half.get());
        if (a.compare(v[0], v[3]) < 0) {
            if (!density) {
                if (log_output) k.logarithm(out, k.half.get());
                else a.copy(out, k.half.get());
                return;
            }
            a.integer(v[5], 0);
        } else {
            // Compare before exponentiating z^2. This bound includes every
            // possible log-scale compensation and the global exponent range.
            a.abs(v[6], v[4]); a.integer(v[7], -LMMC_DECIMAL_MIN_ETINY);
            a.integer(v[8], 3); a.multiply(v[7], v[7], v[8]); a.add(v[6], v[6], v[7]);
            a.multiply(v[6], v[6], k.two.get()); k.logarithm(v[6], v[6]);
            a.multiply(v[5], v[0], k.two.get());
            if (!log_output && a.compare(v[5], v[6]) > 0) {
                if (!density && negative == upper) { a.integer(out, 1); return; }
                throw Failure{LMMC_NUMERIC_RANGE, LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
            }
            if (!density) {
                k.exponential(v[0], v[0]); if (negative) a.negate(v[0], v[0]);
                if (log_output)
                    continuous_log_tail(k, out, LMMC_NUMERIC_DIST_NORMAL, v[0], k.zero.get(), k.one.get(), upper);
                else continuous(k, out, LMMC_NUMERIC_DIST_NORMAL, v[0], k.zero.get(), k.one.get(), false, upper);
                return;
            }
            k.exponential(v[5], v[5]); a.multiply(v[5], v[5], k.half.get());
        }
    }
    k.constant(); a.add(v[5], v[5], v[4]); a.add(v[5], v[5], k.log_root_tau.get());
    a.negate(v[5], v[5]);
    if (log_output) a.copy(out, v[5]);
    else k.exponential(out, v[5]);
}

void normal_affine(Kernel &k, D *out, const D *standardized,
    const lmmc_numeric_distribution_request_t &r) {
    auto &a = k.a;
    if (Arithmetic::zero(r.second.numerator) || lmmc_decimal_sign(r.second.numerator))
        throw Failure{LMMC_NUMERIC_DOMAIN};
    Values v(a, 3);
    auto se = normalized_ratio(k, v[0], r.second);
    auto me = normalized_ratio(k, v[1], r.first);
    a.multiply(v[0], v[0], standardized);
    if (Arithmetic::zero(v[0])) se = me;
    if (Arithmetic::zero(v[1])) me = se;
    const auto exponent = std::max(se, me);
    auto align = [&](D *value, std::int64_t shift) {
        if (-shift > k.context.decimal.precision + 32) { a.integer(value, 0); return; }
        a.integer(v[2], shift);
        std::uint32_t flags = 0;
        a.execution.step();
        const int ok = lmmc_decimal_scaleb_q(value, value, v[2], &k.context.decimal, &flags);
        a.check(ok, flags, value);
    };
    align(v[0], se - exponent); align(v[1], me - exponent);
    a.add(v[0], v[0], v[1]);
    if (Arithmetic::zero(v[0])) { a.integer(out, 0); return; }
    const auto adjusted = certified::ratio_scale({v[0], nullptr}) + exponent;
    const auto etiny = k.context.decimal.emin - k.context.decimal.precision + 1;
    if (adjusted < etiny || adjusted > k.context.decimal.emax)
        throw Failure{LMMC_NUMERIC_RANGE, (adjusted < etiny ? LMMC_DECIMAL_UNDERFLOW : LMMC_DECIMAL_OVERFLOW) |
            LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED};
    a.integer(v[2], exponent);
    std::uint32_t flags = 0;
    a.execution.step();
    const int ok = lmmc_decimal_scaleb_q(out, v[0], v[2], &k.context.decimal, &flags);
    a.check(ok, flags, out);
    if (flags & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
}

namespace {
bool scaled_argument(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r,
    const D *first, const D *second) {
    if (Arithmetic::zero(r.argument.numerator)) return false;
    const auto scale = certified::ratio_scale(r.argument);
    const auto margin = k.context.decimal.precision;
    bool scaled = scale < k.context.decimal.emin + margin || scale > k.context.decimal.emax - margin;
    if (r.distribution == LMMC_NUMERIC_DIST_GAMMA) {
        const auto standardized = scale - certified::ratio_scale({second, nullptr});
        scaled = scaled || standardized < k.context.decimal.emin + margin ||
            standardized > k.context.decimal.emax - margin;
    }
    if (r.distribution == LMMC_NUMERIC_DIST_F)
        scaled = scaled || scale > k.context.decimal.emax -
            std::max<std::int64_t>(0, certified::ratio_scale({first, nullptr})) - margin;
    if (!scaled) return false;
    auto &a = k.a;
    const bool density = r.operation == LMMC_NUMERIC_DIST_DENSITY;
    if (r.distribution == LMMC_NUMERIC_DIST_STUDENT_T) {
        if (scale >= k.context.decimal.emin + margin) return false;
        // |CDF(x)-1/2| <= |x|/sqrt(2*pi); the density's relative
        // central correction is bounded by (df+1)x^2/(2df).
        continuous(k, out, r.distribution, k.zero.get(), first, second, density);
        return true;
    }
    if (lmmc_decimal_sign(r.argument.numerator)) {
        if (r.distribution >= LMMC_NUMERIC_DIST_CHI_SQUARED) { a.integer(out, 0); return true; }
        return false;
    }
    if (r.distribution == LMMC_NUMERIC_DIST_BETA && scale > 0) {
        a.integer(out, density ? 0 : 1); return true;
    }
    Values v(a, 8);
    k.log_ratio(v[0], r.argument);
    if (r.distribution == LMMC_NUMERIC_DIST_GAMMA || r.distribution == LMMC_NUMERIC_DIST_CHI_SQUARED) {
        const D *shape = first, *scale = second;
        if (r.distribution == LMMC_NUMERIC_DIST_CHI_SQUARED) {
            a.multiply(v[1], first, k.half.get()); shape = v[1]; scale = k.two.get();
        }
        k.logarithm(v[2], scale); gamma_log_argument(k, out, v[0], shape, v[2], density);
    } else if (r.distribution == LMMC_NUMERIC_DIST_BETA) {
        beta_log_argument(k, out, v[0], first, second, v[0], density);
    } else if (r.distribution == LMMC_NUMERIC_DIST_F) {
        if (!density) {
            continuous_log_tail(k, v[1], r.distribution, nullptr, first, second, false, nullptr, v[0]);
            k.exponential(out, v[1]);
        } else {
            a.multiply(v[1], first, k.half.get()); a.multiply(v[2], second, k.half.get());
            k.logarithm(v[3], first); k.logarithm(v[4], second);
            a.subtract(v[3], v[3], v[4]); a.add(v[3], v[3], v[0]);
            const bool positive = a.compare(v[3], k.zero.get()) > 0;
            a.abs(v[4], v[3]); a.negate(v[4], v[4]); k.logarithm(v[5], k.epsilon.get());
            if (a.compare(v[4], v[5]) < 0) {
                beta_log_argument(k, out, v[4], positive ? v[2] : v[1], positive ? v[1] : v[2], v[0], true);
            } else {
                k.exponential(v[4], v[4]); a.add(v[5], k.one.get(), v[4]);
                a.divide(v[6], v[4], v[5]); a.divide(v[7], k.one.get(), v[5]);
                beta_kernel(k, v[3], positive ? v[7] : v[6], positive ? v[6] : v[7], v[1], v[2], false);
                a.subtract(v[3], v[3], v[0]); k.exponential(out, v[3]);
            }
        }
    } else return false;
    return true;
}
}

namespace {
void discrete(Kernel &k, D *out, const lmmc_numeric_distribution_request_t &r, const D *p, const D *q) {
    auto &a = k.a;
    Values v(a, 6);
    const bool density = r.operation == LMMC_NUMERIC_DIST_DENSITY;
    a.unsigned_integer(v[0], r.count);
    if (r.distribution == LMMC_NUMERIC_DIST_POISSON) {
        if (Arithmetic::zero(p)) { a.integer(out, !density || !r.count ? 1 : 0); return; }
        if (!density) {
            a.add(v[0], v[0], k.one.get()); gamma_tail(k, out, v[0], p, true); return;
        }
        if (!r.count) a.negate(v[1], p);
        else {
            k.deviance(v[1], v[0], p); k.stirling(v[2], v[0]);
            a.add(v[1], v[1], v[2]);
            k.logarithm(v[2], v[0]); a.multiply(v[2], v[2], k.half.get());
            a.add(v[1], v[1], v[2]); a.add(v[1], v[1], k.log_root_tau.get());
            a.negate(v[1], v[1]);
        }
        k.exponential(out, v[1]); return;
    }
    if (r.count > r.trials || (!density && r.count == r.trials)) {
        a.integer(out, density ? 0 : 1); return;
    }
    if (Arithmetic::zero(p) || Arithmetic::zero(q)) {
        const bool atom = Arithmetic::zero(p) ? r.count == 0 : r.count == r.trials;
        a.integer(out, density ? (atom ? 1 : 0) : (Arithmetic::zero(p) || atom ? 1 : 0)); return;
    }
    a.unsigned_integer(v[1], r.trials);
    a.unsigned_integer(v[2], r.trials - r.count);
    if (!density) {
        a.add(v[0], v[0], k.one.get()); beta_tail(k, out, p, q, v[0], v[2], true); return;
    }
    if (!r.count || r.count == r.trials) {
        k.log_probability(v[3], !r.count ? q : p, !r.count ? p : q);
        a.multiply(v[3], v[3], v[1]);
    } else {
        // C(n,k)=n/(k*(n-k)*B(k,n-k)) shares the stable beta normalization.
        beta_kernel(k, v[3], p, q, v[0], v[2], false);
        k.logarithm(v[4], v[0]); k.logarithm(v[5], v[2]); a.add(v[4], v[4], v[5]);
        k.logarithm(v[5], v[1]); a.subtract(v[4], v[4], v[5]);
        a.subtract(v[3], v[3], v[4]);
    }
    k.exponential(out, v[3]);
}
}
} // namespace lmmc::numeric::distribution

extern "C" lmmc_numeric_result_t lmmc_numeric_distribution_q(
    const lmmc_numeric_distribution_request_t *request, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    using namespace lmmc::numeric::distribution;
    return guarded<lmmc_numeric_result_t>([&] {
        Execution execution(context);
        validate(request, execution);
        const auto &r = *request;
        Decimal complement;
        Kernel k(*context, precision_for(r, execution, complement), r.maximum_iterations);
        auto &a = k.a;
        auto value = a.make();
        std::uint32_t status = 0;
        auto publish = [&] {
            if (r.operation == LMMC_NUMERIC_DIST_CUMULATIVE || r.distribution >= LMMC_NUMERIC_DIST_BINOMIAL)
                k.probability(value.get());
            Arithmetic final(context, status);
            if (r.operation != LMMC_NUMERIC_DIST_QUANTILE) final.round(value.get(), value.get());
            if (status & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW))
                throw Failure{LMMC_NUMERIC_RANGE, status};
            return lmmc_numeric_result_t{LMMC_NUMERIC_OK, status, value.release()};
        };
        if (r.distribution == LMMC_NUMERIC_DIST_NORMAL && r.operation != LMMC_NUMERIC_DIST_QUANTILE) {
            normal_forward(k, value.get(), r);
            return publish();
        }
        if (has_parameter_limits(r, k.context.decimal.precision) &&
            parameter_limits(k, value.get(), r, *context, status)) return publish();
        Values v(a, 5);
        lmmc_numeric_real_view_t other{};
        if (r.operation == LMMC_NUMERIC_DIST_QUANTILE) {
            const D *denominator = r.argument.denominator ? r.argument.denominator : k.one.get();
            if (!complement) a.subtract(v[4], denominator, r.argument.numerator);
            other = {complement ? complement.get() : v[4], denominator};
            if (a.compare(r.argument.numerator, k.zero.get()) <= 0 || a.compare(other.numerator, k.zero.get()) <= 0)
                throw Failure{LMMC_NUMERIC_DOMAIN};
            const auto side = a.compare(other.numerator, r.argument.numerator);
            const bool upper = side < 0;
            const auto tail = certified::ratio_scale(upper ? other : r.argument);
            // Invert algebraic tails in log coordinates before bracketing
            // would consume one iteration per binary exponent.
            const bool two_shapes = r.distribution == LMMC_NUMERIC_DIST_F || r.distribution == LMMC_NUMERIC_DIST_BETA;
            const bool algebraic = r.distribution == LMMC_NUMERIC_DIST_STUDENT_T ? side != 0 :
                (two_shapes || (!upper && r.distribution != LMMC_NUMERIC_DIST_NORMAL));
            const auto shape = two_shapes && upper ? r.second : r.first;
            if (tail < k.context.decimal.emin + k.context.decimal.precision ||
                (algebraic && (tail < -k.target || certified::ratio_scale(shape) < -1))) {
                if (r.distribution != LMMC_NUMERIC_DIST_NORMAL &&
                    a.compare(r.first.numerator, k.zero.get()) <= 0)
                    throw Failure{LMMC_NUMERIC_DOMAIN};
                if (r.distribution != LMMC_NUMERIC_DIST_STUDENT_T &&
                    r.distribution != LMMC_NUMERIC_DIST_CHI_SQUARED &&
                    a.compare(r.second.numerator, k.zero.get()) <= 0)
                    throw Failure{LMMC_NUMERIC_DOMAIN};
                k.log_ratio(v[3], upper ? other : r.argument);
                log_quantile(k, value.get(), r, v[3], upper, *context, status);
                return publish();
            }
        }
        k.ratio(v[0], r.first);
        const bool paired = r.distribution == LMMC_NUMERIC_DIST_NORMAL || r.distribution == LMMC_NUMERIC_DIST_F ||
            r.distribution == LMMC_NUMERIC_DIST_GAMMA || r.distribution == LMMC_NUMERIC_DIST_BETA;
        if (paired) {
            k.ratio(v[1], r.second);
            if (a.compare(v[1], k.zero.get()) <= 0) throw Failure{LMMC_NUMERIC_DOMAIN};
        }
        const int first_sign = a.compare(v[0], k.zero.get());
        if (r.distribution == LMMC_NUMERIC_DIST_BINOMIAL) {
            k.complement(v[2], r.first);
            if (first_sign < 0 || a.compare(v[2], k.zero.get()) < 0) throw Failure{LMMC_NUMERIC_DOMAIN};
        } else if (r.distribution == LMMC_NUMERIC_DIST_POISSON) {
            if (first_sign < 0) throw Failure{LMMC_NUMERIC_DOMAIN};
        } else if (r.distribution != LMMC_NUMERIC_DIST_NORMAL && first_sign <= 0) throw Failure{LMMC_NUMERIC_DOMAIN};
        if (r.distribution >= LMMC_NUMERIC_DIST_BINOMIAL) discrete(k, value.get(), r, v[0], v[2]);
        else {
            if (r.operation == LMMC_NUMERIC_DIST_QUANTILE) {
                quantile(k, value.get(), r.distribution, r.argument, other, v[0], v[1], *context, status);
            } else if (!scaled_argument(k, value.get(), r, v[0], v[1])) {
                k.ratio(v[3], r.argument);
                if (r.distribution == LMMC_NUMERIC_DIST_BETA) k.complement(v[4], r.argument);
                continuous(k, value.get(), r.distribution, v[3], v[0], v[1],
                    r.operation == LMMC_NUMERIC_DIST_DENSITY, false,
                    r.distribution == LMMC_NUMERIC_DIST_BETA ? v[4] : nullptr);
            }
        }
        return publish();
    });
}
