#include "statistics_internal.hpp"

namespace lmmc::numeric::statistics {

std::size_t extent(std::size_t count, std::size_t width) {
    if (width && count > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / width)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return count * width;
}
std::size_t digits(std::size_t count) {
    std::size_t result = 1;
    while (count >= 10) { ++result; count /= 10; }
    return result;
}
void Exact::work(const D *a, const D *b, bool product) {
    const auto da = lmmc_decimal_digits(a), db = lmmc_decimal_digits(b);
    execution.step(product ? extent(1 + da / 19, 1 + db / 19) : std::max(da, db));
}
void Exact::exact() const {
    if (status_ & (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT, status_};
}
void Exact::copy(D *out, const D *value) {
    execution.step(lmmc_decimal_digits(value));
    Arithmetic::copy(out, value);
}
int Exact::compare(const D *a, const D *b) {
    work(a, b, false);
    return Arithmetic::compare(a, b);
}
void Exact::add(D *out, const D *a, const D *b) {
    work(a, b, false); Arithmetic::add(out, a, b); exact();
}
void Exact::subtract(D *out, const D *a, const D *b) {
    work(a, b, false); Arithmetic::subtract(out, a, b); exact();
}
void Exact::multiply(D *out, const D *a, const D *b) {
    work(a, b, true); Arithmetic::multiply(out, a, b); exact();
}
void Exact::divide(D *out, const D *a, const D *b) {
    work(a, b, true); Arithmetic::divide(out, a, b); exact();
}
void Exact::shift(D *out, const D *value, std::int64_t exponent, D *scratch) {
    if (zero(value)) { integer(out, 0); return; }
    if (!exponent) { copy(out, value); return; }
    integer(scratch, exponent);
    execution.step(lmmc_decimal_digits(value));
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_scaleb_q(out, value, scratch, &context().decimal, &flags);
    check(ok, flags, out);
    exact();
}

Column::Column(Arithmetic &a, Inputs values, std::size_t size, std::size_t step)
    : input(values), count(size), stride(step) {
    extent(extent(size, step), sizeof(View));
    if (!values || !size || !step) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    std::vector<const D *, Allocator<const D *>> denominators{Allocator<const D *>(a.context().allocator)};
    bool nonzero = false;
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = input[i * stride];
        validate_view(value, a.execution);
        if (Arithmetic::zero(value.numerator)) continue;
        std::int64_t adjusted = 0;
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_adjusted_exponent_q(&adjusted, value.numerator, &flags);
        decimal_checked(ok, flags);
        const auto exponent = lmmc_decimal_exponent(value.numerator);
        if (!nonzero) { low = exponent; high = adjusted + 1; nonzero = true; }
        else { low = std::min(low, exponent); high = std::max(high, adjusted + 1); }
        if (value.denominator) {
            a.execution.step();
            denominators.push_back(value.denominator);
        }
    }
    const auto compare = [&](const D *x, const D *y) {
        a.execution.step(std::max(lmmc_decimal_digits(x), lmmc_decimal_digits(y)));
        return a.compare(x, y);
    };
    std::sort(denominators.begin(), denominators.end(), [&](const D *x, const D *y) { return compare(x, y) < 0; });
    denominators.erase(std::unique(denominators.begin(), denominators.end(),
        [&](const D *x, const D *y) { return compare(x, y) == 0; }), denominators.end());
    if (denominators.empty()) return;
    auto policy = a.context();
    policy.decimal.precision = 1;
    policy.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    policy.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    policy.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    policy.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    std::uint32_t working_status = 0;
    Exact arithmetic(&policy, working_status);
    common_denominator = arithmetic.make();
    arithmetic.integer(common_denominator.get(), 1);
    auto quotient = arithmetic.make();
    auto integer_digits = [](const D *value) {
        std::int64_t adjusted = 0;
        std::uint32_t flags = 0;
        const auto ok = lmmc_decimal_adjusted_exponent_q(&adjusted, value, &flags);
        decimal_checked(ok, flags);
        if (adjusted >= LMMC_DECIMAL_MAX_PRECISION) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        return static_cast<std::size_t>(adjusted + 1);
    };
    auto precision = [&](std::size_t size) {
        if (size > static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION))
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        arithmetic.execution.digits(size);
        policy.decimal.precision = static_cast<std::int64_t>(size);
    };
    for (const auto *denominator : denominators) {
        const auto width = integer_digits(denominator);
        precision(std::max(integer_digits(common_denominator.get()), width));
        auto divisor = positive_gcd(common_denominator.get(), denominator, arithmetic.execution);
        // LCM clears each denominator while retaining shared factors once.
        arithmetic.divide(quotient.get(), common_denominator.get(), divisor.get());
        precision(integer_digits(quotient.get()) + width);
        arithmetic.multiply(common_denominator.get(), quotient.get(), denominator);
    }
    denominator_digits = integer_digits(common_denominator.get());
}
std::size_t Column::width() const {
    const auto span = static_cast<std::uint64_t>(high - low);
    if (span > static_cast<std::uint64_t>(LMMC_DECIMAL_MAX_PRECISION) - denominator_digits)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return static_cast<std::size_t>(span) + denominator_digits;
}
void Column::denominator(Exact &a, D *out) const {
    if (common_denominator) a.copy(out, common_denominator.get());
    else a.integer(out, 1);
}
const D *Column::value(Exact &a, std::size_t i, const D *denominator, D *out, D *factor) const {
    const auto value = input[i * stride];
    if (Arithmetic::zero(value.numerator)) return value.numerator;
    const D *numerator = value.numerator;
    if (scale) { a.shift(out, numerator, -scale, factor); numerator = out; }
    if (!common_denominator) return numerator;
    if (value.denominator) a.divide(factor, denominator, value.denominator);
    else a.copy(factor, denominator);
    a.multiply(out, numerator, factor);
    return out;
}
lmmc_numeric_context_t working_context(const lmmc_numeric_context_t &context,
    std::size_t width, std::size_t count, unsigned degree) {
    const auto extra = 2 * digits(count) + 8;
    if (width > static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION) - extra)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    const auto precision = extent(width + extra, degree);
    if (precision > static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    auto policy = context;
    policy.decimal.precision = static_cast<std::int64_t>(precision);
    policy.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    policy.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    policy.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    policy.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    Execution(&policy).digits(precision);
    return policy;
}
void sum(Exact &a, const Column &column, const D *denominator, D *out, Values &scratch) {
    a.integer(out, 0);
    for (std::size_t i = 0; i < column.count; ++i) {
        const auto *value = column.value(a, i, denominator, scratch[0], scratch[2]);
        if (!Arithmetic::zero(value)) a.add(out, out, value);
    }
}
void moment(Exact &a, const Column &x, const Column &y, const D *dx, const D *dy,
    const D *sx, const D *sy, const D *count, D *out, Values &scratch) {
    a.integer(out, 0);
    for (std::size_t i = 0; i < x.count; ++i) {
        const auto *vx = x.value(a, i, dx, scratch[0], scratch[2]);
        const auto *vy = &x == &y ? vx : y.value(a, i, dy, scratch[1], scratch[2]);
        if (Arithmetic::zero(vx) || Arithmetic::zero(vy)) continue;
        a.multiply(scratch[3], vx, vy);
        a.add(out, out, scratch[3]);
    }
    // n*sum(x*y)-sum(x)*sum(y) is the exact centered cross moment times n.
    a.multiply(out, out, count);
    a.multiply(scratch[3], sx, sy);
    a.subtract(out, out, scratch[3]);
}
std::uint32_t rational_into(Exact &a, D *out, const D *numerator, const D *denominator,
    const lmmc_numeric_context_t *context, std::int64_t scale, Values &scratch) {
    const D *nn = numerator, *dd = denominator;
    if (scale && !Arithmetic::zero(numerator)) {
        const auto exponent = lmmc_decimal_exponent(denominator);
        const auto adjusted = exponent + static_cast<std::int64_t>(lmmc_decimal_digits(denominator)) - 1;
        const auto bottom = a.context().decimal.emin - a.context().decimal.precision + 1;
        const auto ds = std::clamp(-scale, bottom - exponent, LMMC_DECIMAL_MAX_EMAX - adjusted);
        if (ds) { a.shift(scratch[0], denominator, ds, scratch[2]); dd = scratch[0]; }
        if (scale + ds) { a.shift(scratch[1], numerator, scale + ds, scratch[2]); nn = scratch[1]; }
    }
    std::uint32_t status = 0;
    Arithmetic output(context, status);
    output.execution.step(extent(1 + lmmc_decimal_digits(nn) / 19, 1 + lmmc_decimal_digits(dd) / 19));
    output.divide(out, nn, dd);
    if (status & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, status};
    return status;
}

lmmc_numeric_result_t publish(Exact &a, const D *numerator, const D *denominator,
    bool radical, bool negative, const lmmc_numeric_context_t *context, std::int64_t scale) {
    Decimal n, d, shift;
    const D *nn = numerator, *dd = denominator;
    if (Arithmetic::zero(numerator)) scale = 0;
    if (!radical) {
        Values scratch(a, scale ? 3 : 0);
        auto value = a.make();
        const auto status = rational_into(a, value.get(), numerator, denominator, context, scale, scratch);
        return {LMMC_NUMERIC_OK, status, value.release()};
    }
    // Translate the final exponent policy before the root, so a variance need
    // never fit the caller's range. Clamp the scale to keep that policy valid.
    auto policy = *context;
    const auto translated = std::clamp(scale, context->decimal.emin, context->decimal.emax);
    policy.decimal.emax = std::min(LMMC_DECIMAL_MAX_EMAX, context->decimal.emax - translated);
    policy.decimal.emin = std::max(LMMC_DECIMAL_MIN_EMIN, context->decimal.emin - translated);
    const auto exponent = lmmc_decimal_exponent(denominator);
    const auto ns = 2 * (scale - translated) - exponent;
    if (ns || exponent || translated) shift = a.make();
    if (ns) { n = a.make(); a.shift(n.get(), numerator, ns, shift.get()); nn = n.get(); }
    if (exponent) { d = a.make(); a.shift(d.get(), denominator, -exponent, shift.get()); dd = d.get(); }
    if (negative) {
        if (policy.decimal.round == LMMC_DECIMAL_ROUND_FLOOR) policy.decimal.round = LMMC_DECIMAL_ROUND_CEILING;
        else if (policy.decimal.round == LMMC_DECIMAL_ROUND_CEILING) policy.decimal.round = LMMC_DECIMAL_ROUND_FLOOR;
    }
    auto result = lmmc_numeric_real_q(LMMC_NUMERIC_SQRT, {nn, dd}, &policy);
    Decimal value(result.value);
    if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
    if (negative) a.negate(value.get(), value.get());
    if (translated) {
        // The translated root has already rounded to the final quantum.
        std::uint32_t status = 0;
        Arithmetic output(context, status);
        auto scaling = context->decimal;
        scaling.emax = LMMC_DECIMAL_MAX_EMAX;
        scaling.emin = LMMC_DECIMAL_MIN_EMIN;
        scaling.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
        a.integer(shift.get(), translated);
        output.execution.step(lmmc_decimal_digits(value.get()));
        const auto ok = lmmc_decimal_scaleb_q(value.get(), value.get(), shift.get(), &scaling, &status);
        output.check(ok, status, value.get());
        output.round(value.get(), value.get());
        if (status & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, status};
        result.status |= status;
    }
    result.value = value.release();
    return result;
}
} // namespace lmmc::numeric::statistics
