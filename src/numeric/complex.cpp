#include "complex_exact.hpp"
#include "decimal_arithmetic.hpp"

#include <lmmc/decimal_arithmetic.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_digits.h>
#include <lmmc/decimal_integer.h>
#include <lmmc/decimal_quantum.h>

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

namespace lmmc::numeric {
namespace {

[[noreturn]] void resource() { throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT}; }

std::size_t sum_size(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) resource();
    return a + b;
}

void final_result(int ok, std::uint32_t status) {
    decimal_checked(ok, status);
    if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
        throw Failure{LMMC_NUMERIC_RANGE, status};
}

struct complex_ops {
    enum class op { Add, Subtract, Multiply, Divide };

    static Decimal make(Execution &execution) { return execution.make(); }

    static lmmc_decimal_context_t exact_context(std::size_t digits, Execution &execution) {
        execution.digits(digits);
        if (digits > static_cast<std::uint64_t>(LMMC_DECIMAL_MAX_PRECISION)) resource();
        lmmc_decimal_context_t context;
        lmmc_decimal_context_init(&context, static_cast<std::int64_t>(std::max<std::size_t>(1, digits)));
        return context;
    }

    static lmmc_decimal_context_t working_context(std::int64_t precision, Execution &execution) {
        execution.digits(static_cast<std::size_t>(precision));
        return execution.context().decimal;
    }

    static Decimal small(std::int64_t value, Execution &execution) {
        auto result = make(execution);
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_set_i64_exact_q(result.get(), value, &status);
        decimal_checked(ok, status);
        return result;
    }

    static Decimal copy(const lmmc_decimal_t *value, Execution &execution) {
        auto result = make(execution);
        execution.step(lmmc_decimal_digits(value));
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_copy_q(result.get(), value, &status);
        decimal_checked(ok, status);
        return result;
    }

    static Decimal negative(const lmmc_decimal_t *value, Execution &execution) {
        auto result = make(execution);
        execution.step(lmmc_decimal_digits(value));
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_copy_negate_q(result.get(), value, &status);
        decimal_checked(ok, status);
        return result;
    }

    static Decimal parse(std::string_view text, Execution &execution) {
        execution.step(text.size());
        std::size_t digits = 0;
        for (char c : text) {
            if (c == 'e' || c == 'E') break;
            if (c >= '0' && c <= '9') ++digits;
        }
        execution.digits(digits);
        auto result = make(execution);
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_set_text_exact_q(result.get(), text.data(), text.size(), &status);
        decimal_checked(ok, status);
        execution.coefficient(result.get());
        return result;
    }

    static std::string text(const lmmc_decimal_t *value, Execution &execution) {
        execution.step(lmmc_decimal_digits(value));
        std::uint32_t status = 0;
        const auto *allocator = &execution.context().allocator;
        char *raw = lmmc_decimal_to_scientific(value, 1, allocator, &status);
        decimal_checked(raw != nullptr, status);
        struct buffer {
            char *data;
            const lmmc_decimal_allocator_t *allocator;
            ~buffer() { lmmc_decimal_buffer_free(data, allocator); }
        } buffer{raw, allocator};
        return std::string(raw);
    }

    static Decimal binary(const lmmc_decimal_t *a, const lmmc_decimal_t *b, op op, Execution &execution) {
        const auto da = lmmc_decimal_digits(a), db = lmmc_decimal_digits(b);
        const auto digits = op == op::Multiply ? sum_size(da, db) : sum_size(std::max(da, db), 1);
        auto context = exact_context(digits, execution);
        if (db > std::numeric_limits<std::size_t>::max() / da) resource();
        execution.step(op == op::Add || op == op::Subtract ? digits : da * db);
        auto result = make(execution);
        std::uint32_t status = 0;
        int ok;
        switch (op) {
        case op::Add: ok = lmmc_decimal_add_q(result.get(), a, b, &context, &status); break;
        case op::Subtract: ok = lmmc_decimal_subtract_q(result.get(), a, b, &context, &status); break;
        case op::Multiply: ok = lmmc_decimal_multiply_q(result.get(), a, b, &context, &status); break;
        case op::Divide: ok = lmmc_decimal_divint_q(result.get(), a, b, &context, &status); break;
        default: throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT};
        }
        decimal_checked(ok, status);
        if (status & LMMC_DECIMAL_INEXACT) throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT, status};
        execution.coefficient(result.get());
        return result;
    }

    static int order(const lmmc_decimal_t *a, const lmmc_decimal_t *b, Execution &execution) {
        execution.step(std::max(lmmc_decimal_digits(a), lmmc_decimal_digits(b)));
        std::uint32_t status = 0;
        int result = 0;
        const int ok = lmmc_decimal_order_q(&result, a, b, &status);
        decimal_checked(ok, status);
        return result;
    }

    // Separate powers of ten from coefficients: compact exponents do not
    // consume the integer budget, including in exact quotient comparisons.
    struct decimal_term { Decimal coefficient; std::int64_t exponent = 0; };
    using Sum = std::array<decimal_term, 2>;

    static decimal_term term(const lmmc_decimal_t *value, Execution &execution) {
        auto str = text(value, execution);
        const auto e = str.find_first_of("Ee");
        if (e != std::string::npos) str.resize(e);
        str.erase(std::remove(str.begin(), str.end(), '.'), str.end());
        return {parse(str, execution), lmmc_decimal_exponent(value)};
    }

    static decimal_term product(const decimal_term &a, const decimal_term &b, Execution &execution) {
        return {binary(a.coefficient.get(), b.coefficient.get(), op::Multiply, execution),
                a.exponent + b.exponent};
    }

    static std::int64_t adjusted(const decimal_term &value) {
        return value.exponent + static_cast<std::int64_t>(lmmc_decimal_digits(value.coefficient.get())) - 1;
    }

    static Decimal shifted(const decimal_term &value, std::int64_t exponent, Execution &execution) {
        return parse(text(value.coefficient.get(), execution) + "E" + std::to_string(exponent), execution);
    }

    static void intermediate(int ok, std::uint32_t status, Execution &) {
        decimal_checked(ok, status);
    }

    static bool equal_ratio(const Sum &n, const Sum &d, const lmmc_decimal_t *candidate,
                            Execution &execution) {
        const auto c = term(candidate, execution);
        std::array<decimal_term, 4> terms{{
            {copy(n[0].coefficient.get(), execution), n[0].exponent},
            {copy(n[1].coefficient.get(), execution), n[1].exponent},
            product(d[0], c, execution), product(d[1], c, execution)}};
        terms[2].coefficient = negative(terms[2].coefficient.get(), execution);
        terms[3].coefficient = negative(terms[3].coefficient.get(), execution);
        std::sort(terms.begin(), terms.end(), [](const decimal_term &a, const decimal_term &b) {
            if (lmmc_decimal_is_zero(a.coefficient.get())) return false;
            if (lmmc_decimal_is_zero(b.coefficient.get())) return true;
            return adjusted(a) > adjusted(b);
        });
        auto accumulator = std::move(terms[0]);
        for (std::size_t i = 1; i != terms.size(); ++i) {
            if (lmmc_decimal_is_zero(terms[i].coefficient.get())) continue;
            if (lmmc_decimal_is_zero(accumulator.coefficient.get())) {
                accumulator = std::move(terms[i]);
                continue;
            }
            const auto top = std::max(adjusted(accumulator), adjusted(terms[i]));
            // Three remaining terms cannot cancel a two-decade lead.
            if (adjusted(accumulator) > adjusted(terms[i]) + 1) return false;
            const auto exponent = std::min(accumulator.exponent, terms[i].exponent);
            const auto digits = static_cast<std::size_t>(top - exponent + 2);
            auto context = exact_context(digits, execution);
            auto a = shifted(accumulator, accumulator.exponent - exponent, execution);
            auto b = shifted(terms[i], terms[i].exponent - exponent, execution);
            execution.step(digits);
            std::uint32_t status = 0;
            const int ok = lmmc_decimal_add_q(a.get(), a.get(), b.get(), &context, &status);
            intermediate(ok, status, execution);
            accumulator = {std::move(a), exponent};
        }
        return lmmc_decimal_is_zero(accumulator.coefficient.get()) != 0;
    }

    static std::int64_t sum_scale(const Sum &sum) {
        if (lmmc_decimal_is_zero(sum[0].coefficient.get())) return adjusted(sum[1]);
        if (lmmc_decimal_is_zero(sum[1].coefficient.get())) return adjusted(sum[0]);
        return std::max(adjusted(sum[0]), adjusted(sum[1]));
    }

    static Decimal sum_bound(const Sum &sum, std::int64_t scale,
                             const lmmc_decimal_context_t &context, Execution &execution) {
        std::array<Decimal, 2> inputs;
        for (std::size_t i = 0; i != 2; ++i) {
            const auto &item = sum[i];
            const auto cutoff = -context.precision - 4;
            if (lmmc_decimal_is_zero(item.coefficient.get())) {
                inputs[i] = copy(item.coefficient.get(), execution);
            } else if (adjusted(item) < scale + cutoff) {
                const bool sign = lmmc_decimal_sign(item.coefficient.get()) != 0;
                const bool outward = sign ? context.round == LMMC_DECIMAL_ROUND_FLOOR :
                    context.round == LMMC_DECIMAL_ROUND_CEILING;
                inputs[i] = parse(outward ? (sign ? "-1E" : "1E") + std::to_string(cutoff) :
                    (sign ? "-0" : "0"), execution);
            } else {
                inputs[i] = shifted(item, item.exponent - scale, execution);
            }
        }
        auto result = make(execution);
        execution.step(sum_size(static_cast<std::size_t>(context.precision),
            sum_size(lmmc_decimal_digits(inputs[0].get()), lmmc_decimal_digits(inputs[1].get()))));
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_add_q(result.get(), inputs[0].get(), inputs[1].get(), &context, &status);
        intermediate(ok, status, execution);
        return result;
    }

    static Decimal quotient_bound(const lmmc_decimal_t *n, const lmmc_decimal_t *d,
                                  const lmmc_decimal_context_t &context, Execution &execution) {
        const auto digits = sum_size(static_cast<std::size_t>(context.precision),
            sum_size(lmmc_decimal_digits(n), lmmc_decimal_digits(d)));
        if (digits > std::numeric_limits<std::size_t>::max() / digits) resource();
        execution.step(digits * digits);
        auto result = make(execution);
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_divide_q(result.get(), n, d, &context, &status);
        intermediate(ok, status, execution);
        return result;
    }

    static Decimal finish_scaled(const lmmc_decimal_t *value, std::int64_t scale, int direction,
                                 const lmmc_decimal_context_t &context, std::uint32_t &status,
                                 Execution &execution) {
        auto scaling = exact_context(std::max(static_cast<std::size_t>(context.precision),
            lmmc_decimal_digits(value)), execution);
        scaling.round = direction;
        const auto limit = 2 * (scaling.emax + scaling.precision);
        auto count = small(std::clamp(scale, -limit, limit), execution);
        auto result = make(execution);
        execution.step(lmmc_decimal_digits(value));
        int ok = lmmc_decimal_scaleb_q(result.get(), value, count.get(), &scaling, &status);
        decimal_checked(ok, status);
        ok = lmmc_decimal_finalize_q(result.get(), result.get(), &context, &status);
        decimal_checked(ok, status);
        return result;
    }

    static Decimal rounded_ratio(const Sum &n, const Sum &d, std::int64_t precision,
                                 std::uint32_t &final_status, Execution &execution) {
        auto context = working_context(precision, execution);
        auto zero = small(0, execution);
        if (equal_ratio(n, d, zero.get(), execution)) {
            const bool same_zero_sign = lmmc_decimal_is_zero(n[0].coefficient.get()) &&
                lmmc_decimal_is_zero(n[1].coefficient.get()) &&
                lmmc_decimal_sign(n[0].coefficient.get()) == lmmc_decimal_sign(n[1].coefficient.get());
            if (same_zero_sign ? lmmc_decimal_sign(n[0].coefficient.get()) != 0 :
                context.round == LMMC_DECIMAL_ROUND_FLOOR)
                zero = negative(zero.get(), execution);
            execution.coefficient(zero.get());
            return zero;
        }
        const auto ns = sum_scale(n), ds = sum_scale(d);
        auto work = sum_size(static_cast<std::size_t>(precision), 4);
        for (;;) {
            auto down = exact_context(work, execution), up = down;
            down.round = LMMC_DECIMAL_ROUND_FLOOR;
            up.round = LMMC_DECIMAL_ROUND_CEILING;
            auto nl = sum_bound(n, ns, down, execution), nh = sum_bound(n, ns, up, execution);
            auto dl = sum_bound(d, ds, down, execution), dh = sum_bound(d, ds, up, execution);
            const auto *ld = lmmc_decimal_sign(nl.get()) ? dl.get() : dh.get();
            const auto *hd = lmmc_decimal_sign(nh.get()) ? dh.get() : dl.get();
            auto lo = quotient_bound(nl.get(), ld, down, execution);
            auto hi = quotient_bound(nh.get(), hd, up, execution);
            std::uint32_t ls = 0, hs = 0;
            auto lower = finish_scaled(lo.get(), ns - ds, down.round, context, ls, execution);
            auto upper = finish_scaled(hi.get(), ns - ds, up.round, context, hs, execution);
            const bool lower_finite = lmmc_decimal_kind(lower.get()) == LMMC_DECIMAL_FINITE;
            const bool upper_finite = lmmc_decimal_kind(upper.get()) == LMMC_DECIMAL_FINITE;
            const bool same_sign = lmmc_decimal_sign(lower.get()) == lmmc_decimal_sign(upper.get());
            if (!lower_finite && !upper_finite && same_sign)
                final_result(1, ls | hs);
            const bool same = lower_finite && upper_finite && same_sign &&
                !((ls ^ hs) & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW)) &&
                order(lower.get(), upper.get(), execution) == 0;
            const bool lower_exact = lower_finite && equal_ratio(n, d, lower.get(), execution);
            if (same || lower_exact) {
                auto status = (ls | hs) & (LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_CLAMPED);
                if (!lower_exact)
                    status |= LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_ROUNDED |
                        ((ls | hs) & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW));
                final_result(1, status);
                final_status |= status;
                execution.coefficient(lower.get());
                return lower;
            }
            if (upper_finite && equal_ratio(n, d, upper.get(), execution)) {
                final_status |= hs & (LMMC_DECIMAL_SUBNORMAL | LMMC_DECIMAL_CLAMPED);
                execution.coefficient(upper.get());
                return upper;
            }
            if (same_sign && (ls & hs & (LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_OVERFLOW)))
                final_result(1, ls | hs);
            if (!lower_finite || !upper_finite) {
                work = sum_size(work, std::max<std::size_t>(8, work / 2));
                continue;
            }
            // Exact ties need an algebraic check, not ever more guard digits.
            auto midpoint_context = exact_context(sum_size(work, 2), execution);
            auto lower_term = term(lower.get(), execution), upper_term = term(upper.get(), execution);
            const auto exponent = std::min(lower_term.exponent, upper_term.exponent);
            auto midpoint = shifted(lower_term, lower_term.exponent - exponent, execution);
            auto right = shifted(upper_term, upper_term.exponent - exponent, execution);
            auto two = small(2, execution);
            execution.step(work);
            std::uint32_t status = 0;
            int ok = lmmc_decimal_add_q(midpoint.get(), midpoint.get(), right.get(), &midpoint_context, &status);
            intermediate(ok, status, execution);
            status = 0;
            ok = lmmc_decimal_divide_q(midpoint.get(), midpoint.get(), two.get(), &midpoint_context, &status);
            intermediate(ok, status, execution);
            auto midpoint_term = term(midpoint.get(), execution);
            midpoint = shifted(midpoint_term, midpoint_term.exponent + exponent, execution);
            if (equal_ratio(n, d, midpoint.get(), execution)) {
                status = 0;
                ok = lmmc_decimal_finalize_q(midpoint.get(), midpoint.get(), &context, &status);
                final_result(ok, status);
                final_status |= status;
                execution.coefficient(midpoint.get());
                return midpoint;
            }
            work = sum_size(work, std::max<std::size_t>(8, work / 2));
        }
    }

    static std::array<Decimal, 2> arithmetic(const std::array<lmmc_numeric_real_view_t, 4> &inputs,
                                            op op, std::uint32_t &status, Execution &execution) {
        const auto precision = execution.context().decimal.precision;
        execution.digits(static_cast<std::size_t>(precision));
        for (const auto input : inputs) validate_view(input, execution);
        if (op == op::Divide && lmmc_decimal_is_zero(inputs[2].numerator) &&
            lmmc_decimal_is_zero(inputs[3].numerator))
            throw Failure{LMMC_NUMERIC_DOMAIN, LMMC_DECIMAL_DIVISION_BY_ZERO};
        const bool fractions = std::any_of(inputs.begin(), inputs.end(),
            [](lmmc_numeric_real_view_t input) { return input.denominator != nullptr; });
        const auto &context = execution.context().decimal;
        if (!fractions && (op == op::Add || op == op::Subtract)) {
            const auto component = [&](std::size_t a, std::size_t b) {
                auto result = make(execution);
                execution.step(sum_size(static_cast<std::size_t>(precision),
                    sum_size(lmmc_decimal_digits(inputs[a].numerator), lmmc_decimal_digits(inputs[b].numerator))));
                std::uint32_t flags = 0;
                const int ok = op == op::Add ?
                    lmmc_decimal_add_q(result.get(), inputs[a].numerator, inputs[b].numerator, &context, &flags) :
                    lmmc_decimal_subtract_q(result.get(), inputs[a].numerator, inputs[b].numerator, &context, &flags);
                final_result(ok, flags);
                status |= flags;
                execution.coefficient(result.get());
                return result;
            };
            return {component(0, 2), component(1, 3)};
        }
        if (!fractions && op == op::Multiply) {
            const auto fused = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d, int subtract) {
                auto result = make(execution);
                const auto da = lmmc_decimal_digits(inputs[a].numerator), db = lmmc_decimal_digits(inputs[b].numerator);
                const auto dc = lmmc_decimal_digits(inputs[c].numerator), dd = lmmc_decimal_digits(inputs[d].numerator);
                execution.digits(std::max(sum_size(da, db), sum_size(dc, dd)));
                if (db > std::numeric_limits<std::size_t>::max() / da ||
                    dd > std::numeric_limits<std::size_t>::max() / dc) resource();
                execution.step(sum_size(sum_size(da * db, dc * dd), static_cast<std::size_t>(precision)));
                std::uint32_t flags = 0;
                const int ok = lmmc_decimal_sum_products_q(result.get(), inputs[a].numerator, inputs[b].numerator,
                    inputs[c].numerator, inputs[d].numerator, subtract, &context, &flags);
                final_result(ok, flags);
                status |= flags;
                execution.coefficient(result.get());
                return result;
            };
            return {fused(0, 2, 1, 3, 1), fused(0, 3, 1, 2, 0)};
        }
        std::array<decimal_term, 4> values{{term(inputs[0].numerator, execution), term(inputs[1].numerator, execution),
                                   term(inputs[2].numerator, execution), term(inputs[3].numerator, execution)}};
        auto common = small(1, execution);
        if (fractions) {
            std::array<Decimal, 4> denominators;
            for (std::size_t i = 0; i != 4; ++i) {
                if (!inputs[i].denominator) continue;
                auto denominator = term(inputs[i].denominator, execution);
                values[i].exponent -= denominator.exponent;
                denominators[i] = std::move(denominator.coefficient);
                auto divisor = positive_gcd(common.get(), denominators[i].get(), execution);
                common = binary(common.get(), divisor.get(), op::Divide, execution);
                common = binary(common.get(), denominators[i].get(), op::Multiply, execution);
            }
            for (std::size_t i = 0; i != 4; ++i) {
                auto factor = denominators[i] ?
                    binary(common.get(), denominators[i].get(), op::Divide, execution) : copy(common.get(), execution);
                values[i].coefficient = binary(values[i].coefficient.get(), factor.get(), op::Multiply, execution);
            }
        }
        const auto clone = [&](std::size_t i) -> decimal_term {
            return {copy(values[i].coefficient.get(), execution), values[i].exponent};
        };
        Sum denominator{{{std::move(common), 0}, {small(0, execution), 0}}};
        Sum real, imag;
        if (op == op::Add || op == op::Subtract) {
            real = {clone(0), clone(2)};
            imag = {clone(1), clone(3)};
            if (op == op::Subtract) {
                real[1].coefficient = negative(real[1].coefficient.get(), execution);
                imag[1].coefficient = negative(imag[1].coefficient.get(), execution);
            }
        } else {
            real = {product(values[0], values[2], execution), product(values[1], values[3], execution)};
            imag = {product(values[1], values[2], execution), product(values[0], values[3], execution)};
            if (op == op::Multiply) {
                real[1].coefficient = negative(real[1].coefficient.get(), execution);
                denominator[0] = product(denominator[0], denominator[0], execution);
            } else {
                imag[1].coefficient = negative(imag[1].coefficient.get(), execution);
                denominator = {product(values[2], values[2], execution), product(values[3], values[3], execution)};
            }
        }
        return {rounded_ratio(real, denominator, precision, status, execution),
                rounded_ratio(imag, denominator, precision, status, execution)};
    }
};

} // namespace

bool exact_linear_square_zero(lmmc_numeric_real_view_t real,
    lmmc_numeric_real_view_t imaginary, std::int64_t multiplier, Execution &execution) {
    using Ops = complex_ops;
    auto one = Ops::small(1, execution);
    auto x = Ops::term(real.numerator, execution), y = Ops::term(imaginary.numerator, execution);
    auto xd = Ops::term(real.denominator ? real.denominator : one.get(), execution);
    auto yd = Ops::term(imaginary.denominator ? imaginary.denominator : one.get(), execution);
    auto linear = Ops::product(x, Ops::product(yd, yd, execution), execution);
    auto factor = Ops::small(multiplier, execution);
    linear.coefficient = Ops::binary(linear.coefficient.get(), factor.get(), Ops::op::Multiply, execution);
    auto square = Ops::product(Ops::product(y, y, execution), xd, execution);
    Ops::Sum left{{std::move(linear), std::move(square)}};
    Ops::Sum right{{{Ops::small(0, execution), 0}, {Ops::small(0, execution), 0}}};
    return Ops::equal_ratio(left, right, one.get(), execution);
}

bool exact_complex_component(lmmc_numeric_function_t function,
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_decimal_t *candidate, bool imaginary_component, Execution &execution, std::int64_t scale) {
    using Ops = complex_ops;
    auto one = Ops::small(1, execution);
    auto x = Ops::term(real.numerator, execution);
    auto y = Ops::term(imaginary.numerator, execution);
    auto xd = Ops::term(real.denominator ? real.denominator : one.get(), execution);
    auto yd = Ops::term(imaginary.denominator ? imaginary.denominator : one.get(), execution);
    auto c = Ops::term(candidate, execution);
    c.exponent += scale;
    Ops::Sum left, right;
    if (function == LMMC_NUMERIC_LOG1P) {
        if (!lmmc_decimal_is_zero(candidate) || imaginary_component) return false;
        // |1+x+iy|=1 iff x^2+y^2=-2x. Keep the three
        // scaled terms separate, including compact extreme exponents.
        auto a = Ops::product(x, yd, execution);
        auto b = Ops::product(y, xd, execution);
        left = {Ops::product(a, a, execution), Ops::product(b, b, execution)};
        auto cross = Ops::product(Ops::product(x, xd, execution),
                                  Ops::product(yd, yd, execution), execution);
        auto minus_two = Ops::small(-2, execution);
        cross.coefficient = Ops::binary(cross.coefficient.get(), minus_two.get(),
                                        Ops::op::Multiply, execution);
        right = {std::move(cross), {Ops::small(0, execution), 0}};
    } else if (function == LMMC_NUMERIC_ABS || function == LMMC_NUMERIC_LOG10) {
        auto a = Ops::product(x, yd, execution);
        auto b = Ops::product(y, xd, execution);
        auto d = Ops::product(xd, yd, execution);
        left = {Ops::product(a, a, execution), Ops::product(b, b, execution)};
        auto d2 = Ops::product(d, d, execution);
        auto square = function == LMMC_NUMERIC_ABS ? Ops::product(c, c, execution) : std::move(c);
        right = {Ops::product(square, d2, execution), {Ops::small(0, execution), 0}};
    } else {
        if (lmmc_decimal_is_zero(candidate)) {
            return lmmc_decimal_is_zero(imaginary.numerator) &&
                (lmmc_decimal_is_zero(real.numerator) ||
                 (lmmc_decimal_sign(real.numerator) != 0) != imaginary_component);
        }
        // t=component^2 is the unique positive root of
        // 4t^2 -/+ 4xt - y^2=0 (real/imaginary respectively).
        auto c2 = Ops::product(c, c, execution);
        auto yd2 = Ops::product(yd, yd, execution);
        auto d = Ops::product(xd, yd2, execution);
        auto c4 = Ops::product(c2, c2, execution);
        auto first = Ops::product(c4, d, execution);
        auto second = Ops::product(c2, x, execution);
        second = Ops::product(second, yd2, execution);
        auto four = Ops::small(4, execution);
        first.coefficient = Ops::binary(first.coefficient.get(), four.get(), Ops::op::Multiply, execution);
        second.coefficient = Ops::binary(second.coefficient.get(), four.get(), Ops::op::Multiply, execution);
        if (!imaginary_component) second.coefficient = Ops::negative(second.coefficient.get(), execution);
        left = {std::move(first), std::move(second)};
        auto y2 = Ops::product(y, y, execution);
        right = {Ops::product(y2, xd, execution), {Ops::small(0, execution), 0}};
    }
    return Ops::equal_ratio(left, right, one.get(), execution);
}

std::optional<lmmc_numeric_result_t> exact_beta_integer_shape(
    lmmc_numeric_real_view_t left, lmmc_numeric_real_view_t right,
    std::int64_t working_precision, Execution &execution) {
    const auto limit = static_cast<std::uint64_t>(working_precision) * 2 + 8;
    std::size_t shape_digits = 1;
    for (auto remaining = limit; remaining >= 10; remaining /= 10) ++shape_digits;
    const auto shape = [&](lmmc_numeric_real_view_t input) -> std::uint64_t {
        Decimal quotient;
        const auto *value = input.numerator;
        std::uint32_t status = 0;
        if (input.denominator) {
            auto context = complex_ops::exact_context(shape_digits, execution);
            quotient = complex_ops::make(execution);
            execution.step(sum_size(lmmc_decimal_digits(value), lmmc_decimal_digits(input.denominator)));
            const int ok = lmmc_decimal_divide_q(quotient.get(), value, input.denominator, &context, &status);
            decimal_checked(ok, status);
            if (status & (LMMC_DECIMAL_INEXACT | LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW)) return 0;
            value = quotient.get();
        }
        std::uint64_t count = 0;
        execution.step(lmmc_decimal_digits(value));
        if (!lmmc_decimal_get_u64_q(&count, value, &status)) return 0;
        return count <= limit ? count : 0;
    };
    const auto a = shape(left), b = shape(right);
    if (!a && !b) return std::nullopt;
    const auto count = a && (!b || a <= b) ? a : b;
    const auto input = a && (!b || a <= b) ? right : left;
    const auto exponent = lmmc_decimal_exponent(input.numerator) -
        (input.denominator ? lmmc_decimal_exponent(input.denominator) : 0);
    const auto numerator_digits = lmmc_decimal_digits(input.numerator);
    const auto denominator_digits = input.denominator ? lmmc_decimal_digits(input.denominator) : 1;
    // Exact small-shape products compete with the precision-scaled interval path.
    if (numerator_digits > limit || denominator_digits > limit ||
        (exponent > 0 && static_cast<std::uint64_t>(exponent) > limit - numerator_digits) ||
        (exponent < 0 && static_cast<std::uint64_t>(-exponent) > limit - denominator_digits))
        return std::nullopt;
    const auto p_digits = sum_size(numerator_digits, static_cast<std::size_t>(std::max<std::int64_t>(exponent, 0)));
    const auto q_digits = sum_size(denominator_digits, static_cast<std::size_t>(std::max<std::int64_t>(-exponent, 0)));
    // Each factor p+k*q fits this decimal bound; four bits per digit also
    // bounds both full products before compact powers are materialized.
    const auto factor_digits = sum_size(std::max(p_digits, q_digits), shape_digits + 1);
    if (count > execution.context().max_coefficient_bits / 4 / factor_digits) return std::nullopt;
    auto numerator = complex_ops::term(input.numerator, execution);
    auto denominator = input.denominator ? complex_ops::term(input.denominator, execution) :
        complex_ops::decimal_term{complex_ops::small(1, execution), 0};
    const auto scale = [&](Decimal coefficient, std::int64_t places) {
        if (!places) return coefficient;
        const auto digits = sum_size(lmmc_decimal_digits(coefficient.get()), static_cast<std::size_t>(places));
        auto context = complex_ops::exact_context(digits, execution);
        complex_ops::decimal_term term{std::move(coefficient), places};
        auto value = complex_ops::shifted(term, places, execution);
        execution.step(digits);
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_rescale_q(value.get(), value.get(), 0, &context, &status);
        decimal_checked(ok, status);
        execution.coefficient(value.get());
        return value;
    };
    auto p = scale(std::move(numerator.coefficient), std::max<std::int64_t>(exponent, 0));
    auto q = scale(std::move(denominator.coefficient), std::max<std::int64_t>(-exponent, 0));
    auto n = complex_ops::copy(q.get(), execution), d = complex_ops::copy(p.get(), execution);
    const auto one = complex_ops::small(1, execution);
    const auto cancel = [&](Decimal &x, Decimal &y) {
        auto divisor = positive_gcd(x.get(), y.get(), execution);
        if (complex_ops::order(divisor.get(), one.get(), execution) == 0) return;
        x = complex_ops::binary(x.get(), divisor.get(), complex_ops::op::Divide, execution);
        y = complex_ops::binary(y.get(), divisor.get(), complex_ops::op::Divide, execution);
    };
    cancel(n, d);
    for (std::uint64_t k = 1; k < count; ++k) {
        execution.step();
        p = complex_ops::binary(p.get(), q.get(), complex_ops::op::Add, execution);
        auto factor = complex_ops::make(execution);
        std::uint32_t status = 0;
        const int ok = lmmc_decimal_set_u64_exact_q(factor.get(), k, &status);
        decimal_checked(ok, status);
        factor = complex_ops::binary(factor.get(), q.get(), complex_ops::op::Multiply, execution);
        auto divisor = complex_ops::copy(p.get(), execution);
        cancel(factor, d);
        cancel(n, divisor);
        n = complex_ops::binary(n.get(), factor.get(), complex_ops::op::Multiply, execution);
        d = complex_ops::binary(d.get(), divisor.get(), complex_ops::op::Multiply, execution);
    }
    auto result = complex_ops::make(execution);
    auto context = execution.context().decimal;
    execution.step(sum_size(lmmc_decimal_digits(n.get()), lmmc_decimal_digits(d.get())));
    std::uint32_t status = 0;
    const int ok = lmmc_decimal_divide_q(result.get(), n.get(), d.get(), &context, &status);
    final_result(ok, status);
    execution.coefficient(result.get());
    return lmmc_numeric_result_t{LMMC_NUMERIC_OK, status, result.release()};
}
} // namespace lmmc::numeric

extern "C" lmmc_numeric_complex_result_t lmmc_numeric_complex_arithmetic_q(
    lmmc_numeric_binary_t operation, lmmc_numeric_real_view_t ar, lmmc_numeric_real_view_t ai,
    lmmc_numeric_real_view_t br, lmmc_numeric_real_view_t bi, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_complex_result_t>([&] {
        Execution execution(context);
        complex_ops::op op;
        switch (enum_value(operation)) {
        case LMMC_NUMERIC_ADD: op = complex_ops::op::Add; break;
        case LMMC_NUMERIC_SUBTRACT: op = complex_ops::op::Subtract; break;
        case LMMC_NUMERIC_MULTIPLY: op = complex_ops::op::Multiply; break;
        case LMMC_NUMERIC_DIVIDE: op = complex_ops::op::Divide; break;
        default: throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
        std::uint32_t status = 0;
        auto result = complex_ops::arithmetic({ar, ai, br, bi}, op, status, execution);
        return lmmc_numeric_complex_result_t{LMMC_NUMERIC_OK, status, result[0].release(), result[1].release()};
    });
}

extern "C" lmmc_numeric_complex_result_t lmmc_numeric_complex_negate_q(
    lmmc_numeric_real_view_t real, lmmc_numeric_real_view_t imaginary,
    const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_complex_result_t>([&] {
        Execution execution(context);
        execution.digits(static_cast<std::size_t>(context->decimal.precision));
        validate_view(real, execution);
        validate_view(imaginary, execution);
        std::uint32_t status = 0;
        const auto component = [&](lmmc_numeric_real_view_t input) {
            auto result = complex_ops::negative(input.numerator, execution);
            const auto digits = sum_size(static_cast<std::size_t>(context->decimal.precision),
                sum_size(lmmc_decimal_digits(input.numerator), input.denominator ? lmmc_decimal_digits(input.denominator) : 0));
            execution.step(digits);
            std::uint32_t flags = 0;
            const int ok = input.denominator ?
                lmmc_decimal_divide_q(result.get(), result.get(), input.denominator, &context->decimal, &flags) :
                lmmc_decimal_finalize_q(result.get(), result.get(), &context->decimal, &flags);
            final_result(ok, flags);
            status |= flags;
            execution.coefficient(result.get());
            return result;
        };
        auto re = component(real), im = component(imaginary);
        return lmmc_numeric_complex_result_t{LMMC_NUMERIC_OK, status, re.release(), im.release()};
    });
}
