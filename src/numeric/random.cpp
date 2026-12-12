#include "random_internal.hpp"
#include "numeric_array_internal.hpp"

#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_convert.h>
#include <lmmc/decimal_digits.h>
#include <lmmc/decimal_integer.h>
#include <algorithm>

namespace lmmc::numeric::random {
namespace {
std::uint64_t rotate(std::uint64_t value, unsigned count) noexcept {
    return (value << count) | (value >> (64 - count));
}

std::size_t sum_size(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return a + b;
}

// Coefficients stay at exponent zero. Separate exponents prevent products of
// compact exact endpoints from overflowing before their ratio is formed.
class exact {
public:
    explicit exact(Arithmetic &a) : a_(a), shift_(a.make()), left_(a.make()), right_(a.make()) {}

    void coefficient(D *out, const D *value) {
        scale(out, value, -lmmc_decimal_exponent(value));
    }
    void multiply(D *out, const D *left, const D *right) {
        binary(out, left, right, true);
    }
    void add(D *out, const D *left, const D *right) {
        binary(out, left, right, false);
    }
    void shift(D *out, const D *value, std::uint64_t places) {
        if (Arithmetic::zero(value) || !places) { a_.copy(out, value); return; }
        if (places > std::numeric_limits<std::size_t>::max())
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        const auto digits = sum_size(lmmc_decimal_digits(value), static_cast<std::size_t>(places));
        policy(digits);
        a_.execution.step(digits);
        std::uint32_t flags = 0;
        const int ok = lmmc_decimal_shift_left_q(out, value, places, &flags);
        checked(ok, flags, out);
    }
    int compare(const D *left, std::int64_t le, const D *right, std::int64_t re) {
        const bool lz = Arithmetic::zero(left), rz = Arithmetic::zero(right);
        if (lz || rz || lmmc_decimal_sign(left) != lmmc_decimal_sign(right))
            return a_.compare(left, right);
        const auto la = le + static_cast<std::int64_t>(lmmc_decimal_digits(left));
        const auto ra = re + static_cast<std::int64_t>(lmmc_decimal_digits(right));
        if (la != ra) return (la < ra ? -1 : 1) * (lmmc_decimal_sign(left) ? -1 : 1);
        if (le == re) return a_.compare(left, right);
        if (le > re) {
            shift(left_.get(), left, static_cast<std::uint64_t>(le - re));
            return a_.compare(left_.get(), right);
        }
        shift(right_.get(), right, static_cast<std::uint64_t>(re - le));
        return a_.compare(left, right_.get());
    }
    void ratio(D *out, const D *numerator, const D *denominator, std::int64_t exponent,
               const lmmc_decimal_context_t &target, std::uint32_t &flags) {
        if (Arithmetic::zero(numerator)) {
            a_.execution.step();
            const int ok = lmmc_decimal_finalize_q(out, numerator, &target, &flags);
            decimal_checked(ok, flags);
            return;
        }
        const auto nd = static_cast<std::int64_t>(lmmc_decimal_digits(numerator));
        const auto dd = static_cast<std::int64_t>(lmmc_decimal_digits(denominator));
        const auto low = std::max(LMMC_DECIMAL_MIN_ETINY, exponent + LMMC_DECIMAL_MIN_ETINY);
        const auto high = std::min(LMMC_DECIMAL_MAX_EMAX - nd + 1,
                                   exponent + LMMC_DECIMAL_MAX_EMAX - dd + 1);
        if (low > high) throw Failure{LMMC_NUMERIC_RANGE};
        const auto ne = std::max(low, std::min(exponent, high));
        scale(left_.get(), numerator, ne);
        scale(right_.get(), denominator, ne - exponent);
        a_.execution.step(sum_size(lmmc_decimal_digits(numerator),
                                   static_cast<std::size_t>(target.precision)));
        const int ok = lmmc_decimal_divide_q(out, left_.get(), right_.get(), &target, &flags);
        decimal_checked(ok, flags);
        if (lmmc_decimal_kind(out) == LMMC_DECIMAL_FINITE) a_.execution.coefficient(out);
    }

    void quotient(D *out, const D *numerator, const D *denominator) {
        const auto digits = lmmc_decimal_digits(numerator);
        auto context = policy(digits);
        a_.execution.step(digits);
        std::uint32_t flags = 0;
        const int ok = lmmc_decimal_divint_q(out, numerator, denominator, &context, &flags);
        checked(ok, flags, out);
    }

private:
    lmmc_decimal_context_t policy(std::size_t digits) {
        a_.execution.digits(digits);
        if (digits > static_cast<std::uint64_t>(LMMC_DECIMAL_MAX_PRECISION))
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        lmmc_decimal_context_t result;
        lmmc_decimal_context_init(&result, static_cast<std::int64_t>(std::max<std::size_t>(digits, 1)));
        result.round = a_.context().decimal.round;
        return result;
    }
    void checked(int ok, std::uint32_t flags, const D *out) {
        decimal_checked(ok, flags);
        if (flags & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW))
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT, flags};
        if (flags & LMMC_DECIMAL_INEXACT)
            throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT, flags};
        a_.execution.coefficient(out);
    }
    void scale(D *out, const D *value, std::int64_t exponent) {
        if (!exponent) { a_.copy(out, value); return; }
        a_.integer(shift_.get(), exponent);
        lmmc_decimal_context_t context;
        lmmc_decimal_context_max(&context);
        a_.execution.step(lmmc_decimal_digits(value));
        std::uint32_t flags = 0;
        const int ok = lmmc_decimal_scaleb_q(out, value, shift_.get(), &context, &flags);
        checked(ok, flags, out);
    }
    void binary(D *out, const D *left, const D *right, bool product) {
        const auto ld = lmmc_decimal_digits(left), rd = lmmc_decimal_digits(right);
        const auto digits = product ? sum_size(ld, rd) : sum_size(std::max(ld, rd), 1);
        auto context = policy(digits);
        const auto lwork = 1 + ld / 19, rwork = 1 + rd / 19;
        if (product && rwork > std::numeric_limits<std::size_t>::max() / lwork)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        a_.execution.step(product ? lwork * rwork : digits);
        std::uint32_t flags = 0;
        const int ok = product ? lmmc_decimal_multiply_q(out, left, right, &context, &flags) :
                                 lmmc_decimal_add_q(out, left, right, &context, &flags);
        checked(ok, flags, out);
    }
    Arithmetic &a_;
    Decimal shift_, left_, right_;
};

std::array<std::int64_t, 3> uniform_bounds(lmmc_numeric_real_view_t lower,
    lmmc_numeric_real_view_t upper, Arithmetic &a, exact &exact, Values &v) {
    exact.coefficient(v[0], lower.numerator);
    exact.coefficient(v[2], upper.numerator);
    if (lower.denominator) exact.coefficient(v[1], lower.denominator); else a.integer(v[1], 1);
    if (upper.denominator) exact.coefficient(v[3], upper.denominator); else a.integer(v[3], 1);
    const auto ade = lower.denominator ? lmmc_decimal_exponent(lower.denominator) : 0;
    const auto bde = upper.denominator ? lmmc_decimal_exponent(upper.denominator) : 0;
    const auto le = lmmc_decimal_exponent(lower.numerator) + bde;
    const auto re = lmmc_decimal_exponent(upper.numerator) + ade;
    exact.multiply(v[4], v[0], v[3]);
    exact.multiply(v[5], v[2], v[1]);
    exact.multiply(v[6], v[1], v[3]);
    if (exact.compare(v[4], le, v[5], re) >= 0) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    return {le, re, ade + bde};
}

void jump(State &state, const std::uint64_t (&polynomial)[4], const Execution &execution) {
    State result{};
    for (auto word : polynomial) for (unsigned bit = 0; bit != 64; ++bit) {
        if (word & (UINT64_C(1) << bit))
            for (std::size_t i = 0; i != state.size(); ++i) result[i] ^= state[i];
        next(state, execution);
    }
    state = result;
}

struct delete_rng {
    void operator()(lmmc_numeric_rng_t *rng) const noexcept { lmmc_numeric_rng_delete(rng); }
};
using Rng = std::unique_ptr<lmmc_numeric_rng_t, delete_rng>;

Rng make_rng(const State &state, const Execution &execution) {
    execution.step();
    const auto &allocator = execution.context().allocator;
    std::uint32_t status = 0;
    void *storage = lmmc_decimal_buffer_allocate(1, sizeof(lmmc_numeric_rng_t), 0, &allocator, &status);
    decimal_checked(storage != nullptr, status);
    return Rng(new (storage) lmmc_numeric_rng_t{allocator, state});
}
} // namespace

State seeded(std::uint64_t seed) noexcept {
    State state;
    for (auto &word : state) {
        auto z = (seed += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        word = z ^ (z >> 31);
    }
    return state;
}

std::uint64_t next(State &state, const Execution &execution) {
    execution.step();
    const auto result = rotate(state[1] * 5, 7) * 9;
    const auto t = state[1] << 17;
    state[2] ^= state[0];
    state[3] ^= state[1];
    state[1] ^= state[2];
    state[0] ^= state[3];
    state[2] ^= t;
    state[3] = rotate(state[3], 45);
    return result;
}

std::uint64_t bounded(State &state, std::uint64_t bound, const Execution &execution) {
    if (!bound) return next(state, execution);
    if (bound == 1) return 0;
    const auto threshold = (UINT64_C(0) - bound) % bound;
    for (;;) {
        const auto word = next(state, execution);
        if (word >= threshold) return word % bound;
    }
}

class Uniform {
    Arithmetic &a;
    std::uint64_t bits;
    exact exact_;
    Values v;
    std::int64_t exponent, de;
    Decimal result;
    std::uint32_t flags = 0;

    static std::uint64_t precision_bits(lmmc_numeric_real_view_t lower,
                                       lmmc_numeric_real_view_t upper, Arithmetic &a) {
        validate_view(lower, a.execution);
        validate_view(upper, a.execution);
        const auto p = static_cast<std::uint64_t>(a.context().decimal.precision);
        const auto bits = (p / 3) * 10 + ((p % 3) * 10 + 2) / 3;
        if (bits >= std::numeric_limits<std::size_t>::max())
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        a.execution.integer_bits(static_cast<std::size_t>(bits + 1));
        a.execution.digits(static_cast<std::size_t>(p));
        return bits;
    }

    int evaluate() {
        auto &exact = exact_;
        D *left = v[4], *right = v[5], *divisor = v[6];
        D *grid = v[8], *sample = v[9], *weight = v[10];
        D *numerator = v[13], *term = v[14], *denominator = v[15];
        a.negate(weight, sample);
        exact.add(weight, grid, weight);
        exact.multiply(numerator, left, weight);
        exact.multiply(term, right, sample);
        exact.add(numerator, numerator, term);
        flags = 0;
        exact.ratio(result.get(), numerator, denominator, exponent - de, a.context().decimal, flags);
        if (lmmc_decimal_kind(result.get()) != LMMC_DECIMAL_FINITE)
            return lmmc_decimal_sign(result.get()) ? -1 : 1;
        exact.coefficient(term, result.get());
        exact.multiply(term, term, divisor);
        const auto result_exponent = lmmc_decimal_exponent(result.get()) + de;
        if (exact.compare(term, result_exponent, left, exponent) < 0) return -1;
        return exact.compare(term, result_exponent, right, exponent) < 0 ? 0 : 1;
    }

    void draw(State &state, std::uint64_t count) {
        auto &exact = exact_;
        D *sample = v[9], *radix = v[11], *word = v[12];
        a.integer(sample, 0);
        a.text(radix, "18446744073709551616");
        for (std::uint64_t remaining = count; remaining; ) {
            const auto take = static_cast<unsigned>(std::min<std::uint64_t>(remaining, 64));
            auto value = next(state, a.execution);
            if (take < 64) {
                value >>= 64 - take;
                a.unsigned_integer(radix, UINT64_C(1) << take);
            }
            a.unsigned_integer(word, value);
            exact.multiply(sample, sample, radix);
            exact.add(sample, sample, word);
            remaining -= take;
        }
    }

public:
    Uniform(lmmc_numeric_real_view_t lower, lmmc_numeric_real_view_t upper, Arithmetic &a)
        : a(a), bits(precision_bits(lower, upper, a)), exact_(a), v(a, 18) {
        auto &exact = exact_;
        D *left = v[4], *right = v[5], *divisor = v[6], *candidate = v[7];
        D *grid = v[8], *sample = v[9], *weight = v[10], *radix = v[11];
        D *word = v[12], *numerator = v[13], *term = v[14], *denominator = v[15];
        D *width = v[16], *location = v[17];
        const auto exponents = uniform_bounds(lower, upper, a, exact, v);
        const auto le = exponents[0], re = exponents[1];
        de = exponents[2];

        // Ceiling(lower) is the least representable value not below the interval.
        // It also handles gradual underflow and finite saturation on negative overflow.
        auto ceiling = a.context().decimal;
        ceiling.round = LMMC_DECIMAL_ROUND_CEILING;
        exact.ratio(candidate, left, divisor, le - de, ceiling, flags);
        if (lmmc_decimal_kind(candidate) != LMMC_DECIMAL_FINITE)
            throw Failure{LMMC_NUMERIC_RANGE};
        exact.coefficient(term, candidate);
        exact.multiply(term, term, divisor);
        const auto ce = lmmc_decimal_exponent(candidate) + de;
        if (exact.compare(term, ce, left, le) < 0 || exact.compare(term, ce, right, re) >= 0)
            throw Failure{LMMC_NUMERIC_RANGE};

        exponent = Arithmetic::zero(left) ? re : Arithmetic::zero(right) ? le : std::min(le, re);
        if (!Arithmetic::zero(term)) exponent = std::min(exponent, ce);
        if (!Arithmetic::zero(left)) exact.shift(left, left, static_cast<std::uint64_t>(le - exponent));
        if (!Arithmetic::zero(right)) exact.shift(right, right, static_cast<std::uint64_t>(re - exponent));
        if (!Arithmetic::zero(term)) exact.shift(term, term, static_cast<std::uint64_t>(ce - exponent));
        a.negate(weight, left);
        exact.add(location, term, weight);
        exact.add(width, right, weight);
        a.integer(grid, 1);
        a.text(radix, "18446744073709551616");
        for (std::uint64_t remaining = bits; remaining; ) {
            const auto take = static_cast<unsigned>(std::min<std::uint64_t>(remaining, 64));
            if (take < 64) a.unsigned_integer(radix, UINT64_C(1) << take);
            exact.multiply(grid, grid, radix);
            remaining -= take;
        }
        result = a.make();
        // A directed rounding cell can occupy an arbitrarily small fraction of
        // the interval. Refine until a dyadic neighbour of ceiling(lower) works.
        for (;;) {
            exact.multiply(denominator, divisor, grid);
            exact.multiply(numerator, location, grid);
            exact.quotient(sample, numerator, width);
            if (a.compare(sample, grid) < 0 && evaluate() == 0) break;
            a.integer(word, 1);
            exact.add(sample, sample, word);
            if (a.compare(sample, grid) < 0 && evaluate() == 0) break;
            if (bits >= std::numeric_limits<std::size_t>::max() - 1)
                throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
            a.execution.integer_bits(static_cast<std::size_t>(++bits + 1));
            a.integer(radix, 2);
            exact.multiply(grid, grid, radix);
        }
    }

    Decimal sample(State &state, std::uint32_t &status) {
        auto &exact = exact_;
        D *grid = v[8], *sample = v[9], *weight = v[10], *radix = v[11], *word = v[12];
        if (!result) result = a.make();
        draw(state, bits);
        if (evaluate() != 0) {
            // Rounding is monotone, so accepted grid indices form one interval.
            // Locate it after the first rejection; a singleton then needs no
            // further entropy instead of waiting exponentially long for a hit.
            Values bounds(a, 4);
            D *lo = bounds[0], *hi = bounds[1], *first = bounds[2], *span = bounds[3];
            a.integer(word, 1);
            a.integer(radix, 2);
            const auto boundary = [&](D *out, bool upper) {
                a.integer(lo, 0);
                a.copy(hi, grid);
                while (a.compare(lo, hi) < 0) {
                    exact.add(sample, lo, hi);
                    exact.quotient(sample, sample, radix);
                    const auto side = evaluate();
                    if (side < 0 || (upper && side == 0)) exact.add(lo, sample, word);
                    else a.copy(hi, sample);
                }
                a.copy(out, lo);
            };
            boundary(first, false);
            boundary(span, true);
            a.negate(weight, first);
            exact.add(span, span, weight);
            if (Arithmetic::zero(span)) throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT};
            if (a.compare(span, word) == 0) a.copy(sample, first);
            else {
                a.negate(weight, word);
                exact.add(weight, span, weight);
                a.execution.step(lmmc_decimal_digits(weight));
                std::uint32_t size_status = 0;
                const auto count = lmmc_decimal_size_in_base_q(weight, 2, &a.context().allocator, &size_status);
                decimal_checked(count != std::numeric_limits<std::size_t>::max(), size_status);
                a.execution.integer_bits(count);
                do { draw(state, count); } while (a.compare(sample, span) >= 0);
                exact.add(sample, sample, first);
            }
            if (evaluate() != 0) throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT};
        }
        status = flags;
        return std::move(result);
    }
};
} // namespace lmmc::numeric::random

using namespace lmmc::numeric;
namespace rng_ops = lmmc::numeric::random;

extern "C" lmmc_numeric_rng_result_t lmmc_numeric_rng_create_q(
    uint64_t seed, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_result_t>([&] {
        Execution execution(context);
        execution.step(4);
        auto result = rng_ops::make_rng(rng_ops::seeded(seed), execution);
        execution.step(0);
        return lmmc_numeric_rng_result_t{LMMC_NUMERIC_OK, 0, result.release()};
    });
}
extern "C" lmmc_numeric_rng_result_t lmmc_numeric_rng_clone_q(
    const lmmc_numeric_rng_t *source, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_result_t>([&] {
        Execution execution(context);
        if (!source) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto result = rng_ops::make_rng(source->state, execution);
        execution.step(0);
        return lmmc_numeric_rng_result_t{LMMC_NUMERIC_OK, 0, result.release()};
    });
}
extern "C" void lmmc_numeric_rng_delete(lmmc_numeric_rng_t *rng) {
    if (!rng) return;
    const auto allocator = rng->allocator;
    rng->~lmmc_numeric_rng();
    lmmc_decimal_buffer_free(rng, &allocator);
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_seed_q(
    lmmc_numeric_rng_t *rng, uint64_t seed, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_status_t>([&] {
        Execution execution(context);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        execution.step(4);
        const auto state = rng_ops::seeded(seed);
        execution.step(0);
        rng->state = state;
        return lmmc_numeric_rng_status_t{LMMC_NUMERIC_OK, 0};
    });
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_next_u64_q(
    lmmc_numeric_rng_t *rng, uint64_t *out, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_status_t>([&] {
        Execution execution(context);
        if (!rng || !out) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        const auto value = rng_ops::next(state, execution);
        execution.step(0);
        rng->state = state;
        *out = value;
        return lmmc_numeric_rng_status_t{LMMC_NUMERIC_OK, 0};
    });
}
namespace {
lmmc_numeric_rng_status_t apply_jump(lmmc_numeric_rng_t *rng,
    const std::uint64_t (&polynomial)[4], const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_status_t>([&] {
        Execution execution(context);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        rng_ops::jump(state, polynomial, execution);
        execution.step(0);
        rng->state = state;
        return lmmc_numeric_rng_status_t{LMMC_NUMERIC_OK, 0};
    });
}
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_jump_q(
    lmmc_numeric_rng_t *rng, const lmmc_numeric_context_t *context) {
    static constexpr std::uint64_t polynomial[4] = {
        UINT64_C(0x180ec6d33cfd0aba), UINT64_C(0xd5a61266f0c9392c),
        UINT64_C(0xa9582618e03fc9aa), UINT64_C(0x39abdc4529b1661c)};
    return apply_jump(rng, polynomial, context);
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_long_jump_q(
    lmmc_numeric_rng_t *rng, const lmmc_numeric_context_t *context) {
    static constexpr std::uint64_t polynomial[4] = {
        UINT64_C(0x76e15d3efefdcbbf), UINT64_C(0xc5004e441c522fb3),
        UINT64_C(0x77710069854ee241), UINT64_C(0x39109bb02acbe635)};
    return apply_jump(rng, polynomial, context);
}
extern "C" lmmc_numeric_rng_status_t lmmc_numeric_rng_integer_q(
    lmmc_numeric_rng_t *rng, int64_t lower, int64_t upper, int64_t *out,
    const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_rng_status_t>([&] {
        Execution execution(context);
        if (!rng || !out || lower > upper) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        const auto span = static_cast<std::uint64_t>(upper) - static_cast<std::uint64_t>(lower) + 1;
        const auto bits = static_cast<std::uint64_t>(lower) + rng_ops::bounded(state, span, execution);
        const auto value = bits <= static_cast<std::uint64_t>(INT64_MAX) ? static_cast<std::int64_t>(bits) :
            INT64_MIN + static_cast<std::int64_t>(bits - (UINT64_C(1) << 63));
        execution.step(0);
        rng->state = state;
        *out = value;
        return lmmc_numeric_rng_status_t{LMMC_NUMERIC_OK, 0};
    });
}
extern "C" lmmc_numeric_result_t lmmc_numeric_rng_uniform_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t lower,
    lmmc_numeric_real_view_t upper, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic a(context, status);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        auto state = rng->state;
        rng_ops::Uniform uniform(lower, upper, a);
        auto result = uniform.sample(state, status);
        a.execution.step(0);
        rng->state = state;
        return lmmc_numeric_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}
extern "C" lmmc_numeric_array_result_t lmmc_numeric_rng_permutation_q(
    lmmc_numeric_rng_t *rng, size_t count, const lmmc_numeric_context_t *context) {
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic a(context, status);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t));
        auto state = rng->state;
        auto result = make_array(a, count);
        for (std::size_t i = 0; i < count; ++i) a.unsigned_integer(result->values[i], i);
        for (std::size_t i = count; i > 1; --i) {
            const auto j = rng_ops::bounded(state, static_cast<std::uint64_t>(i), a.execution);
            result->values.swap_elements(i - 1, static_cast<std::size_t>(j));
        }
        a.execution.step(0);
        rng->state = state;
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}

extern "C" lmmc_numeric_array_result_t lmmc_numeric_rng_uniform_array_q(
    lmmc_numeric_rng_t *rng, lmmc_numeric_real_view_t lower,
    lmmc_numeric_real_view_t upper, size_t count, const lmmc_numeric_context_t *context) {
    std::uint32_t status = 0;
    auto output = guarded<lmmc_numeric_array_result_t>([&] {
        Arithmetic a(context, status);
        if (!rng) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        validate_view(lower, a.execution);
        validate_view(upper, a.execution);
        auto state = rng->state;
        auto result = make_array(a, 0);
        if (!count) {
            rng_ops::exact exact(a);
            Values bounds(a, 7);
            (void)rng_ops::uniform_bounds(lower, upper, a, exact, bounds);
        }
        a.execution.step(count);
        result->values.reserve(count);
        if (count) {
            const auto initial_status = status;
            rng_ops::Uniform uniform(lower, upper, a);
            status = initial_status;
            for (std::size_t i = 0; i < count; ++i) {
                const auto previous = status;
                result->values.append(uniform.sample(state, status));
                status |= previous;
            }
        }
        a.execution.step(0);
        rng->state = state;
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
    output.status |= status;
    return output;
}
