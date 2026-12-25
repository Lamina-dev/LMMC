#include "eigen_internal.hpp"

#include <lmmc/decimal_convert.h>
#include <lmmc/decimal_digits.h>
#include <algorithm>

namespace lmmc::numeric::eigen {

void power_ten(Arithmetic &a, D *out, std::int64_t exponent) {
    const lmmc_decimal_triple_t value{LMMC_DECIMAL_FINITE, 0, 0, 1, exponent};
    std::uint32_t flags = 0;
    a.execution.step();
    const auto ok = lmmc_decimal_from_triple_q(out, &value, &flags);
    a.check(ok, flags, out);
}

void Work::norm(D *out, const Values &values, std::size_t first,
                std::size_t count, std::size_t stride) {
    scaled_norm(a, out, values, first, count, stride, s[18], s[19], s[20]);
}

void Work::symmetric(Values &h, Values &real, Values *q,
                     std::size_t maximum, std::size_t &iterations) {
    if (q) for (std::size_t i = 0; i < n; ++i) a.integer((*q)[i * n + i], 1);
    for (;;) {
        bool changed = false;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t r = p + 1; r < n; ++r) {
                const auto pp = p * n + p, rr = r * n + r, pr = p * n + r;
                if (a.zero(h[pr])) continue;
                a.abs(s[0], h[pp]);
                a.abs(s[1], h[rr]);
                a.add(s[0], s[0], s[1]);
                a.multiply(s[0], s[0], eps);
                a.abs(s[1], h[pr]);
                if (a.compare(s[1], s[0]) <= 0) continue;
                if (iterations == maximum) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
                changed = true;
                // Stable Jacobi tangent; no subtraction of nearly equal roots.
                a.subtract(s[0], h[rr], h[pp]);
                a.add(s[1], h[pr], h[pr]);
                a.divide(s[0], s[0], s[1]);
                a.abs(s[1], s[0]);
                if (a.compare(s[1], s[22]) > 0) {
                    a.divide(s[2], s[22], s[1]);
                    a.fma(s[3], s[2], s[2], s[22]);
                    a.sqrt(s[3], s[3]);
                    a.add(s[3], s[3], s[22]);
                    a.divide(s[1], s[2], s[3]);
                } else {
                    a.fma(s[2], s[1], s[1], s[22]);
                    a.sqrt(s[2], s[2]);
                    a.add(s[1], s[1], s[2]);
                    a.divide(s[1], s[22], s[1]);
                }
                if (lmmc_decimal_sign(s[0])) a.negate(s[1], s[1]);
                a.fma(s[2], s[1], s[1], s[22]);
                a.sqrt(s[2], s[2]);
                a.divide(s[2], s[22], s[2]);
                a.multiply(s[3], s[1], s[2]);
                a.multiply(s[4], s[1], h[pr]);
                a.subtract(h[pp], h[pp], s[4]);
                a.add(h[rr], h[rr], s[4]);
                a.integer(h[pr], 0);
                a.integer(h[r * n + p], 0);
                for (std::size_t k = 0; k < n; ++k) {
                    if (k != p && k != r) {
                        a.multiply(s[4], s[2], h[k * n + p]);
                        a.multiply(s[5], s[3], h[k * n + r]);
                        a.subtract(s[4], s[4], s[5]);
                        a.multiply(s[5], s[3], h[k * n + p]);
                        a.fma(s[5], s[2], h[k * n + r], s[5]);
                        a.copy(h[k * n + p], s[4]);
                        a.copy(h[p * n + k], s[4]);
                        a.copy(h[k * n + r], s[5]);
                        a.copy(h[r * n + k], s[5]);
                    }
                    if (q) {
                        a.multiply(s[4], s[2], (*q)[k * n + p]);
                        a.multiply(s[5], s[3], (*q)[k * n + r]);
                        a.subtract(s[4], s[4], s[5]);
                        a.multiply(s[5], s[3], (*q)[k * n + p]);
                        a.fma(s[5], s[2], (*q)[k * n + r], s[5]);
                        a.copy((*q)[k * n + p], s[4]);
                        a.copy((*q)[k * n + r], s[5]);
                    }
                }
            }
        }
        if (!changed) break;
        ++iterations;
    }
    for (std::size_t i = 0; i < n; ++i) a.copy(real[i], h[i * n + i]);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t smallest = i;
        for (std::size_t j = i + 1; j < n; ++j)
            if (a.compare(real[j], real[smallest]) < 0) smallest = j;
        if (smallest == i) continue;
        real.swap_elements(i, smallest);
        if (q) for (std::size_t j = 0; j < n; ++j)
            q->swap_elements(j * n + i, j * n + smallest);
    }
}

std::int64_t adjusted_exponent(Arithmetic &a, const D *value) {
    std::int64_t exponent = 0;
    std::uint32_t flags = 0;
    a.execution.step();
    const auto ok = lmmc_decimal_adjusted_exponent_q(&exponent, value, &flags);
    a.check(ok, flags);
    return exponent;
}

void shift_exponent(Arithmetic &a, D *out, const D *value,
                    std::int64_t exponent, D *count) {
    a.integer(count, exponent);
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_scaleb_q(out, value, count, &a.context().decimal, &flags);
    a.check(ok, flags, out);
    if (flags & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
}

namespace {
std::int64_t sum_exponents(std::int64_t left, std::int64_t right) {
    if ((right > 0 && left > INT64_MAX - right) ||
        (right < 0 && left < INT64_MIN - right)) throw Failure{LMMC_NUMERIC_RANGE};
    return left + right;
}

void symmetry(const lmmc_numeric_real_view_t *entries, std::size_t n, Arithmetic &a) {
    Values factors(a, 4);
    auto left = a.make(), right = a.make(), count = a.make();
    for (std::size_t i = 0; i < n; ++i) for (std::size_t j = i + 1; j < n; ++j) {
        const auto x = entries[i * n + j], y = entries[j * n + i];
        if (!x.denominator && !y.denominator) {
            if (a.compare(x.numerator, y.numerator)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            continue;
        }
        if (a.zero(x.numerator) || a.zero(y.numerator)) {
            if (a.zero(x.numerator) != a.zero(y.numerator))
                throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            continue;
        }
        const auto xd = lmmc_decimal_digits(x.numerator);
        const auto yd = lmmc_decimal_digits(y.numerator);
        const auto xden = x.denominator ? lmmc_decimal_digits(x.denominator) : 1;
        const auto yden = y.denominator ? lmmc_decimal_digits(y.denominator) : 1;
        const auto limit = static_cast<std::size_t>(LMMC_DECIMAL_MAX_PRECISION);
        if (xden > limit || yden > limit || xd > limit - yden || yd > limit - xden)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        auto policy = a.context();
        policy.decimal.precision = static_cast<std::int64_t>(std::max(xd + yden, yd + xden));
        std::uint32_t status = 0;
        Arithmetic exact(&policy, status);
        exact.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
        const D *parts[] = {x.numerator, y.denominator, y.numerator, x.denominator};
        std::int64_t exponents[4]{};
        for (std::size_t k = 0; k < 4; ++k) {
            if (parts[k]) {
                exponents[k] = adjusted_exponent(exact, parts[k]);
                shift_exponent(exact, factors[k], parts[k], -exponents[k], count.get());
            } else exact.integer(factors[k], 1);
        }
        exact.multiply(left.get(), factors[0], factors[1]);
        exact.multiply(right.get(), factors[2], factors[3]);
        const auto le = adjusted_exponent(exact, left.get());
        const auto re = adjusted_exponent(exact, right.get());
        const auto lexp = sum_exponents(sum_exponents(exponents[0], exponents[1]), le);
        const auto rexp = sum_exponents(sum_exponents(exponents[2], exponents[3]), re);
        if (lexp != rexp) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        shift_exponent(exact, left.get(), left.get(), -le, count.get());
        shift_exponent(exact, right.get(), right.get(), -re, count.get());
        if (exact.compare(left.get(), right.get())) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
}

void working_range(std::uint32_t status) {
    if (status & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, status};
}

void validate_matrix(const lmmc_numeric_real_view_t *entries, std::size_t n,
                     Execution &execution) {
    if (!entries || !n) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (n > SIZE_MAX / n || n * n > static_cast<std::size_t>(PTRDIFF_MAX) /
        (2 * sizeof(Decimal))) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    const auto count = n * n;
    if (count > SIZE_MAX / sizeof(*entries) ||
        reinterpret_cast<std::uintptr_t>(entries) > UINTPTR_MAX - count * sizeof(*entries))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    for (std::size_t i = 0; i < count; ++i) validate_view(entries[i], execution);
}

lmmc_numeric_context_t working_policy(lmmc_numeric_context_t policy, std::size_t n) {
    std::int64_t guard = 24;
    for (auto size = n; size; size /= 10) guard += 2;
    if (policy.decimal.precision > LMMC_DECIMAL_MAX_PRECISION - guard)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    policy.decimal.precision += guard;
    policy.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    policy.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    policy.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    policy.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    return policy;
}

void load_matrix(Arithmetic &a, Values &h, const lmmc_numeric_real_view_t *entries,
                 const std::uint32_t &status) {
    for (std::size_t i = 0; i < h.size(); ++i) {
        if (entries[i].denominator) a.divide(h[i], entries[i].numerator, entries[i].denominator);
        else a.copy(h[i], entries[i].numerator);
        working_range(status);
    }
}

void solve_block(Arithmetic &a, Values &h, std::size_t n, bool symmetric, bool vectors,
                 Values &real, Values &imaginary, Values &vr, Values &vi,
                 const D *epsilon, std::size_t maximum, std::size_t &iterations,
                 std::uint32_t &status) {
    if (n == 1) {
        a.copy(real[0], h[0]);
        if (vectors) a.integer(vr[0], 1);
        return;
    }
    std::int64_t exponent = 0;
    bool nonzero = false;
    for (std::size_t i = 0; i < h.size(); ++i) if (!a.zero(h[i])) {
        const auto current = adjusted_exponent(a, h[i]);
        if (!nonzero || current > exponent) exponent = current;
        nonzero = true;
    }
    auto count = a.make();
    for (std::size_t i = 0; i < h.size(); ++i)
        shift_exponent(a, h[i], h[i], -exponent, count.get());
    Work work(a, n, epsilon);
    try {
        if (symmetric) work.symmetric(h, real, vectors ? &vr : nullptr, maximum, iterations);
        else {
            Values original(a, vectors ? h.size() : 0);
            if (vectors) original.copy(h, a);
            work.schur(h, real, imaginary, maximum, iterations);
            working_range(status);
            if (vectors) work.vectors(original, real, imaginary, vr, vi);
        }
    } catch (const Failure &failure) {
        if (failure.code != LMMC_NUMERIC_ALLOCATION_FAILURE && failure.code != LMMC_NUMERIC_INTERRUPTED)
            working_range(status);
        throw;
    }
    working_range(status);
    for (std::size_t i = 0; i < n; ++i) {
        shift_exponent(a, real[i], real[i], exponent, count.get());
        if (!symmetric) shift_exponent(a, imaginary[i], imaginary[i], exponent, count.get());
    }
}

void solve(Arithmetic &a, Values &h, std::size_t n, bool symmetric, bool vectors,
           Values &real, Values &imaginary, Values &vr, Values &vi,
           const D *epsilon, std::size_t maximum, std::size_t &iterations,
           std::uint32_t &status) {
    std::vector<std::size_t, Allocator<std::size_t>> order(n, 0,
        Allocator<std::size_t>(a.context().allocator));
    std::vector<unsigned char, Allocator<unsigned char>> seen(n, 0,
        Allocator<unsigned char>(a.context().allocator));
    std::size_t finish = 0;
    for (std::size_t root = 0; root < n; ++root) {
        if (seen[root]) continue;
        const auto first = finish;
        order[finish++] = root;
        seen[root] = 1;
        // Exact undirected connectivity identifies permuted diagonal blocks.
        // No numerical threshold is allowed to merge their spectral scales.
        for (std::size_t current = first; current < finish; ++current) {
            const auto row = order[current];
            for (std::size_t j = 0; j < n; ++j) {
                a.execution.step();
                if (!seen[j] && (!a.zero(h[row * n + j]) || !a.zero(h[j * n + row]))) {
                    seen[j] = 1;
                    order[finish++] = j;
                }
            }
        }
        const auto size = finish - first;
        if (size == n) {
            solve_block(a, h, n, symmetric, vectors, real, imaginary, vr, vi,
                        epsilon, maximum, iterations, status);
            return;
        }
        Values block(a, size * size), br(a, size), bi(a, symmetric ? 0 : size);
        Values bvr(a, vectors ? size * size : 0), bvi(a, vectors && !symmetric ? size * size : 0);
        for (std::size_t i = 0; i < size; ++i) for (std::size_t j = 0; j < size; ++j)
            a.copy(block[i * size + j], h[order[first + i] * n + order[first + j]]);
        solve_block(a, block, size, symmetric, vectors, br, bi, bvr, bvi,
                    epsilon, maximum, iterations, status);
        for (std::size_t j = 0; j < size; ++j) {
            a.copy(real[first + j], br[j]);
            if (!symmetric) a.copy(imaginary[first + j], bi[j]);
            if (vectors) for (std::size_t i = 0; i < size; ++i) {
                const auto target = order[first + i] * n + first + j;
                a.copy(vr[target], bvr[i * size + j]);
                if (!symmetric) a.copy(vi[target], bvi[i * size + j]);
            }
        }
    }
    if (symmetric) for (std::size_t i = 0; i < n; ++i) {
        std::size_t smallest = i;
        for (std::size_t j = i + 1; j < n; ++j)
            if (a.compare(real[j], real[smallest]) < 0) smallest = j;
        if (smallest == i) continue;
        real.swap_elements(i, smallest);
        if (vectors) for (std::size_t j = 0; j < n; ++j)
            vr.swap_elements(j * n + i, j * n + smallest);
    }
}
}
} // namespace lmmc::numeric::eigen

extern "C" lmmc_numeric_eigen_result_t lmmc_numeric_eigen_q(
    const lmmc_numeric_real_view_t *entries, std::size_t n, int symmetric,
    int vectors, std::size_t maximum, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_eigen_result_t>([&] {
        lmmc_numeric_eigen_result_t result{};
        Arithmetic output(context, result.status);
        if (!maximum || (symmetric != 0 && symmetric != 1) ||
            (vectors != 0 && vectors != 1)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        eigen::validate_matrix(entries, n, output.execution);
        const auto count = n * n;
        const auto policy = eigen::working_policy(*context, n);
        std::uint32_t working_status = 0;
        Arithmetic a(&policy, working_status);
        a.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
        if (symmetric) eigen::symmetry(entries, n, a);
        Values h(a, count);
        auto epsilon = a.make();
        eigen::load_matrix(a, h, entries, working_status);
        eigen::power_ten(a, epsilon.get(), -policy.decimal.precision + 8);
        Values real(a, n), imaginary(a, symmetric ? 0 : n);
        Values vr(a, vectors ? count : 0), vi(a, vectors && !symmetric ? count : 0);
        eigen::solve(a, h, n, symmetric != 0, vectors != 0, real, imaginary, vr, vi,
                     epsilon.get(), maximum, result.iterations, working_status);
        auto real_values = make_array(output, n);
        Array imaginary_values, real_vectors, imaginary_vectors;
        if (!symmetric) imaginary_values = make_array(output, n);
        if (vectors) {
            real_vectors = make_array(output, count);
            if (!symmetric) imaginary_vectors = make_array(output, count);
        }
        for (std::size_t i = 0; i < n; ++i) {
            output.round(real_values->values[i], real[i]);
            if (!symmetric) {
                output.round(imaginary_values->values[i], imaginary[i]);
            }
        }
        if (vectors) for (std::size_t i = 0; i < count; ++i) {
            output.round(real_vectors->values[i], vr[i]);
            if (!symmetric) output.round(imaginary_vectors->values[i], vi[i]);
        }
        output.execution.step(0);
        result.real_values = real_values.release();
        result.imaginary_values = imaginary_values.release();
        result.real_vectors = real_vectors.release();
        result.imaginary_vectors = imaginary_vectors.release();
        return result;
    });
}

extern "C" void lmmc_numeric_eigen_result_clear(lmmc_numeric_eigen_result_t *result) {
    if (!result) return;
    lmmc_numeric_array_delete(result->real_values);
    lmmc_numeric_array_delete(result->imaginary_values);
    lmmc_numeric_array_delete(result->real_vectors);
    lmmc_numeric_array_delete(result->imaginary_vectors);
    *result = {};
}

extern "C" lmmc_numeric_qz_result_t lmmc_numeric_qz_q(
    const lmmc_numeric_real_view_t *first, const lmmc_numeric_real_view_t *second,
    std::size_t n, std::size_t maximum, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_qz_result_t>([&] {
        lmmc_numeric_qz_result_t result{};
        Arithmetic output(context, result.status);
        if (!maximum) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        eigen::validate_matrix(first, n, output.execution);
        eigen::validate_matrix(second, n, output.execution);
        const auto policy = eigen::working_policy(*context, n);
        std::uint32_t status = 0;
        Arithmetic a(&policy, status);
        a.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
        const auto count = n * n;
        auto h = make_array(a, count), t = make_array(a, count);
        auto q = make_array(a, count), z = make_array(a, count);
        eigen::load_matrix(a, h->values, first, status);
        eigen::load_matrix(a, t->values, second, status);
        auto epsilon = a.make(), exponent = a.make();
        eigen::power_ten(a, epsilon.get(), -policy.decimal.precision + 8);
        auto scale = [&](Values &matrix) {
            std::int64_t shift = 0;
            bool nonzero = false;
            for (std::size_t i = 0; i < count; ++i) if (!a.zero(matrix[i])) {
                const auto e = eigen::adjusted_exponent(a, matrix[i]);
                if (!nonzero || shift < e) shift = e;
                nonzero = true;
            }
            if (shift) for (std::size_t i = 0; i < count; ++i)
                eigen::shift_exponent(a, matrix[i], matrix[i], -shift, exponent.get());
            return shift;
        };
        const auto hs = scale(h->values), ts = scale(t->values);
        eigen::Work work(a, n, epsilon.get());
        work.qz(h->values, t->values, q->values, z->values, maximum, result.iterations);
        eigen::working_range(status);
        for (std::size_t i = 0; i < count; ++i) {
            if (hs) eigen::shift_exponent(a, h->values[i], h->values[i], hs, exponent.get());
            if (ts) eigen::shift_exponent(a, t->values[i], t->values[i], ts, exponent.get());
            output.round(h->values[i], h->values[i]);
            output.round(t->values[i], t->values[i]);
            output.round(q->values[i], q->values[i]);
            output.round(z->values[i], z->values[i]);
        }
        output.execution.step(0);
        result.s = h.release();
        result.t = t.release();
        result.q = q.release();
        result.z = z.release();
        return result;
    });
}

extern "C" void lmmc_numeric_qz_result_clear(lmmc_numeric_qz_result_t *result) {
    if (!result) return;
    lmmc_numeric_array_delete(result->s);
    lmmc_numeric_array_delete(result->t);
    lmmc_numeric_array_delete(result->q);
    lmmc_numeric_array_delete(result->z);
    *result = {};
}
