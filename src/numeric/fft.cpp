#include <lmmc/numeric_fft.h>
#include <lmmc/decimal_arithmetic.h>

#include "numeric_array_internal.hpp"

namespace lmmc::numeric {
namespace {

bool power_of_two(std::size_t n) { return n && !(n & (n - 1)); }
bool power_of_four(std::size_t n) {
    if (!n) return false;
    while (n % 4 == 0) n /= 4;
    return n == 1;
}
std::size_t next_power(std::size_t n, std::size_t radix, const Execution &execution) {
    if (!n) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    std::size_t result = 1;
    while (result < n) {
        execution.step();
        if (result > SIZE_MAX / radix) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        result *= radix;
    }
    return result;
}
void storage_size(std::size_t n) {
    if (n > static_cast<std::size_t>(PTRDIFF_MAX) / (2 * sizeof(Decimal)))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
}
void inputs(const D *const *real, const D *const *imaginary, std::size_t n, Arithmetic &a) {
    if (!n || !real || !imaginary) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    storage_size(n);
    const auto bytes = n * sizeof(D *);
    if (reinterpret_cast<std::uintptr_t>(real) > UINTPTR_MAX - bytes ||
        reinterpret_cast<std::uintptr_t>(imaginary) > UINTPTR_MAX - bytes)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    for (std::size_t i = 0; i < n; ++i) {
        a.finite(real[i]);
        a.finite(imaginary[i]);
    }
}
lmmc_numeric_context_t working_context(const lmmc_numeric_context_t &context, std::size_t n) {
    std::int64_t guard = 16;
    do { guard += 2; n /= 10; } while (n);
    if (context.decimal.precision > LMMC_DECIMAL_MAX_PRECISION - guard)
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    auto result = context;
    result.decimal.precision += guard;
    result.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
    result.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
    result.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
    result.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
    return result;
}

/* Positive-phase roots. Axis roots are exact, including those used by chirps. */
class roots {
public:
    explicit roots(Arithmetic &a) : a_(a), scratch_(a, 3) {}
    void get(D *real, D *imaginary, std::size_t k, std::size_t n) {
        a_.execution.step();
        k %= n;
        if (!k || (n % 2 == 0 && k == n / 2)) {
            a_.integer(real, k ? -1 : 1);
            a_.integer(imaginary, 0);
            return;
        }
        if (n % 4 == 0 && (k == n / 4 || k == n - n / 4)) {
            a_.integer(real, 0);
            a_.integer(imaginary, k == n / 4 ? 1 : -1);
            return;
        }
        const bool negative_imaginary = k > n / 2;
        if (negative_imaginary) k = n - k;
        const bool negative_real = n % 2 == 0 && k > n / 4;
        if (negative_real) k = n / 2 - k;
        const bool exchange = n % 4 == 0 && k > n / 8;
        if (exchange) k = n / 4 - k;
        if (!pi_) pi_ = take(lmmc_numeric_pi_q(&a_.context()));
        a_.unsigned_integer(scratch_[0], k);
        a_.unsigned_integer(scratch_[1], n);
        a_.divide(scratch_[0], scratch_[0], scratch_[1]);
        a_.add(scratch_[0], scratch_[0], scratch_[0]);
        a_.multiply(scratch_[2], pi_.get(), scratch_[0]);
        auto c = take(lmmc_numeric_real_q(LMMC_NUMERIC_COS, {scratch_[2], nullptr}, &a_.context()));
        auto s = take(lmmc_numeric_real_q(LMMC_NUMERIC_SIN, {scratch_[2], nullptr}, &a_.context()));
        const auto *re = exchange ? s.get() : c.get();
        const auto *im = exchange ? c.get() : s.get();
        if (negative_real) a_.negate(real, re);
        else a_.copy(real, re);
        if (negative_imaginary) a_.negate(imaginary, im);
        else a_.copy(imaginary, im);
    }
private:
    Decimal take(lmmc_numeric_result_t result) {
        Decimal value(result.value);
        if (result.code != LMMC_NUMERIC_OK) throw Failure{result.code, result.status};
        if (!value) throw Failure{LMMC_NUMERIC_INTERNAL_INVARIANT};
        a_.check(1, result.status, value.get());
        return value;
    }
    Arithmetic &a_;
    Values scratch_;
    Decimal pi_;
};

class transform {
public:
    explicit transform(Arithmetic &a) : a_(a), scratch_(a, 14) {}

    /* Outputs may alias inputs; all products are read before publication. */
    void product(D *real, D *imaginary, const D *ar, const D *ai, const D *br, const D *bi) {
        a_.execution.step();
        std::uint32_t flags = 0;
        const auto real_ok = lmmc_decimal_sum_products_q(scratch_[12], ar, br, ai, bi, 1,
            &a_.context().decimal, &flags);
        a_.check(real_ok, flags, scratch_[12]);
        a_.execution.step();
        flags = 0;
        const auto imaginary_ok = lmmc_decimal_sum_products_q(scratch_[13], ar, bi, ai, br, 0,
            &a_.context().decimal, &flags);
        a_.check(imaginary_ok, flags, scratch_[13]);
        a_.copy(real, scratch_[12]);
        a_.copy(imaginary, scratch_[13]);
    }

    void radix(Values &data, const Values &roots, std::size_t n, bool inverse, bool radix4) {
        if (n <= 1) return;
        const std::size_t radix = radix4 ? 4 : 2;
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t reversed = 0, value = i;
            for (std::size_t places = n; places > 1; places /= radix) {
                a_.execution.step();
                reversed = reversed * radix + value % radix;
                value /= radix;
            }
            if (reversed > i) {
                data.swap_elements(2 * i, 2 * reversed);
                data.swap_elements(2 * i + 1, 2 * reversed + 1);
            }
        }
        for (std::size_t length = radix;; length *= radix) {
            const auto part = length / radix;
            const auto stride = n / length;
            for (std::size_t base = 0; base < n; base += length) {
                for (std::size_t j = 0; j < part; ++j) {
                    a_.execution.step();
                    a_.copy(scratch_[0], data[2 * (base + j)]);
                    a_.copy(scratch_[1], data[2 * (base + j) + 1]);
                    for (std::size_t r = 1; r < radix; ++r)
                        rotate(scratch_[2 * r], scratch_[2 * r + 1],
                            data[2 * (base + j + r * part)], data[2 * (base + j + r * part) + 1],
                            roots, j * r * stride, n, inverse);
                    if (radix4) {
                        for (std::size_t c = 0; c < 2; ++c) {
                            a_.add(scratch_[8 + c], scratch_[c], scratch_[4 + c]);
                            a_.subtract(scratch_[10 + c], scratch_[c], scratch_[4 + c]);
                            a_.add(scratch_[c], scratch_[2 + c], scratch_[6 + c]);
                            a_.subtract(scratch_[4 + c], scratch_[2 + c], scratch_[6 + c]);
                            a_.add(data[2 * (base + j) + c], scratch_[8 + c], scratch_[c]);
                            a_.subtract(data[2 * (base + j + 2 * part) + c], scratch_[8 + c], scratch_[c]);
                        }
                        // u +/- i*v, with -i for the forward odd branch.
                        if (inverse) {
                            a_.subtract(data[2 * (base + j + part)], scratch_[10], scratch_[5]);
                            a_.add(data[2 * (base + j + part) + 1], scratch_[11], scratch_[4]);
                            a_.add(data[2 * (base + j + 3 * part)], scratch_[10], scratch_[5]);
                            a_.subtract(data[2 * (base + j + 3 * part) + 1], scratch_[11], scratch_[4]);
                        } else {
                            a_.add(data[2 * (base + j + part)], scratch_[10], scratch_[5]);
                            a_.subtract(data[2 * (base + j + part) + 1], scratch_[11], scratch_[4]);
                            a_.subtract(data[2 * (base + j + 3 * part)], scratch_[10], scratch_[5]);
                            a_.add(data[2 * (base + j + 3 * part) + 1], scratch_[11], scratch_[4]);
                        }
                    } else {
                        for (std::size_t c = 0; c < 2; ++c) {
                            a_.add(data[2 * (base + j) + c], scratch_[c], scratch_[2 + c]);
                            a_.subtract(data[2 * (base + j + part) + c], scratch_[c], scratch_[2 + c]);
                        }
                    }
                }
            }
            if (length == n) break;
        }
        if (inverse) normalize(data, n);
    }

    void normalize(Values &data, std::size_t n) {
        a_.unsigned_integer(scratch_[0], n);
        for (std::size_t i = 0; i < 2 * n; ++i) a_.divide(data[i], data[i], scratch_[0]);
    }

private:
    void rotate(D *real, D *imaginary, const D *ar, const D *ai,
        const Values &roots, std::size_t k, std::size_t n, bool inverse) {
        if (!k) {
            a_.copy(real, ar);
            a_.copy(imaginary, ai);
        } else if (k == n / 4 && n % 4 == 0) {
            if (inverse) { a_.negate(real, ai); a_.copy(imaginary, ar); }
            else { a_.copy(real, ai); a_.negate(imaginary, ar); }
        } else if (k == n / 2 && n % 2 == 0) {
            a_.negate(real, ar);
            a_.negate(imaginary, ai);
        } else {
            const D *imag = roots[2 * k + 1];
            if (!inverse) { a_.negate(scratch_[11], imag); imag = scratch_[11]; }
            product(real, imaginary, ar, ai, roots[2 * k], imag);
        }
    }
    Arithmetic &a_;
    Values scratch_;
};

Values root_table(Arithmetic &a, roots &roots, std::size_t n) {
    Values result(a, 2 * n);
    const auto quarter = n / 4;
    for (std::size_t k = 0; k <= n / 2; ++k) {
        if (n % 4 == 0 && k > n / 8) {
            if (k <= quarter) {
                a.copy(result[2 * k], result[2 * (quarter - k) + 1]);
                a.copy(result[2 * k + 1], result[2 * (quarter - k)]);
            } else {
                a.negate(result[2 * k], result[2 * (2 * quarter - k)]);
                a.copy(result[2 * k + 1], result[2 * (2 * quarter - k) + 1]);
            }
        } else roots.get(result[2 * k], result[2 * k + 1], k, n);
        if (k && k != n - k) {
            a.copy(result[2 * (n - k)], result[2 * k]);
            a.negate(result[2 * (n - k) + 1], result[2 * k + 1]);
        }
    }
    return result;
}

std::size_t add_mod(std::size_t a, std::size_t b, std::size_t modulus) {
    return a >= modulus - b ? a - (modulus - b) : a + b;
}

void bluestein(Values &data, std::size_t n, std::size_t m, bool inverse,
    Arithmetic &a, roots &roots, transform &transform) {
    Values left(a, 2 * m), right(a, 2 * m), chirp(a, 2 * n);
    for (std::size_t i = 0; i < 2 * m; ++i) {
        a.integer(left[i], 0);
        a.integer(right[i], 0);
    }
    const auto modulus = 2 * n;
    std::size_t square = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (k <= n / 2) {
            roots.get(chirp[2 * k], chirp[2 * k + 1], square, modulus);
            if (!inverse) a.negate(chirp[2 * k + 1], chirp[2 * k + 1]);
        } else {
            // (n-k)^2 differs from k^2 by n^2 modulo 2*n.
            const auto mirror = n - k;
            if (n % 2) {
                a.negate(chirp[2 * k], chirp[2 * mirror]);
                a.negate(chirp[2 * k + 1], chirp[2 * mirror + 1]);
            } else {
                a.copy(chirp[2 * k], chirp[2 * mirror]);
                a.copy(chirp[2 * k + 1], chirp[2 * mirror + 1]);
            }
        }
        if (k == 0) {
            a.copy(left[0], data[0]);
            a.copy(left[1], data[1]);
        } else {
            transform.product(left[2 * k], left[2 * k + 1], data[2 * k], data[2 * k + 1],
                chirp[2 * k], chirp[2 * k + 1]);
        }
        a.copy(right[2 * k], chirp[2 * k]);
        a.negate(right[2 * k + 1], chirp[2 * k + 1]);
        if (k) {
            a.copy(right[2 * (m - k)], right[2 * k]);
            a.copy(right[2 * (m - k) + 1], right[2 * k + 1]);
        }
        square = add_mod(square, 2 * k + 1, modulus);
    }
    auto table = root_table(a, roots, m);
    const bool radix4 = power_of_four(m);
    transform.radix(left, table, m, false, radix4);
    transform.radix(right, table, m, false, radix4);
    for (std::size_t k = 0; k < m; ++k)
        transform.product(left[2 * k], left[2 * k + 1], left[2 * k], left[2 * k + 1],
            right[2 * k], right[2 * k + 1]);
    transform.radix(left, table, m, true, radix4);
    for (std::size_t k = 0; k < n; ++k)
        transform.product(data[2 * k], data[2 * k + 1], left[2 * k], left[2 * k + 1],
            chirp[2 * k], chirp[2 * k + 1]);
    if (inverse) transform.normalize(data, n);
}

} // namespace
} // namespace lmmc::numeric

extern "C" lmmc_numeric_array_result_t lmmc_numeric_fft_q(
    const lmmc_decimal_t *const *real, const lmmc_decimal_t *const *imaginary,
    size_t size, lmmc_numeric_fft_direction_t direction,
    lmmc_numeric_fft_algorithm_t algorithm, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic final(context, status);
        const auto direction_value = enum_value(direction), algorithm_value = enum_value(algorithm);
        if ((direction_value != LMMC_NUMERIC_FFT_FORWARD && direction_value != LMMC_NUMERIC_FFT_INVERSE) ||
            (algorithm_value != LMMC_NUMERIC_FFT_AUTO && algorithm_value != LMMC_NUMERIC_FFT_RADIX4) ||
            (algorithm == LMMC_NUMERIC_FFT_RADIX4 && !power_of_four(size)))
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        inputs(real, imaginary, size, final);
        const auto workspace = power_of_two(size) ? size : next_power(2 * size - 1, 2, final.execution);
        storage_size(workspace);
        auto policy = working_context(*context, workspace);
        std::uint32_t working_status = 0;
        Arithmetic a(&policy, working_status);
        a.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
        auto result = make_array(a, 2 * size);
        for (std::size_t k = 0; k < size; ++k) {
            a.copy(result->values[2 * k], real[k]);
            a.copy(result->values[2 * k + 1], imaginary[k]);
        }
        if (size > 1) {
            roots roots(a);
            transform transform(a);
            const bool inverse = direction == LMMC_NUMERIC_FFT_INVERSE;
            if (power_of_two(size)) {
                auto table = root_table(a, roots, size);
                transform.radix(result->values, table, size, inverse, power_of_four(size));
            } else bluestein(result->values, size, workspace, inverse, a, roots, transform);
        }
        for (std::size_t k = 0; k < 2 * size; ++k) final.round(result->values[k], result->values[k]);
        // A rounded twiddle or intermediate is still inexact if final rounding is exact.
        status |= working_status;
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}

extern "C" lmmc_numeric_fft_size_result_t lmmc_numeric_fft_radix4_next_size_q(
    size_t size, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_fft_size_result_t>([&] {
        Execution execution(context);
        return lmmc_numeric_fft_size_result_t{LMMC_NUMERIC_OK, 0, next_power(size, 4, execution)};
    });
}

extern "C" lmmc_numeric_array_result_t lmmc_numeric_fft_radix4_pad_q(
    const lmmc_decimal_t *const *real, const lmmc_decimal_t *const *imaginary,
    size_t size, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_array_result_t>([&] {
        std::uint32_t status = 0;
        Arithmetic a(context, status);
        inputs(real, imaginary, size, a);
        const auto count = next_power(size, 4, a.execution);
        storage_size(count);
        auto result = make_array(a, 2 * count);
        for (std::size_t k = 0; k < size; ++k) {
            a.copy(result->values[2 * k], real[k]);
            a.copy(result->values[2 * k + 1], imaginary[k]);
        }
        for (std::size_t k = 2 * size; k < 2 * count; ++k) a.integer(result->values[k], 0);
        return lmmc_numeric_array_result_t{LMMC_NUMERIC_OK, status, result.release()};
    });
}
