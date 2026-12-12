#include "eigen_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::eigen {

void Work::reflector(std::size_t count) {
    norm(s[17], v, 0, count, 1);
    if (a.zero(s[17])) {
        a.integer(s[16], 0);
        return;
    }
    a.copy(s[0], v[0]);
    if (!lmmc_decimal_sign(s[0])) a.negate(s[17], s[17]);
    a.divide(s[16], s[0], s[17]);
    a.subtract(s[16], s[22], s[16]);
    // Divide in two stages, avoiding overflow in x[0]-beta.
    a.divide(s[1], s[0], s[17]);
    a.subtract(s[1], s[1], s[22]);
    for (std::size_t i = 1; i < count; ++i) {
        a.divide(v[i], v[i], s[17]);
        a.divide(v[i], v[i], s[1]);
    }
    a.integer(v[0], 1);
}

void Work::left(Values &h, std::size_t first, std::size_t count, std::size_t column) {
    if (a.zero(s[16])) return;
    for (std::size_t j = column; j < n; ++j) {
        a.integer(s[8], 0);
        for (std::size_t i = 0; i < count; ++i)
            a.fma(s[8], v[i], h[(first + i) * n + j], s[8]);
        a.multiply(s[8], s[8], s[16]);
        for (std::size_t i = 0; i < count; ++i) {
            a.multiply(s[9], s[8], v[i]);
            a.subtract(h[(first + i) * n + j], h[(first + i) * n + j], s[9]);
        }
    }
}

void Work::right(Values &h, std::size_t first, std::size_t count, std::size_t rows) {
    if (a.zero(s[16])) return;
    for (std::size_t i = 0; i < rows; ++i) {
        a.integer(s[8], 0);
        for (std::size_t j = 0; j < count; ++j)
            a.fma(s[8], h[i * n + first + j], v[j], s[8]);
        a.multiply(s[8], s[8], s[16]);
        for (std::size_t j = 0; j < count; ++j) {
            a.multiply(s[9], s[8], v[j]);
            a.subtract(h[i * n + first + j], h[i * n + first + j], s[9]);
        }
    }
}

void Work::francis(Values &h, std::size_t low, std::size_t end, std::size_t stalled) {
    a.copy(s[0], h[end * n + end]);
    a.copy(s[1], h[(end - 1) * n + end - 1]);
    a.multiply(s[2], h[end * n + end - 1], h[(end - 1) * n + end]);
    if (stalled && stalled % 10 == 0) {
        a.abs(s[3], h[end * n + end - 1]);
        a.abs(s[4], h[(end - 1) * n + end - 2]);
        a.add(s[3], s[3], s[4]);
        a.rational(s[4], 3, 2);
        a.fma(s[0], s[4], s[3], s[0]);
        a.copy(s[1], s[0]);
        a.multiply(s[2], s[3], s[3]);
        a.rational(s[4], -7, 16);
        a.multiply(s[2], s[2], s[4]);
    }
    a.add(s[3], s[0], s[1]);
    a.multiply(s[4], s[0], s[1]);
    a.subtract(s[4], s[4], s[2]);
    a.subtract(s[5], h[low * n + low], s[3]);
    a.fma(v[0], h[low * n + low], s[5], s[4]);
    a.fma(v[0], h[low * n + low + 1], h[(low + 1) * n + low], v[0]);
    a.add(s[5], h[low * n + low], h[(low + 1) * n + low + 1]);
    a.subtract(s[5], s[5], s[3]);
    a.multiply(v[1], h[(low + 1) * n + low], s[5]);
    a.multiply(v[2], h[(low + 1) * n + low], h[(low + 2) * n + low + 1]);
    for (std::size_t k = low; k < end; ++k) {
        const std::size_t count = k + 1 == end ? 2 : 3;
        if (k != low) for (std::size_t i = 0; i < count; ++i)
            a.copy(v[i], h[(k + i) * n + k - 1]);
        reflector(count);
        if (k != low) {
            a.copy(h[k * n + k - 1], s[17]);
            for (std::size_t i = 1; i < count; ++i) a.integer(h[(k + i) * n + k - 1], 0);
        }
        left(h, k, count, k);
        right(h, k, count, std::min(k + count + 1, end + 1));
    }
}

void Work::pair(const Values &h, std::size_t k, Values &real, Values &imaginary) {
    const std::size_t indices[] = {k * n + k, k * n + k + 1,
                                   (k + 1) * n + k, (k + 1) * n + k + 1};
    std::int64_t exponent = 0;
    bool nonzero = false;
    for (const auto index : indices) if (!a.zero(h[index])) {
        const auto current = adjusted_exponent(a, h[index]);
        if (!nonzero || current > exponent) exponent = current;
        nonzero = true;
    }
    // A trailing block can be far smaller than its enclosing matrix. Form
    // its quadratic only after removing that block's common exponent.
    for (std::size_t i = 0; i < 4; ++i)
        shift_exponent(a, s[10 + i], h[indices[i]], -exponent, s[14]);
    a.add(s[0], s[10], s[13]);
    a.divide(s[0], s[0], s[23]);
    a.subtract(s[1], s[10], s[13]);
    a.divide(s[1], s[1], s[23]);
    a.multiply(s[2], s[11], s[12]);
    a.fma(s[2], s[1], s[1], s[2]);
    if (!a.zero(s[2]) && lmmc_decimal_sign(s[2])) {
        a.negate(s[2], s[2]);
        a.sqrt(s[2], s[2]);
        a.copy(real[k], s[0]);
        a.copy(real[k + 1], s[0]);
        a.copy(imaginary[k], s[2]);
        a.negate(imaginary[k + 1], s[2]);
    } else {
        a.sqrt(s[2], s[2]);
        if (lmmc_decimal_sign(s[0])) a.negate(s[2], s[2]);
        a.add(real[k], s[0], s[2]);
        if (a.zero(real[k])) a.copy(real[k + 1], real[k]);
        else {
            // The determinant quotient preserves a small second root.
            a.multiply(s[3], s[11], s[12]);
            a.negate(s[3], s[3]);
            a.fma(s[3], s[10], s[13], s[3]);
            a.divide(real[k + 1], s[3], real[k]);
        }
    }
    for (std::size_t i = k; i < k + 2; ++i) {
        shift_exponent(a, real[i], real[i], exponent, s[14]);
        shift_exponent(a, imaginary[i], imaginary[i], exponent, s[14]);
    }
}

void Work::schur(Values &h, Values &real, Values &imaginary,
                 std::size_t maximum, std::size_t &iterations) {
    // Householder similarity reduction; vectors are recovered from A-lambda I.
    for (std::size_t k = 0; k + 2 < n; ++k) {
        const auto count = n - k - 1;
        for (std::size_t i = 0; i < count; ++i) a.copy(v[i], h[(k + i + 1) * n + k]);
        reflector(count);
        a.copy(h[(k + 1) * n + k], s[17]);
        for (std::size_t i = k + 2; i < n; ++i) a.integer(h[i * n + k], 0);
        left(h, k + 1, count, k + 1);
        right(h, k + 1, count, n);
    }
    std::size_t remaining = n, stalled = 0;
    while (remaining) {
        const auto end = remaining - 1;
        auto low = end;
        while (low) {
            if (a.zero(h[low * n + low - 1])) break;
            a.abs(s[0], h[(low - 1) * n + low - 1]);
            a.abs(s[1], h[low * n + low]);
            a.add(s[0], s[0], s[1]);
            a.multiply(s[0], s[0], eps);
            a.abs(s[1], h[low * n + low - 1]);
            if (a.compare(s[1], s[0]) <= 0) {
                // A second test guards highly unbalanced off-diagonal pairs.
                a.abs(s[2], h[(low - 1) * n + low]);
                a.multiply(s[2], s[2], s[1]);
                a.multiply(s[0], s[0], s[0]);
                if (a.compare(s[2], s[0]) <= 0) {
                    a.integer(h[low * n + low - 1], 0);
                    break;
                }
            }
            --low;
        }
        if (low == end) {
            a.copy(real[end], h[end * n + end]);
            --remaining;
            stalled = 0;
        } else if (low + 1 == end) {
            pair(h, low, real, imaginary);
            remaining -= 2;
            stalled = 0;
        } else {
            if (iterations == maximum) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
            francis(h, low, end, stalled);
            ++iterations;
            ++stalled;
        }
    }
}

} // namespace lmmc::numeric::eigen
