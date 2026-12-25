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

// Moler-Stewart implicit QZ. Return the bulge width, or zero for a
// converged complex pair. All shifts are homogeneous, including zero.
std::size_t Work::qz_shift(const Values &h, const Values &t, std::size_t low,
                           std::size_t end, std::size_t stalled) {
    const auto p = (end - 1) * (n + 1), r = end * (n + 1);
    const auto k = low * (n + 1);
    auto single = [&](const D *alpha, const D *beta) {
        a.multiply(v[0], alpha, t[k]);
        a.negate(v[0], v[0]);
        a.fma(v[0], beta, h[k], v[0]);
        a.multiply(v[1], beta, h[k + n]);
        return 2;
    };
    if (stalled && stalled % 10 == 0 && low + 1 < end) {
        a.abs(s[0], h[r - 1]);
        a.add(s[0], s[0], h[r]);
        return single(s[0], t[r]);
    }

    // det(H - x T) = b*x^2 - c*x + d on the trailing two rows.
    auto *b = s[0], *c = s[1], *d = s[2], *disc = s[3];
    a.multiply(b, t[p], t[r]);
    a.multiply(c, h[r - 1], t[p + 1]);
    a.negate(c, c);
    a.fma(c, h[p], t[r], c);
    a.fma(c, h[r], t[p], c);
    a.multiply(d, h[r - 1], h[p + 1]);
    a.negate(d, d);
    a.fma(d, h[p], h[r], d);
    // Evaluate the discriminant as a squared diagonal difference plus
    // the off-diagonal product, retaining closely spaced conjugate pairs.
    a.multiply(s[4], h[p], t[r]);
    a.add(s[4], s[4], s[4]);
    a.subtract(s[4], s[4], c);
    a.multiply(disc, h[p], t[p + 1]);
    a.negate(disc, disc);
    a.fma(disc, h[p + 1], t[p], disc);
    a.multiply(disc, disc, h[r - 1]);
    a.multiply(disc, disc, t[r]);
    a.integer(s[5], 4);
    a.multiply(disc, disc, s[5]);
    a.fma(disc, s[4], s[4], disc);
    if (a.zero(disc) || !lmmc_decimal_sign(disc)) {
        // Choose the root nearest H(end,end)/T(end,end), evaluating the
        // smaller root through the determinant to avoid cancellation.
        a.sqrt(disc, disc);
        a.multiply(s[4], h[r], t[p]);
        a.add(s[4], s[4], s[4]);
        const bool minus = a.compare(s[4], c) < 0;
        if (lmmc_decimal_sign(c)) a.negate(disc, disc);
        a.add(s[5], c, disc);
        if (minus != bool(lmmc_decimal_sign(c)) && !a.zero(s[5])) {
            a.add(s[6], d, d);
            return single(s[6], s[5]);
        }
        a.add(s[6], b, b);
        return single(s[5], s[6]);
    }
    if (low + 1 == end) return 0;

    // First column of the quadratic in H*T^{-1}, with the two leading
    // triangular denominators cleared. Only three entries can be nonzero.
    const auto j = k + n + 1;
    a.multiply(s[4], t[k + 1], h[k + n]);
    a.negate(s[4], s[4]);
    a.fma(s[4], t[j], h[k], s[4]);
    a.multiply(s[5], t[k], h[k + n]);
    a.multiply(s[6], t[k], t[j]);
    a.multiply(s[7], c, s[6]);
    a.negate(s[7], s[7]);
    a.fma(s[7], b, s[4], s[7]);
    a.multiply(s[5], b, s[5]);
    a.multiply(v[0], d, s[6]);
    a.multiply(v[0], v[0], t[k]);
    a.fma(v[0], h[k], s[7], v[0]);
    a.fma(v[0], h[k + 1], s[5], v[0]);
    a.multiply(v[1], h[k + n], s[7]);
    a.fma(v[1], h[j], s[5], v[1]);
    a.multiply(v[2], h[j + n], s[5]);
    return 3;
}

void Work::qz(Values &h, Values &t, Values &q, Values &z,
              std::size_t maximum, std::size_t &iterations) {
    for (std::size_t i = 0; i < n; ++i) {
        a.integer(q[i * n + i], 1);
        a.integer(z[i * n + i], 1);
    }
    auto rows = [&](std::size_t k, std::size_t count, std::size_t first) {
        reflector(count);
        left(h, k, count, first);
        left(t, k, count, k);
        right(q, k, count, n);
    };
    // Reverse a two-entry reflector to eliminate the left entry of a row.
    auto clear_left = [&](Values &matrix, std::size_t i, std::size_t j,
                          std::size_t last) {
        const auto index = i * n + j;
        if (a.zero(matrix[index])) return;
        a.copy(v[0], matrix[index + 1]);
        a.copy(v[1], matrix[index]);
        reflector(2);
        v.swap_elements(0, 1);
        right(h, j, 2, last + 1);
        right(t, j, 2, i + 1);
        right(z, j, 2, n);
        a.integer(matrix[index], 0);
        a.copy(matrix[index + 1], s[17]);
    };

    // QR of B followed by paired eliminations to Hessenberg-triangular form.
    for (std::size_t k = 0; k + 1 < n; ++k) {
        auto last = n - 1;
        while (last > k && a.zero(t[last * n + k])) --last;
        if (last == k) continue;
        for (auto i = k; i <= last; ++i) a.copy(v[i - k], t[i * n + k]);
        rows(k, last - k + 1, 0);
        a.copy(t[k * n + k], s[17]);
        for (auto i = k + 1; i <= last; ++i) a.integer(t[i * n + k], 0);
    }
    for (std::size_t k = 0; k + 2 < n; ++k) {
        for (auto i = n - 1; i > k + 1; --i) {
            if (a.zero(h[i * n + k])) continue;
            a.copy(v[0], h[(i - 1) * n + k]);
            a.copy(v[1], h[i * n + k]);
            rows(i - 1, 2, k + 1);
            a.copy(h[(i - 1) * n + k], s[17]);
            a.integer(h[i * n + k], 0);
            clear_left(t, i, i - 1, n - 1);
        }
    }

    std::size_t remaining = n, stalled = 0;
    while (remaining > 1) {
        const auto end = remaining - 1;
        auto low = end;
        while (low) {
            const auto i = low * (n + 1);
            if (a.zero(h[i - 1])) break;
            a.abs(s[0], h[i]);
            a.abs(s[1], h[i - n - 1]);
            a.add(s[0], s[0], s[1]);
            a.multiply(s[0], s[0], eps);
            a.abs(s[1], h[i - 1]);
            if (a.compare(s[1], s[0]) <= 0) {
                a.abs(s[2], h[i - n]);
                a.multiply(s[2], s[2], s[1]);
                a.multiply(s[0], s[0], s[0]);
                if (a.compare(s[2], s[0]) <= 0) {
                    a.integer(h[i - 1], 0);
                    break;
                }
            }
            --low;
        }
        if (low == end) {
            --remaining;
            stalled = 0;
            continue;
        }

        // Chase an infinite eigenvalue down the diagonal of T. Each left
        // elimination opens one bulge in H, closed from the right.
        auto zero = end + 1;
        for (auto i = low; i <= end; ++i) {
            const auto j = i * (n + 1);
            a.abs(s[0], t[j]);
            if (i > low) a.abs(s[1], t[j - n]); else a.integer(s[1], 0);
            if (i < end) {
                a.abs(s[2], t[j + 1]);
                a.add(s[1], s[1], s[2]);
            }
            a.multiply(s[1], s[1], eps);
            if (a.compare(s[0], s[1]) <= 0) {
                zero = i;
                a.integer(t[j], 0);
                break;
            }
        }
        if (zero <= end) {
            for (auto i = zero; i < end; ++i) {
                const auto j = i * (n + 1) + 1;
                a.copy(v[0], t[j]);
                a.copy(v[1], t[j + n]);
                rows(i, 2, i == low ? i : i - 1);
                a.copy(t[j], s[17]);
                a.integer(t[j + n], 0);
                if (i > low) clear_left(h, i + 1, i - 1, i + 1);
            }
            clear_left(h, end, end - 1, end);
            --remaining;
            stalled = 0;
            continue;
        }

        const auto width = qz_shift(h, t, low, end, stalled);
        if (!width) {
            // Diagonalize the triangular factor of a conjugate pair. Take
            // the dominant right singular direction first to avoid dividing
            // by a small singular value when restoring triangular form.
            const auto i = low * (n + 1), j = end * (n + 1);
            if (!a.zero(t[i + 1])) {
                a.multiply(s[0], t[i], t[i]);
                a.multiply(s[1], t[j], t[j]);
                a.fma(s[1], t[i + 1], t[i + 1], s[1]);
                a.subtract(s[0], s[0], s[1]);
                a.multiply(s[1], t[i], t[i + 1]);
                a.add(s[1], s[1], s[1]);
                norm(s[2], s, 0, 2, 1);
                if (lmmc_decimal_sign(s[0])) {
                    a.copy(v[0], s[1]);
                    a.subtract(v[1], s[2], s[0]);
                } else {
                    a.add(v[0], s[2], s[0]);
                    a.copy(v[1], s[1]);
                }
                reflector(2);
                right(h, low, 2, remaining);
                right(t, low, 2, remaining);
                right(z, low, 2, n);
                a.copy(v[0], t[i]);
                a.copy(v[1], t[j - 1]);
                rows(low, 2, low);
                a.copy(t[i], s[17]);
                a.integer(t[j - 1], 0);
                a.integer(t[i + 1], 0);
            }
            remaining -= 2;
            stalled = 0;
            continue;
        }
        if (iterations == maximum) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        ++iterations;
        ++stalled;
        for (auto k = low; k < end; ++k) {
            const auto count = std::min(width, remaining - k);
            if (k != low) for (std::size_t i = 0; i < count; ++i)
                a.copy(v[i], h[(k + i) * n + k - 1]);
            rows(k, count, k);
            if (k != low) {
                a.copy(h[k * n + k - 1], s[17]);
                for (std::size_t i = 1; i < count; ++i)
                    a.integer(h[(k + i) * n + k - 1], 0);
            }
            for (auto i = k + count - 1; i > k; --i)
                for (auto j = k; j < i; ++j)
                    clear_left(t, i, j, std::min(end, k + count));
        }
        // A real shift on an isolated pair is an exact split in real
        // arithmetic. Near a defective zero root both diagonals may vanish,
        // so compare the residual to the whole pair, not just the diagonal.
        if (low + 1 == end) {
            const auto i = end * (n + 1);
            a.abs(s[0], h[i - n - 1]);
            a.abs(s[1], h[i - n]);
            a.add(s[0], s[0], s[1]);
            a.abs(s[1], h[i]);
            a.add(s[0], s[0], s[1]);
            a.multiply(s[0], s[0], eps);
            a.abs(s[1], h[i - 1]);
            if (a.compare(s[1], s[0]) <= 0) a.integer(h[i - 1], 0);
        }
    }
    for (std::size_t i = 0; i < n; ++i) if (lmmc_decimal_sign(t[i * n + i])) {
        for (std::size_t j = 0; j < n; ++j) {
            const auto k = j * n + i;
            a.negate(h[k], h[k]);
            a.negate(t[k], t[k]);
            a.negate(z[k], z[k]);
        }
    }
}

} // namespace lmmc::numeric::eigen
