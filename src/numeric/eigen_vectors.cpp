#include "eigen_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::eigen {
namespace {
class complex {
public:
    explicit complex(Arithmetic &arithmetic) : a(arithmetic), s(arithmetic, 8) {}
    void multiply(D *real, D *imag, const D *ar, const D *ai, const D *br, const D *bi) {
        a.multiply(s[0], ar, br);
        a.multiply(s[1], ai, bi);
        a.subtract(s[2], s[0], s[1]);
        a.multiply(s[0], ar, bi);
        a.fma(s[3], ai, br, s[0]);
        a.copy(real, s[2]);
        a.copy(imag, s[3]);
    }
    void divide(D *real, D *imag, const D *ar, const D *ai, const D *br, const D *bi) {
        a.abs(s[0], br);
        a.abs(s[1], bi);
        // Smith division avoids squaring a tiny pivot.
        if (a.compare(s[0], s[1]) >= 0) {
            a.divide(s[0], bi, br);
            a.fma(s[1], bi, s[0], br);
            a.fma(s[2], ai, s[0], ar);
            a.multiply(s[3], ar, s[0]);
            a.subtract(s[3], ai, s[3]);
        } else {
            a.divide(s[0], br, bi);
            a.fma(s[1], br, s[0], bi);
            a.fma(s[2], ar, s[0], ai);
            a.multiply(s[3], ai, s[0]);
            a.subtract(s[3], s[3], ar);
        }
        a.divide(s[2], s[2], s[1]);
        a.divide(s[3], s[3], s[1]);
        a.copy(real, s[2]);
        a.copy(imag, s[3]);
    }
private:
    Arithmetic &a;
    Values s;
};
}

void Work::vectors(const Values &matrix, const Values &real, const Values &imaginary,
                   Values &vr, Values &vi) {
    Values shifted(a, 2 * n * n), solution(a, 2 * n);
    std::vector<std::size_t, Allocator<std::size_t>> permutation(n, 0,
        Allocator<std::size_t>(a.context().allocator));
    complex c(a);
    a.integer(s[10], 0);
    for (std::size_t i = 0; i < n * n; ++i) {
        a.abs(s[0], matrix[i]);
        if (a.compare(s[0], s[10]) > 0) a.copy(s[10], s[0]);
    }
    a.unsigned_integer(s[11], n);
    a.multiply(s[11], s[11], eps);
    a.integer(s[12], 100);
    a.multiply(s[11], s[11], s[12]);
    for (std::size_t column = 0; column < n; ++column) {
        if (column && !a.zero(imaginary[column]) && lmmc_decimal_sign(imaginary[column])) {
            for (std::size_t i = 0; i < n; ++i) {
                a.copy(vr[i * n + column], vr[i * n + column - 1]);
                a.negate(vi[i * n + column], vi[i * n + column - 1]);
            }
            continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
            permutation[i] = i;
            a.integer(solution[2 * i], 0);
            a.integer(solution[2 * i + 1], 0);
            for (std::size_t j = 0; j < n; ++j) {
                const auto k = 2 * (i * n + j);
                a.copy(shifted[k], matrix[i * n + j]);
                a.integer(shifted[k + 1], 0);
                if (i == j) {
                    a.subtract(shifted[k], shifted[k], real[column]);
                    a.negate(shifted[k + 1], imaginary[column]);
                }
            }
        }
        // Complete pivoting leaves the smallest pivot free. Unlike an inverse
        // solve this remains defined at an exactly repeated or defective root.
        std::size_t rank = 0;
        for (; rank + 1 < n; ++rank) {
            std::size_t row = rank, col = rank;
            a.integer(s[0], 0);
            for (std::size_t i = rank; i < n; ++i) for (std::size_t j = rank; j < n; ++j) {
                const auto k = 2 * (i * n + j);
                a.abs(s[1], shifted[k]);
                a.abs(s[2], shifted[k + 1]);
                a.add(s[1], s[1], s[2]);
                if (a.compare(s[1], s[0]) > 0) {
                    a.copy(s[0], s[1]);
                    row = i;
                    col = j;
                }
            }
            if (a.zero(s[0])) break;
            if (row != rank) for (std::size_t j = 0; j < 2 * n; ++j)
                shifted.swap_elements(2 * rank * n + j, 2 * row * n + j);
            if (col != rank) {
                for (std::size_t i = 0; i < n; ++i) for (std::size_t part = 0; part < 2; ++part)
                    shifted.swap_elements(2 * (i * n + rank) + part, 2 * (i * n + col) + part);
                std::swap(permutation[rank], permutation[col]);
            }
            const auto pivot = 2 * (rank * n + rank);
            for (std::size_t i = rank + 1; i < n; ++i) {
                const auto first = 2 * (i * n + rank);
                c.divide(s[4], s[5], shifted[first], shifted[first + 1], shifted[pivot], shifted[pivot + 1]);
                a.integer(shifted[first], 0);
                a.integer(shifted[first + 1], 0);
                for (std::size_t j = rank + 1; j < n; ++j) {
                    const auto top = 2 * (rank * n + j), target = 2 * (i * n + j);
                    c.multiply(s[6], s[7], s[4], s[5], shifted[top], shifted[top + 1]);
                    a.subtract(shifted[target], shifted[target], s[6]);
                    a.subtract(shifted[target + 1], shifted[target + 1], s[7]);
                }
            }
        }
        a.integer(solution[2 * (rank + column % (n - rank))], 1);
        for (std::size_t i = rank; i-- > 0;) {
            a.integer(s[4], 0);
            a.integer(s[5], 0);
            for (std::size_t j = i + 1; j < n; ++j) {
                const auto k = 2 * (i * n + j);
                c.multiply(s[6], s[7], shifted[k], shifted[k + 1], solution[2 * j], solution[2 * j + 1]);
                a.subtract(s[4], s[4], s[6]);
                a.subtract(s[5], s[5], s[7]);
            }
            const auto k = 2 * (i * n + i);
            c.divide(solution[2 * i], solution[2 * i + 1], s[4], s[5], shifted[k], shifted[k + 1]);
        }
        norm(s[0], solution, 0, 2 * n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            a.divide(vr[permutation[i] * n + column], solution[2 * i], s[0]);
            a.divide(vi[permutation[i] * n + column], solution[2 * i + 1], s[0]);
        }
        a.abs(s[12], real[column]);
        a.abs(s[13], imaginary[column]);
        a.add(s[12], s[12], s[13]);
        a.add(s[12], s[12], s[10]);
        a.multiply(s[12], s[12], s[11]);
        for (std::size_t i = 0; i < n; ++i) {
            a.integer(s[4], 0);
            a.integer(s[5], 0);
            for (std::size_t j = 0; j < n; ++j) {
                a.fma(s[4], matrix[i * n + j], vr[j * n + column], s[4]);
                a.fma(s[5], matrix[i * n + j], vi[j * n + column], s[5]);
            }
            c.multiply(s[6], s[7], real[column], imaginary[column], vr[i * n + column], vi[i * n + column]);
            a.subtract(s[4], s[4], s[6]);
            a.subtract(s[5], s[5], s[7]);
            a.abs(s[4], s[4]);
            a.abs(s[5], s[5]);
            a.add(s[4], s[4], s[5]);
            if (a.compare(s[4], s[12]) > 0) throw Failure{LMMC_NUMERIC_NONCONVERGENCE};
        }
    }
}

} // namespace lmmc::numeric::eigen
