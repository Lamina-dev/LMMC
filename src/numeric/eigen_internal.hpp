#pragma once

#include "numeric_array_internal.hpp"
#include <lmmc/numeric_eigen.h>

namespace lmmc::numeric::eigen {

void power_ten(Arithmetic &a, D *out, std::int64_t exponent);
std::int64_t adjusted_exponent(Arithmetic &a, const D *value);
void shift_exponent(Arithmetic &a, D *out, const D *value,
                    std::int64_t exponent, D *count);

class Work {
public:
    Work(Arithmetic &arithmetic, std::size_t size, const D *epsilon)
        : a(arithmetic), n(size), s(arithmetic, 24), v(arithmetic, size), eps(epsilon) {
        a.integer(s[22], 1);
        a.integer(s[23], 2);
    }
    Arithmetic &a;
    std::size_t n;
    Values s;
    Values v;
    const D *eps;

    void norm(D *out, const Values &values, std::size_t first,
              std::size_t count, std::size_t stride);
    void symmetric(Values &h, Values &real, Values *vectors,
                   std::size_t maximum, std::size_t &iterations);
    void schur(Values &h, Values &real, Values &imaginary,
               std::size_t maximum, std::size_t &iterations);
    void qz(Values &h, Values &t, Values &q, Values &z,
            std::size_t maximum, std::size_t &iterations);
    void vectors(const Values &matrix, const Values &real, const Values &imaginary,
                 Values &vr, Values &vi);
private:
    void reflector(std::size_t count);
    void left(Values &h, std::size_t first, std::size_t count, std::size_t column);
    void right(Values &h, std::size_t first, std::size_t count, std::size_t rows);
    void pair(const Values &h, std::size_t k, Values &real, Values &imaginary);
    void francis(Values &h, std::size_t low, std::size_t end, std::size_t stalled);
    std::size_t qz_shift(const Values &h, const Values &t, std::size_t low,
                         std::size_t end, std::size_t stalled);
};

} // namespace lmmc::numeric::eigen
