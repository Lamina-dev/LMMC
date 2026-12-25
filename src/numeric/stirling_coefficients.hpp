#pragma once

#include "certified_real.hpp"
#include "decimal_arithmetic.hpp"

namespace lmmc::numeric::certified {

// Absolute B_(2n)/(2n(2n-1)), requested in ascending order from n=1.
class stirling_coefficients {
public:
    explicit stirling_coefficients(Work &work)
        : work_(work), tangent_(Allocator<Interval>(work.allocator())) {
        tangent_.push_back(work.integer(1));
    }

    Interval coefficient(std::uint64_t n) {
        // tan(z)=sum t_n*z^(2n-1), tan'=1+tan^2. All operations in
        // (2n-1)t_n=sum t_k*t_(n-k) are positive: unlike Bernoulli's
        // subtractive recurrence, increasing n does not lose precision.
        while (tangent_.size() < n) {
            const auto m = static_cast<std::uint64_t>(tangent_.size()) + 1;
            work_.term(m);
            auto next = work_.integer(0);
            for (std::uint64_t k = 1; k < m; ++k) {
                work_.term(k);
                next = work_.add(next, work_.multiply(tangent_[static_cast<std::size_t>(k - 1)],
                    tangent_[static_cast<std::size_t>(m - k - 1)]));
            }
            tangent_.push_back(work_.divide(next, work_.integer(2 * m - 1)));
        }
        // Each correction restarts at n=1, but shares the tangent table.
        if (n == 1) {
            factorial_ = work_.integer(1);
            fourth_power_ = work_.integer(4);
        } else {
            factorial_ = work_.multiply(factorial_, work_.integer(2 * n - 3));
            factorial_ = work_.multiply(factorial_, work_.integer(2 * n - 2));
            fourth_power_ = work_.multiply(fourth_power_, work_.integer(4));
        }
        auto numerator = work_.multiply(tangent_[static_cast<std::size_t>(n - 1)], factorial_);
        auto denominator = work_.multiply(fourth_power_, work_.subtract(fourth_power_, work_.integer(1)));
        return work_.divide(numerator, denominator);
    }
private:
    Work &work_;
    std::vector<Interval, Allocator<Interval>> tangent_;
    Interval factorial_;
    Interval fourth_power_;
};

} // namespace lmmc::numeric::certified
