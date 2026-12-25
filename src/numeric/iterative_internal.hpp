#pragma once

#include <lmmc/numeric_iterative.h>
#include "numeric_array_internal.hpp"

namespace lmmc::numeric::iterative {
using Indices = std::vector<std::size_t, Allocator<std::size_t>>;

struct Preconditioner {
    Arithmetic &a;
    lmmc_numeric_preconditioner_kind_t kind;
    Indices offsets, columns, diagonal;
    Values values, scratch;
    Preconditioner(Arithmetic &arithmetic, const lmmc_numeric_iterative_problem_t &problem,
                   const Values &entries, std::size_t n);
    void apply(const Values &input, Values &output);
};

struct Work {
    Arithmetic &a;
    const lmmc_numeric_iterative_problem_t &problem;
    std::uint32_t &status;
    std::size_t m, n, iterations = 0;
    lmmc_numeric_iterative_termination_t termination = LMMC_NUMERIC_ITERATIVE_BREAKDOWN;
    Values entries, b, x, r, ax, gradient, constants, scratch;
    std::vector<const D *, Allocator<const D *>> inputs;
    std::vector<D *, Allocator<D *>> outputs;
    Preconditioner preconditioner;
    // constants: absolute/relative tolerances, stopping threshold, initial/final
    // residual norms, operator norm estimate, normal residual norm, one, condition estimate.
    Work(Arithmetic &arithmetic, const lmmc_numeric_iterative_problem_t &input,
         std::uint32_t &working_status, std::size_t rows, std::size_t columns);
    void range() const;
    void apply(const Values &input, Values &output, bool transpose = false);
    void dot(D *out, const Values &left, const Values &right);
    void norm(D *out, const Values &input);
    void hypot(D *out, const D *left, const D *right);
    void axpy(Values &out, const D *scale, const Values &input);
    void divide(Values &out, const Values &input, const D *scale);
    bool residual();
    bool update(const D *scale, const Values &direction);
    void cg();
    void bicgstab();
    void gmres();
    void minres();
    void least_squares();
};

void load(Arithmetic &a, D *out, lmmc_numeric_real_view_t value);
std::size_t product(std::size_t left, std::size_t right);
} // namespace lmmc::numeric::iterative
