#include "iterative_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::iterative {

Preconditioner::Preconditioner(Arithmetic &arithmetic,
    const lmmc_numeric_iterative_problem_t &problem, const Values &entries, std::size_t n)
    : a(arithmetic), kind(problem.options.preconditioner),
      offsets(Allocator<std::size_t>(a.context().allocator)),
      columns(Allocator<std::size_t>(a.context().allocator)),
      diagonal(Allocator<std::size_t>(a.context().allocator)), values(a),
      scratch(a, kind >= LMMC_NUMERIC_PRECONDITIONER_ILU0 ? 3 : 0) {
    if (kind == LMMC_NUMERIC_PRECONDITIONER_NONE) return;
    const auto &matrix = *problem.matrix;
    if (kind == LMMC_NUMERIC_PRECONDITIONER_JACOBI) {
        values.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto value = a.make();
            bool found = false;
            for (auto k = matrix.row_offsets[i]; k < matrix.row_offsets[i + 1]; ++k) {
                a.execution.step();
                if (matrix.column_indices[k] == i) {
                    a.copy(value.get(), entries[k]);
                    found = true;
                    break;
                }
            }
            if (!found || a.zero(value.get()) ||
                (problem.options.method == LMMC_NUMERIC_ITERATIVE_MINRES && lmmc_decimal_sign(value.get())))
                throw Failure{LMMC_NUMERIC_DOMAIN};
            values.append(std::move(value));
        }
        return;
    }
    diagonal.resize(n);

    const bool dropping = kind == LMMC_NUMERIC_PRECONDITIONER_ILUT;
    if (dropping) load(a, scratch[2], problem.options.drop_tolerance);
    offsets.reserve(n + 1);
    offsets.push_back(0);
    Values row(a, n);
    Indices active{Allocator<std::size_t>(a.context().allocator)};
    Indices candidates{Allocator<std::size_t>(a.context().allocator)};
    Indices kept{Allocator<std::size_t>(a.context().allocator)};
    active.reserve(n);
    candidates.reserve(n);
    kept.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        active.clear();
        for (auto k = matrix.row_offsets[i]; k < matrix.row_offsets[i + 1]; ++k) {
            const auto j = matrix.column_indices[k];
            active.push_back(j);
            a.copy(row[j], entries[k]);
        }
        auto position = std::lower_bound(active.begin(), active.end(), i,
            [&](std::size_t l, std::size_t r) { a.execution.step(); return l < r; });
        if (position == active.end() || *position != i) {
            if (!dropping) throw Failure{LMMC_NUMERIC_DOMAIN};
            a.execution.step(static_cast<std::size_t>(active.end() - position));
            active.insert(position, i);
            a.integer(row[i], 0);
        }
        for (std::size_t p = 0; p < active.size() && active[p] < i; ++p) {
            const auto j = active[p];
            if (a.zero(row[j])) continue;
            a.divide(row[j], row[j], values[diagonal[j]]);
            if (dropping) {
                a.abs(scratch[0], row[j]);
                if (a.compare(scratch[0], scratch[2]) < 0) {
                    a.integer(row[j], 0);
                    continue;
                }
            }
            for (auto k = diagonal[j] + 1; k < offsets[j + 1]; ++k) {
                const auto col = columns[k];
                auto found = std::lower_bound(active.begin() + static_cast<std::ptrdiff_t>(p + 1),
                    active.end(), col, [&](std::size_t l, std::size_t r) {
                        a.execution.step(); return l < r;
                    });
                if (found == active.end() || *found != col) {
                    if (!dropping) continue;
                    a.execution.step(static_cast<std::size_t>(active.end() - found));
                    active.insert(found, col);
                    a.integer(row[col], 0);
                }
                a.negate(scratch[0], row[j]);
                a.fma(row[col], scratch[0], values[k], row[col]);
            }
        }
        if (a.zero(row[i])) throw Failure{LMMC_NUMERIC_DOMAIN};
        kept.clear();
        if (dropping) {
            // Keep at most maximum_fill entries on each side of the diagonal.
            // Ties are resolved by column, independently of allocator/layout.
            for (int upper = 0; upper < 2; ++upper) {
                candidates.clear();
                for (const auto j : active) {
                    a.execution.step();
                    if (j == i || (j > i) != (upper != 0) || a.zero(row[j])) continue;
                    a.abs(scratch[0], row[j]);
                    if (a.compare(scratch[0], scratch[2]) >= 0) candidates.push_back(j);
                }
                std::sort(candidates.begin(), candidates.end(), [&](std::size_t l, std::size_t r) {
                    a.abs(scratch[0], row[l]);
                    a.abs(scratch[1], row[r]);
                    const auto order = a.compare(scratch[0], scratch[1]);
                    return order ? order > 0 : l < r;
                });
                const auto count = std::min(candidates.size(), problem.options.maximum_fill);
                for (std::size_t k = 0; k < count; ++k) kept.push_back(candidates[k]);
            }
            kept.push_back(i);
            std::sort(kept.begin(), kept.end(), [&](std::size_t l, std::size_t r) {
                a.execution.step(); return l < r;
            });
        } else {
            for (const auto j : active) { a.execution.step(); kept.push_back(j); }
        }
        for (const auto j : kept) {
            if (j == i) diagonal[i] = values.size();
            auto value = a.make();
            a.copy(value.get(), row[j]);
            columns.push_back(j);
            values.append(std::move(value));
        }
        offsets.push_back(values.size());
    }
}

void Preconditioner::apply(const Values &input, Values &output) {
    if (kind == LMMC_NUMERIC_PRECONDITIONER_NONE) { output.copy(input, a); return; }
    if (kind == LMMC_NUMERIC_PRECONDITIONER_JACOBI) {
        for (std::size_t i = 0; i < input.size(); ++i) a.divide(output[i], input[i], values[i]);
        return;
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        a.copy(output[i], input[i]);
        for (auto k = offsets[i]; k < diagonal[i]; ++k) {
            a.negate(scratch[0], values[k]);
            a.fma(output[i], scratch[0], output[columns[k]], output[i]);
        }
    }
    for (auto i = input.size(); i-- > 0;) {
        for (auto k = diagonal[i] + 1; k < offsets[i + 1]; ++k) {
            a.negate(scratch[0], values[k]);
            a.fma(output[i], scratch[0], output[columns[k]], output[i]);
        }
        a.divide(output[i], output[i], values[diagonal[i]]);
    }
}

} // namespace lmmc::numeric::iterative
