#include "iterative_internal.hpp"

#include <lmmc/decimal_digits.h>
#include <algorithm>

namespace lmmc::numeric::iterative {

std::size_t product(std::size_t left, std::size_t right) {
    if (right && left > static_cast<std::size_t>(PTRDIFF_MAX) / right / sizeof(Decimal))
        throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    return left * right;
}

void load(Arithmetic &a, D *out, lmmc_numeric_real_view_t value) {
    validate_view(value, a.execution);
    if (value.denominator) a.divide(out, value.numerator, value.denominator);
    else a.copy(out, value.numerator);
}

namespace {
Values matrix_values(Arithmetic &a, const lmmc_numeric_sparse_view_t *matrix) {
    Values values(a, matrix ? matrix->nonzeros : 0);
    if (matrix) for (std::size_t i = 0; i < matrix->nonzeros; ++i)
        load(a, values[i], matrix->values[i]);
    return values;
}

void symmetry(Arithmetic &a, const lmmc_numeric_sparse_view_t &matrix) {
    auto left = a.make(), right = a.make();
    for (std::size_t i = 0; i < matrix.rows; ++i) {
        for (auto k = matrix.row_offsets[i]; k < matrix.row_offsets[i + 1]; ++k) {
            const auto j = matrix.column_indices[k];
            const auto x = matrix.values[k];
            a.execution.step();
            if (i == j || a.zero(x.numerator)) continue;
            const auto begin = matrix.column_indices + matrix.row_offsets[j];
            const auto end = matrix.column_indices + matrix.row_offsets[j + 1];
            auto found = std::lower_bound(begin, end, i, [&](std::size_t l, std::size_t r) {
                a.execution.step(); return l < r;
            });
            if (found == end || *found != i) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            const auto y = matrix.values[static_cast<std::size_t>(found - matrix.column_indices)];
            if (!x.denominator && !y.denominator) {
                if (a.compare(x.numerator, y.numerator)) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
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
            std::uint32_t flags = 0;
            Arithmetic exact(&policy, flags);
            exact.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
            if (y.denominator) exact.multiply(left.get(), x.numerator, y.denominator);
            else exact.copy(left.get(), x.numerator);
            if (x.denominator) exact.multiply(right.get(), y.numerator, x.denominator);
            else exact.copy(right.get(), y.numerator);
            if (flags & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, flags};
            if (exact.compare(left.get(), right.get())) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        }
    }
}

bool is_least_squares(lmmc_numeric_iterative_method_t method) {
    return method == LMMC_NUMERIC_ITERATIVE_LSQR || method == LMMC_NUMERIC_ITERATIVE_LSMR;
}

void validate(Arithmetic &a, const lmmc_numeric_iterative_problem_t *p,
              std::size_t &m, std::size_t &n) {
    if (!p || (!p->matrix == !p->operation) || !p->rhs || !p->options.maximum_iterations ||
        a.context().decimal.precision <= 0 ||
        enum_value(p->options.method) > LMMC_NUMERIC_ITERATIVE_LSMR ||
        enum_value(p->options.preconditioner) > LMMC_NUMERIC_PRECONDITIONER_ILUT)
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    const auto &o = p->options;
    const bool least_squares = is_least_squares(o.method);
    m = p->matrix ? p->matrix->rows : p->operation->rows;
    n = p->matrix ? p->matrix->columns : p->operation->columns;
    if (!m || !n || (!least_squares && m != n) ||
        (o.method == LMMC_NUMERIC_ITERATIVE_GMRES && !o.restart) ||
        (o.preconditioner == LMMC_NUMERIC_PRECONDITIONER_ILUT && !o.maximum_fill) ||
        ((p->operation || least_squares) &&
         o.preconditioner != LMMC_NUMERIC_PRECONDITIONER_NONE) ||
        (o.method == LMMC_NUMERIC_ITERATIVE_MINRES && o.preconditioner > LMMC_NUMERIC_PRECONDITIONER_JACOBI))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    product(std::max(m, n), 1);
    validate_view(o.absolute_tolerance, a.execution);
    validate_view(o.relative_tolerance, a.execution);
    if (lmmc_decimal_sign(o.absolute_tolerance.numerator) && !a.zero(o.absolute_tolerance.numerator))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (lmmc_decimal_sign(o.relative_tolerance.numerator) && !a.zero(o.relative_tolerance.numerator))
        throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    if (o.preconditioner == LMMC_NUMERIC_PRECONDITIONER_ILUT) {
        validate_view(o.drop_tolerance, a.execution);
        if (lmmc_decimal_sign(o.drop_tolerance.numerator) && !a.zero(o.drop_tolerance.numerator))
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    }
    if (p->operation) {
        if (!p->operation->forward ||
            (least_squares && !p->operation->transpose))
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
    } else {
        const auto &matrix = *p->matrix;
        product(matrix.nonzeros, 1);
        if (!matrix.row_offsets || (matrix.nonzeros && (!matrix.column_indices || !matrix.values)) ||
            matrix.row_offsets[0] || matrix.row_offsets[m] != matrix.nonzeros)
            throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
        for (std::size_t i = 0; i < m; ++i) {
            a.execution.step();
            const auto first = matrix.row_offsets[i], last = matrix.row_offsets[i + 1];
            if (first > last || last > matrix.nonzeros) throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
            for (auto k = first; k < last; ++k) {
                if (matrix.column_indices[k] >= n ||
                    (k != first && matrix.column_indices[k - 1] >= matrix.column_indices[k]))
                    throw Failure{LMMC_NUMERIC_INVALID_ARGUMENT};
                validate_view(matrix.values[k], a.execution);
            }
        }
    }
    for (std::size_t i = 0; i < m; ++i) validate_view(p->rhs[i], a.execution);
    if (p->initial_guess) for (std::size_t i = 0; i < n; ++i)
        validate_view(p->initial_guess[i], a.execution);
}
} // namespace

Work::Work(Arithmetic &arithmetic, const lmmc_numeric_iterative_problem_t &input,
           std::uint32_t &working_status, std::size_t rows, std::size_t columns)
    : a(arithmetic), problem(input), status(working_status), m(rows), n(columns),
      entries(matrix_values(a, input.matrix)), b(a, m), x(a, n), r(a, m), ax(a, m),
      gradient(a, is_least_squares(input.options.method) ? n : 0),
      constants(a, gradient.size() ? 9 : 8), scratch(a, 5),
      inputs(Allocator<const D *>(a.context().allocator)), outputs(Allocator<D *>(a.context().allocator)),
      preconditioner(a, input, entries, n) {
    if (input.operation) { inputs.resize(std::max(m, n)); outputs.resize(std::max(m, n)); }
    for (std::size_t i = 0; i < m; ++i) load(a, b[i], input.rhs[i]);
    for (std::size_t i = 0; i < n; ++i) {
        if (input.initial_guess) load(a, x[i], input.initial_guess[i]);
        else a.integer(x[i], 0);
    }
    load(a, constants[0], input.options.absolute_tolerance);
    load(a, constants[1], input.options.relative_tolerance);
    a.integer(constants[5], 0);
    a.integer(constants[7], 1);
    norm(constants[2], b);
    a.fma(constants[2], constants[1], constants[2], constants[0]);
    range();
}

void Work::range() const {
    if (status & LMMC_DECIMAL_UNDERFLOW) throw Failure{LMMC_NUMERIC_RANGE, status};
}

void Work::apply(const Values &input, Values &output, bool transpose) {
    if (problem.operation) {
        for (std::size_t i = 0; i < input.size(); ++i) inputs[i] = input[i];
        for (std::size_t i = 0; i < output.size(); ++i) {
            outputs[i] = output[i];
            std::uint32_t flags = 0;
            const auto ok = lmmc_decimal_set_text_exact_q(output[i], "NaN", 3, &flags);
            decimal_checked(ok, flags);
        }
        a.execution.step();
        const auto callback = transpose ? problem.operation->transpose : problem.operation->forward;
        const auto code = callback(problem.operation->user, inputs.data(), input.size(),
                                   outputs.data(), output.size(), &a.context());
        callback_checked(code);
        for (std::size_t i = 0; i < output.size(); ++i) a.finite(output[i]);
    } else {
        const auto &matrix = *problem.matrix;
        for (std::size_t i = 0; i < output.size(); ++i) a.integer(output[i], 0);
        for (std::size_t i = 0; i < m; ++i) {
            for (auto k = matrix.row_offsets[i]; k < matrix.row_offsets[i + 1]; ++k) {
                const auto j = matrix.column_indices[k];
                if (transpose) a.fma(output[j], entries[k], input[i], output[j]);
                else a.fma(output[i], entries[k], input[j], output[i]);
            }
        }
    }
    range();
}

void Work::dot(D *out, const Values &left, const Values &right) {
    a.integer(scratch[4], 0);
    for (std::size_t i = 0; i < left.size(); ++i)
        a.fma(scratch[4], left[i], right[i], scratch[4]);
    a.copy(out, scratch[4]);
    range();
}

void Work::norm(D *out, const Values &input) {
    scaled_norm(a, out, input, 0, input.size(), 1, scratch[0], scratch[1], scratch[2]);
    range();
}

void Work::hypot(D *out, const D *left, const D *right) {
    a.abs(scratch[0], left);
    a.abs(scratch[1], right);
    if (a.compare(scratch[0], scratch[1]) < 0) scratch.swap_elements(0, 1);
    if (a.zero(scratch[0])) a.integer(out, 0);
    else {
        a.divide(scratch[1], scratch[1], scratch[0]);
        a.fma(scratch[1], scratch[1], scratch[1], constants[7]);
        a.sqrt(scratch[1], scratch[1]);
        a.multiply(out, scratch[0], scratch[1]);
    }
    range();
}

void Work::axpy(Values &out, const D *scale, const Values &input) {
    for (std::size_t i = 0; i < out.size(); ++i) a.fma(out[i], scale, input[i], out[i]);
}
void Work::divide(Values &out, const Values &input, const D *scale) {
    for (std::size_t i = 0; i < out.size(); ++i) a.divide(out[i], input[i], scale);
}

bool Work::residual() {
    apply(x, ax);
    for (std::size_t i = 0; i < m; ++i) a.subtract(r[i], b[i], ax[i]);
    norm(constants[4], r);
    if (gradient.size()) {
        if (a.zero(constants[4])) a.integer(constants[6], 0);
        else {
            apply(r, gradient, true);
            norm(constants[6], gradient);
        }
    }
    if (a.compare(constants[4], constants[2]) <= 0) {
        termination = LMMC_NUMERIC_ITERATIVE_RESIDUAL;
        return true;
    }
    if (!gradient.size()) return false;
    if (!a.zero(constants[6])) {
        if (a.zero(constants[5])) return false;
        a.divide(scratch[4], constants[6], constants[4]);
        a.divide(scratch[4], scratch[4], constants[5]);
        range();
        if (a.compare(scratch[4], constants[1]) > 0) return false;
    }
    termination = LMMC_NUMERIC_ITERATIVE_STATIONARY;
    return true;
}

bool Work::update(const D *scale, const Values &direction) {
    bool changed = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (changed) a.fma(x[i], scale, direction[i], x[i]);
        else {
            a.fma(scratch[3], scale, direction[i], x[i]);
            if (!a.compare(scratch[3], x[i])) continue;
            a.copy(x[i], scratch[3]);
            changed = true;
        }
    }
    range();
    return changed;
}

} // namespace lmmc::numeric::iterative

extern "C" lmmc_numeric_iterative_result_t lmmc_numeric_iterative_q(
    const lmmc_numeric_iterative_problem_t *problem, const lmmc_numeric_context_t *context) {
    using namespace lmmc::numeric;
    return guarded<lmmc_numeric_iterative_result_t>([&] {
        lmmc_numeric_iterative_result_t result{};
        Arithmetic output(context, result.status);
        std::size_t m = 0, n = 0;
        iterative::validate(output, problem, m, n);
        auto policy = *context;
        std::int64_t guard = 24;
        for (auto size = std::max(m, n); size; size /= 10) guard += 2;
        if (policy.decimal.precision > LMMC_DECIMAL_MAX_PRECISION - guard)
            throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
        policy.decimal.precision += guard;
        policy.decimal.emax = LMMC_DECIMAL_MAX_EMAX;
        policy.decimal.emin = LMMC_DECIMAL_MIN_EMIN;
        policy.decimal.clamp = LMMC_DECIMAL_CLAMP_DEFAULT;
        policy.decimal.round = LMMC_DECIMAL_ROUND_HALF_EVEN;
        std::uint32_t working_status = 0;
        Arithmetic a(&policy, working_status);
        a.execution.digits(static_cast<std::size_t>(policy.decimal.precision));
        if (problem->matrix && (problem->options.method == LMMC_NUMERIC_ITERATIVE_CG ||
                                problem->options.method == LMMC_NUMERIC_ITERATIVE_MINRES))
            iterative::symmetry(a, *problem->matrix);
        iterative::Work work(a, *problem, working_status, m, n);
        const bool initial = work.residual();
        a.copy(work.constants[3], work.constants[4]);
        if (!initial) switch (problem->options.method) {
        case LMMC_NUMERIC_ITERATIVE_CG: work.cg(); break;
        case LMMC_NUMERIC_ITERATIVE_BICGSTAB: work.bicgstab(); break;
        case LMMC_NUMERIC_ITERATIVE_GMRES: work.gmres(); break;
        case LMMC_NUMERIC_ITERATIVE_MINRES: work.minres(); break;
        case LMMC_NUMERIC_ITERATIVE_LSQR:
        case LMMC_NUMERIC_ITERATIVE_LSMR: work.least_squares(); break;
        }
        work.range();
        auto solution = make_array(output, n);
        auto initial_norm = output.make(), final_norm = output.make(), solution_norm = output.make();
        Decimal normal_norm, operator_norm, condition;
        for (std::size_t i = 0; i < n; ++i) {
            output.round(solution->values[i], work.x[i]);
            a.copy(work.x[i], solution->values[i]);
        }
        result.converged = work.residual();
        result.termination = work.termination;
        if (!result.converged) {
            if (work.termination == LMMC_NUMERIC_ITERATIVE_RESIDUAL ||
                work.termination == LMMC_NUMERIC_ITERATIVE_STATIONARY)
                result.termination = LMMC_NUMERIC_ITERATIVE_PRECISION_LIMIT;
            else if (work.iterations == problem->options.maximum_iterations)
                result.termination = LMMC_NUMERIC_ITERATIVE_ITERATION_LIMIT;
        }
        work.norm(work.scratch[4], work.x);
        output.round(solution_norm.get(), work.scratch[4]);
        if (work.gradient.size()) {
            normal_norm = output.make();
            output.round(normal_norm.get(), work.constants[6]);
            if (work.iterations) {
                operator_norm = output.make();
                condition = output.make();
                output.round(operator_norm.get(), work.constants[5]);
                output.round(condition.get(), work.constants[8]);
            }
        }
        output.round(initial_norm.get(), work.constants[3]);
        output.round(final_norm.get(), work.constants[4]);
        output.execution.step(0);
        result.iterations = work.iterations;
        result.solution = solution.release();
        result.initial_residual_norm = initial_norm.release();
        result.final_residual_norm = final_norm.release();
        result.solution_norm = solution_norm.release();
        result.normal_residual_norm = normal_norm.release();
        result.operator_norm_estimate = operator_norm.release();
        result.condition_estimate = condition.release();
        return result;
    });
}

extern "C" void lmmc_numeric_iterative_result_clear(lmmc_numeric_iterative_result_t *result) {
    if (!result) return;
    lmmc_numeric_array_delete(result->solution);
    lmmc_decimal_delete(result->initial_residual_norm);
    lmmc_decimal_delete(result->final_residual_norm);
    lmmc_decimal_delete(result->solution_norm);
    lmmc_decimal_delete(result->normal_residual_norm);
    lmmc_decimal_delete(result->operator_norm_estimate);
    lmmc_decimal_delete(result->condition_estimate);
    result->solution = nullptr;
    result->initial_residual_norm = nullptr;
    result->final_residual_norm = nullptr;
    result->solution_norm = nullptr;
    result->normal_residual_norm = nullptr;
    result->operator_norm_estimate = nullptr;
    result->condition_estimate = nullptr;
}
