#include <lmmc/numeric_iterative.h>
#include <lmmc/decimal_compare.h>
#include <lmmc/decimal_inspect.h>
#include <lmmc/decimal_roots.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); return 0; \
} } while (0)

typedef lmmc_decimal_t D;
static D *number(const char *text) {
    uint32_t status = 0;
    D *value = lmmc_decimal_new(NULL, &status);
    if (!value || !lmmc_decimal_set_text_exact_q(value, text, strlen(text), &status) || status) abort();
    return value;
}
static int equal(const D *a, const D *b) {
    uint32_t status = 0;
    int order = 2;
    return lmmc_decimal_order_q(&order, a, b, &status) && !status && !order;
}
static int near(const D *a, const D *b, const char *tolerance) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    int order = 2;
    D *delta = number("0"), *limit = number(tolerance);
    int ok = lmmc_decimal_context_init(&policy, 160) &&
        lmmc_decimal_subtract_q(delta, a, b, &policy, &status) &&
        lmmc_decimal_abs_q(delta, delta, &policy, &status) &&
        lmmc_decimal_order_q(&order, delta, limit, &status);
    lmmc_decimal_delete(delta); lmmc_decimal_delete(limit);
    return ok && !(status & LMMC_DECIMAL_ERRORS) && order < 0;
}
static int empty(lmmc_numeric_iterative_result_t result) {
    return !result.solution && !result.initial_residual_norm && !result.final_residual_norm &&
        !result.solution_norm && !result.normal_residual_norm && !result.operator_norm_estimate &&
        !result.condition_estimate;
}

typedef struct fixture {
    D *owned[64];
    size_t count, offsets[6], columns[25];
    lmmc_numeric_real_view_t entries[25], rhs[5], guess[5];
    lmmc_numeric_sparse_view_t matrix;
    lmmc_numeric_iterative_problem_t problem;
    lmmc_numeric_context_t context;
} fixture;
static D *literal(fixture *f, const char *text) {
    D *value = number(text);
    if (f->count == 64) abort();
    f->owned[f->count++] = value;
    return value;
}
static void setup(fixture *f, size_t m, size_t n, const char *const *matrix,
                  const char *const *rhs, int64_t precision) {
    size_t i, j, count = 0;
    memset(f, 0, sizeof(*f));
    if (!lmmc_numeric_context_init(&f->context, precision) || m > 5 || n > 5) abort();
    for (i = 0; i < m; ++i) {
        f->offsets[i] = count;
        for (j = 0; j < n; ++j) if (strcmp(matrix[i * n + j], "0")) {
            f->columns[count] = j;
            f->entries[count++] = (lmmc_numeric_real_view_t){literal(f, matrix[i * n + j]), NULL};
        }
        f->rhs[i] = (lmmc_numeric_real_view_t){literal(f, rhs[i]), NULL};
    }
    f->offsets[m] = count;
    f->matrix = (lmmc_numeric_sparse_view_t){m, n, count, f->offsets, f->columns, f->entries};
    f->problem.matrix = &f->matrix;
    f->problem.rhs = f->rhs;
    f->problem.options.method = LMMC_NUMERIC_ITERATIVE_CG;
    f->problem.options.absolute_tolerance = (lmmc_numeric_real_view_t){literal(f, precision == 15 ? "1e-12" : "1e-94"), NULL};
    f->problem.options.relative_tolerance = f->problem.options.absolute_tolerance;
    f->problem.options.maximum_iterations = 100;
    f->problem.options.restart = n;
    f->problem.options.drop_tolerance = (lmmc_numeric_real_view_t){literal(f, "0.0001"), NULL};
    f->problem.options.maximum_fill = 20;
}
static void dispose(fixture *f) {
    size_t i;
    for (i = 0; i < f->count; ++i) lmmc_decimal_delete(f->owned[i]);
}

/* Independent 160-digit residual, evaluated from the borrowed rational CSR and
 * the published solution, not from the solver's recursive work vectors. */
static int certificate(const fixture *f, lmmc_numeric_iterative_result_t result, int stationary) {
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    D *r[5], *sum = number("0"), *entry = number("0"), *rhs = number("0");
    D *norm = number("0"), *zero = number("0"), *gradient = number("0");
    const char *tolerance = f->context.decimal.precision == 15 ? "1e-10" : "1e-90";
    size_t i, j, k;
    CHECK(lmmc_decimal_context_init(&policy, 160));
    CHECK(result.code == LMMC_NUMERIC_OK && result.solution && result.final_residual_norm);
    CHECK(lmmc_numeric_array_size(result.solution) == f->matrix.columns);
    for (i = 0; i < f->matrix.rows; ++i) {
        r[i] = number("0");
        CHECK(lmmc_decimal_copy_q(sum, zero, &status));
        for (k = f->offsets[i]; k < f->offsets[i + 1]; ++k) {
            if (f->entries[k].denominator) CHECK(lmmc_decimal_divide_q(entry,
                f->entries[k].numerator, f->entries[k].denominator, &policy, &status));
            else CHECK(lmmc_decimal_copy_q(entry, f->entries[k].numerator, &status));
            CHECK(lmmc_decimal_fma_q(sum, entry,
                lmmc_numeric_array_get(result.solution, f->columns[k]), sum, &policy, &status));
        }
        if (f->rhs[i].denominator) CHECK(lmmc_decimal_divide_q(rhs,
            f->rhs[i].numerator, f->rhs[i].denominator, &policy, &status));
        else CHECK(lmmc_decimal_copy_q(rhs, f->rhs[i].numerator, &status));
        CHECK(lmmc_decimal_subtract_q(r[i], rhs, sum, &policy, &status));
        CHECK(lmmc_decimal_fma_q(norm, r[i], r[i], norm, &policy, &status));
        if (result.converged && !stationary) CHECK(near(r[i], zero, tolerance));
    }
    CHECK(lmmc_decimal_sqrt_q(norm, norm, &policy, &status));
    CHECK(near(result.final_residual_norm, norm, tolerance));
    CHECK(lmmc_decimal_copy_q(norm, zero, &status));
    for (j = 0; j < f->matrix.columns; ++j) {
        const D *x = lmmc_numeric_array_get(result.solution, j);
        CHECK(lmmc_decimal_fma_q(norm, x, x, norm, &policy, &status));
    }
    CHECK(lmmc_decimal_sqrt_q(norm, norm, &policy, &status));
    CHECK(result.solution_norm && near(result.solution_norm, norm, tolerance));
    CHECK(!!result.normal_residual_norm == (f->problem.options.method >= LMMC_NUMERIC_ITERATIVE_LSQR));
    CHECK(!!result.operator_norm_estimate == (result.normal_residual_norm && result.iterations));
    CHECK(!!result.condition_estimate == !!result.operator_norm_estimate);
    CHECK(lmmc_decimal_copy_q(norm, zero, &status));
    if (result.normal_residual_norm) for (j = 0; j < f->matrix.columns; ++j) {
        CHECK(lmmc_decimal_copy_q(gradient, zero, &status));
        for (i = 0; i < f->matrix.rows; ++i) for (k = f->offsets[i]; k < f->offsets[i + 1]; ++k)
            if (f->columns[k] == j) {
                if (f->entries[k].denominator) CHECK(lmmc_decimal_divide_q(entry,
                    f->entries[k].numerator, f->entries[k].denominator, &policy, &status));
                else CHECK(lmmc_decimal_copy_q(entry, f->entries[k].numerator, &status));
                CHECK(lmmc_decimal_fma_q(gradient, entry, r[i], gradient, &policy, &status));
            }
        if (stationary && result.converged) CHECK(near(gradient, zero, tolerance));
        CHECK(lmmc_decimal_fma_q(norm, gradient, gradient, norm, &policy, &status));
    }
    if (result.normal_residual_norm) {
        CHECK(lmmc_decimal_sqrt_q(norm, norm, &policy, &status));
        CHECK(near(result.normal_residual_norm, norm, tolerance));
    }
    CHECK(!(status & LMMC_DECIMAL_ERRORS));
    for (i = 0; i < f->matrix.rows; ++i) lmmc_decimal_delete(r[i]);
    lmmc_decimal_delete(sum); lmmc_decimal_delete(entry); lmmc_decimal_delete(rhs);
    lmmc_decimal_delete(norm); lmmc_decimal_delete(zero); lmmc_decimal_delete(gradient);
    return 1;
}

static int reference(fixture *f, const char *const *expected, const char *denominator, int stationary) {
    lmmc_numeric_iterative_result_t result;
    lmmc_decimal_context_t policy;
    uint32_t status = 0;
    uint64_t hashes[64];
    D *den = number(denominator), *value = number("0");
    size_t i;
    CHECK(lmmc_decimal_context_init(&policy, 160));
    for (i = 0; i < f->count; ++i) hashes[i] = lmmc_decimal_hash_representation(f->owned[i]);
    result = lmmc_numeric_iterative_q(&f->problem, &f->context);
    CHECK(result.code == LMMC_NUMERIC_OK && result.converged);
    CHECK(result.iterations <= f->problem.options.maximum_iterations);
    CHECK(result.termination == (stationary ? LMMC_NUMERIC_ITERATIVE_STATIONARY :
        LMMC_NUMERIC_ITERATIVE_RESIDUAL));
    CHECK(certificate(f, result, stationary));
    for (i = 0; i < f->matrix.columns; ++i) {
        D *numerator = number(expected[i]);
        CHECK(lmmc_decimal_divide_q(value, numerator, den, &policy, &status));
        CHECK(near(lmmc_numeric_array_get(result.solution, i), value,
            f->context.decimal.precision == 15 ? "1e-11" : "1e-91"));
        lmmc_decimal_delete(numerator);
    }
    for (i = 0; i < f->count; ++i) CHECK(hashes[i] == lmmc_decimal_hash_representation(f->owned[i]));
    lmmc_numeric_iterative_result_clear(&result);
    CHECK(empty(result) && result.code == LMMC_NUMERIC_OK && result.converged);
    lmmc_numeric_iterative_result_clear(&result);
    lmmc_decimal_delete(den); lmmc_decimal_delete(value);
    return 1;
}

static const char *const spd[] = {"4", "1", "0", "1", "3", "1", "0", "1", "2"};
static const char *const spd_rhs[] = {"6", "10", "8"};
static const char *const solution[] = {"1", "2", "3"};

static int mathematics(void) {
    const char *const nonsymmetric[] = {"4", "1", "0", "2", "3", "1", "0", "1", "2"};
    const char *const nonsymmetric_rhs[] = {"6", "11", "8"};
    const char *const indefinite[] = {"1", "2", "0", "2", "1", "1", "0", "1", "1"};
    const char *const indefinite_rhs[] = {"5", "7", "5"};
    const char *const rectangular[] = {"1", "0", "0", "1", "1", "1"};
    const char *const consistent[] = {"1", "2", "3"};
    const char *const inconsistent[] = {"1", "2", "4"};
    const char *const least_squares[] = {"4", "7"};
    int precision, method, preconditioner;
    size_t i;
    for (precision = 0; precision < 2; ++precision) {
        fixture f;
        setup(&f, 3, 3, spd, spd_rhs, precision ? 100 : 15);
        for (method = LMMC_NUMERIC_ITERATIVE_CG; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            for (preconditioner = 0; preconditioner <= 3; ++preconditioner) {
                if ((method == LMMC_NUMERIC_ITERATIVE_MINRES && preconditioner > 1) ||
                    (method >= LMMC_NUMERIC_ITERATIVE_LSQR && preconditioner)) continue;
                f.problem.options.preconditioner = (lmmc_numeric_preconditioner_kind_t)preconditioner;
                CHECK(reference(&f, solution, "1", 0));
            }
        }
        /* Ratios force p100 work rather than a binary64-compatible integer path. */
        for (i = 0; i < 3; ++i) f.rhs[i].denominator = literal(&f, "3");
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_NONE;
        for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            CHECK(reference(&f, solution, "3", 0));
        }
        dispose(&f);
        setup(&f, 3, 3, nonsymmetric, nonsymmetric_rhs, precision ? 100 : 15);
        for (method = LMMC_NUMERIC_ITERATIVE_BICGSTAB; method <= LMMC_NUMERIC_ITERATIVE_GMRES; ++method) {
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            for (preconditioner = 0; preconditioner <= 3; ++preconditioner) {
                f.problem.options.preconditioner = (lmmc_numeric_preconditioner_kind_t)preconditioner;
                CHECK(reference(&f, solution, "1", 0));
            }
        }
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_NONE;
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
        f.problem.options.restart = 2;
        f.problem.options.maximum_iterations = 1000;
        CHECK(reference(&f, solution, "1", 0));
        dispose(&f);
        setup(&f, 3, 3, indefinite, indefinite_rhs, precision ? 100 : 15);
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_MINRES;
        CHECK(reference(&f, solution, "1", 0));
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_JACOBI;
        CHECK(reference(&f, solution, "1", 0));
        dispose(&f);
        setup(&f, 3, 2, rectangular, consistent, precision ? 100 : 15);
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSQR;
        CHECK(reference(&f, solution, "1", 0));
        dispose(&f);
        setup(&f, 3, 2, rectangular, inconsistent, precision ? 100 : 15);
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSQR;
        CHECK(reference(&f, least_squares, "3", 1));
        dispose(&f);
    }
    return 1;
}

static int least_squares(void) {
    const char *const tall[] = {"1", "2", "2", "4", "0", "0"};
    const char *const inconsistent[] = {"3", "6", "1"}, *const minimal[] = {"3", "6"};
    const char *const wide[] = {"1", "0", "1", "0", "1", "1"};
    const char *const rhs[] = {"1", "2"}, *const from_zero[] = {"0", "1", "1"};
    const char *const from_guess[] = {"1", "2", "0"};
    const char *const deficient[] = {"1", "2", "0", "2", "4", "0"};
    const char *const incompatible[] = {"1", "3"}, *const shortest[] = {"7", "14", "0"};
    const char *const diagonal[] = {"1", "0", "0", "2"}, *const ones[] = {"1", "1"};
    const char *const ill_conditioned[] = {"1", "0", "0", "1e-6"};
    const char *const scaled_rhs[] = {"1", "2e-6"};
    int precision, method;
    for (precision = 0; precision < 2; ++precision) {
        const int digits = precision ? 100 : 15;
        const char *tolerance = precision ? "1e-90" : "1e-12";
        for (method = LMMC_NUMERIC_ITERATIVE_LSQR; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
            fixture f;
            lmmc_numeric_iterative_result_t result;
            D *denominator, *scaled;
            uint32_t status = 0;
            setup(&f, 3, 2, tall, inconsistent, digits);
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            CHECK(reference(&f, minimal, "5", 1));
            dispose(&f);
            setup(&f, 2, 3, deficient, incompatible, digits);
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            CHECK(reference(&f, shortest, "25", 1));
            dispose(&f);
            setup(&f, 2, 3, wide, rhs, digits);
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            CHECK(reference(&f, from_zero, "1", 0));
            f.guess[0].numerator = literal(&f, "1");
            f.guess[1].numerator = literal(&f, "1");
            f.guess[2].numerator = literal(&f, "-1");
            f.problem.initial_guess = f.guess;
            CHECK(reference(&f, from_guess, "1", 0));
            dispose(&f);

            /* The first Krylov line is x=t(1,2). Minimizing ||r|| gives 5/17;
             * minimizing ||A^T r|| gives 17/65. */
            setup(&f, 2, 2, diagonal, ones, digits);
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            f.problem.options.maximum_iterations = 1;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && !result.converged && result.iterations == 1);
            CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_ITERATION_LIMIT);
            CHECK(certificate(&f, result, 0));
            denominator = literal(&f, method == LMMC_NUMERIC_ITERATIVE_LSQR ? "17" : "65");
            scaled = literal(&f, "0");
            CHECK(lmmc_decimal_multiply_q(scaled, denominator, lmmc_numeric_array_get(result.solution, 0),
                &f.context.decimal, &status));
            CHECK(near(scaled, literal(&f, method == LMMC_NUMERIC_ITERATIVE_LSQR ? "5" : "17"), tolerance));
            CHECK(near(result.condition_estimate, literal(&f, "1"), tolerance));
            lmmc_numeric_iterative_result_clear(&result);
            f.problem.options.maximum_iterations = 2;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.converged && result.iterations == 2);
            CHECK(certificate(&f, result, 0));
            CHECK(near(result.condition_estimate, literal(&f, "2.5"), tolerance));
            CHECK(lmmc_decimal_multiply_q(scaled, result.operator_norm_estimate, result.operator_norm_estimate,
                &f.context.decimal, &status));
            CHECK(near(scaled, literal(&f, "5"), tolerance));
            lmmc_numeric_iterative_result_clear(&result);
            dispose(&f);

            setup(&f, 2, 2, ill_conditioned, scaled_rhs, digits);
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.converged);
            CHECK(certificate(&f, result, 0));
            CHECK(near(lmmc_numeric_array_get(result.solution, 1), literal(&f, "2"), tolerance));
            CHECK(near(result.condition_estimate, literal(&f, "1000000.000001"),
                precision ? "1e-80" : "1e-8"));
            lmmc_numeric_iterative_result_clear(&result);
            dispose(&f);
        }
    }
    return 1;
}

static int preconditioners(void) {
    const char *const matrix[] = {"4", "1", "1", "1", "4", "0", "1", "0", "4"};
    const char *const rhs[] = {"9", "9", "13"};
    const char *const tiny_matrix[] = {"1e-100", "0", "0", "2e-100"};
    const char *const tiny_rhs[] = {"1e-100", "4e-100"};
    int precision, kind;
    for (precision = 0; precision < 2; ++precision) {
        fixture f;
        lmmc_numeric_iterative_result_t result;
        setup(&f, 3, 3, matrix, rhs, precision ? 100 : 15);
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
        f.problem.options.maximum_iterations = 1;
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILU0;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged && result.iterations == 1);
        CHECK(certificate(&f, result, 0));
        lmmc_numeric_iterative_result_clear(&result);
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILUT;
        f.problem.options.drop_tolerance.numerator = literal(&f, "0");
        CHECK(reference(&f, solution, "1", 0));
        f.problem.options.maximum_fill = 1;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged);
        CHECK(certificate(&f, result, 0));
        lmmc_numeric_iterative_result_clear(&result);
        f.problem.options.maximum_fill = 20;
        f.problem.options.drop_tolerance.numerator = literal(&f, "100");
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged);
        lmmc_numeric_iterative_result_clear(&result);
        dispose(&f);
        setup(&f, 2, 2, tiny_matrix, tiny_rhs, precision ? 100 : 15);
        f.problem.options.absolute_tolerance.numerator = literal(&f, "0");
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
        f.problem.options.drop_tolerance.numerator = literal(&f, "0");
        for (kind = 0; kind < 4; ++kind) {
            f.problem.options.preconditioner = (lmmc_numeric_preconditioner_kind_t)kind;
            CHECK(reference(&f, solution, "1", 0));
        }
        dispose(&f);
    }
    return 1;
}

static int guesses_and_bounds(void) {
    const char *const scalar[] = {"3"}, *const scalar_rhs[] = {"1"};
    const char *const zero_matrix[] = {"0", "0", "0", "0"};
    const char *const zero_rhs[] = {"1", "2"};
    fixture f;
    lmmc_numeric_iterative_result_t result;
    int method;
    size_t i;
    setup(&f, 3, 3, spd, spd_rhs, 100);
    for (i = 0; i < 3; ++i) f.guess[i] = (lmmc_numeric_real_view_t){literal(&f, solution[i]), NULL};
    f.problem.initial_guess = f.guess;
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.converged && !result.iterations);
        CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_RESIDUAL);
        CHECK(certificate(&f, result, 0));
        CHECK(lmmc_decimal_is_zero(result.initial_residual_norm));
        lmmc_numeric_iterative_result_clear(&result);
    }
    f.guess[0].numerator = literal(&f, "0.5");
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        CHECK(reference(&f, solution, "1", 0));
    }
    f.problem.initial_guess = NULL;
    f.problem.options.maximum_iterations = 1;
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged && result.iterations == 1);
        CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_ITERATION_LIMIT);
        CHECK(certificate(&f, result, 0));
        lmmc_numeric_iterative_result_clear(&result);
    }
    dispose(&f);
    setup(&f, 1, 1, scalar, scalar_rhs, 2);
    f.problem.options.absolute_tolerance.numerator = literal(&f, "0");
    f.problem.options.relative_tolerance.numerator = literal(&f, "1e-20");
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        D *expected = number("0.33"), *residual = number("0.01");
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged);
        CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_PRECISION_LIMIT);
        CHECK(equal(lmmc_numeric_array_get(result.solution, 0), expected));
        CHECK(equal(result.final_residual_norm, residual));
        CHECK(result.status & LMMC_DECIMAL_INEXACT);
        lmmc_numeric_iterative_result_clear(&result);
        lmmc_decimal_delete(expected); lmmc_decimal_delete(residual);
    }
    dispose(&f);
    setup(&f, 2, 2, zero_matrix, zero_rhs, 15);
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
    result = lmmc_numeric_iterative_q(&f.problem, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && !result.converged && !result.iterations);
    CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_BREAKDOWN);
    CHECK(certificate(&f, result, 0));
    lmmc_numeric_iterative_result_clear(&result);
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_MINRES;
    result = lmmc_numeric_iterative_q(&f.problem, &f.context);
    CHECK(result.code == LMMC_NUMERIC_OK && !result.converged);
    lmmc_numeric_iterative_result_clear(&result);
    for (method = LMMC_NUMERIC_ITERATIVE_LSQR; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && result.converged && !result.iterations);
        CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_STATIONARY);
        CHECK(certificate(&f, result, 1));
        lmmc_numeric_iterative_result_clear(&result);
    }
    dispose(&f);
    {
        const char *const skew[] = {"0", "-1", "1", "0"}, *const rhs[] = {"1", "0"};
        setup(&f, 2, 2, skew, rhs, 15);
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
        f.problem.options.restart = 1;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged && result.iterations == 1);
        CHECK(result.termination == LMMC_NUMERIC_ITERATIVE_STAGNATION);
        CHECK(certificate(&f, result, 0));
        lmmc_numeric_iterative_result_clear(&result);
    }
    dispose(&f);
    return 1;
}

typedef struct operator_state {
    fixture *f;
    size_t calls, transpose_calls, fail_at;
    lmmc_numeric_code_t failure;
    int omit_output;
} operator_state;

static lmmc_numeric_code_t action(operator_state *state, const D *const *input,
    size_t input_size, D *const *output, size_t output_size,
    const lmmc_numeric_context_t *context, int transpose) {
    const fixture *f = state->f;
    uint64_t hashes[5];
    uint32_t status = 0;
    size_t i, k;
    ++state->calls;
    if (transpose) ++state->transpose_calls;
    if (state->calls == state->fail_at) return state->failure;
    if (context->decimal.precision <= f->context.decimal.precision ||
        input_size != (transpose ? f->matrix.rows : f->matrix.columns) ||
        output_size != (transpose ? f->matrix.columns : f->matrix.rows))
        return LMMC_NUMERIC_INTERNAL_INVARIANT;
    for (i = 0; i < input_size; ++i) hashes[i] = lmmc_decimal_hash_representation(input[i]);
    for (i = 0; i < output_size; ++i) {
        if (state->omit_output && i + 1 == output_size) continue;
        if (!lmmc_decimal_set_text_exact_q(output[i], "0", 1, &status))
            return LMMC_NUMERIC_ALLOCATION_FAILURE;
    }
    if (state->omit_output) return LMMC_NUMERIC_OK;
    for (i = 0; i < f->matrix.rows; ++i) for (k = f->offsets[i]; k < f->offsets[i + 1]; ++k) {
        size_t j = f->columns[k];
        if (context->charge && !context->charge(context->work_user, 1)) return LMMC_NUMERIC_INTERRUPTED;
        if (!lmmc_decimal_fma_q(output[transpose ? j : i], f->entries[k].numerator,
            input[transpose ? i : j], output[transpose ? j : i], &context->decimal, &status))
            return LMMC_NUMERIC_ALLOCATION_FAILURE;
    }
    for (i = 0; i < input_size; ++i)
        if (hashes[i] != lmmc_decimal_hash_representation(input[i])) return LMMC_NUMERIC_INTERNAL_INVARIANT;
    if (status & LMMC_DECIMAL_MALLOC_ERROR) return LMMC_NUMERIC_ALLOCATION_FAILURE;
    if (status & (LMMC_DECIMAL_OVERFLOW | LMMC_DECIMAL_UNDERFLOW)) return LMMC_NUMERIC_RANGE;
    if (status & LMMC_DECIMAL_ERRORS) return LMMC_NUMERIC_DOMAIN;
    return LMMC_NUMERIC_OK;
}
static lmmc_numeric_code_t forward(void *user, const D *const *input, size_t input_size,
    D *const *output, size_t output_size, const lmmc_numeric_context_t *context) {
    return action((operator_state *)user, input, input_size, output, output_size, context, 0);
}
static lmmc_numeric_code_t transpose(void *user, const D *const *input, size_t input_size,
    D *const *output, size_t output_size, const lmmc_numeric_context_t *context) {
    return action((operator_state *)user, input, input_size, output, output_size, context, 1);
}

static int callbacks(void) {
    const char *const rectangular[] = {"1", "0", "0", "1", "1", "1"};
    const char *const rhs[] = {"1", "2", "4"};
    const char *const expected[] = {"4", "7"};
    int precision, method, code;
    for (precision = 0; precision < 2; ++precision) {
        fixture f;
        operator_state state = {0};
        lmmc_numeric_linear_operator_t operation;
        lmmc_numeric_iterative_result_t result;
        setup(&f, 3, 3, spd, spd_rhs, precision ? 100 : 15);
        state.f = &f;
        operation = (lmmc_numeric_linear_operator_t){3, 3, forward, transpose, &state};
        f.problem.matrix = NULL;
        f.problem.operation = &operation;
        for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
            f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
            CHECK(reference(&f, solution, "1", 0));
        }
        CHECK(state.transpose_calls > 0);
        for (code = LMMC_NUMERIC_INVALID_ARGUMENT; code <= LMMC_NUMERIC_ITERATION_LIMIT; ++code) {
            state.calls = 0; state.fail_at = 2; state.failure = (lmmc_numeric_code_t)code;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == state.failure && empty(result));
        }
        state.calls = 0; state.fail_at = 2; state.failure = (lmmc_numeric_code_t)99;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INTERNAL_INVARIANT && empty(result));
        state.fail_at = 0; state.omit_output = 1;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_DOMAIN && empty(result));
        state.omit_output = 0;
        operation.transpose = NULL;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && empty(result));
        operation.transpose = transpose;
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_JACOBI;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && empty(result));
        f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_NONE;
        CHECK(reference(&f, solution, "1", 0));
        dispose(&f);
        setup(&f, 3, 2, rectangular, rhs, precision ? 100 : 15);
        state.f = &f;
        operation.columns = 2;
        f.problem.matrix = NULL; f.problem.operation = &operation;
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSQR;
        CHECK(reference(&f, expected, "3", 1));
        f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSMR;
        CHECK(reference(&f, expected, "3", 1));
        dispose(&f);
    }
    return 1;
}

static int failure(fixture *f, lmmc_numeric_code_t code) {
    lmmc_numeric_iterative_result_t result = lmmc_numeric_iterative_q(&f->problem, &f->context);
    CHECK(result.code == code && empty(result));
    lmmc_numeric_iterative_result_clear(&result);
    return 1;
}

static int invalid_inputs(void) {
    fixture f;
    lmmc_numeric_iterative_options_t options;
    lmmc_numeric_iterative_result_t result;
    const char *const negative[] = {"-1"}, *const one[] = {"1"};
    const char *const rank_deficient[] = {"1", "1", "1", "1"};
    const char *const inconsistent[] = {"1", "2"};
    D *zero, *minus, *nan, *fraction;
    size_t saved;
    setup(&f, 3, 3, spd, spd_rhs, 15);
    zero = literal(&f, "0"); minus = literal(&f, "-1");
    nan = literal(&f, "NaN"); fraction = literal(&f, "0.5");
    options = f.problem.options;
    result = lmmc_numeric_iterative_q(NULL, &f.context);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && empty(result));
    result = lmmc_numeric_iterative_q(&f.problem, NULL);
    CHECK(result.code == LMMC_NUMERIC_INVALID_ARGUMENT && empty(result));
    f.problem.options.maximum_iterations = 0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.method = (lmmc_numeric_iterative_method_t)99;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.preconditioner = (lmmc_numeric_preconditioner_kind_t)99;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.absolute_tolerance.numerator = minus;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.relative_tolerance.numerator = nan;
    CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
    f.problem.options = options;
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES; f.problem.options.restart = 0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILUT;
    f.problem.options.maximum_fill = 0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options.maximum_fill = 2; f.problem.options.drop_tolerance.numerator = minus;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_MINRES;
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILU0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSQR;
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_JACOBI;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_LSMR;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.problem.options = options;
    f.matrix.rows = 0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.matrix.rows = 3; f.matrix.columns = 2;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.matrix.columns = 3;
    f.matrix.row_offsets = NULL;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.matrix.row_offsets = f.offsets;
    f.offsets[0] = 1;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.offsets[0] = 0;
    saved = f.offsets[1]; f.offsets[1] = f.matrix.nonzeros + 1;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.offsets[1] = saved;
    --f.offsets[3];
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    ++f.offsets[3];
    f.columns[1] = 0;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.columns[1] = 3;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.columns[1] = 1;
    f.matrix.values = NULL;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.matrix.values = f.entries;
    f.entries[0].denominator = zero;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.entries[0].denominator = fraction;
    CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
    f.entries[0].denominator = NULL;
    {
        const D *saved_value = f.entries[0].numerator;
        f.entries[0].numerator = nan;
        CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
        f.entries[0].numerator = saved_value;
        saved_value = f.entries[1].numerator;
        f.entries[1].numerator = fraction;
        CHECK(failure(&f, LMMC_NUMERIC_INVALID_ARGUMENT));
        f.entries[1].numerator = saved_value;
    }
    f.context.max_coefficient_bits = 1;
    CHECK(failure(&f, LMMC_NUMERIC_RESOURCE_LIMIT));
    f.context.max_coefficient_bits = SIZE_MAX;
    CHECK(reference(&f, solution, "1", 0));
    dispose(&f);
    setup(&f, 1, 1, negative, one, 15);
    CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_MINRES;
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_JACOBI;
    CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
    dispose(&f);
    setup(&f, 2, 2, rank_deficient, inconsistent, 15);
    f.problem.options.method = LMMC_NUMERIC_ITERATIVE_GMRES;
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILU0;
    CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
    f.problem.options.preconditioner = LMMC_NUMERIC_PRECONDITIONER_ILUT;
    CHECK(failure(&f, LMMC_NUMERIC_DOMAIN));
    dispose(&f);
    lmmc_numeric_iterative_result_clear(NULL);
    return 1;
}

typedef struct heap { size_t calls, fail_at, live; } heap;
static void *allocate(void *user, size_t bytes) {
    heap *state = (heap *)user;
    void *result;
    if (++state->calls == state->fail_at) return NULL;
    result = malloc(bytes);
    if (result) ++state->live;
    return result;
}
static void deallocate(void *user, void *value) {
    heap *state = (heap *)user;
    if (value) { if (!state->live) abort(); --state->live; free(value); }
}
typedef struct work { size_t remaining; } work;
static int charge(void *user, size_t steps) {
    work *state = (work *)user;
    if (steps > state->remaining) return 0;
    state->remaining -= steps;
    return 1;
}

static int recovery(void) {
    fixture f;
    heap memory = {0};
    work budget;
    int method, kind;
    size_t i, calls, steps;
    setup(&f, 3, 3, spd, spd_rhs, 100);
    f.context.allocator = (lmmc_decimal_allocator_t){&memory, allocate, deallocate};
    f.context.charge = charge; f.context.work_user = &budget;
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        for (kind = 0; kind < 4; ++kind) {
            lmmc_numeric_iterative_result_t result;
            size_t faults[6], stops[5];
            if ((method == LMMC_NUMERIC_ITERATIVE_MINRES && kind > 1) ||
                (method >= LMMC_NUMERIC_ITERATIVE_LSQR && kind)) continue;
            f.problem.options.preconditioner = (lmmc_numeric_preconditioner_kind_t)kind;
            memory.calls = 0; memory.fail_at = 0; budget.remaining = SIZE_MAX;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.converged);
            calls = memory.calls; steps = SIZE_MAX - budget.remaining;
            CHECK(memory.live && steps);
            lmmc_numeric_iterative_result_clear(&result);
            CHECK(!memory.live);
            faults[0] = 1; faults[1] = calls > 1 ? 2 : 1; faults[2] = 1 + (calls - 1) / 4;
            faults[3] = 1 + (calls - 1) / 2; faults[4] = calls > 1 ? calls - 1 : 1; faults[5] = calls;
            for (i = 0; i < 6; ++i) {
                memory.calls = 0; memory.fail_at = faults[i]; budget.remaining = SIZE_MAX;
                result = lmmc_numeric_iterative_q(&f.problem, &f.context);
                CHECK(result.code == LMMC_NUMERIC_ALLOCATION_FAILURE && empty(result) && !memory.live);
            }
            memory.fail_at = 0;
            stops[0] = 0; stops[1] = 1; stops[2] = steps / 4; stops[3] = steps / 2; stops[4] = steps - 1;
            for (i = 0; i < 5; ++i) {
                budget.remaining = stops[i];
                result = lmmc_numeric_iterative_q(&f.problem, &f.context);
                CHECK(result.code == LMMC_NUMERIC_INTERRUPTED && empty(result) && !memory.live);
            }
            budget.remaining = SIZE_MAX;
            result = lmmc_numeric_iterative_q(&f.problem, &f.context);
            CHECK(result.code == LMMC_NUMERIC_OK && result.converged);
            CHECK(certificate(&f, result, 0));
            lmmc_numeric_iterative_result_clear(&result);
            CHECK(!memory.live);
        }
    }
    dispose(&f);
    return 1;
}

static int rounding_and_range(void) {
    const char *const identity[] = {"1"}, *const tiny_rhs[] = {"1e-50"};
    const char *const huge_rhs[] = {"1e600000000000000000"};
    fixture f;
    lmmc_numeric_iterative_result_t result;
    int method;
    setup(&f, 1, 1, identity, tiny_rhs, 15);
    f.problem.options.absolute_tolerance.numerator = literal(&f, "0");
    f.context.decimal.emin = -10;
    for (method = 0; method <= LMMC_NUMERIC_ITERATIVE_LSMR; ++method) {
        f.problem.options.method = (lmmc_numeric_iterative_method_t)method;
        result = lmmc_numeric_iterative_q(&f.problem, &f.context);
        CHECK(result.code == LMMC_NUMERIC_OK && !result.converged);
        CHECK(lmmc_decimal_is_zero(lmmc_numeric_array_get(result.solution, 0)));
        CHECK(result.status & LMMC_DECIMAL_UNDERFLOW);
        lmmc_numeric_iterative_result_clear(&result);
    }
    CHECK(lmmc_numeric_context_init(&f.context, 100));
    {
        const char *const expected[] = {"1e-50"};
        CHECK(reference(&f, expected, "1", 0));
    }
    dispose(&f);
    setup(&f, 1, 1, identity, huge_rhs, 15);
    CHECK(failure(&f, LMMC_NUMERIC_RANGE));
    dispose(&f);
    return 1;
}

int main(void) {
    return mathematics() && least_squares() && preconditioners() && guesses_and_bounds() &&
        callbacks() && invalid_inputs() && recovery() && rounding_and_range() ? 0 : 1;
}
