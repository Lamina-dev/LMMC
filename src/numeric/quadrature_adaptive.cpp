#include "quadrature_internal.hpp"
#include "interpolation_internal.hpp"

#include <algorithm>
#include <lmmc/decimal_convert.h>

namespace lmmc::numeric::quadrature {
namespace {
struct sample {
    Decimal x, y;
};
using observations = std::vector<sample, Allocator<sample>>;

void remember(Arithmetic &a, observations &points, const D *x, const D *y) {
    points.push_back({a.make(), a.make()});
    a.copy(points.back().x.get(), x);
    a.copy(points.back().y.get(), y);
}

// Non-nested samples remain constraints on the interpolant of every descendant
// covering them. In particular a bisected midpoint belongs to both children.
void distribute(Arithmetic &a, observations &points, const D *cut, observations &left, observations &right) {
    for (auto &point : points) {
        const auto side = a.compare(point.x.get(), cut);
        if (!side) remember(a, left, point.x.get(), point.y.get());
        (side < 0 ? left : right).push_back(std::move(point));
    }
    points.clear();
}

struct leaf {
    explicit leaf(Arithmetic &a) : data(a, 12), points(Allocator<sample>(a.context().allocator)) {}
    Values data;
    observations points;
    std::size_t depth = 0;
    bool checked = false;
    bool unresolved_shape = false;
    D *x(std::size_t i) { return data[i]; }
    D *f(std::size_t i) { return data[i + 5]; }
    const D *error() const { return data[11]; }
    D *value() { return data[10]; }
    D *error() { return data[11]; }
};

bool quarters(Problem &p, leaf &part) {
    p.midpoint(part.x(1), part.x(0), part.x(2));
    p.midpoint(part.x(3), part.x(2), part.x(4));
    for (std::size_t i = 0; i < 4; ++i)
        if (p.a.compare(part.x(i), part.x(i + 1)) >= 0) return false;
    return true;
}

void child(Problem &p, leaf &out, leaf &parent, std::size_t first) {
    out.depth = parent.depth + 1;
    out.checked = false;
    out.unresolved_shape = false;
    out.points.clear();
    for (std::size_t i = 0; i < 3; ++i) {
        p.a.copy(out.x(2 * i), parent.x(first + i));
        p.a.copy(out.f(2 * i), parent.f(first + i));
    }
}

struct panel {
    explicit panel(Arithmetic &a) : data(a, 5), points(Allocator<sample>(a.context().allocator)) {}
    Values data;
    observations points;
    std::size_t depth = 0;
    D *lower() { return data[0]; }
    D *upper() { return data[1]; }
    D *value() { return data[2]; }
    D *error() { return data[3]; }
    const D *error() const { return data[3]; }
    D *floor() { return data[4]; }
};

// Center both rules at the same sample. A constant offset then contributes
// only to the integral, not to the defects or the absolute mean deviation.
class rules {
public:
    explicit rules(Problem &problem) : p(problem), a(p.a), v(a, 9), nodes(a, 7), weights(a, 5), samples(a, 7),
        closed(a, 5), barycentric(a, 12), basis(a, 7), scratch(a, 2) {
        // The Kronrod extension of P3 has new roots x^4 - 10x^2/9 + 155/891 = 0.
        // Solve in the guarded Decimal context rather than rounding a table.
        a.rational(v[0], 160, 297);
        a.sqrt(v[0], v[0]);
        a.multiply(v[1], v[0], p.half());
        a.rational(v[2], 5, 9);
        a.add(nodes[6], v[2], v[1]);
        a.rational(nodes[5], 3, 5);
        a.subtract(nodes[4], v[2], v[1]);
        a.integer(nodes[3], 0);
        for (std::size_t i = 4; i < 7; ++i) {
            a.sqrt(nodes[i], nodes[i]);
            a.negate(nodes[6 - i], nodes[i]);
        }
        a.rational(v[1], 24948, 114545);
        a.divide(v[1], v[1], v[0]);
        a.rational(v[2], 2028807, 4009075);
        a.subtract(weights[0], v[2], v[1]);
        a.multiply(weights[0], weights[0], p.half());
        a.rational(weights[1], 12500, 46557);
        a.add(weights[2], v[2], v[1]);
        a.multiply(weights[2], weights[2], p.half());
        a.rational(weights[3], 22016, 48825);
        a.rational(weights[4], 5, 9);
        for (std::size_t i = 0; i < 5; ++i)
            a.rational(closed[i], static_cast<std::int64_t>(i) - 2, 2);
        for (const auto *grid : {&nodes, &closed}) {
            const D *x[7];
            for (std::size_t i = 0; i < grid->size(); ++i) x[i] = (*grid)[i];
            interpolation::weights(a, x, grid->size(), barycentric, scratch, grid == &nodes ? 0 : 7);
        }
    }

    void initial(leaf &part) {
        auto *sum = v[0], *term = v[1], *width = v[2];
        symmetric(sum, term, part, 0);
        a.integer(term, 6);
        a.divide(sum, sum, term);
        a.add(sum, sum, part.f(2));
        p.half_width(width, part.x(0), part.x(4));
        a.multiply(sum, sum, width);
        a.multiply(part.value(), sum, p.two());
        p.publish(part.value());
    }

    void simpson(leaf &part) {
        auto *ends = v[0], *inner = v[1], *term = v[2], *width = v[3];
        p.sample(part.f(1), part.x(1));
        p.sample(part.f(3), part.x(3));
        symmetric(ends, term, part, 0);
        symmetric(inner, term, part, 1);
        p.half_width(width, part.x(0), part.x(4));
        // Richardson correction and the extrapolated (Boole) mean.
        a.integer(term, 4);
        a.multiply(inner, inner, term);
        a.subtract(term, inner, ends);
        a.abs(term, term);
        a.integer(v[4], 90);
        a.divide(term, term, v[4]);
        a.multiply(part.error(), term, width);
        a.integer(term, 7);
        a.multiply(ends, ends, term);
        a.integer(term, 8);
        a.fma(ends, inner, term, ends);
        a.divide(ends, ends, v[4]);
        a.add(ends, ends, part.f(2));
        a.multiply(ends, ends, width);
        a.multiply(part.value(), ends, p.two());
    }

    void abscissa(D *out, std::size_t i, const D *center, const D *width) {
        a.fma(out, nodes[i], width, center);
    }

    // As in QUADPACK DQK21, scale the embedded defect by the integral
    // of |f - mean|. All weights act on differences from the midpoint.
    void embedded(const D *lo, const D *center, const D *hi, const D *middle, D *norm, observations &points) {
        auto *width = v[0], *x = v[1], *gauss = v[2], *kronrod = v[3], *term = v[4];
        auto *mean = v[5], *defect = v[6], *ratio = v[7];
        p.half_width(width, lo, hi);
        a.integer(kronrod, 0);
        if (norm) {
            a.abs(term, middle);
            a.multiply(norm, term, weights[3]);
        }
        a.integer(samples[3], 0);
        for (std::size_t i = 0; i < 3; ++i) {
            p.room(2);
            for (auto j : {i, 6 - i}) {
                abscissa(x, j, center, width);
                if (a.compare(x, j < 3 ? lo : center) <= 0 || a.compare(x, j < 3 ? center : hi) >= 0)
                    throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
                p.sample(samples[j], x);
                remember(a, points, x, samples[j]);
                if (norm) {
                    a.abs(term, samples[j]);
                    a.fma(norm, weights[i], term, norm);
                }
                a.subtract(samples[j], samples[j], middle);
            }
            a.add(term, samples[i], samples[6 - i]);
            if (i == 1) a.multiply(gauss, weights[4], term);
            a.fma(kronrod, weights[i], term, kronrod);
        }
        a.multiply(mean, kronrod, p.half());
        a.integer(variation(), 0);
        for (std::size_t i = 0; i < 7; ++i) {
            a.subtract(term, samples[i], mean);
            a.abs(term, term);
            a.fma(variation(), weights[std::min(i, 6 - i)], term, variation());
        }
        a.subtract(defect, kronrod, gauss);
        a.abs(defect, defect);
        if (!a.zero(variation()) && !a.zero(defect)) {
            a.integer(ratio, 200);
            a.multiply(ratio, ratio, defect);
            if (a.compare(ratio, variation()) >= 0) a.copy(defect, variation());
            else {
                a.divide(term, ratio, variation());
                a.sqrt(term, term);
                a.multiply(defect, ratio, term);
            }
        }
        a.multiply(variation(), variation(), width);
        a.multiply(defect, defect, width);
        a.add(term, mean, middle);
        a.multiply(term, term, width);
        a.multiply(term, term, p.two());
        if (norm) a.multiply(norm, norm, width);
    }

    void evaluate(panel &part, D *center, D *middle, const D *roundoff) {
        p.midpoint(center, part.lower(), part.upper());
        if (a.compare(center, part.lower()) <= 0 || a.compare(center, part.upper()) >= 0)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        p.room(nodes.size());
        p.sample(middle, center);
        const auto inherited = part.points.size();
        remember(a, part.points, center, middle);
        embedded(part.lower(), center, part.upper(), middle, part.floor(), part.points);
        a.copy(part.value(), v[4]);
        a.multiply(part.floor(), part.floor(), roundoff);
        a.copy(part.error(), a.compare(v[6], part.floor()) < 0 ? part.floor() : v[6]);
        discrepancy(part.points, inherited, nodes, center, middle, part.error());
    }

    // Agreement on the initial grid may describe just the smooth background.
    // Compare an interleaved open mesh to each panel's interpolant, not its
    // mean: a linear trend must not mask an isolated excursion.
    void survey(panel &part, std::size_t count) {
        auto *width = v[0], *t = v[1], *gap = v[2], *x = v[3], *center = v[4], *y = v[5];
        p.midpoint(center, part.lower(), part.upper());
        p.half_width(width, part.lower(), part.upper());
        const auto start = part.points.size() - nodes.size();
        const auto *middle = part.points[start].y.get();
        const D *grid[7];
        for (std::size_t i = 0; i < 7; ++i) grid[i] = nodes[i];
        a.integer(samples[3], 0);
        for (std::size_t i = 0; i < 3; ++i) {
            a.subtract(samples[i], part.points[start + 1 + 2 * i].y.get(), middle);
            a.subtract(samples[6 - i], part.points[start + 2 + 2 * i].y.get(), middle);
        }
        for (std::size_t i = 0; i < count; ++i) {
            a.rational(t, static_cast<std::int64_t>(2 * i + 1) - static_cast<std::int64_t>(count),
                       static_cast<std::int64_t>(count));
            a.fma(x, t, width, center);
            if (a.compare(x, part.lower()) <= 0 || a.compare(x, part.upper()) >= 0)
                throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
            p.sample(y, x);
            residual(gap, grid, nodes.size(), t, middle, y);
            a.multiply(gap, gap, width);
            a.rational(t, 2, 7);
            a.multiply(gap, gap, t);
            if (a.compare(gap, part.floor()) <= 0) continue;
            remember(a, part.points, x, y);
            if (a.compare(gap, part.error()) > 0) a.copy(part.error(), gap);
        }
    }

    // Simpson survey gaps are unequal. Walk one uniform mesh across them
    // rather than giving the widest (least resolved) gaps the lowest density.
    void survey(leaf &part, std::size_t &index, std::size_t count) {
        auto *width = v[0], *t = v[1], *gap = v[2], *x = v[3], *center = v[4], *y = v[5], *span = v[6];
        p.midpoint(center, p.lower, p.upper);
        p.half_width(span, p.lower, p.upper);
        p.half_width(width, part.x(0), part.x(4));
        const D *grid[5];
        for (std::size_t i = 0; i < 5; ++i) {
            grid[i] = closed[i];
            a.subtract(samples[i], part.f(i), part.f(2));
        }
        for (; index < count; ++index) {
            a.rational(t, static_cast<std::int64_t>(2 * index + 1) - static_cast<std::int64_t>(count),
                       static_cast<std::int64_t>(count));
            a.fma(x, t, span, center);
            if (a.compare(x, part.x(4)) >= 0) break;
            if (a.compare(x, part.x(0)) <= 0) continue;
            p.sample(y, x);
            a.subtract(t, x, part.x(2));
            a.divide(t, t, width);
            residual(gap, grid, closed.size(), t, part.f(2), y);
            a.multiply(gap, gap, width);
            a.rational(t, 2, 5);
            a.multiply(gap, gap, t);
            if (a.zero(gap)) continue;
            remember(a, part.points, x, y);
            if (a.compare(gap, part.error()) > 0) a.copy(part.error(), gap);
        }
    }

    void check(leaf &part, bool survey = false) {
        part.checked = true;
        embedded(part.x(0), part.x(2), part.x(4), part.f(2), nullptr, part.points);
        auto *term = v[4], *defect = v[6], *ratio = v[7];
        a.subtract(term, term, part.value());
        a.abs(term, term);
        if (a.compare(term, defect) > 0) a.copy(defect, term);
        if (a.compare(defect, part.error()) > 0) a.copy(part.error(), defect);
        // In a nearly flat survey, a single excursion of mass m has mean
        // absolute deviation at most 2m. A rule missing that excursion can
        // meet absolute tolerance while missing essentially all variation.
        if (survey) {
            a.multiply(ratio, term, p.two());
            part.unresolved_shape = a.compare(ratio, variation()) > 0;
        }
        compare_samples(part);
    }

    void compare_samples(leaf &part) {
        if (part.points.empty()) return;
        p.half_width(v[0], part.x(0), part.x(4));
        for (std::size_t i = 0; i < 5; ++i) a.subtract(samples[i], part.f(i), part.f(2));
        discrepancy(part.points, part.points.size(), closed, part.x(2), part.f(2), part.error());
    }

    D *variation() { return v[8]; }

    void refine(leaf &parent, leaf &left, leaf &right) {
        simpson(left);
        simpson(right);
        if (parent.unresolved_shape) {
            check(left, true);
            check(right, true);
            return;
        }
        auto *sum = v[0], *defect = v[1], *weight = v[2];
        // Compare like orders: the returned estimates are Boole, not Simpson.
        // Use the two lower-order defects to localize their joint discrepancy.
        a.add(defect, left.value(), right.value());
        a.subtract(defect, defect, parent.value());
        a.abs(defect, defect);
        a.add(sum, left.error(), right.error());
        if (a.zero(sum) || a.zero(defect)) {
            // Coincident nested estimates need independent samples.
            a.integer(left.error(), 0);
            a.integer(right.error(), 0);
            check(left);
            check(right);
            return;
        }
        a.divide(weight, left.error(), sum);
        a.multiply(left.error(), defect, weight);
        a.subtract(right.error(), defect, left.error());
        compare_samples(left);
        compare_samples(right);
    }

private:
    void residual(D *gap, const D *const *grid, std::size_t n, const D *t, const D *middle, const D *value) {
        interpolation::basis(a, grid, n, barycentric, n == 7 ? 0 : 7, t, basis, scratch);
        a.subtract(gap, middle, value);
        for (std::size_t i = 0; i < n; ++i) a.fma(gap, samples[i], basis[i], gap);
        a.abs(gap, gap);
    }

    // Compare functions, not just their integrals (as in CQUAD). A narrow
    // excursion may cancel in the integral or disappear at all new nodes.
    // Scale the largest pointwise discrepancy by one sample's share of the panel.
    void discrepancy(const observations &points, std::size_t count, const Values &grid,
                     const D *center, const D *middle, D *error) {
        if (!count) return;
        const D *x[7];
        const auto n = grid.size();
        for (std::size_t i = 0; i < n; ++i) x[i] = grid[i];
        auto *width = v[0], *t = v[1], *gap = v[2], *largest = v[3];
        a.integer(largest, 0);
        for (std::size_t j = 0; j < count; ++j) {
            a.subtract(t, points[j].x.get(), center);
            a.divide(t, t, width);
            residual(gap, x, n, t, middle, points[j].y.get());
            if (a.compare(gap, largest) > 0) a.copy(largest, gap);
        }
        a.multiply(largest, largest, width);
        a.rational(t, 2, static_cast<std::int64_t>(n));
        a.multiply(largest, largest, t);
        if (a.compare(largest, error) > 0) a.copy(error, largest);
    }

    void symmetric(D *sum, D *term, leaf &part, std::size_t i) {
        a.subtract(sum, part.f(i), part.f(2));
        a.subtract(term, part.f(4 - i), part.f(2));
        a.add(sum, sum, term);
    }

    Problem &p;
    Arithmetic &a;
    Values v, nodes, weights, samples, closed, barycentric, basis, scratch;
};

// Neumaier totals keep frozen leaves in the global estimate without rescanning them.
void accumulate(Arithmetic &a, D *sum, D *correction, const D *value, Values &scratch) {
    a.add(scratch[0], sum, value);
    a.abs(scratch[1], sum);
    a.abs(scratch[2], value);
    if (a.compare(scratch[1], scratch[2]) >= 0) {
        a.subtract(scratch[1], sum, scratch[0]);
        a.add(scratch[1], scratch[1], value);
    } else {
        a.subtract(scratch[1], value, scratch[0]);
        a.add(scratch[1], scratch[1], sum);
    }
    a.add(correction, correction, scratch[1]);
    a.copy(sum, scratch[0]);
}
}

void gauss_kronrod(Problem &p) {
    auto &a = p.a;
    rules rule(p);
    Values scratch(a, 3), totals(a, 6), work(a, 10);
    auto *center = work[0], *middle = work[1], *eps = work[2], *sum = work[3];
    auto *error = work[4], *floor = work[5], *change = work[6];
    // QUADPACK's roundoff floor uses the precision of the callback, not
    // the additional digits reserved for the abscissas and accumulation.
    lmmc_decimal_triple_t unit{LMMC_DECIMAL_FINITE, 0, 0, 50, 1 - p.output.context().decimal.precision};
    std::uint32_t flags = 0;
    const auto ok = lmmc_decimal_from_triple_q(eps, &unit, &flags);
    a.check(ok, flags, eps);
    for (std::size_t i = 0; i < totals.size(); ++i) a.integer(totals[i], 0);
    std::vector<panel, Allocator<panel>> heap{Allocator<panel>(a.context().allocator)};
    const auto precedes = [&](const panel &x, const panel &y) { return a.compare(x.error(), y.error()) < 0; };
    const auto account = [&](panel &part, bool remove) {
        std::size_t i = 0;
        for (auto *amount : {part.value(), part.error(), part.floor()}) {
            if (remove) a.negate(change, amount);
            accumulate(a, totals[i], totals[i + 1], remove ? change : amount, scratch);
            i += 2;
        }
    };
    auto *frozen = work[7];
    a.integer(frozen, 0);
    const auto include = [&](panel &part) {
        account(part, false);
        if (a.compare(part.error(), part.floor()) <= 0) return false;
        if (part.depth == p.request.maximum_depth) {
            a.add(frozen, frozen, part.error());
            return false;
        }
        heap.push_back(std::move(part));
        std::push_heap(heap.begin(), heap.end(), precedes);
        return true;
    };

    // A single pair can agree on the background alone. Start with a
    // composite survey even on nonconstant backgrounds, then refine by error.
    constexpr std::size_t survey = 64;
    constexpr auto pieces = survey;
    const auto count = p.request.breakpoint_count;
    struct Cut { const D *point; bool marked; };
    std::vector<Cut, Allocator<Cut>> cuts{Allocator<Cut>(a.context().allocator)};
    if (count > cuts.max_size() - pieces) throw Failure{LMMC_NUMERIC_RESOURCE_LIMIT};
    cuts.reserve(count + pieces);
    Values grid(a, pieces - 1);
    p.midpoint(center, p.lower, p.upper);
    p.half_width(middle, p.lower, p.upper);
    for (std::size_t i = 1; i < pieces; ++i) {
        a.rational(change, 2 * static_cast<std::int64_t>(i) - static_cast<std::int64_t>(pieces), pieces);
        a.fma(grid[i - 1], middle, change, center);
        cuts.push_back({grid[i - 1], false});
    }
    if (count) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto *x = p.request.breakpoints[i];
            if (a.compare(x, p.lower) && a.compare(x, p.upper)) cuts.push_back({x, true});
        }
        std::sort(cuts.begin(), cuts.end(), [&](Cut x, Cut y) { return a.compare(x.point, y.point) < 0; });
    }
    cuts.push_back({p.upper, true});
    panel initial(a);
    // Probe both sides of survey seams without evaluating a possible pole.
    // These samples constrain the interpolant, not the quadrature weights.
    auto *offset = work[8], *probe = work[9];
    const auto observe = [&](const D *at, const D *from) {
        a.subtract(probe, from, at);
        // Use the geometric mean of the panel width and local spacing.
        // Near a cut translation can consume most of the working digits.
        const auto scale = [](const D *x) {
            return lmmc_decimal_exponent(x) + static_cast<std::int64_t>(lmmc_decimal_digits(x));
        };
        auto digits = p.output.context().decimal.precision;
        if (!a.zero(at))
            digits = std::min(digits, a.context().decimal.precision - std::max<std::int64_t>(0, scale(at) - scale(probe)));
        unit.lo = 1;
        unit.exponent = -std::max<std::int64_t>(1, digits / 2);
        flags = 0;
        const auto converted = lmmc_decimal_from_triple_q(offset, &unit, &flags);
        a.check(converted, flags, offset);
        a.fma(probe, probe, offset, at);
        if (!a.compare(probe, at) || !a.compare(probe, from))
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        p.sample(middle, probe);
        remember(a, initial.points, probe, middle);
    };
    std::vector<panel, Allocator<panel>> pending{Allocator<panel>(a.context().allocator)};
    const auto integrate = [&](const D *lo, const D *hi, bool probe_left, bool probe_right) {
        initial.points.clear();
        a.copy(initial.lower(), lo);
        a.copy(initial.upper(), hi);
        if (probe_left) observe(lo, hi);
        if (probe_right) observe(hi, lo);
        rule.evaluate(initial, center, middle, eps);
        if (probe_left && probe_right) {
            pending.push_back(std::move(initial));
            initial = panel(a);
        } else if (include(initial)) initial = panel(a);
    };
    // Grade physical endpoints and supplied cuts alike. The final open
    // panel still contributes its full defect, including at singularities.
    Values edge(a, 4);
    const auto approach = [&](const D *at, const D *from, bool forward) {
        a.copy(edge[0], from);
        a.rational(edge[1], 1, 10);
        const auto digits = static_cast<std::size_t>(p.output.context().decimal.precision);
        for (std::size_t j = 0; j < std::min(digits, p.request.maximum_depth); ++j) {
            a.subtract(edge[2], edge[0], at);
            a.fma(edge[2], edge[2], edge[1], at);
            if (!a.compare(edge[2], at) || !a.compare(edge[2], edge[0])) break;
            if (forward) integrate(edge[2], edge[0], true, j == 0);
            else integrate(edge[0], edge[2], j == 0, true);
            a.copy(edge[0], edge[2]);
        }
        if (forward) integrate(at, edge[0], true, false);
        else integrate(edge[0], at, false, true);
    };
    const D *lower = p.lower;
    bool left_cut = true;
    for (std::size_t i = 0; i < cuts.size();) {
        const D *upper = cuts[i].point;
        bool right_cut = false;
        do {
            right_cut |= cuts[i++].marked;
        } while (i < cuts.size() && !a.compare(upper, cuts[i].point));
        if (a.compare(lower, upper)) {
            if (!p.request.maximum_depth) integrate(lower, upper, true, true);
            else if (left_cut && right_cut) {
                p.midpoint(edge[3], lower, upper);
                approach(lower, edge[3], true);
                approach(upper, edge[3], false);
            } else if (left_cut) approach(lower, upper, true);
            else if (right_cut) approach(upper, lower, false);
            else integrate(lower, upper, true, true);
        }
        lower = upper;
        left_cut = right_cut;
    }
    // A feature in one panel says nothing about the unsampled gaps in
    // another. Reserve at least half of the remaining calls for refinement.
    const auto available = p.request.maximum_evaluations - p.result.evaluations;
    const auto per_panel = pending.empty() ? 0 : available / 2 / pending.size();
    std::size_t extra = 0;
    for (std::size_t width = 4; width <= survey && width <= per_panel; width *= 4)
        extra = width;
    for (auto &part : pending) {
        if (extra) rule.survey(part, extra);
        include(part);
    }
    pending.clear();
    for (;;) {
        a.add(sum, totals[0], totals[1]);
        a.add(error, totals[2], totals[3]);
        a.add(floor, totals[4], totals[5]);
        if (a.compare(error, floor) < 0) a.copy(error, floor);
        p.publish(sum, error);
        if (p.converged(sum, error)) return;
        // Even an unattainable tolerance deserves a resolved estimate. Stop
        // when the remaining discretization error is no larger than roundoff.
        a.add(change, floor, floor);
        if (a.compare(error, change) <= 0 && !p.converged(sum, floor))
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        if (heap.empty() || (a.zero(p.request.relative_tolerance) && !p.converged(sum, frozen)))
            throw Stopped{LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT};
        std::pop_heap(heap.begin(), heap.end(), precedes);
        panel parent = std::move(heap.back());
        heap.pop_back();
        panel left(a), right(a);
        left.depth = right.depth = parent.depth + 1;
        a.copy(left.lower(), parent.lower());
        p.midpoint(left.upper(), parent.lower(), parent.upper());
        a.copy(right.lower(), left.upper());
        a.copy(right.upper(), parent.upper());
        distribute(a, parent.points, left.upper(), left.points, right.points);
        rule.evaluate(left, center, middle, eps);
        rule.evaluate(right, center, middle, eps);
        // Also account for integral changes larger than the local defects.
        a.add(change, left.value(), right.value());
        a.subtract(change, change, parent.value());
        a.abs(change, change);
        a.add(error, left.error(), right.error());
        if (a.compare(change, error) > 0) {
            a.subtract(change, change, error);
            a.multiply(change, change, p.half());
            a.add(left.error(), left.error(), change);
            a.add(right.error(), right.error(), change);
        }
        account(parent, true);
        include(left);
        include(right);
        ++p.result.refinements;
    }
}

void adaptive(Problem &p) {
    auto &a = p.a;
    leaf root(a);
    a.copy(root.x(0), p.lower);
    a.copy(root.x(4), p.upper);
    p.midpoint(root.x(2), p.lower, p.upper);
    if (a.compare(root.x(2), p.lower) <= 0 || a.compare(root.x(2), p.upper) >= 0)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    p.sample(root.f(0), root.x(0));
    p.sample(root.f(4), root.x(4));
    p.sample(root.f(2), root.x(2));
    rules rule(p);
    rule.initial(root);
    if (!quarters(p, root)) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    p.room(2);
    rule.simpson(root);
    p.publish(root.value(), root.error());
    const bool agreement = p.converged(root.value(), root.error());
    if (agreement) {
        if (!p.converged()) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        rule.check(root);
        p.publish(root.value(), root.error());
        if (!p.request.maximum_depth && p.converged(root.value(), root.error())) return;
    }
    // A polynomial background can hide a localized feature just as readily
    // as a constant one. Survey independently of the observed variation.
    const bool partition = p.request.maximum_depth && (agreement || p.request.maximum_depth >= 5);

    Values scratch(a, 3), totals(a, 4), output(a, 3);
    for (std::size_t i = 0; i < totals.size(); ++i) a.integer(totals[i], 0);
    std::vector<leaf, Allocator<leaf>> heap{Allocator<leaf>(a.context().allocator)};
    const auto precedes = [&](const leaf &x, const leaf &y) { return a.compare(x.error(), y.error()) < 0; };
    auto include = [&](leaf &part) {
        accumulate(a, totals[0], totals[1], part.value(), scratch);
        accumulate(a, totals[2], totals[3], part.error(), scratch);
        if (part.depth >= p.request.maximum_depth || a.zero(part.error())) return false;
        heap.push_back(std::move(part));
        std::push_heap(heap.begin(), heap.end(), precedes);
        return true;
    };
    bool surveying = partition;
    bool unresolved_at_limit = false;
    auto publish = [&]() {
        a.add(output[0], totals[0], totals[1]);
        a.add(output[1], totals[2], totals[3]);
        if (a.compare(output[1], p.zero()) < 0)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        p.publish(output[0], output[1]);
        if (!p.converged(output[0], output[1])) {
            surveying = false;
            return false;
        }
        if (unresolved_at_limit) throw Stopped{LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT};
        if (surveying) {
            // Follow the strongest remaining signal, not every small tail.
            return heap.empty() || !heap.front().unresolved_shape;
        }
        // Only the largest error can increase here, so the heap stays ordered.
        if (heap.empty() || heap.front().checked) return true;
        auto &part = heap.front();
        a.copy(output[2], part.error());
        rule.check(part);
        a.subtract(output[2], part.error(), output[2]);
        if (a.zero(output[2])) return true;
        accumulate(a, totals[2], totals[3], output[2], scratch);
        a.add(output[1], totals[2], totals[3]);
        p.publish(output[0], output[1]);
        return p.converged(output[0], output[1]);
    };
    if (partition) {
        // Use the open rule's knots in each Simpson gap as breakpoints,
        // retaining each boundary sample and the root's independent probes.
        p.room(4);
        const auto remaining = p.request.maximum_evaluations - p.result.evaluations;
        // Four Simpson gaps, each with up to eight panels, three interior
        // closed nodes and six independent open nodes per panel.
        const std::size_t knots = p.request.maximum_depth >= 5 && remaining >= 4 * (7 + 8 * 9) ? 7 : 0;
        // Four gaps, optionally split into eight parts each, consume the
        // corresponding number of binary levels of the original interval.
        const auto depth = std::min<std::size_t>(p.request.maximum_depth, knots ? 5 : 2);
        std::vector<leaf, Allocator<leaf>> pending{Allocator<leaf>(a.context().allocator)};
        Values v(a, 4);
        auto *center = v[0], *width = v[1], *x = v[2], *f = v[3];
        a.copy(x, root.x(0));
        a.copy(f, root.f(0));
        for (std::size_t i = 0; i < 4; ++i) {
            p.midpoint(center, root.x(i), root.x(i + 1));
            p.half_width(width, root.x(i), root.x(i + 1));
            for (std::size_t j = 0; j <= knots; ++j) {
                leaf part(a);
                part.depth = depth;
                a.copy(part.x(0), x);
                a.copy(part.f(0), f);
                if (j == knots) {
                    a.copy(x, root.x(i + 1));
                    a.copy(f, root.f(i + 1));
                } else {
                    rule.abscissa(x, j, center, width);
                    if (a.compare(x, part.x(0)) <= 0 || a.compare(x, root.x(i + 1)) >= 0)
                        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
                    p.sample(f, x);
                }
                a.copy(part.x(4), x);
                a.copy(part.f(4), f);
                p.midpoint(part.x(2), part.x(0), part.x(4));
                if (!quarters(p, part)) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
                p.room(3);
                p.sample(part.f(2), part.x(2));
                rule.simpson(part);
                for (auto &point : root.points) {
                    if (point.x && a.compare(point.x.get(), part.x(4)) <= 0)
                        part.points.push_back(std::move(point));
                }
                // Check before include() freezes zero defects. On compact
                // support all five closed samples can miss the same feature.
                if (p.converged(part.value(), part.error())) {
                    rule.check(part, true);
                    if (part.depth == p.request.maximum_depth) unresolved_at_limit |= part.unresolved_shape;
                } else rule.compare_samples(part);
                pending.push_back(std::move(part));
            }
        }
        const auto available = p.request.maximum_evaluations - p.result.evaluations;
        const auto extra = 2 * std::min<std::size_t>(2048, available / 4);
        std::size_t index = 0;
        for (auto &part : pending) {
            if (extra) rule.survey(part, index, extra);
            include(part);
        }
        ++p.result.refinements;
        if (publish()) return;
    } else include(root);

    bool roundoff_blocked = false;
    leaf left(a), right(a);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), precedes);
        leaf parent = std::move(heap.back());
        heap.pop_back();
        child(p, left, parent, 0);
        child(p, right, parent, 2);
        if (!quarters(p, left) || !quarters(p, right)) {
            roundoff_blocked = true;
            continue;
        }
        p.room(4);
        distribute(a, parent.points, parent.x(2), left.points, right.points);
        parent.unresolved_shape &= surveying;
        rule.refine(parent, left, right);
        if (surveying && left.depth == p.request.maximum_depth) {
            const auto &stronger = precedes(left, right) ? right : left;
            unresolved_at_limit = stronger.unresolved_shape && (heap.empty() || precedes(heap.front(), stronger));
        }
        a.negate(output[2], parent.value());
        accumulate(a, totals[0], totals[1], output[2], scratch);
        a.negate(output[2], parent.error());
        accumulate(a, totals[2], totals[3], output[2], scratch);
        const bool kept_left = include(left);
        const bool kept_right = include(right);
        ++p.result.refinements;
        if (publish()) return;
        if (kept_left) left = std::move(parent);
        if (kept_right) right = kept_left ? leaf(a) : std::move(parent);
    }
    throw Stopped{roundoff_blocked ? LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT :
                                    LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT};
}
} // namespace lmmc::numeric::quadrature
