#include "quadrature_internal.hpp"

#include <algorithm>
#include <lmmc/decimal_convert.h>

namespace lmmc::numeric::quadrature {
namespace {
struct leaf {
    explicit leaf(Arithmetic &a) : data(a, 12) {}
    Values data;
    std::size_t depth = 0;
    bool split_at_sample = false;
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
    out.split_at_sample = false;
    out.unresolved_shape = false;
    for (std::size_t i = 0; i < 3; ++i) {
        if (i == 1 && parent.split_at_sample) continue;
        p.a.copy(out.x(2 * i), parent.x(first + i));
        p.a.copy(out.f(2 * i), parent.f(first + i));
    }
    if (parent.split_at_sample) p.midpoint(out.x(2), out.x(0), out.x(4));
}

struct panel {
    explicit panel(Arithmetic &a) : data(a, 5) {}
    Values data;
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
    explicit rules(Problem &problem) : p(problem), a(p.a), v(a, 9), nodes(a, 7), weights(a, 5), samples(a, 7) {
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
    void embedded(const D *lo, const D *center, const D *hi, const D *middle, D *norm) {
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
        embedded(part.lower(), center, part.upper(), middle, part.floor());
        a.copy(part.value(), v[4]);
        a.multiply(part.floor(), part.floor(), roundoff);
        a.copy(part.error(), a.compare(v[6], part.floor()) < 0 ? part.floor() : v[6]);
    }

    void check(leaf &part, bool survey = false) {
        embedded(part.x(0), part.x(2), part.x(4), part.f(2), nullptr);
        auto *width = v[0], *x = v[1], *term = v[4], *defect = v[6], *ratio = v[7];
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
        if (part.depth < p.request.maximum_depth &&
            (part.unresolved_shape || !p.converged(part.value(), part.error()))) {
            // A fresh bisection can lose the only sample that contradicted
            // Simpson. Retain the largest departure as a shared endpoint.
            std::size_t split = 3;
            a.integer(term, 0);
            for (std::size_t i = 0; i < 7; ++i) {
                a.abs(defect, samples[i]);
                if (a.compare(defect, term) > 0) {
                    a.copy(term, defect);
                    split = i;
                }
            }
            if (split != 3) {
                abscissa(x, split, part.x(2), width);
                a.copy(part.x(2), x);
                a.add(part.f(2), part.f(2), samples[split]);
                part.split_at_sample = true;
            }
        }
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
    }

private:
    void symmetric(D *sum, D *term, leaf &part, std::size_t i) {
        a.subtract(sum, part.f(i), part.f(2));
        a.subtract(term, part.f(4 - i), part.f(2));
        a.add(sum, sum, term);
    }

    Problem &p;
    Arithmetic &a;
    Values v, nodes, weights, samples;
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
    Values scratch(a, 3), totals(a, 6), work(a, 7);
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
    const auto include = [&](panel &part) {
        account(part, false);
        if (part.depth == p.request.maximum_depth || a.compare(part.error(), part.floor()) <= 0) return false;
        heap.push_back(std::move(part));
        std::push_heap(heap.begin(), heap.end(), precedes);
        return true;
    };

    // A single pair can agree on the background alone. Start with a
    // composite survey even on nonconstant backgrounds, then refine by error.
    constexpr std::size_t survey = 64;
    const auto pieces = p.request.maximum_depth ? survey : 1;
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
    cuts.push_back({p.upper, false});
    panel initial(a);
    const auto integrate = [&](const D *lo, const D *hi) {
        a.copy(initial.lower(), lo);
        a.copy(initial.upper(), hi);
        rule.evaluate(initial, center, middle, eps);
        if (include(initial)) initial = panel(a);
    };
    // An open rule can miss both tails of a peak centred exactly at a
    // supplied cut. Approach each marked side geometrically without ever
    // evaluating there. Do not grade ordinary survey boundaries.
    Values edge(a, count ? 4 : 0);
    const auto approach = [&](const D *at, const D *from, bool forward) {
        a.copy(edge[0], from);
        a.rational(edge[1], 1, 10);
        const auto digits = static_cast<std::size_t>(p.output.context().decimal.precision);
        for (std::size_t j = 0; j < std::min(digits, p.request.maximum_depth); ++j) {
            a.subtract(edge[2], edge[0], at);
            a.fma(edge[2], edge[2], edge[1], at);
            if (!a.compare(edge[2], at) || !a.compare(edge[2], edge[0])) break;
            if (forward) integrate(edge[2], edge[0]);
            else integrate(edge[0], edge[2]);
            a.copy(edge[0], edge[2]);
        }
        if (forward) integrate(at, edge[0]);
        else integrate(edge[0], at);
    };
    const D *lower = p.lower;
    bool left_cut = false;
    for (std::size_t i = 0; i < cuts.size();) {
        const D *upper = cuts[i].point;
        bool right_cut = false;
        do {
            right_cut |= cuts[i++].marked;
        } while (i < cuts.size() && !a.compare(upper, cuts[i].point));
        if (a.compare(lower, upper)) {
            if (left_cut && right_cut) {
                p.midpoint(edge[3], lower, upper);
                approach(lower, edge[3], true);
                approach(upper, edge[3], false);
            } else if (left_cut) approach(lower, upper, true);
            else if (right_cut) approach(upper, lower, false);
            else integrate(lower, upper);
        }
        lower = upper;
        left_cut = right_cut;
    }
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
        if (heap.empty()) throw Stopped{LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT};
        std::pop_heap(heap.begin(), heap.end(), precedes);
        panel parent = std::move(heap.back());
        heap.pop_back();
        panel left(a), right(a);
        left.depth = right.depth = parent.depth + 1;
        a.copy(left.lower(), parent.lower());
        p.midpoint(left.upper(), parent.lower(), parent.upper());
        a.copy(right.lower(), left.upper());
        a.copy(right.upper(), parent.upper());
        rule.evaluate(left, center, middle, eps);
        rule.evaluate(right, center, middle, eps);
        // A bisection can lose a feature sampled only at the parent midpoint.
        // Charge unexplained change to both children until they resolve it.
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
    bool partition = false;
    if (p.converged(root.value(), root.error())) {
        if (!p.converged()) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        rule.check(root);
        p.publish(root.value(), root.error());
        if (p.converged(root.value(), root.error())) {
            if (!p.request.maximum_depth || !p.converged(root.value(), rule.variation())) return;
            partition = true;
        }
    }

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
        if (heap.empty() || heap.front().split_at_sample) return true;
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
        // No resolved variation to order by. Use the open rule's knots in
        // each Simpson gap as breakpoints, retaining each boundary sample.
        Values v(a, 4);
        auto *center = v[0], *width = v[1], *x = v[2], *f = v[3];
        a.copy(x, root.x(0));
        a.copy(f, root.f(0));
        for (std::size_t i = 0; i < 4; ++i) {
            p.midpoint(center, root.x(i), root.x(i + 1));
            p.half_width(width, root.x(i), root.x(i + 1));
            for (std::size_t j = 0; j <= 7; ++j) {
                leaf part(a);
                part.depth = 1;
                a.copy(part.x(0), x);
                a.copy(part.f(0), f);
                if (j == 7) {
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
                // Check before include() freezes zero defects. On compact
                // support all five closed samples can miss the same feature.
                if (p.converged(part.value(), part.error())) {
                    rule.check(part, true);
                    if (part.depth == p.request.maximum_depth) unresolved_at_limit |= part.unresolved_shape;
                }
                include(part);
            }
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
        p.room(parent.split_at_sample ? 6 : 4);
        if (parent.split_at_sample) {
            p.sample(left.f(2), left.x(2));
            p.sample(right.f(2), right.x(2));
        }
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
