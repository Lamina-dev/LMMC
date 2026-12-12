#include "quadrature_internal.hpp"

#include <algorithm>

namespace lmmc::numeric::quadrature {
namespace {
struct leaf {
    explicit leaf(Arithmetic &a) : data(a, 12) {}
    Values data;
    std::size_t depth = 0;
    D *x(std::size_t i) { return data[i]; }
    D *f(std::size_t i) { return data[i + 5]; }
    const D *error() const { return data[11]; }
    D *value() { return data[10]; }
    D *error() { return data[11]; }
};

void panel(Problem &p, leaf &leaf, std::size_t first, std::size_t stride,
           D *out, Values &scratch) {
    auto &a = p.a;
    p.half_width(scratch[0], leaf.x(first), leaf.x(first + 2 * stride));
    a.integer(scratch[1], 3);
    a.divide(scratch[0], scratch[0], scratch[1]);
    a.integer(scratch[1], 4);
    a.add(out, leaf.f(first), leaf.f(first + 2 * stride));
    a.fma(out, scratch[1], leaf.f(first + stride), out);
    a.multiply(out, out, scratch[0]);
}

bool quarters(Problem &p, leaf &leaf) {
    p.midpoint(leaf.x(1), leaf.x(0), leaf.x(2));
    p.midpoint(leaf.x(3), leaf.x(2), leaf.x(4));
    for (std::size_t i = 0; i < 4; ++i)
        if (p.a.compare(leaf.x(i), leaf.x(i + 1)) >= 0) return false;
    return true;
}

void finish(Problem &p, leaf &leaf, Values &scratch) {
    auto &a = p.a;
    p.sample(leaf.f(1), leaf.x(1));
    p.sample(leaf.f(3), leaf.x(3));
    panel(p, leaf, 0, 2, scratch[2], scratch);
    panel(p, leaf, 0, 1, scratch[3], scratch);
    panel(p, leaf, 2, 1, scratch[4], scratch);
    a.add(leaf.value(), scratch[3], scratch[4]);
    a.subtract(scratch[2], leaf.value(), scratch[2]);
    a.integer(scratch[1], 15);
    a.divide(scratch[2], scratch[2], scratch[1]);
    a.add(leaf.value(), leaf.value(), scratch[2]);
    a.abs(leaf.error(), scratch[2]);
}

void child(Problem &p, leaf &out, leaf &parent, std::size_t first) {
    out.depth = parent.depth + 1;
    for (std::size_t i = 0; i < 3; ++i) {
        p.a.copy(out.x(2 * i), parent.x(first + i));
        p.a.copy(out.f(2 * i), parent.f(first + i));
    }
}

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

void adaptive(Problem &p) {
    auto &a = p.a;
    Values scratch(a, 5), totals(a, 4), next(a, 4), output(a, 3);
    leaf root(a), left(a), right(a);
    std::vector<leaf, Allocator<leaf>> heap{Allocator<leaf>(a.context().allocator)};
    const auto precedes = [&a](const leaf &x, const leaf &y) {
        return a.compare(x.error(), y.error()) < 0;
    };
    bool roundoff_blocked = false;
    auto retain = [&](leaf &leaf) {
        if (leaf.depth >= p.request.maximum_depth) return;
        heap.push_back(std::move(leaf));
        std::push_heap(heap.begin(), heap.end(), precedes);
    };
    a.copy(root.x(0), p.lower);
    a.copy(root.x(4), p.upper);
    p.midpoint(root.x(2), p.lower, p.upper);
    if (a.compare(root.x(2), p.lower) <= 0 || a.compare(root.x(2), p.upper) >= 0)
        throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    p.sample(root.f(0), root.x(0));
    p.sample(root.f(4), root.x(4));
    p.sample(root.f(2), root.x(2));
    panel(p, root, 0, 2, root.value(), scratch);
    p.publish(root.value());
    if (!quarters(p, root)) throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
    p.room(2);
    finish(p, root, scratch);
    a.copy(totals[0], root.value());
    a.integer(totals[1], 0);
    a.copy(totals[2], root.error());
    a.integer(totals[3], 0);
    p.publish(root.value(), root.error());
    if (p.converged(root.value(), root.error())) return;
    retain(root);
    for (;;) {
        if (heap.empty()) throw Stopped{roundoff_blocked ? LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT :
                                                        LMMC_NUMERIC_QUADRATURE_DEPTH_LIMIT};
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
        finish(p, left, scratch);
        finish(p, right, scratch);
        next.copy(totals, a);
        a.negate(output[2], parent.value());
        accumulate(a, next[0], next[1], output[2], scratch);
        accumulate(a, next[0], next[1], left.value(), scratch);
        accumulate(a, next[0], next[1], right.value(), scratch);
        a.negate(output[2], parent.error());
        accumulate(a, next[2], next[3], output[2], scratch);
        accumulate(a, next[2], next[3], left.error(), scratch);
        accumulate(a, next[2], next[3], right.error(), scratch);
        a.add(output[0], next[0], next[1]);
        a.add(output[1], next[2], next[3]);
        if (a.compare(output[1], p.zero()) < 0)
            throw Stopped{LMMC_NUMERIC_QUADRATURE_ROUNDOFF_LIMIT};
        p.publish(output[0], output[1]);
        ++p.result.refinements;
        totals.swap(next);
        if (p.converged(output[0], output[1])) return;
        // Reuse the removed parent's Decimal buffers for one child workspace.
        retain(left);
        if (left.depth < p.request.maximum_depth) left = std::move(parent);
        retain(right);
        if (right.depth < p.request.maximum_depth) right = leaf(a);
    }
}
} // namespace lmmc::numeric::quadrature
