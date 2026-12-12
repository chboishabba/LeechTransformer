"""Offline exact-rational orientation demand reference, not a GPU admission policy.
Reuse the R4 interval algebra. One frozen source/operand generation per cut.
No source-FP32 equivalence inferred from an exact-real sign.
"""
from fractions import Fraction as Q
from scripts.x369_r4_interval_certificate import Interval, point, dot


def need(ok, message):
    if not ok:
        raise ValueError(message)


def widen(v, error):
    error = Q(error)
    need(error >= 0, "nonnegative external error")
    return v + Interval(-error, error)


def outward(v, bits):
    need(type(bits) is int and 1 <= bits <= 128, "bounded dyadic precision")
    scale = 1 << bits
    a, b = v.lo * scale, v.hi * scale
    return Interval(Q(a.numerator // a.denominator, scale),
                    Q(-((-b.numerator) // b.denominator), scale))


def meet(a, b):
    lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
    need(lo <= hi, "contradictory same-source certificates")
    return Interval(lo, hi)


def strict_sign(v):
    return 1 if v.lo > 0 else -1 if v.hi < 0 else None


def same_sign(source, native):
    s, n = strict_sign(source), strict_sign(native)
    return s if s is not None and s == n else None


class Cut:
    """One input pull, many expert-history demands. Exact operands in this
    reference, external state/operation uncertainty charged separately.
    Coarse/fine boxes enclose the SAME dot, not two different trajectories.
    """
    def __init__(self, generation, x, wx, histories, wh):
        self.generation = generation
        self.x, self.wx, self.wh = tuple(map(Q, x)), tuple(map(Q, wx)), tuple(map(Q, wh))
        self.histories = tuple(tuple(map(Q, h)) for h in histories)
        need(len(self.x) == len(self.wx) == len(self.wh) > 0 and self.histories
             and all(len(h) == len(self.wh) for h in self.histories), "literal fibre width")
        self.pulls, self.bounds = {}, {}
        self.pull_builds = self.history_builds = 0

    @staticmethod
    def partial(a, b, bits):
        return dot([outward(point(x), bits) for x in a],
                   [outward(point(x), bits) for x in b])

    def refine(self, expert, bits, *, generation):
        need(generation == self.generation, "stale operand generation")
        need(type(expert) is int and 0 <= expert < len(self.histories), "expert demand")
        if bits not in self.pulls:
            self.pulls[bits] = self.partial(self.x, self.wx, bits)
            self.pull_builds += 1
        raw = self.pulls[bits] + self.partial(self.histories[expert], self.wh, bits)
        self.history_builds += 1
        v = meet(self.bounds[expert], raw) if expert in self.bounds else raw
        self.bounds[expert] = v
        return v

    def resolve(self, precisions, *, generation, source_errors, native_errors):
        """Both error vectors bound projected incoming state discrepancy
        PLUS actual rounding relative to this frozen dot. Never silently
        remove either. No exact-zero tie admission through a strict guard.
        """
        need(generation == self.generation, "stale operand generation")
        need(len(source_errors) == len(native_errors) == len(self.histories), "complete error budgets")
        need(tuple(precisions) == tuple(sorted(set(precisions))) and len(precisions) > 0,
             "ordered finite precision ladder")
        pending = set(range(len(self.histories)))
        decided = {}
        for bits in precisions:
            for e in sorted(pending):
                v = self.refine(e, bits, generation=generation)
                s = same_sign(widen(v, source_errors[e]), widen(v, native_errors[e]))
                if s is not None:
                    decided[e] = (bits, s)
            pending -= decided.keys()
            if not pending:
                break
        return decided, sorted(pending)


def self_test():
    from itertools import product
    checks = 0
    # Exact rational grids, cancellation, zero, and common input reuse.
    vals = (Q(-3, 8), Q(-1, 32), Q(0), Q(1, 32), Q(3, 8))
    for a, b, c, d in product(vals, repeat=4):
        cut = Cut("frozen", [a], [b], [[c], [d]], [1])
        for e, h in enumerate((c, d)):
            old = cut.refine(e, 2, generation="frozen")
            new = cut.refine(e, 8, generation="frozen")
            exact = a*b+h
            need(old.lo <= new.lo <= exact <= new.hi <= old.hi, "same-source nesting")
            s = strict_sign(new)
            need(s is None or s == (int(exact > 0)-int(exact < 0)), "strict sign")
            checks += 2
        need(cut.pull_builds == 2 and cut.history_builds == 4, "one pull per precision")
        checks += 1
    cut = Cut("same", [1, 1], [1, 1], [[-1, -1+Q(1,2**23)], [1, 0], [-1, -1]], [1, 1])
    ok, pending = cut.resolve((8, 24, 48), generation="same", source_errors=[0]*3, native_errors=[0]*3)
    need(ok == {1:(8,1), 0:(24,1)} and pending == [2], "selective reopening and exact zero refusal")
    need(cut.history_builds == 6 and cut.pull_builds == 3, "only unresolved history demands reopened")
    checks += 2
    cut = Cut("same", [1, 1], [1, 1], [[-1, -1+Q(1,2**23)]], [1,1])
    ok, pending = cut.resolve((8,24,48), generation="same", source_errors=[Q(1,2**20)], native_errors=[0])
    need(not ok and pending == [0], "arithmetic refinement cannot erase incoming uncertainty")
    need(same_sign(point(1), point(-1)) is None, "opposite trajectories cannot be merged")
    checks += 2
    for action in (lambda: cut.refine(0,48,generation="changed"), lambda: meet(point(1),point(-1))):
        try:
            action()
        except ValueError:
            checks += 1
        else:
            raise AssertionError("negative control accepted")
    print("orientation precision cut reference PASS", checks)


if __name__ == "__main__":
    self_test()
