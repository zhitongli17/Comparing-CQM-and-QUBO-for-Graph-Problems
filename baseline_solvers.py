"""
Classical exact baseline for minimum multi-way cut and minimum vertex cover.

Solves each problem directly as an integer linear program with SciPy's `milp`
(HiGHS solver).

Input format (same as the paper's (V, T, E)):
    V : list of vertices
    T : list of terminals (subset of V)
    E : list of (u, v, w) with positive weights w
"""
import statistics
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def solve_multiway_cut(V, T, E):
    """Exact minimum multi-way cut.

    Variables: x[u,t] in {0,1} (vertex u gets label t) and y[e,t] >= 0.
    Edge cost = (w/2) * sum_t |x[u,t] - x[v,t]|, modelled with
    y[e,t] >= x[u,t]-x[v,t] and y[e,t] >= x[v,t]-x[u,t].
    For a feasible labeling, two different labels give sum_t |.| = 2 (cost w)
    and equal labels give 0, so the objective equals the cut weight.
    """
    V = list(V)
    T = list(T)
    nV, nT, nE = len(V), len(T), len(E)
    vid = {v: i for i, v in enumerate(V)}
    tid = {t: j for j, t in enumerate(T)}

    def xi(u, j):  #index of x[u, terminal j]
        return vid[u] * nT + j

    def yi(e, j):  #index of y[e, terminal j]
        return nV * nT + e * nT + j

    n = nV * nT + nE * nT
    c = np.zeros(n)
    for e, (_, _, w) in enumerate(E):
        for j in range(nT):
            c[yi(e, j)] = w / 2.0

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    #(C1) one-hot labeling: sum_t x[u,t] = 1
    for u in V:
        for j in range(nT):
            rows.append(r); cols.append(xi(u, j)); vals.append(1.0)
        lo.append(1.0); hi.append(1.0); r += 1
    #edge linearization
    for e, (u, v, _) in enumerate(E):
        for j in range(nT):
            #y - x_u + x_v >= 0
            rows += [r, r, r]; cols += [yi(e, j), xi(u, j), xi(v, j)]; vals += [1.0, -1.0, 1.0]
            lo.append(0.0); hi.append(np.inf); r += 1
            #y + x_u - x_v >= 0
            rows += [r, r, r]; cols += [yi(e, j), xi(u, j), xi(v, j)]; vals += [1.0, 1.0, -1.0]
            lo.append(0.0); hi.append(np.inf); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()

    lb = np.zeros(n)
    ub = np.ones(n)
    ub[nV * nT:] = np.inf
    #(C2) terminal fixing: x[t,t] = 1 (the other labels of t follow from one-hot)
    for t in T:
        lb[xi(t, tid[t])] = 1.0
    integrality = np.zeros(n)
    integrality[: nV * nT] = 1

    res = milp(c, constraints=LinearConstraint(A, lo, hi),
               integrality=integrality, bounds=Bounds(lb, ub))
    if res.status != 0:
        raise RuntimeError(f"solver did not prove optimality: {res.message}")
    x = res.x
    labeling = {u: T[int(np.argmax([x[xi(u, j)] for j in range(nT)]))] for u in V}
    cost = sum(w for (u, v, w) in E if labeling[u] != labeling[v])  # recomputed, not trusted from solver
    assert abs(cost - res.fun) < 1e-6, (cost, res.fun)
    return cost, labeling


def solve_vertex_cover(V, E):
    """Exact minimum vertex cover (E may be (u,v) or (u,v,w); weights ignored)."""
    V = list(V)
    vid = {v: i for i, v in enumerate(V)}
    n = len(V)
    rows, cols, vals = [], [], []
    for r, e in enumerate(E):
        u, v = e[0], e[1]
        rows += [r, r]; cols += [vid[u], vid[v]]; vals += [1.0, 1.0]
    A = coo_matrix((vals, (rows, cols)), shape=(len(E), n)).tocsr()
    res = milp(np.ones(n), constraints=LinearConstraint(A, 1.0, np.inf),
               integrality=np.ones(n), bounds=Bounds(0, 1))
    if res.status != 0:
        raise RuntimeError(f"solver did not prove optimality: {res.message}")
    cover = {v for v in V if res.x[vid[v]] > 0.5}
    assert all(e[0] in cover or e[1] in cover for e in E)
    return len(cover), cover


def median_time(fn, repeats=7):
    #Median wall-clock seconds over `repeats` runs after one untimed warm-up (as in the paper).
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


if __name__ == "__main__":
    #Tiny self-tests with answers that can be checked by hand.
    #1. Path 1 - a - 2 with weights 3 and 2: a joins terminal 1, cutting the weight-2 edge.
    cost, lab = solve_multiway_cut(["1", "a", "2"], ["1", "2"], [("1", "a", 3), ("a", "2", 2)])
    assert cost == 2, cost
    #2. Star with three terminals (weights 1, 2, 3): centre joins the heaviest, cutting 1 + 2.
    cost, lab = solve_multiway_cut(["a", "t1", "t2", "t3"], ["t1", "t2", "t3"],
                                   [("a", "t1", 1), ("a", "t2", 2), ("a", "t3", 3)])
    assert cost == 3 and lab["a"] == "t3", (cost, lab)
    #3. Triangle vertex cover needs 2 vertices.
    size, cover = solve_vertex_cover([1, 2, 3], [(1, 2), (2, 3), (1, 3)])
    assert size == 2, size
    print("self-tests passed")
