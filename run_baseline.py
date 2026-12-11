"""
Run the exact classical baseline on the example instances.

Requirements
------------
    pip install numpy
    pip install scipy

Usage:  python run_baseline.py
"""
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baseline_solvers import median_time, solve_multiway_cut, solve_vertex_cover
from example_graphs import EXAMPLE_1, EXAMPLE_2, VC_EXAMPLE_1, VC_EXAMPLE_2
from graph_generators import random_connected_graph

MW_SIZES = [10, 20, 30, 50, 80, 120, 200, 300]
VC_SIZES = [10, 20, 30, 50]
MAX_N = int(sys.argv[1]) if len(sys.argv) > 1 else None


def weighted_edges(E):
    #{(u, v): w} -> [(u, v, w)]
    return [(u, v, w) for (u, v), w in E.items()]


def vc_random_graph(n, edge_prob, seed):
    rnd = random.Random(seed)
    V = list(range(n))
    E = [(i, j) for i in V for j in V if i < j and rnd.random() < edge_prob]
    return V, E


rows = []


def record(problem, name, nV, nE, opt, t, expected=None):
    flag = ""
    if expected is not None:
        flag = "  OK" if opt == expected else f"  *** MISMATCH, paper says {expected} ***"
    print(f"{problem:<14}{name:<14}|V|={nV:<4}|E|={nE:<5}optimum={opt:<6}median time={t:.4f}s{flag}")
    rows.append([problem, name, nV, nE, opt, f"{t:.6f}"])


#multi-way cut, worked examples
for name, ex, expected in (("Example 1", EXAMPLE_1, 3), ("Example 2", EXAMPLE_2, 7)):
    V, T, E = ex["V"], ex["T"], weighted_edges(ex["E"])
    opt, _ = solve_multiway_cut(V, T, E)
    record("multiway_cut", name, len(V), len(E), opt, median_time(lambda: solve_multiway_cut(V, T, E)), expected)

#multi-way cut, scaling instances
for n in MW_SIZES:
    if MAX_N is not None and n > MAX_N:
        continue
    V, T, Ed = random_connected_graph(n, n_terminals=3, extra_edge_prob=0.05, seed=42)
    E = weighted_edges(Ed)
    opt, _ = solve_multiway_cut(V, T, E)
    record("multiway_cut", f"random n={n}", len(V), len(E), opt, median_time(lambda: solve_multiway_cut(V, T, E)))

#vertex cover, worked examples
for name, (V, E), expected in (("Example 1'", VC_EXAMPLE_1, 3), ("Example 2'", VC_EXAMPLE_2, 4)):
    opt, _ = solve_vertex_cover(V, E)
    record("vertex_cover", name, len(V), len(E), opt, median_time(lambda: solve_vertex_cover(V, E)), expected)

#vertex cover, scaling instances
for n, expected_E in zip(VC_SIZES, (10, 38, 86, 227)):
    V, E = vc_random_graph(n, 0.2, 1)
    if len(E) != expected_E:
        print(f"*** WARNING: n={n} has {len(E)} edges, paper Table 5 says {expected_E} ***")
    opt, _ = solve_vertex_cover(V, E)
    record("vertex_cover", f"random n={n}", len(V), len(E), opt, median_time(lambda: solve_vertex_cover(V, E)))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_results.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["problem", "instance", "V", "E", "optimum", "median_time_s"])
    w.writerows(rows)
print("wrote", out)
