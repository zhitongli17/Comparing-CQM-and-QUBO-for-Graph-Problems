"""
exp_conditions.py  --  exhaustive check of the candidate penalty-multiplier
condition of Section 4.3.

Condition:
    let W_u be the weighted degree of vertex u, k the number of terminals, and
        c = max( (k-1)/k * max_{u not in T} W_u ,  max_{t in T} W_t ).
    If lambda > c, every minimiser of the BQM that cqm_to_bqm builds from the
    two-constraint CQM (C1 one-hot, C2 terminal fixing) is feasible.

For each (k, n) in SETTINGS this script draws NUM_GRAPHS dense random graphs,
converts the CQM with a fixed multiplier, solves the BQM exhaustively with
ExactSolver, and counts the graphs that have at least one INFEASIBLE
minimum-energy sample ("infeasible ground state").

Three multipliers are tested per graph:
    floor(c) + 1   (condition satisfied; expected: 0 infeasible ground states)
    1              (far below c)
    floor(c / 2)   (below c, at least 1)

Run:  python3 exp_conditions.py
Needs multiway_cut_qubo_vs_cqm.py and graph_generators.py in the same folder.
Pure ExactSolver, no randomness inside the solver. The graphs are seeded, so
the output is reproducible for a given dimod version.
"""
import math

import dimod
from dimod import ExactSolver

from multiway_cut_qubo_vs_cqm import build_cqm, is_feasible
from graph_generators import random_connected_graph

SETTINGS = [(2, 8), (3, 5)]      # (k terminals, n vertices)
NUM_GRAPHS = 30
EDGE_PROB = 0.7                  # "dense": extra-edge probability on top of a random tree
MAX_WEIGHT = 5
SEED_BASE = 1000
ATOL = 1e-9                      # tolerance for "minimum energy"


def weighted_degrees(V, E):
    W = {u: 0 for u in V}
    for (u, v), w in E.items():
        W[u] += w
        W[v] += w
    return W


def condition_bound(V, T, E):
    """c = max((k-1)/k * max_{u not in T} W_u, max_{t in T} W_t)."""
    k = len(T)
    W = weighted_degrees(V, E)
    non_terminal = [W[u] for u in V if u not in T]
    term = max(W[t] for t in T)
    free = (k - 1) / k * max(non_terminal) if non_terminal else 0
    return max(free, term)


def has_infeasible_ground_state(V, T, E, lam):
    cqm = build_cqm(V, T, E)
    bqm, _invert = dimod.cqm_to_bqm(cqm, lagrange_multiplier=lam)
    ground = ExactSolver().sample(bqm).lowest(atol=ATOL)
    return any(not is_feasible(s, V, T) for s in ground.samples())


def main():
    for k, n in SETTINGS:
        counts = {"floor(c)+1": 0, "1": 0, "floor(c/2)": 0}
        for i in range(NUM_GRAPHS):
            V, T, E = random_connected_graph(
                n, n_terminals=k, extra_edge_prob=EDGE_PROB,
                max_weight=MAX_WEIGHT, seed=SEED_BASE + i)
            c = condition_bound(V, T, E)
            lams = {
                "floor(c)+1": math.floor(c) + 1,
                "1": 1,
                "floor(c/2)": max(1, math.floor(c / 2)),
            }
            for name, lam in lams.items():
                if has_infeasible_ground_state(V, T, E, lam):
                    counts[name] += 1
        print(f"(k, |V|) = ({k}, {n}): graphs with an infeasible ground state, "
              f"out of {NUM_GRAPHS}")
        for name, cnt in counts.items():
            print(f"    lambda = {name:11s}: {cnt}/{NUM_GRAPHS}")


if __name__ == "__main__":
    main()
