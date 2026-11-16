"""
Graph generators for the multi-way cut QUBO vs. CQM comparison.

Every generator returns (V, T, E):
  V -- list of all vertices, including terminals
  T -- list of terminal vertices (a subset of V)
  E -- dict {(u, v): weight} of undirected edges, each listed once

Only random_connected_graph() is used for the experiments reported in the
dissertation (model-size and build-time scaling, Sections 4.2-4.3). The other
generators (path, cycle, grid, star) are provided for further testing and
were not part of the reported experiments.
"""
import random


def path_graph(n, n_terminals=2, weight=1, seed=None):
    """0 -- 1 -- 2 -- ... -- (n-1). Terminals are evenly spaced along the path.
    Simplest possible topology."""
    rnd = random.Random(seed)
    V = list(range(n))
    E = {}
    for i in range(n - 1):
        w = weight if seed is None else rnd.randint(1, weight)
        E[(i, i + 1)] = w
    step = max(1, n // n_terminals)
    T = [i * step for i in range(n_terminals)]
    T = sorted(set(t if t < n else n - 1 for t in T))
    while len(T) < n_terminals:  # pad out if rounding collapsed some
        candidate = max(T) + 1
        if candidate < n:
            T.append(candidate)
        else:
            break
    return V, T[:n_terminals], E


def cycle_graph(n, n_terminals=3, weight=1, seed=None):
    """A ring 0 -- 1 -- ... -- (n-1) -- 0. Terminals evenly spaced around it."""
    rnd = random.Random(seed)
    V = list(range(n))
    E = {}
    for i in range(n):
        j = (i + 1) % n
        w = weight if seed is None else rnd.randint(1, weight)
        E[(min(i, j), max(i, j))] = w
    step = n // n_terminals
    T = [i * step for i in range(n_terminals)]
    return V, T, E


def grid_graph(rows, cols, n_terminals=3, weight=1, seed=None):
    """A rows x cols grid, 4-connected. Terminals placed at spread-out corners
    when possible."""
    rnd = random.Random(seed)

    def idx(r, c):
        return r * cols + c

    V = list(range(rows * cols))
    E = {}
    for r in range(rows):
        for c in range(cols):
            u = idx(r, c)
            if c + 1 < cols:
                v = idx(r, c + 1)
                E[(u, v)] = weight if seed is None else rnd.randint(1, weight)
            if r + 1 < rows:
                v = idx(r + 1, c)
                E[(u, v)] = weight if seed is None else rnd.randint(1, weight)

    corners = [idx(0, 0), idx(0, cols - 1), idx(rows - 1, 0), idx(rows - 1, cols - 1)]
    T = corners[:n_terminals]
    if len(T) < n_terminals:
        T += [v for v in V if v not in T][: n_terminals - len(T)]
    return V, T, E


def star_graph(n_leaves, n_terminals=2, weight=1, seed=None):
    """One center vertex connected to n_leaves leaves. Terminals are leaves.
    Extreme/degenerate case."""
    rnd = random.Random(seed)
    V = list(range(n_leaves + 1))  # 0 = center, 1..n_leaves = leaves
    E = {}
    for leaf in range(1, n_leaves + 1):
        E[(0, leaf)] = weight if seed is None else rnd.randint(1, weight)
    T = list(range(1, n_terminals + 1))
    return V, T, E


def random_connected_graph(n_vertices, n_terminals=3, extra_edge_prob=0.05,
                            max_weight=5, seed=None):
    """A random connected graph, used for the scaling sweeps.

    Tree: the vertices are taken in random order and each is attached to a
    uniformly chosen vertex already in the tree (so connectivity is
    guaranteed). This is NOT a uniformly random spanning tree.
    Extra edges: every remaining vertex pair is added independently with
    probability extra_edge_prob.
    Weights: integers drawn uniformly from {1, ..., max_weight}.
    Terminals: the first n_terminals vertices (0, 1, ..., n_terminals-1).
    Results are reproducible for a fixed seed."""
    rnd = random.Random(seed)
    V = list(range(n_vertices))
    T = V[:n_terminals]

    E = {}
    nodes = list(V)
    rnd.shuffle(nodes)
    connected = {nodes[0]}
    for u in nodes[1:]:
        v = rnd.choice(list(connected))
        E[(min(u, v), max(u, v))] = rnd.randint(1, max_weight)
        connected.add(u)

    for i in V:
        for j in V:
            if i < j and (i, j) not in E and rnd.random() < extra_edge_prob:
                E[(i, j)] = rnd.randint(1, max_weight)

    return V, T, E


if __name__ == "__main__":
    # Quick self-check: print size of each generator's default output.
    for name, (V, T, E) in {
        "path_graph(10)": path_graph(10),
        "cycle_graph(12, 3)": cycle_graph(12, 3),
        "grid_graph(5, 5, 4)": grid_graph(5, 5, 4),
        "star_graph(8, 2)": star_graph(8, 2),
        "random_connected_graph(20, 3, seed=1)": random_connected_graph(20, 3, seed=1),
    }.items():
        print(f"{name:45s} |V|={len(V):3d} |T|={len(T)} |E|={len(E):3d}")
