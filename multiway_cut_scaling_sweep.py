"""
Multi-way cut -- model-size / build-time scaling sweep

generate a series of random connected graphs of increasing size,
build both BQMs on each with skip_solve=True, and print one row per scale point.

Graphs come from graph_generators.random_connected_graph()
"""
from graph_generators import random_connected_graph
from multiway_cut_qubo_vs_cqm import run_comparison

# The 8 scale points used in Table 4.1 / Table 4.3.
SIZES = [10, 20, 30, 50, 80, 120, 200, 300]

N_TERMINALS = 3          # k = 3 throughout
EXTRA_EDGE_PROB = 0.05   # random_connected_graph's default
SEED = 42                # fixed so the sweep is exactly reproducible


def run_sweep(sizes=SIZES, n_terminals=N_TERMINALS,
               extra_edge_prob=EXTRA_EDGE_PROB, seed=SEED):
    print("=" * 70)
    print("MULTI-WAY CUT SCALING SWEEP -- model size and build time")
    print("=" * 70)
    header = (f"{'|V|':>4} {'|E|':>5} | {'manual_vars':>11} {'cqm_vars':>8} | "
              f"{'manual_qterms':>13} {'cqm_qterms':>10} | "
              f"{'manual_build(s)':>15} {'cqm_build(s)':>12} {'ratio':>7}")
    print(header)

    rows = []
    for n in sizes:
        V, T, E = random_connected_graph(
            n, n_terminals=n_terminals, extra_edge_prob=extra_edge_prob, seed=seed)
        r = run_comparison(f"random n={n}", V, T, E, skip_solve=True, verbose=False)
        rows.append(r)
        print(f"{r['n_vertices']:>4} {r['n_edges']:>5} | "
              f"{r['manual_vars']:>11} {r['cqm_vars']:>8} | "
              f"{r['manual_qterms']:>13} {r['cqm_qterms']:>10} | "
              f"{r['t_build_manual']:>15.4f} {r['t_build_cqm']:>12.4f} "
              f"{r['build_time_ratio']:>6.1f}x")
    return rows


if __name__ == "__main__":
    run_sweep()

"""
TO RE-RUN WITH DIFFERENT SETTINGS:
    run_sweep(sizes=[...], n_terminals=3, extra_edge_prob=0.05, seed=42)
    - Build times are the median of 7 timed runs after a warm-up and still vary from machine to machine
"""
