"""
Repeated simulated-annealing runs on multi-way cut Example 2.

For each model (hand-built QUBO and CQM-derived BQM) this runs the same
annealing budget N times and reports:
  - run-level success: how many runs had their BEST read decode to a
    feasible labeling of the optimal cost (with a 95% Wilson interval);
  - read-level success: the fraction of ALL reads (N x NUM_READS) that decode
    to a feasible labeling of the optimal cost.

Usage:  python repeat_runs_2.py [N_RUNS]      (default 2)

The budget (NUM_READS, NUM_SWEEPS) is the one defined in
multiway_cut_qubo_vs_cqm.py; the optimum is computed by exhaustive search.
Runs are not seeded, so results vary from run to run.
"""
import sys, time, math
import dimod
from dimod import SimulatedAnnealingSampler
import multiway_cut_qubo_vs_cqm as M      # must sit in the same folder as your scripts
from example_graphs import EXAMPLE_2

N_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
NUM_READS, NUM_SWEEPS = M.NUM_READS, M.NUM_SWEEPS

V, T, E = EXAMPLE_2['V'], EXAMPLE_2['T'], EXAMPLE_2['E']
OPTIMUM = M.brute_force_ground_truth(V, T, E)[0]     # exhaustive search
manual = M.build_manual_qubo(V, T, E, 20)
cqm_bqm, _ = dimod.cqm_to_bqm(M.build_cqm(V, T, E))


def classify(sample):
    """Return ('feasible', cost) or ('infeasible', None). Checks the constraints explicitly."""
    if not M.is_feasible(sample, V, T):
        return 'infeasible', None
    return 'feasible', M.cut_cost(M.decode_sample(sample, V, T), E)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


print(f"Example 2, optimum cost {OPTIMUM}; {N_RUNS} runs x {NUM_READS} reads x {NUM_SWEEPS} sweeps")
for name, bqm in (("hand-built", manual), ("CQM-derived", cqm_bqm)):
    hits, ok_reads, misses, times = 0, 0, [], []
    for r in range(N_RUNS):
        t0 = time.perf_counter()
        ss = SimulatedAnnealingSampler().sample(bqm, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS)
        times.append(time.perf_counter() - t0)
        status, cost = classify(ss.first.sample)
        if status == 'feasible' and cost == OPTIMUM:
            hits += 1
        else:
            misses.append((status, cost))
        ok_reads += sum(d.num_occurrences for d in ss.data()
                        if classify(d.sample) == ('feasible', OPTIMUM))
    lo, hi = wilson(hits, N_RUNS)
    total_reads = N_RUNS * NUM_READS
    print(f"{name}: {hits}/{N_RUNS} runs reached cost {OPTIMUM} "
          f"(95% CI {lo:.2f}-{hi:.2f}); misses: {misses}; "
          f"reads reaching it: {ok_reads}/{total_reads} ({ok_reads/total_reads:.1%}); "
          f"mean time per run {sum(times)/len(times):.1f}s")
