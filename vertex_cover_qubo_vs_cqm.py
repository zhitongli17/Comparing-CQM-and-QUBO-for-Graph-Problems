"""
QUBO vs. CQM for Minimum Vertex Cover
======================================
Companion to multiway_cut_qubo_vs_cqm.py, using a problem with
INEQUALITY constraints instead of equality ones

Requirements
------------
    pip install dimod

Graphs
------
In example_graphs.py.
"""
import itertools
import statistics
import time
import dimod
from dimod import SimulatedAnnealingSampler, ExactSolver

EXACT_VAR_LIMIT = 20          # ExactSolver brute-forces 2^n_vars states
BRUTEFORCE_SUBSET_LIMIT = 22  # ground-truth brute force is 2^|V| subsets

# Simulated-annealing budget for instances above EXACT_VAR_LIMIT
# and number of timed build repetitions.
NUM_READS = 200
NUM_SWEEPS = 1000
TIMING_REPEATS = 7


def timed_median(fn, repeats=TIMING_REPEATS):
    """Call fn() once untimed (warm-up), then 'repeats' times timed with
    time.perf_counter(). Returns (median_seconds, result_of_last_call)."""
    fn()
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def var_name(u):
    return f'x_{u}'


def suggest_penalty(E):
    """Any alpha > 1 works: removing one vertex from the cover only ever saves 1 in the objective, so the penalty for leaving an edge uncovered must exceed that. alpha=2 is the standard textbook choice."""
    return 2


def build_manual_qubo(V, E, alpha=None):
    """Hand-built QUBO: one variable per vertex, penalty (1-x_u)(1-x_v) per edge."""
    if alpha is None:
        alpha = suggest_penalty(E)
    bqm = dimod.BinaryQuadraticModel(vartype=dimod.BINARY)

    for u in V:
        bqm.add_linear(var_name(u), 1)  # minimize cover size

    for (u, v) in E:
        # alpha * (1 - x_u)(1 - x_v) = alpha - alpha*x_u - alpha*x_v + alpha*x_u*x_v
        bqm.add_linear(var_name(u), -alpha)
        bqm.add_linear(var_name(v), -alpha)
        bqm.add_quadratic(var_name(u), var_name(v), alpha)
        bqm.offset += alpha

    return bqm


def build_cqm(V, E):
    """CQM with the covering rule kept literal: x_u + x_v >= 1 per edge."""
    cqm = dimod.ConstrainedQuadraticModel()
    x = {u: dimod.Binary(var_name(u)) for u in V}

    cqm.set_objective(dimod.quicksum(x[u] for u in V))

    for (u, v) in E:
        cqm.add_constraint(x[u] + x[v] >= 1, label=f'cover_{u}_{v}')

    return cqm


def is_vertex_cover(subset, E):
    return all(u in subset or v in subset for (u, v) in E)


def brute_force_ground_truth(V, E):
    """Exhaustively check every subset of V. Returns (None, None) if too
    large (2^|V| grows fast)."""
    if len(V) > BRUTEFORCE_SUBSET_LIMIT:
        return None, None
    best_size, optimal_covers = None, []
    for r in range(len(V) + 1):
        for combo in itertools.combinations(V, r):
            subset = set(combo)
            if is_vertex_cover(subset, E):
                if best_size is None or r < best_size:
                    best_size, optimal_covers = r, [subset]
                elif r == best_size:
                    optimal_covers.append(subset)
        if best_size is not None:
            break  # found the minimum size; no need to check larger r
    return best_size, optimal_covers


def decode_sample(sample, V):
    return {u for u in V if sample[var_name(u)] == 1}


def choose_method(*bqms):
    """One solving method for the whole instance: exact if the LARGER of the
    models fits within EXACT_VAR_LIMIT, otherwise simulated annealing."""
    larger_n = max(len(b.variables) for b in bqms)
    return 'exact' if larger_n <= EXACT_VAR_LIMIT else 'heuristic'


def solve_bqm(bqm, label, method, num_reads, num_sweeps):
    """Solve with the given method ('exact' or 'heuristic')."""
    n_vars = len(bqm.variables)
    if method == 'exact':
        t0 = time.perf_counter()
        result = ExactSolver().sample(bqm).first
        elapsed = time.perf_counter() - t0
        print(f"  [{label}] ExactSolver over {2**n_vars:,} states "
              f"-> energy {result.energy}  ({elapsed:.2f}s)")
        return result.sample, result.energy, 'exact'
    else:
        t0 = time.perf_counter()
        result = SimulatedAnnealingSampler().sample(
            bqm, num_reads=num_reads, num_sweeps=num_sweeps).first
        elapsed = time.perf_counter() - t0
        print(f"  [{label}] SimulatedAnnealing ({num_reads} reads x {num_sweeps} sweeps) "
              f"-> best energy {result.energy}  ({elapsed:.2f}s)  [heuristic]")
        return result.sample, result.energy, 'heuristic'


def run_comparison(name, V, E, alpha=None, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS,
                    skip_solve=False, verbose=True):
    def log(*a):
        if verbose:
            print(*a)

    log("=" * 70)
    log(name)
    log("=" * 70)

    if alpha is None:
        alpha = suggest_penalty(E)
        log(f"(no penalty given -- using default alpha = {alpha})")

    best_size, optimal_covers = (None, None)
    if not skip_solve:
        best_size, optimal_covers = brute_force_ground_truth(V, E)
        if best_size is not None:
            log(f"\nGround truth (brute force over all subsets): "
                f"min cover size = {best_size}, {len(optimal_covers)} optimal cover(s)")
        else:
            log("\nGround truth: skipped (|V| too large to brute force)")

    # Median of TIMING_REPEATS runs after one untimed warm-up. The CQM time
    # covers BOTH building the CQM and converting it with cqm_to_bqm.
    t_build_manual, bqm_manual = timed_median(lambda: build_manual_qubo(V, E, alpha))
    t_build_cqm, (bqm_from_cqm, invert) = timed_median(
        lambda: dimod.cqm_to_bqm(build_cqm(V, E)))

    log(f"\nModel size comparison ({len(V)} real decision variables x_u):")
    log(f"  Manual QUBO (Lucas 2014 / Section 5.1 style): "
        f"{len(bqm_manual.variables)} vars, {len(bqm_manual.quadratic)} quadratic terms, "
        f"built in {t_build_manual:.6f}s")
    log(f"  CQM-derived QUBO (dimod.cqm_to_bqm, automatic): "
        f"{len(bqm_from_cqm.variables)} vars, {len(bqm_from_cqm.quadratic)} quadratic terms, "
        f"built in {t_build_cqm:.6f}s")
    extra_vars = len(bqm_from_cqm.variables) - len(bqm_manual.variables)
    extra_terms = len(bqm_from_cqm.quadratic) - len(bqm_manual.quadratic)
    log(f"  -> CQM-derived QUBO has {extra_vars:+d} extra variables "
        f"(expect +1 per edge -- {len(E)} edges here) and {extra_terms:+d} extra quadratic terms")
    if t_build_manual > 0:
        log(f"  -> build/conversion time ratio (CQM / manual): {t_build_cqm / t_build_manual:.1f}x")

    result = {
        'name': name, 'n_vertices': len(V), 'n_edges': len(E), 'penalty_alpha': alpha,
        'manual_vars': len(bqm_manual.variables), 'manual_qterms': len(bqm_manual.quadratic),
        'cqm_vars': len(bqm_from_cqm.variables), 'cqm_qterms': len(bqm_from_cqm.quadratic),
        'extra_vars': extra_vars, 'extra_qterms': extra_terms,
        't_build_manual': t_build_manual, 't_build_cqm': t_build_cqm,
        'bqm_manual': bqm_manual, 'bqm_cqm': bqm_from_cqm,
    }

    if skip_solve:
        log()
        return result

    method = choose_method(bqm_manual, bqm_from_cqm)
    method_desc = 'ExactSolver (both models)' if method == 'exact' else \
             f'SimulatedAnnealing, {num_reads}x{num_sweeps} (both models)'
    log(f"\nSolving both with the same method: {method_desc}")

    sample_manual, energy_manual, _ = solve_bqm(bqm_manual, "Manual QUBO", method, num_reads, num_sweeps)
    sample_cqm, energy_cqm, _ = solve_bqm(bqm_from_cqm, "CQM-derived QUBO", method, num_reads, num_sweeps)

    cover_manual = decode_sample(sample_manual, V)
    cover_cqm = decode_sample(invert(sample_cqm), V)

    valid_manual = is_vertex_cover(cover_manual, E)
    valid_cqm = is_vertex_cover(cover_cqm, E)

    log(f"\nDecoded covers:")
    log(f"  Manual QUBO -> {cover_manual}  size={len(cover_manual)}  valid_cover={valid_manual}")
    log(f"  CQM-derived -> {cover_cqm}  size={len(cover_cqm)}  valid_cover={valid_cqm}")
    if best_size is not None:
        log(f"\n  Manual QUBO reached the true optimum:      "
            f"{valid_manual and len(cover_manual) == best_size}")
        log(f"  CQM-derived QUBO reached the true optimum: "
            f"{valid_cqm and len(cover_cqm) == best_size}")
    log()

    result.update({
        'manual_cover_size': len(cover_manual), 'cqm_cover_size': len(cover_cqm),
        'manual_valid': valid_manual, 'cqm_valid': valid_cqm, 'ground_truth': best_size,
    })
    return result


if __name__ == "__main__":
    from example_graphs import VC_EXAMPLE_1, VC_EXAMPLE_2

    # EXAMPLE 1'
    V1, E1 = VC_EXAMPLE_1
    run_comparison("EXAMPLE 1' (6 vertices, 6 edges)", V1, E1)

    # EXAMPLE 2' 
    V2, E2 = VC_EXAMPLE_2
    run_comparison("EXAMPLE 2' (8 vertices, 10 edges)", V2, E2)

    # Scaling sweep
    import random

    def random_graph(n, edge_prob, seed):
        rnd = random.Random(seed)
        V = list(range(n))
        E = [(i, j) for i in V for j in V if i < j and rnd.random() < edge_prob]
        return V, E

    print("=" * 70)
    print("SCALING SWEEP -- does CQM overhead grow with edge count?")
    print("=" * 70)
    print(f"{'|V|':>4} {'|E|':>5} | {'manual_vars':>11} {'cqm_vars':>8} {'extra_vars':>10} | "
          f"{'manual_qterms':>13} {'cqm_qterms':>10} {'extra_qterms':>12}")
    for n in [10, 20, 30, 50]:
        V, E = random_graph(n, edge_prob=0.2, seed=1)
        r = run_comparison(f"random n={n}", V, E, skip_solve=True, verbose=False)
        print(f"{r['n_vertices']:>4} {r['n_edges']:>5} | "
              f"{r['manual_vars']:>11} {r['cqm_vars']:>8} {r['extra_vars']:>+10} | "
              f"{r['manual_qterms']:>13} {r['cqm_qterms']:>10} {r['extra_qterms']:>+12}")
