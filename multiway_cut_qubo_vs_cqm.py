"""
QUBO vs. CQM for the Minimum Multi-Way Cut Problem
====================================================
For each graph, this script:
  1. Builds the paper-style hand-derived QUBO directly from formula (2).
  2. Builds an equivalent Constrained Quadratic Model (CQM), where the
     labeling constraints are kept literal instead of folded into penalty
     terms by hand.
  3. Converts the CQM to a BQM automatically via dimod.cqm_to_bqm(), which
     picks its own penalty/Lagrange weighting.
  4. Solves BOTH with the SAME method and the SAME budget (apples-to-apples),
     and compares:
        - model size (variables, quadratic terms)
        - the actual multi-way cut cost of the decoded labeling
        - (when feasible) whether each one reached the true optimum

Requirements
------------
    pip install dimod

Everything runs fully offline (dimod's local ExactSolver and
SimulatedAnnealingSampler), no D-Wave account or QPU access needed.

Graphs
------
By default the two worked-example graphs in example_graphs.py are tested,
(other graphs can also be added to example_graphs.py for testing). 

The two worked examples & QUBO are reproduced from:
  Heidari, Dinneen & Delmas (2023), "An Equivalent QUBO Model to the
  Minimum Multi-Way Cut Problem".
"""

import itertools
import statistics
import time
import dimod
from dimod import SimulatedAnnealingSampler, ExactSolver

# Tunable limits
# ExactSolver is brute force over 2^n_vars states. 20 vars -> ~1e6 states, runs in a few seconds.
EXACT_VAR_LIMIT = 20

# Ground-truth brute force is over |T|^|free vertices| labelings 
# (not 2^n_vars, so it tolerates more vertices).
BRUTEFORCE_LABEL_LIMIT = 200_000

# Simulated-annealing budget used for every instance above EXACT_VAR_LIMIT.
NUM_READS = 200
NUM_SWEEPS = 1000

# Build times are the median of this many timed runs.
TIMING_REPEATS = 7


#================================================================
# Model builds
#================================================================
def var_name(u, t):
    return f'x_{u}_{t}'


def suggest_alpha(E):
    return sum(E.values()) + 1


def build_manual_qubo(V, T, E, alpha):
    """Hand-built QUBO following Heidari, Dinneen & Delmas (2023), formula (2).
    V: list of all vertices (including terminals)
    T: list of terminal vertices (subset of V)
    E: dict {(u, v): weight} of undirected edges, each listed once
    alpha: penalty weight (must dominate the objective)
    """
    bqm = dimod.BinaryQuadraticModel(vartype=dimod.BINARY)

    # "exactly one label" penalty for every vertex
    for u in V:
        for t in T:
            bqm.add_linear(var_name(u, t), -alpha)
        for i, t in enumerate(T):
            for tp in T[i + 1:]:
                bqm.add_quadratic(var_name(u, t), var_name(u, tp), 2 * alpha)
        bqm.offset += alpha

    # terminal exclusion: a terminal may not take another terminal's label
    # (together with the one-hot term, this forces x_{t,t} = 1)
    for t in T:
        for tp in T:
            if tp != t:
                bqm.add_linear(var_name(tp, t), alpha)

    # cut-cost objective
    for (u, v), C in E.items():
        for t in T:
            for tp in T:
                if t != tp:
                    bqm.add_quadratic(var_name(u, t), var_name(v, tp), C)

    return bqm


def build_cqm(V, T, E):
    #CQM with the labeling rules
    cqm = dimod.ConstrainedQuadraticModel()
    x = {(u, t): dimod.Binary(var_name(u, t)) for u in V for t in T}

    objective = dimod.quicksum(
        C * x[(u, t)] * x[(v, tp)]
        for (u, v), C in E.items()
        for t in T
        for tp in T
        if t != tp
    )
    cqm.set_objective(objective)

    for u in V:
        cqm.add_constraint(
            dimod.quicksum(x[(u, t)] for t in T) == 1,
            label=f'one_label_{u}'
        )
    for t in T:
        cqm.add_constraint(x[(t, t)] == 1, label=f'terminal_fix_{t}')

    return cqm


#================================================================
# Helpers: ground truth, decoding, solving
#================================================================
def cut_cost(labeling, E):
    return sum(w for (u, v), w in E.items() if labeling[u] != labeling[v])


def brute_force_ground_truth(V, T, E):
    """Exhaustively checks every valid labeling (terminals fixed to
    themselves). Returns (None, None) if the space is too large."""
    free_vertices = [u for u in V if u not in T]
    n_labelings = len(T) ** len(free_vertices)
    if n_labelings > BRUTEFORCE_LABEL_LIMIT:
        return None, None

    best_cost, optimal_labelings = None, []
    for combo in itertools.product(T, repeat=len(free_vertices)):
        labeling = dict(zip(free_vertices, combo))
        labeling.update({t: t for t in T})
        cost = cut_cost(labeling, E)
        if best_cost is None or cost < best_cost:
            best_cost, optimal_labelings = cost, [labeling]
        elif cost == best_cost:
            optimal_labelings.append(labeling)
    return best_cost, optimal_labelings


def decode_sample(sample, V, T):
    """Works for both the manual QUBO's sample and a CQM sample decoded
    back via invert() -- both use the same x_{u}_{t} variable names.

    Does NOT check feasibility: for a sample that violates a constraint the
    returned labeling may be partial or arbitrary. Call is_feasible() first."""
    labeling = {}
    for u in V:
        for t in T:
            if sample[var_name(u, t)] == 1:
                labeling[u] = t
                break
    return labeling


def is_feasible(sample, V, T):
    """True iff the sample satisfies (C1) one-hot labeling for every vertex
    and (C2) every terminal is labeled with itself."""
    return (all(sum(sample[var_name(u, t)] for t in T) == 1 for u in V)
            and all(sample[var_name(t, t)] == 1 for t in T))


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


def choose_method(*bqms):
    """One solving method for the whole instance: exact if the LARGER of the
    models fits within EXACT_VAR_LIMIT, otherwise simulated annealing. The
    same method is then applied to every model of that instance."""
    larger_n = max(len(b.variables) for b in bqms)
    return 'exact' if larger_n <= EXACT_VAR_LIMIT else 'heuristic'


def solve_bqm(bqm, label, method, num_reads, num_sweeps):
    """Solve with the given method ('exact' or 'heuristic').
    Returns (best_sample, best_energy, method_used)."""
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
            bqm, num_reads=num_reads, num_sweeps=num_sweeps
        ).first
        elapsed = time.perf_counter() - t0
        print(f"  [{label}] SimulatedAnnealing ({num_reads} reads x {num_sweeps} sweeps) "
              f"-> best energy {result.energy}  ({elapsed:.2f}s)  "
              f"[heuristic -- not guaranteed optimal]")
        return result.sample, result.energy, 'heuristic'


#================================================================
# The main comparison routine
#================================================================
def run_comparison(name, V, T, E, alpha=None, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS,
                    skip_solve=False, verbose=True):
    """
    skip_solve=True builds both models and reports size + build-time overhead
    only, without running any solver. Use this for scaling sweeps over many/
    large graphs, where you only care about how model size and construction
    cost grow.
    """
    def log(*a):
        if verbose:
            print(*a)

    log("=" * 70)
    log(name)
    log("=" * 70)

    if alpha is None:
        alpha = suggest_alpha(E)
        log(f"(no alpha given -- using default alpha = sum(edge weights) + 1 = {alpha})")

    n_vars_manual_form = len(V) * len(T)

    # Ground truth, if the labeling space is small enough
    best_cost, optimal_labelings = (None, None)
    if not skip_solve:
        best_cost, optimal_labelings = brute_force_ground_truth(V, T, E)
        if best_cost is not None:
            log(f"\nGround truth (brute force over valid labelings): "
                f"min cut cost = {best_cost}, {len(optimal_labelings)} optimal labeling(s)")
        else:
            log("\nGround truth: skipped (too many free vertices to brute force -- "
                f"raise BRUTEFORCE_LABEL_LIMIT if you want to try anyway)")

    """Build both formulations on the SAME graph, timing each build.
    Each time is the median of TIMING_REPEATS runs after one untimed warm-up.
    The CQM time covers BOTH building the CQM and converting it with cqm_to_bqm."""
    t_build_manual, bqm_manual = timed_median(
        lambda: build_manual_qubo(V, T, E, alpha))
    t_build_cqm, (bqm_from_cqm, invert) = timed_median(
        lambda: dimod.cqm_to_bqm(build_cqm(V, T, E)))

    log(f"\nModel size comparison (both start from the same "
        f"{n_vars_manual_form} decision variables x_u,t):")
    log(f"  Manual QUBO (hand-built, Heidari/Dinneen/Delmas style): "
        f"{len(bqm_manual.variables)} vars, {len(bqm_manual.quadratic)} quadratic terms, "
        f"built in {t_build_manual:.4f}s")
    log(f"  CQM-derived QUBO (dimod.cqm_to_bqm, automatic):         "
        f"{len(bqm_from_cqm.variables)} vars, {len(bqm_from_cqm.quadratic)} quadratic terms, "
        f"built in {t_build_cqm:.4f}s")
    extra_vars = len(bqm_from_cqm.variables) - len(bqm_manual.variables)
    extra_terms = len(bqm_from_cqm.quadratic) - len(bqm_manual.quadratic)
    build_ratio = t_build_cqm / t_build_manual if t_build_manual > 0 else float('inf')
    log(f"  -> CQM-derived QUBO is {extra_vars:+d} variables, {extra_terms:+d} quadratic "
        f"terms, and {build_ratio:.1f}x the build/conversion time of the hand-built one")

    result = {
        'name': name,
        'n_vertices': len(V), 'n_terminals': len(T), 'n_edges': len(E), 'alpha': alpha,
        'manual_vars': len(bqm_manual.variables), 'manual_qterms': len(bqm_manual.quadratic),
        'cqm_vars': len(bqm_from_cqm.variables), 'cqm_qterms': len(bqm_from_cqm.quadratic),
        'extra_vars': extra_vars, 'extra_qterms': extra_terms,
        't_build_manual': t_build_manual, 't_build_cqm': t_build_cqm,
        'build_time_ratio': build_ratio,
        'bqm_manual': bqm_manual, 'bqm_cqm': bqm_from_cqm,  # kept for matrix/heatmap tools
    }

    if skip_solve:
        log()
        return result

    # Solve BOTH with the identical method and budget
    method = choose_method(bqm_manual, bqm_from_cqm)
    method_desc = 'ExactSolver (both models)' if method == 'exact' else \
             f'SimulatedAnnealing, {num_reads} reads x {num_sweeps} sweeps (both models)'
    log(f"\nSolving both with the same method for a fair comparison: {method_desc}")

    sample_manual, energy_manual, method_manual = solve_bqm(
        bqm_manual, "Manual QUBO", method, num_reads, num_sweeps)
    sample_cqm_bqm, energy_cqm_bqm, method_cqm = solve_bqm(
        bqm_from_cqm, "CQM-derived QUBO", method, num_reads, num_sweeps)

    sample_cqm = invert(sample_cqm_bqm)
    feasible_manual = is_feasible(sample_manual, V, T)
    feasible_cqm = is_feasible(sample_cqm, V, T)
    labeling_manual = decode_sample(sample_manual, V, T)
    labeling_cqm = decode_sample(sample_cqm, V, T)

    # A cut cost is only meaningful for a feasible labeling.
    cost_manual = cut_cost(labeling_manual, E) if feasible_manual else None
    cost_cqm = cut_cost(labeling_cqm, E) if feasible_cqm else None

    log(f"\nDecoded labelings and actual multi-way cut cost "
        f"(raw BQM energies are NOT comparable across the two models -- "
        f"different offsets/penalty weights -- so compare the actual cut "
        f"cost of the decoded labeling instead):")
    log(f"  Manual QUBO   -> {labeling_manual}  -> feasible={feasible_manual}, cut cost {cost_manual}")
    log(f"  CQM-derived   -> {labeling_cqm}  -> feasible={feasible_cqm}, cut cost {cost_cqm}")

    if best_cost is not None:
        log(f"\n  Manual QUBO reached the true optimum:      {cost_manual == best_cost}")
        log(f"  CQM-derived QUBO reached the true optimum: {cost_cqm == best_cost}")
    log()

    result.update({
        'manual_cost': cost_manual, 'cqm_cost': cost_cqm, 'ground_truth': best_cost,
        'manual_feasible': feasible_manual, 'cqm_feasible': feasible_cqm,
        'manual_reached_optimum': (cost_manual == best_cost) if best_cost is not None else None,
        'cqm_reached_optimum': (cost_cqm == best_cost) if best_cost is not None else None,
        'solve_method': method_manual,
        'bqm_manual': bqm_manual, 'bqm_cqm': bqm_from_cqm,  # kept for matrix/heatmap tools
    })
    return result


if __name__ == "__main__":
    # Graphs are imported from example_graphs.py
    from example_graphs import EXAMPLE_1, EXAMPLE_2

    # EXAMPLE 1 -- 2 terminals
    run_comparison("EXAMPLE 1 -- 2 terminals",
                    EXAMPLE_1['V'], EXAMPLE_1['T'], EXAMPLE_1['E'], alpha=25)


    # EXAMPLE 2 -- 3 terminals
    run_comparison("EXAMPLE 2 -- 3 terminals",
                    EXAMPLE_2['V'], EXAMPLE_2['T'], EXAMPLE_2['E'], alpha=20)

    """
    TO RUN YOUR OWN GRAPH:
       1. Add it to example_graphs.py with ('V', 'T', 'E') dictionary structure.
       2. Import and call:
            run_comparison("MY GRAPH", MY_EXAMPLE['V'], MY_EXAMPLE['T'], MY_EXAMPLE['E'])
    
     Notes:
      - Terminal is automatically fixed to its own label.
      - If alpha=None, it defaults to sum(edge weights) + 1,
      - If EXACT_VAR_LIMIT is exceeded, both models switch to simulated annealing.
      - Ground-truth brute force runs only when the number of possible labelings does not exceed BRUTEFORCE_LABEL_LIMIT.
    """
