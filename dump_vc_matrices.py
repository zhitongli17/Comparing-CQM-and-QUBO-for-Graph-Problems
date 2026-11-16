"""
Full QUBO matrix dump -- vertex cover, Example 1' and Example 2'.

Prints every linear coefficient, every quadratic coefficient, and the
offset for both the manual QUBO and the CQM-derived QUBO, as a Markdown table.

Graphs come from example_graphs.py.

Slack variables: cqm_to_bqm() gives each slack variable a random name that
changes on every run. To make the output reproducible, they are renamed
s1, s2, ... in the order of the edges they belong to (the order of E). Each
slack couples only to the two endpoint variables of its own edge, which is
how the edge is identified.
"""
import dimod
from example_graphs import VC_EXAMPLE_1, VC_EXAMPLE_2
from vertex_cover_qubo_vs_cqm import build_manual_qubo, build_cqm, var_name


def relabel_slacks(bqm, E):
    """Return a copy of bqm with the library's random slack names replaced by
    s1, s2, ... following the order of the edges in E."""
    edge_index = {frozenset((var_name(u), var_name(v))): i
                  for i, (u, v) in enumerate(E, 1)}
    mapping = {}
    for s in bqm.variables:
        if str(s).startswith('slack'):
            ends = frozenset(bqm.adj[s])      # the slack's only neighbours
            mapping[s] = f"s{edge_index[ends]}"
    return bqm.relabel_variables(mapping, inplace=False)


def matrix_order(bqm):
    """Slack variables first (numerically s1, s2, ..., s10), then the real
    decision variables sorted by name."""
    slacks = sorted((v for v in bqm.variables if str(v).startswith('s')),
                    key=lambda v: int(str(v)[1:]))
    others = sorted((v for v in bqm.variables if not str(v).startswith('s')), key=str)
    return slacks + others


def full_matrix_md(bqm, order, title):
    n = len(order)
    lines = [f"**{title}** ({n}x{n})", "",
             "| |" + "|".join(str(v) for v in order) + "|",
             "|---" + "|---" * n + "|"]
    for i, vi in enumerate(order):
        row = [str(vi)]
        for j, vj in enumerate(order):
            if i == j:
                val = bqm.linear.get(vi, 0)
            elif i < j:
                val = bqm.quadratic.get((vi, vj), bqm.quadratic.get((vj, vi), 0))
            else:
                val = ""
            row.append(f"{val:g}" if val != "" and val != 0 else ("" if val == "" else "0"))
        lines.append("|" + "|".join(row) + "|")
    lines.append(f"\noffset = {bqm.offset:g}\n")
    return "\n".join(lines)


# --- Example 1' ---
V1, E1 = VC_EXAMPLE_1
bqm_m1 = build_manual_qubo(V1, E1)
cqm1 = build_cqm(V1, E1)
bqm_c1, invert1 = dimod.cqm_to_bqm(cqm1)
bqm_c1 = relabel_slacks(bqm_c1, E1)
order1_m = [var_name(u) for u in V1]
order1_c = matrix_order(bqm_c1)
print(full_matrix_md(bqm_m1, order1_m, "VC Example 1' - Manual QUBO"))
print(full_matrix_md(bqm_c1, order1_c, "VC Example 1' - CQM-derived QUBO"))

# --- Example 2' ---
V2, E2 = VC_EXAMPLE_2
bqm_m2 = build_manual_qubo(V2, E2)
cqm2 = build_cqm(V2, E2)
bqm_c2, invert2 = dimod.cqm_to_bqm(cqm2)
bqm_c2 = relabel_slacks(bqm_c2, E2)
order2_m = [var_name(u) for u in V2]
order2_c = matrix_order(bqm_c2)
print(full_matrix_md(bqm_m2, order2_m, "VC Example 2' - Manual QUBO"))
print(full_matrix_md(bqm_c2, order2_c, "VC Example 2' - CQM-derived QUBO"))
