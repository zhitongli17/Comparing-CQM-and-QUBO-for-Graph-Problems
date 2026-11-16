"""
Full QUBO matrix dump -- multi-way cut, Example 1 and Example 2.

Prints every linear coefficient, every quadratic coefficient, and the
offset for both the manual QUBO and the CQM-derived QUBO, as a Markdown table.

Graphs come from example_graphs.py.
"""
import dimod
from example_graphs import EXAMPLE_1, EXAMPLE_2
from multiway_cut_qubo_vs_cqm import build_manual_qubo, build_cqm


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
                val = ""  # lower triangle blank
            row.append(f"{val:g}" if val != "" and val != 0 else ("" if val == "" else "0"))
        lines.append("|" + "|".join(row) + "|")
    lines.append(f"\noffset = {bqm.offset:g}\n")
    return "\n".join(lines)


# --- Example 1 ---
V1, T1, E1 = EXAMPLE_1['V'], EXAMPLE_1['T'], EXAMPLE_1['E']
alpha1 = 25
bqm_m1 = build_manual_qubo(V1, T1, E1, alpha1)
cqm1 = build_cqm(V1, T1, E1)
bqm_c1, invert1 = dimod.cqm_to_bqm(cqm1)
order1 = sorted(bqm_m1.variables, key=str)
print(full_matrix_md(bqm_m1, order1, "Example 1 - Manual QUBO"))
print(full_matrix_md(bqm_c1, order1, "Example 1 - CQM-derived QUBO"))

# --- Example 2 ---
V2, T2, E2 = EXAMPLE_2['V'], EXAMPLE_2['T'], EXAMPLE_2['E']
alpha2 = 20
bqm_m2 = build_manual_qubo(V2, T2, E2, alpha2)
cqm2 = build_cqm(V2, T2, E2)
bqm_c2, invert2 = dimod.cqm_to_bqm(cqm2)
order2 = sorted(bqm_m2.variables, key=str)
print(full_matrix_md(bqm_m2, order2, "Example 2 - Manual QUBO"))
print(full_matrix_md(bqm_c2, order2, "Example 2 - CQM-derived QUBO"))
