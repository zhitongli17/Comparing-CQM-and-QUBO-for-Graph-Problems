"""
Example Graphs for the QUBO vs. CQM Comparison Scripts
========================================================
  - multiway_cut_qubo_vs_cqm.py and vertex_cover_qubo_vs_cqm.py both
    run experiments from graphs here.
  - A future reader can try a different graph by editing this file.

Multi-way cut's two graphs are the originals (from Heidari, Dinneen &
Delmas 2023); vertex cover's two graphs (Example 1' and Example 2', per
Section 5.2) are the SAME two graphs with terminal labels and edge weights
dropped, since vertex cover is unweighted and has no notion of terminals.

Each multi-way cut example is a dict with keys:
    V : list of ALL vertices, including terminals
    T : list of terminal vertices (subset of V)
    E : dict {(u, v): weight} of undirected edges, each listed once

Each vertex cover example is a plain (V, E) pair, with E a list of
undirected edges.
"""

# ================================================================
# EXAMPLE 1 -- 2 terminals 
# ================================================================
EXAMPLE_1 = {
    'V': ['a', 'b', 'c', 'd', 1, 2],
    'T': [1, 2],
    'E': {
        ('a', 'b'): 1, ('b', 'd'): 2, ('d', 'c'): 2, ('a', 'c'): 2,
        ('a', 1): 5, ('c', 2): 4,
    },
}

# ================================================================
# EXAMPLE 2 -- 3 terminals
# ================================================================
EXAMPLE_2 = {
    'V': ['a', 'b', 'c', 'd', 'e', 1, 2, 3],
    'T': [1, 2, 3],
    'E': {
        ('a', 'b'): 2, ('a', 1): 1, ('a', 2): 5, ('b', 'd'): 2,
        ('b', 'c'): 1, ('c', 3): 1, ('d', 1): 2, ('e', 1): 1,
        (1, 2): 1, (2, 3): 2,
    },
}


def strip_for_vertex_cover(example):
    """Turn a multi-way cut example (V, T, E with weights) into the
    vertex cover version used in Section 5.2.

    Returns (V, E) where E is a plain list of (u, v) edges.
    """
    V = list(example['V'])
    E = list(example['E'].keys())
    return V, E

VC_EXAMPLE_1 = strip_for_vertex_cover(EXAMPLE_1)
VC_EXAMPLE_2 = strip_for_vertex_cover(EXAMPLE_2)


# =====================================================================
# ADD YOUR OWN GRAPH HERE. Copy one of the patterns above:
#
# Multi-way cut:
#   MY_EXAMPLE = {
#       'V': [...],                   # ALL vertices, including terminals
#       'T': [...],                   # the terminal vertices (subset of V)
#       'E': {(u, v): weight, ...},   # undirected edges, each listed once
#   }
#   Then in multiway_cut_qubo_vs_cqm.py:
#       from example_graphs import MY_EXAMPLE
#       run_comparison("MY GRAPH", MY_EXAMPLE['V'], MY_EXAMPLE['T'], MY_EXAMPLE['E'])
#
# Vertex cover (any graph, not necessarily derived from a multi-way cut
# instance):
#   MY_VC_EXAMPLE = (
#       [...],                        # V: list of vertices
#       [(u, v), ...],                # E: undirected edges, each listed once
#   )
#   Then in vertex_cover_qubo_vs_cqm.py:
#       from example_graphs import MY_VC_EXAMPLE
#       V, E = MY_VC_EXAMPLE
#       run_comparison("MY GRAPH", V, E)
#
# Or derive a vertex cover instance from any multi-way cut instance the
# same way Example 1'/2' are derived here:
#       from example_graphs import MY_EXAMPLE, strip_for_vertex_cover
#       V, E = strip_for_vertex_cover(MY_EXAMPLE)
# =====================================================================
