---- MODULE f08_t1_cfg_view_symmetry ----
EXTENDS Naturals, TLC

CONSTANT Nodes

VARIABLES cur, step

Init == cur \in Nodes /\ step = 0

Next == cur' = cur /\ step' = (step + 1) % 2

Sym == Permutations(Nodes)

View == cur

Inv == cur \in Nodes /\ step \in 0..1
====
