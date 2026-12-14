---- MODULE M41RandomSubsetSymParity ----
EXTENDS Naturals, Sequences, Randomization, TLCExt
CONSTANT Nodes
VARIABLE v1, v2, v3
Perms == Permutations(Nodes)
Init == v1 \in Nodes /\ v2 = {} /\ v3 = 0
Next == v1' \in Nodes /\ v2' = RandomSubset(2, Nodes) /\ v3' = Len(Trace)
Inv == v3 <= 3 /\ v2 \subseteq Nodes
====
