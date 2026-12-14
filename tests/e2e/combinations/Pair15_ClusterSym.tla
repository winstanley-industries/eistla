---- MODULE Pair15_ClusterSym ----
EXTENDS Naturals, TLC, FiniteSets

CONSTANT Nodes
VARIABLE active

Sym == Permutations(Nodes)

NodeCount == TLCEval(Cardinality(Nodes))

Init == active = {}

Next ==
    \/ (\E n \in Nodes : n \notin active /\ active' = active \cup {n})
    \/ (\E n \in active : active' = active \ {n})

Inv ==
    /\ active \subseteq Nodes
    /\ Cardinality(active) <= NodeCount
    /\ [n \in Nodes |-> n \in active] \in [Nodes -> Any]

====
