---- MODULE ConsensusTypes ----
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT Nodes, MaxTerm, Values

Terms == 1..MaxTerm

IsQuorum(S) == 2 * Cardinality(S) > Cardinality(Nodes)

RECURSIVE MaxSeq(_)
MaxSeq(seq) ==
    IF Len(seq) = 0 THEN 0
    ELSE LET rest == MaxSeq(Tail(seq))
         IN IF Head(seq) > rest THEN Head(seq) ELSE rest

====
