---- MODULE F6_Iter7_FindingsPass ----
EXTENDS Integers, Sequences, FiniteSets

S == {"ab"}
T == {{"ab"}}
r == [s |-> {"ab"}]
f == [i \in {1} |-> {"ab"}]
q == <<{"ab"}>>
het == {"a", 1}

ASSUME \E s \in T : <<"a", "b">> \in s
ASSUME <<"a", "b">> \in r.s
ASSUME <<"a", "b">> \in f[1]
ASSUME <<"a", "b">> \in q[1]
ASSUME "a" \in het
ASSUME ({y \in SUBSET (1..26) : FALSE}) \subseteq {1}

VARIABLE x
Init == x = 1
Next == x = 1 /\ x' = 2
Inv == IF x = 1 THEN (Cardinality(S) = 1) ELSE ((<<"a", "b">> \in S) /\ (<<"a", "b">> \in r.s))
====
