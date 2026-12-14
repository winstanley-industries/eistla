---- MODULE F6_Iter17i_RecLetPrimeBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Init == x \in S /\ f = [k \in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [k \in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x')] \/ f' = ([k \in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)])')
====
