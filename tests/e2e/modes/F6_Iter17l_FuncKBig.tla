---- MODULE F6_Iter17l_FuncKBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5000000 : (k = 1) \/ (m1 = [j \in {1, 2} |-> k + j])}
Next ==
    /\ x' = x
    /\ IF 2 \in A THEN A' = A ELSE A' = A
====
