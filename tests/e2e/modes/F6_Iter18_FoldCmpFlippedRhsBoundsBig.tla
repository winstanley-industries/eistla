---- MODULE F6_Iter18_FoldCmpFlippedRhsBoundsBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5000000 : (1 = k /\ x = m1) \/ 1 < k}
Next ==
    \E nx \in S :
        /\ x' = nx
        /\ A' = {k \in 1..5000000 : IF 2 <= k /\ 5000000 >= k THEN TRUE ELSE (x' = m1)}
====
