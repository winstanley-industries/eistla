---- MODULE F6_Iter18_FoldCmpFlippedRhsBoundsSmall ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5 : (1 = k /\ x = m1) \/ 1 < k}
Next ==
    \E nx \in S :
        /\ x' = nx
        /\ A' = {k \in 1..5 : IF 2 <= k /\ 5 >= k THEN TRUE ELSE (x' = m1)}
====
