---- MODULE F6_Iter18_FoldCmpNonBoundFlippedSmall ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5 : (3 = k /\ x = m1) \/ (3 < k /\ 4 <= k) \/ (3 > k /\ 2 >= k /\ 2 /= k)}
Next ==
    \E nx \in S :
        /\ x' = nx
        /\ A' = {k \in 1..5 : (k = 3 /\ x' = m1) \/ (k > 3 /\ k >= 4) \/ (k < 3 /\ k <= 2 /\ k /= 2)}
====
