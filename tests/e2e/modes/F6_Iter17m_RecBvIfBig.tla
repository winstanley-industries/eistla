---- MODULE F6_Iter17m_RecBvIfBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init ==
    /\ x \in S
    /\ A = {k \in 1..5000000 : (k = 1 /\ x = m1) \/ k > 1}
Next ==
    \E nx \in S :
        /\ x' = nx
        /\ LET x_alias == x
               RECURSIVE P(_), Q(_), R(_), T(_)
               P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)
               Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)
               R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)
               T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1)
           IN A' = {k \in 1..5000000 : IF k = 2 THEN (P(k + 29) = 30 /\ (R(k + 19))' = m1) ELSE TRUE}
====
