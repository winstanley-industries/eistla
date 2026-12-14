---- MODULE F6_Iter17h_NestedOpChainShadowBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1, m2
VARIABLES x, f
Sym == Permutations(S)
Inner(k, v) == LET a == IF k = 1 THEN v ELSE m2
                   k1 == k + 0
               IN IF k1 = 1 THEN a ELSE m1
Mid(k, v) == LET x1 == Inner(k, v)
                 x2 == Inner(2, m1)
             IN IF k = 1 THEN x1 ELSE x2
Outer(k, v) == LET a == Mid(k, v)
                   v2 == [j \in {1, 2} |-> IF j = 1 THEN a ELSE m1]
               IN v2[1]
Init == x \in S /\ f = [k \in 1..5000000 |-> Outer(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Outer(k, x')])
====
