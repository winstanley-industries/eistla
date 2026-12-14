---- MODULE F6_Iter17i_FuncAppExceptSymBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1, m2
VARIABLES x, f
Sym == Permutations(S)
Outer(k, v) == LET a == IF k = 1 THEN v ELSE m2  v2 == [j \in {1, 2} |-> IF j = 1 THEN a ELSE m1]  v3 == [v2 EXCEPT ![2] = m2] IN v3[1]
Init == x \in S /\ f = [k \in 1..5000000 |-> Outer(k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Outer(k, x')])
====
