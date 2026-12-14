---- MODULE F6_Iter17h_LambdaLetSymLazyBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1, m2
VARIABLES x, f
Sym == Permutations(S)
Apply2(Op(_, _), a, b) == Op(a, b)
Init == x \in S /\ f = [k \in 1..5000000 |-> LET L(u, v) == IF u = 1 THEN v ELSE m2 IN Apply2(L, k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Apply2(LAMBDA u, v : IF u = 1 THEN v ELSE m2, k, x')])
====
