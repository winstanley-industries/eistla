---- MODULE F6_Iter17i_MultiHopLambdaExceptBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1, m2
VARIABLES x, f
Sym == Permutations(S)
BaseOp(u, v) == IF u = 1 THEN v ELSE m2
Hop1(Op(_, _), a, b) == Op(a, b)
Hop2(Op(_, _), a, b) == LET L(u, w) == Hop1(Op, u, w) IN L(a, b)
Init == x \in S /\ f = [k \in 1..5000000 |-> Hop2(BaseOp, k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [f EXCEPT ![1] = x'] \/ f' = [k \in 1..5000000 |-> Hop2(LAMBDA u, v : LET w == u + 0 IN BaseOp(w, v), k, x')])
====
