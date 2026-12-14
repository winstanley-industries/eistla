---- MODULE F6_Iter17i_RecHorizHoPrimeBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
RECURSIVE R(_, _, _)
R(Op(_), k, v) == IF k <= 1 THEN Op(v) ELSE R(Op, 1, v)
Init == x \in S /\ f = [k \in 1..5000000 |-> R(LAMBDA z : z, k, x)]
Next == \E nx \in S : x' = nx /\ (f' = [k \in 1..5000000 |-> R(LAMBDA z : z, k, x')] \/ f' = ([k \in 1..5000000 |-> R(LAMBDA z : z, k, x)])')
====
