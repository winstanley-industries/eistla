---- MODULE F6_Iter17i_LetPrimeWrapperBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
RECURSIVE R(_, _)
R(k, v) == IF k <= 1 THEN v ELSE R(1, v)
Init == x \in S /\ f = [k \in 1..5000000 |-> LET a == R(k, x) IN a]
Next == \E nx \in S : x' = nx /\ (f' = [k \in 1..5000000 |-> LET a == R(k, x') IN a] \/ f' = ([k \in 1..5000000 |-> LET a == R(k, x) IN a])')
====
