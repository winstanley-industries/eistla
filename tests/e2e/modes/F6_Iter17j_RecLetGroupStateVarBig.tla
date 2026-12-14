---- MODULE F6_Iter17j_RecLetGroupStateVarBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Init == x \in S /\ f = [k \in 1..5000000 |-> x]
Next == \E nx \in S : x' = nx /\
  LET RECURSIVE A(_), B(_)
      A(n) == IF n <= 0 THEN x ELSE B(n - 1)
      B(n) == IF n <= 0 THEN x ELSE A(n - 1)
  IN (f' = [k \in 1..5000000 |-> IF k = 1 THEN (A(1))' ELSE A(1)]
      \/ f' = [k \in 1..5000000 |-> IF k = 1 THEN x' ELSE x])
====
