---- MODULE F6_Iter17j_LetOutsideUsedBothPrimeBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Init == x \in S /\ f = [k \in 1..5000000 |-> x]
Next == \E nx \in S : x' = nx /\
  LET cur == x IN
  (f' = [k \in 1..5000000 |-> IF k = 1 THEN (cur)' ELSE cur]
   \/ f' = [k \in 1..5000000 |-> IF k = 1 THEN x' ELSE x])
====
