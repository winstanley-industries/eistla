---- MODULE F6_Iter17h_SymUnfoldedLetOpBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
Init == x \in S /\ f = [k \in 1..5000000 |-> IF k = 1 THEN x ELSE m1]
Next == \E nx \in S : x' = nx /\ f' = [k \in 1..5000000 |-> LET G(u) == IF u = 1 THEN x' ELSE m1 IN G(k)]
====
