---- MODULE F6_Iter17e_PrimeOnlyNextBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES x, y, f

Init == x \in S /\ y \in S /\ f = [p \in (1..5000000) \X S |-> IF p[1] = 1 THEN x ELSE p[2]]
Next == \E nx \in S, ny \in S : x' = nx /\ y' = ny /\ f' = [p \in (1..5000000) \X S |-> IF p[1] = 1 THEN x' ELSE p[2]]
====
