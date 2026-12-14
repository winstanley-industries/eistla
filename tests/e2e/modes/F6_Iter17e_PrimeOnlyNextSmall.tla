---- MODULE F6_Iter17e_PrimeOnlyNextSmall ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES x, y, f

Init == x \in S /\ y \in S /\ f = [p \in (1..3) \X S |-> IF p[1] = 1 THEN x ELSE p[2]]
Next == \E nx \in S, ny \in S : x' = nx /\ y' = ny /\ f' = [p \in (1..3) \X S |-> IF p[1] = 1 THEN x' ELSE p[2]]
====
