---- MODULE F6_Iter17k_AtomEqBadSmall ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, A
Sym == Permutations(S)
Init == x \in S /\ A = {k \in 1..5 : (k = 1) \/ (k = m1)}
Next == x' = x /\ (IF 2 \in A THEN A' = A ELSE A' = A)
====
