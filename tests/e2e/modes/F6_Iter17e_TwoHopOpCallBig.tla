---- MODULE F6_Iter17e_TwoHopOpCallBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
VARIABLES x, y, f

Leaf(v, q) == IF q[1] = 1 THEN v ELSE q[2]
Hop(v, q) == Leaf(v, q)

Init == x \in S /\ y \in S /\ f = [p \in (1..5000000) \X S |-> Hop(x, p)]
Next == \E nx \in S, ny \in S : x' = nx /\ y' = ny /\ f' = [p \in (1..5000000) \X S |-> Hop(x, p)]
====
