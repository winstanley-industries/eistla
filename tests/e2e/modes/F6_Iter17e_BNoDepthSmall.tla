---- MODULE F6_Iter17e_BNoDepthSmall ----
EXTENDS Naturals
CONSTANT S
VARIABLES x, f

Init == x \in S /\ f = [p \in (1..3) \X S |-> p[2]]
Next == \E y \in S : x' = y /\ f' = [p \in (1..3) \X S |-> p[2]]
====
