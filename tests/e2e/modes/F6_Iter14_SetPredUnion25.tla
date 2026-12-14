---- MODULE F6_Iter14_SetPredUnion25 ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
  LET F == [s \in SUBSET (1..25) |-> x]
      U == {y \in (DOMAIN F) \cup {{99}} : y = {99}}
      D == {y \in (SUBSET (1..25)) \ {{1}} : y = {}}
      I == {y \in (SUBSET (1..25)) \cap {{}, {99}} : y = {}}
      N == {y \in {z \in SUBSET (1..25) : z \subseteq {1}} : y = {1}}
  IN /\ U = {{99}}
     /\ D = {{}}
     /\ I = {{}}
     /\ N = {{1}}
====
