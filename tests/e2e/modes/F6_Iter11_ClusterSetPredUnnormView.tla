---- MODULE F6_Iter11_ClusterSetPredUnnormView ----
EXTENDS Naturals
VARIABLES x, y
Init == \E S \in {{"a", 1}} : x = {n \in Nat : n > 0 /\ "a" \in S} /\ y = 0
Next == y < 8 /\ x' = x /\ y' = y + 1
View == y
Inv == 1 \in x
====
