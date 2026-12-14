---- MODULE F6_Iter11_ArgMaxRealsInfinity ----
EXTENDS Reals
VARIABLES x, z
Init == x = 0 /\ z = 0
Next ==
    /\ x' = CHOOSE a \in {1 / 2, 1 / 3} : \A b \in {1 / 2, 1 / 3} : b <= a
    /\ z' = CHOOSE c \in {1, Infinity} : \A d \in {1, Infinity} : d <= c
Inv == x \in {0, 1 / 2} /\ z \in {0, Infinity}
====
