---- MODULE Pair12_AotFuncDef ----
EXTENDS Naturals

VARIABLE counter

fact[n \in 0..4] == IF n = 0 THEN 1 ELSE n * fact[n - 1]

H == INSTANCE Pair12_Helper WITH Scale <- fact[3], idx <- counter

Init == H!HelperInit

Next == H!HelperNext

Inv ==
    LET doubleFact[k \in 0..3] ==
            IF k = 0 THEN 1 ELSE 2 * doubleFact[k - 1]
    IN  H!HelperInv /\ counter <= doubleFact[3]

====
