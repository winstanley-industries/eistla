---- MODULE F6_Iter16_CborSetPredSub25 ----
EXTENDS Naturals, FiniteSets, CBOR
VARIABLE x

Init == x = 0
Next == x < 1 /\ x' = x + 1

Inv ==
    LET S == {s \in SUBSET (1..25) : s = {} \/ s = {1}}
    IN FromCBOR(ToCBOR(S)) = {{}, {1}}
====
