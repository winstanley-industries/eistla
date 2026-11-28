---- MODULE DieHard ----
EXTENDS Naturals

VARIABLES small, big

TypeOK ==
    /\ small \in 0..3
    /\ big \in 0..5

Init ==
    /\ small = 0
    /\ big = 0

FillSmall ==
    /\ small' = 3
    /\ big' = big

FillBig ==
    /\ big' = 5
    /\ small' = small

EmptySmall ==
    /\ small' = 0
    /\ big' = big

EmptyBig ==
    /\ big' = 0
    /\ small' = small

Min(a, b) == IF a < b THEN a ELSE b

SmallToBig ==
    LET moved == Min(small, 5 - big)
    IN /\ small' = small - moved
       /\ big' = big + moved

BigToSmall ==
    LET moved == Min(big, 3 - small)
    IN /\ big' = big - moved
       /\ small' = small + moved

Next ==
    \/ FillSmall
    \/ FillBig
    \/ EmptySmall
    \/ EmptyBig
    \/ SmallToBig
    \/ BigToSmall

NotSolved == big # 4

====
