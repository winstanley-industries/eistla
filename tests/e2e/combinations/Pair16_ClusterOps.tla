Preamble prose before Pair16_ClusterOps for multi-module framing (F1).

---- MODULE Pair16_ClusterOps ----
EXTENDS Naturals

VARIABLE level, tag

-----------------------------------------------------------------------------
N == INSTANCE Naturals
M == INSTANCE Pair16_Sub WITH Bound <- 3

a (-) b == IF a >= b THEN a - b ELSE 0
a^* == a + 2

Init ==
    /\ level = 0
    /\ tag = \o12

Next ==
    \/ /\ level < 3
       /\ level' = (level^* (-) 1)
       /\ tag' = LET s == {u + v : <<u, v>> \in {<<1, 2>>, <<2, 3>>}}
                 IN  IF \o12 \in s THEN 3 ELSE 5
    \/ /\ level = 3
       /\ level' = 0
       /\ tag' = \o12

Inv ==
    /\ M!SubValid(level)
    /\ level \in N!Nat
    /\ tag \in {5, \o12}

====
Trailing note after Pair16_ClusterOps module end.
