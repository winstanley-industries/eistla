---- MODULE f08_t1_cfg_constants_basic ----
EXTENDS Naturals

CONSTANTS N, S, B, SetC, MV, ScopedC

M == INSTANCE f08_submod

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ (N = 42)
    /\ (S = "hello")
    /\ (B = TRUE)
    /\ (SetC = {1, 2})
    /\ (MV # N)
    /\ (ScopedC = 8)
    /\ (M!ScopedVal = 8)
====
