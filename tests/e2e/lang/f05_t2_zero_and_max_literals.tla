---- MODULE f05_t2_zero_and_max_literals ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = x

Inv ==
    /\ (\b0 = 0)
    /\ (\B0 = 0)
    /\ (\o0 = 0)
    /\ (\O0 = 0)
    /\ (\h0 = 0)
    /\ (\H0 = 0)
    /\ (\b11111111 = 255)
    /\ (\o377 = 255)
    /\ ((\h7FFFFFFF - \h7FFFFFFF) = 0)
====
