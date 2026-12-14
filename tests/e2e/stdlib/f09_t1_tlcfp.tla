---- MODULE f09_t1_tlcfp ----
EXTENDS TLCExt, TLC, Naturals

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ TLCFP(42) = TLCFP(42)
    /\ TLCFP({1, 2}) = TLCFP({2, 1})
    /\ TLCFP(1) # TLCFP(2)
    /\ TLCFP(<<1, 2>>) = TLCFP(<<1, 2>>)
    /\ TLCFP([a |-> 1, b |-> 2]) = TLCFP([b |-> 2, a |-> 1])
====
