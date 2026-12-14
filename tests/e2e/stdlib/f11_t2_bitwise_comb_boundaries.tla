---- MODULE f11_t2_bitwise_comb_boundaries ----
EXTENDS Bitwise, Combinatorics, Naturals

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ shiftR(0, 0) = 0
    /\ shiftR(15, 4) = 0
    /\ (0 & 255) = 0
    /\ (0 | 0) = 0
    /\ (5 ^^ 5) = 0
    /\ Not(0) = 0
    /\ factorial[0] = 1
    /\ choose(5, 0) = 1
    /\ choose(5, 5) = 1
====
