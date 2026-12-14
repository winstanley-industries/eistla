---- MODULE f11_t1_bitwise_combinatorics ----
EXTENDS Bitwise, Combinatorics, Naturals

VARIABLE x

Init == x = 0

Next == UNCHANGED x

Inv ==
    /\ (6 & 3) = 2
    /\ (4 | 3) = 7
    /\ (6 ^^ 3) = 5
    /\ Not(5) = 2
    /\ shiftR(12, 2) = 3
    /\ factorial[5] = 120
    /\ choose(5, 2) = 10
====
