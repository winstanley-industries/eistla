---- MODULE f10_t1_tc_tlaps ----
EXTENDS TransitiveClosure, TLAPS, Naturals

VARIABLE x

R == {<<1, 2>>, <<2, 3>>}

Init == x = 0

Next == UNCHANGED x

Inv == Warshall(R) = {<<1, 2>>, <<2, 3>>, <<1, 3>>}

THEOREM ClosureOk == Warshall({<<1, 2>>, <<2, 3>>}) # {} OBVIOUS
====
