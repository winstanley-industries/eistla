---- MODULE F6_Iter17_LazyFuncSym ----
EXTENDS Naturals, TLC
CONSTANT A
Sym == Permutations(A)
VARIABLES f, x

Init == x \in A /\ f = [p \in (1..5000000) \X {1} |-> x]

Next == \E y \in A : x' = y /\ f' = [f EXCEPT ![<<1, 1>>] = y]

Live == []<>(x \in A)
====
