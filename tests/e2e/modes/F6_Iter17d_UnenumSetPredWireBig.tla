---- MODULE F6_Iter17d_UnenumSetPredWireBig ----
EXTENDS Naturals, TLC
CONSTANT S
Sym == Permutations(S)
Dom == {q \in (1..5000000) \X S : q[1] <= 2}
VARIABLES x, f
Init == x \in S /\ f = [q \in Dom |-> IF q[2] = x THEN 1 ELSE 0]
Next == \E y \in S : x' = y /\ f' = [f EXCEPT ![<<1, y>>] = 2]
====
