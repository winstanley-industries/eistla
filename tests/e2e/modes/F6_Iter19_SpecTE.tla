---- MODULE F6_Iter19_SpecTE ----
EXTENDS Integers, TLC
CONSTANT S, m1
VARIABLES x, s, f
Sym == Permutations(S)
Init ==
    /\ x = m1
    /\ s = {k \in 1..5000000 : k > 0}
    /\ f = [k \in 1..5000000 |-> k]
Next == x' = m1 /\ s' = s /\ f' = f
Inv == x /= m1
====
