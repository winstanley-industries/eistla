---- MODULE F6_Iter17i_RecStateVarHelperBig ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f
Sym == Permutations(S)
StateHelper == x
RECURSIVE R(_)
R(k) == IF k <= 1 THEN StateHelper ELSE R(1)
Init == x \in S /\ f = [k \in 1..5000000 |-> R(k)]
Next == \E nx \in S : x' = nx /\ (f' = ([k \in 1..5000000 |-> R(k)])' \/ f' = [k \in 1..5000000 |-> StateHelper])
====
