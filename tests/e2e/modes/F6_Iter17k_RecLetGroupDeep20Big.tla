---- MODULE F6_Iter17k_RecLetGroupDeep20Big ----
EXTENDS Integers, TLC
CONSTANTS S, m1
VARIABLES x, f, A
Sym == Permutations(S)
Init == x \in S /\ f = [k \in 1..5000000 |-> x] /\ A = {k \in 1..5000000 : (k = 1 /\ x = m1) \/ k > 1}
Next ==
  \E nx \in S :
    x' = nx /\
    LET x_alias == x
        RECURSIVE P(_), Q(_)
        P(n) == IF n <= 0 THEN x_alias ELSE Q(n - 1)
        Q(n) == IF n <= 0 THEN x_alias ELSE P(n - 1)
    IN (f' = [f EXCEPT ![1] = (P(20))'] /\ A' = {k \in 1..5000000 : (k = 1 /\ (P(20))' = m1) \/ k > 1}) \/ UNCHANGED <<f, A>>
====
