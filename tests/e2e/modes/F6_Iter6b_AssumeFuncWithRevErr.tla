---- MODULE F6_Iter6b_AssumeFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x

ASSUME LET f == [s \in {"ab"} |-> 1]
           h == [k \in {<<"a", "b">>} \cup DOMAIN f |-> IF k = <<"a", "b">> THEN 2 ELSE f[k]]
       IN h["ab"] = 2 /\ Cardinality(DOMAIN h) = 1

Init == x = 0
Next == x = 0 /\ x' = 1
Inv == TRUE
====
