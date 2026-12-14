---- MODULE F6_Iter6b_RevCupDomainErr ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x

ASSUME LET f == [s \in {"ab"} |-> 1]
           h == [k \in DOMAIN f \cup {<<"a", "b">>} |-> IF k = "zz" THEN 2 ELSE f[k]]
       IN h["ab"] = 1

Init == x = 0
Next == x = 0 /\ x' = 1
Inv == TRUE
====
