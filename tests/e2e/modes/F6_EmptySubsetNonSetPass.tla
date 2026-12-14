---- MODULE F6_EmptySubsetNonSetPass ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Inv ==
    /\ ({} \subseteq 1)
    /\ ({} \in SUBSET 1)
    /\ (SUBSET {} \subseteq SUBSET 1)
    /\ (({} \X {1}) \subseteq 1)
    /\ (5 \in (Nat \cup SUBSET {1}))
    /\ ("a" \in (Nat \cup {"a"}))
    /\ (LET S == SUBSET {1} IN 5 \in (Nat \cup S))
====
