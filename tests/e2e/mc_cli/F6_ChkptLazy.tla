---- MODULE F6_ChkptLazy ----
EXTENDS Integers
VARIABLE x, y
View == y
Init ==
    /\ x = <<[a : Nat], {z \in Nat : z < 2}, ({1} \X Nat), SUBSET {1}>>
    /\ y = 0
Next ==
    \/ (y = 0 /\ y' \in {10, 20} /\ UNCHANGED x)
    \/ (y = 10 /\ y' = 11 /\ UNCHANGED x)
    \/ (y = 20 /\ y' = 20 /\ UNCHANGED x)
Safe ==
    /\ ([a |-> 5] \in x[1])
    /\ (1 \in x[2])
    /\ ~(2 \in x[2])
    /\ (<<1, 5>> \in x[3])
    /\ ({1} \in x[4])
    /\ y /= 11
====
