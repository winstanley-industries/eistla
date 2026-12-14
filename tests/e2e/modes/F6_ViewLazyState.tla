---- MODULE F6_ViewLazyState ----
EXTENDS Integers
VARIABLES x, u, v, y
View == y
Init ==
    /\ x = [a : Nat]
    /\ u = {z \in Nat : z < 2}
    /\ v = Nat
    /\ y = 0
Next == y < 3 /\ y' = y + 1 /\ UNCHANGED <<x, u, v>>
Inv ==
    /\ ([a |-> 5] \in x)
    /\ (1 \in u)
    /\ ~(2 \in u)
    /\ (3 \in v)
====
