---- MODULE F6_Iter17m_BumpRestoreLambdaUaf ----
EXTENDS Integers
VARIABLE x

Init == x = 0

Apply(F(_), arg) == F(arg)

Next ==
    LET big == [k \in 1..40 |-> k + 9]
    IN Apply(LAMBDA arg :
        \E i \in {1, 2} :
            \/ (i = 1 /\ arg[1] = 10 /\ x' = 99 /\ FALSE)
            \/ (i = 2 /\ LET tmp == [k \in 1..40 |-> 777] IN tmp[1] = 777 /\ arg[1] = 10 /\ x' = arg[20]),
        big)
====
