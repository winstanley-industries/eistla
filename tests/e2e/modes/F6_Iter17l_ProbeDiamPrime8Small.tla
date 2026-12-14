---- MODULE F6_Iter17l_ProbeDiamPrime8Small ----
EXTENDS Integers
VARIABLES x, y

Init == x = 0 /\ y = 0

Next ==
    /\ x' \in {1, 2}
    /\ UNCHANGED y
    /\ (LET a0 == x
            a1 == (a0 + a0) % 997
            a2 == (a1 + a1) % 997
            a3 == (a2 + a2) % 997
            a4 == (a3 + a3) % 997
            a5 == (a4 + a4) % 997
            a6 == (a5 + a5) % 997
            a7 == (a6 + a6) % 997
        IN a7 >= 0)'
    /\ LET b0 == x + 1
           b1 == (b0 + b0) % 997
           b2 == (b1 + b1) % 997
           b3 == (b2 + b2) % 997
           b4 == (b3 + b3) % 997
           b5 == (b4 + b4) % 997
           b6 == (b5 + b5) % 997
           b7 == (b6 + b6) % 997
       IN (b7)' >= 0
    /\ ENABLED (
        /\ x' \in {1, 2}
        /\ UNCHANGED y
        /\ LET c0 == y + 1
               c1 == (c0 + c0) % 997
               c2 == (c1 + c1) % 997
               c3 == (c2 + c2) % 997
               c4 == (c3 + c3) % 997
               c5 == (c4 + c4) % 997
               c6 == (c5 + c5) % 997
               c7 == (c6 + c6) % 997
           IN UNCHANGED <<c7>> /\ (c7)' >= 0
       )
====
