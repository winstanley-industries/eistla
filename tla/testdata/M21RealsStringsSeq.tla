---- MODULE M21RealsStringsSeq ----
EXTENDS Reals, Sequences, Naturals

VARIABLE x

Init == x = 0

Next == x < 1 /\ x' = x + 1

Inv ==
    /\ x \in 0..1
    /\ 42 \in Int
    /\ Len("hello") = 5
    /\ SubSeq("hello", 2, 4) = "ell"
    /\ ("ab" \o "cd") = "abcd"
    /\ "ab" \in STRING

====
