----------------------- MODULE M222TlcMetadataBoth ------------------------
EXTENDS Integers, Sequences, TLC

VARIABLES x

Init ==
    /\ x = 1
    /\ Len("abc") = 3
    /\ SubSeq("abcd", 2, 3) = "bc"

Next ==
    /\ x < 3
    /\ x' = x + 1

Inv ==
    /\ x \in 1..3
    /\ TLCGet("level") \in Nat
    /\ TLCGet("diameter") >= 1
    /\ TLCGet("distinct") \in Nat
    /\ TLCGet("queue") \in Nat
    /\ Len("hi!") = 3
    /\ SubSeq("hello", 2, 4) = "ell"

===============================================================================
