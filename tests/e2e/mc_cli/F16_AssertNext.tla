---- MODULE F16_AssertNext ----
EXTENDS Integers, TLC
VARIABLE x

Init == x = 0
Next == Assert(FALSE, "assert_in_next") /\ x' = 1
====
