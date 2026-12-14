---- MODULE F15_UserFile ----
EXTENDS Integers, TLC
VARIABLE x

Init == PrintT("user_marker") /\ x = 0
Next == x' = x
====
