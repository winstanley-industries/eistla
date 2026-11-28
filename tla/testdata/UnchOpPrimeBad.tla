---- MODULE UnchOpPrimeBad ----
VARIABLE x
P == IF FALSE THEN x' ELSE 1
Init == x = 0
Next == x' = 1 /\ UNCHANGED P
=============================================================================
