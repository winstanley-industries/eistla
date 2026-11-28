---- MODULE UnchLetPrimeBad ----
VARIABLE x
Init == x = 0
Next == x' = 1 /\ LET p == IF FALSE THEN x' ELSE 1 IN UNCHANGED p
=============================================================================
