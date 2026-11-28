---- MODULE UnchIfFalsePrimeBad ----
VARIABLE x
Init == x = 0
Next == x' = 1 /\ UNCHANGED (IF FALSE THEN x' ELSE 1)
=============================================================================
