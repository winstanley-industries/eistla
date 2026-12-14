---- MODULE F6_Iter18b_ContinueInvTypeErrAndFalse ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' \in {1, 2}
Inv == IF x = 0 THEN TRUE ELSE IF x = 1 THEN ({1} \in {2, 3}) ELSE FALSE
====
