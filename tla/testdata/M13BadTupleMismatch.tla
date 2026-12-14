---- MODULE M13BadTupleMismatch ----
VARIABLE x
Init == x = 0
Next == x' = x
InvEmpty == \E <<>> \in {<<>>} : TRUE
InvLen == \E <<a, b>> \in {<<1, 2, 3>>} : TRUE
====
