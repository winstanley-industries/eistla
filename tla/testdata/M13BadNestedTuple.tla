---- MODULE M13BadNestedTuple ----
VARIABLE x
Init == x = 0 /\ \E <<a, <<b, c>>>> \in {<<1, <<2, 3>>>>} : TRUE
Next == x' = x
====
