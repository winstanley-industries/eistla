---- MODULE F6_Iter6_StateMultiBinderExceptErr ----
EXTENDS Sequences
VARIABLE f
Init == f = [a \in {"a"}, b \in {"b"} |-> a \o b]
Next == f' = [f EXCEPT !["ab"] = f["ab"] \o "z"]
Inv == f["ab"] \in {"ab", "abz"}
====
