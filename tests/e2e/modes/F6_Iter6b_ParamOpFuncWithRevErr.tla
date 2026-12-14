---- MODULE F6_Iter6b_ParamOpFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x

f == [s \in {"ab"} |-> 1]
h(u) == [k \in {<<"a", "b">>} \cup DOMAIN f |-> IF k = u THEN 2 ELSE f[k]]

Init == x = 0
Next == x = 0 /\ x' = 1
Inv == h(<<"a", "b">>)["ab"] = 2
====
