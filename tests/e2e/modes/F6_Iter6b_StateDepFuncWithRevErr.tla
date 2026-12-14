---- MODULE F6_Iter6b_StateDepFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x

f == [s \in {"ab"} |-> 1]
h == [k \in {<<"a", "b">>} \cup DOMAIN f |-> IF k = <<"a", "b">> THEN x + 2 ELSE f[k]]

Init == x = 0
Next == x = 0 /\ x' = 1
Inv == h["ab"] = 2
====
