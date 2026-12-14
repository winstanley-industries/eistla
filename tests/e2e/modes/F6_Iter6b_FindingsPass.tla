---- MODULE F6_Iter6b_FindingsPass ----
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLE x

Init == x = 0
Next == x = 0 /\ x' = 1

f == [s \in {"ab"} |-> 1]
h == [k \in {<<"a", "b">>} \cup DOMAIN f |-> IF k = <<"a", "b">> THEN 2 ELSE f[k]]

ASSUME LET lf == [s \in {"ab"} |-> 1]
           lh == [k \in {<<"a", "b">>} \cup DOMAIN lf |-> IF k = "zz" THEN 2 ELSE lf[k]]
       IN lh[<<"a", "b">>] = 1

ASSUME LET lf == [s \in {"ab"} |-> 1]
           lh == [k \in {<<"a", "b">>} \cup DOMAIN lf |-> IF k = "zz" THEN 2 ELSE lf[k]]
       IN lh["ab"] = 1

ASSUME LET lf == [s \in {"ab"} |-> 1]
           lh == [k \in {<<"a", "b">>} \cup DOMAIN lf |-> IF k = <<"a", "b">> THEN 2 ELSE lf[k]]
       IN Cardinality(DOMAIN lh) = 1 /\ lh["ab"] = 2

ASSUME LET S == {"ab"} IN Cardinality(S) = 1 /\ (<<"a", "b">> \in S)
ASSUME LET S == {"cb", <<"a", "b">>} IN Cardinality(S) = 2 /\ (<<"c", "b">> \in S)
ASSUME LET lf == [s \in {"ab"} |-> 1] D == {"zz"} \cup DOMAIN lf IN Cardinality(D) = 2 /\ (<<"a", "b">> \in DOMAIN lf)

Inv ==
    /\ h["ab"] = 2
    /\ Cardinality(DOMAIN h) = 1
    /\ (LET lf == [s \in {"ab"} |-> 1]
            lh == [k \in {<<"a", "b">>} \cup DOMAIN lf |-> IF k = "zz" THEN 2 ELSE lf[k]]
        IN lh[<<"a", "b">>] = 1)
====
