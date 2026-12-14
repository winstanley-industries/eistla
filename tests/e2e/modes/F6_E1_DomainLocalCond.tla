---- MODULE F6_E1_DomainLocalCond ----
EXTENDS Naturals
VARIABLE f

Init == f = [a \in 1..2 |-> 10]
Next == f' = f
Inv == LET k == "bad" IN (IF k \in DOMAIN f THEN f[k] ELSE 0) = 0
====
