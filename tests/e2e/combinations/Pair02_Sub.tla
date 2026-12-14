---- MODULE Pair02_Sub ----
EXTENDS Naturals

CONSTANT Cap
VARIABLE pos

SubInit == pos = 0
SubNext ==
    IF pos < Cap THEN pos' = pos + 1 ELSE pos' = 0
SubOk == pos \in 0..Cap

====
