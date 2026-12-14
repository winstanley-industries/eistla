---- MODULE M18_T5_ClusterPostAlias ----
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0

Next == x' = (x + 1) % 4

SafeOk == x \in 0..3
SafeFail == x < 2

PostCheck == TLCGet("distinct") = 4
AliasRec == [pos |-> x, label |-> IF x >= 2 THEN "bad" ELSE "good"]
====
