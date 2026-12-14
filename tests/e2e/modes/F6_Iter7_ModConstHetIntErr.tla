---- MODULE F6_Iter7_ModConstHetIntErr ----
S == {"a", 1}
ASSUME 1 \in S
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
