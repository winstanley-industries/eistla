---- MODULE M18_T4_ClusterLive ----
EXTENDS Naturals

VARIABLE st

Init == st = 0

Go == st < 2 /\ st' = st + 1
Back == st = 2 /\ st' = 0
Drop == st = 1 /\ st' = 3
Hold == st = 3 /\ st' = 3

NextOk == Go \/ Back
NextBad == Go \/ Back \/ Drop \/ Hold

SpecOk == Init /\ [][NextOk]_st /\ WF_st(NextOk)
SpecBad == Init /\ [][NextBad]_st /\ WF_st(NextBad)

TypeOk == st \in 0..3
Live == []<>(st = 2)
====
