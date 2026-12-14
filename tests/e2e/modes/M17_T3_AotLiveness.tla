---- MODULE M17_T3_AotLiveness ----
EXTENDS Naturals

VARIABLE phase

Init == phase = 0

Advance == phase < 2 /\ phase' = phase + 1
Cycle == phase = 2 /\ phase' = 0
Trap == phase = 1 /\ phase' = 3
LoopTrap == phase = 3 /\ phase' = 3

NextPass == Advance \/ Cycle
NextFail == Advance \/ Cycle \/ Trap \/ LoopTrap

FairPass == Init /\ [][NextPass]_phase /\ WF_phase(NextPass)
FairFail == Init /\ [][NextFail]_phase /\ WF_phase(NextFail)

TypeOk == phase \in 0..3
LiveProp == []<>(phase = 2)
====
