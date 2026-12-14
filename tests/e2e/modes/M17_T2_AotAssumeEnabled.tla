---- MODULE M17_T2_AotAssumeEnabled ----
EXTENDS Naturals

CONSTANT Limit

VARIABLE step

ASSUME Limit \in 1..5

Init == step = 0

Advance == step < Limit /\ step' = step + 1
Reset == step = Limit /\ step' = 0

Next == Advance \/ Reset

Safe == step \in 0..Limit
EnabledInv == (step < Limit) => ENABLED Advance
AlwaysSafe == []Safe
StepProp == [][Advance \/ Reset]_step
====
