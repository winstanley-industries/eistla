---- MODULE M18_B2_ClusterErrors ----
EXTENDS Naturals, TLC

CONSTANT Kind

VARIABLE step

Init == step = 0

Next ==
    IF Kind = "assert" /\ step = 1
    THEN Assert(FALSE, "m18_b2_assert_boom") /\ step' = 2
    ELSE IF step < 2
         THEN step' = step + 1
         ELSE IF Kind = "deadlock"
              THEN FALSE
              ELSE step' = 0

Inv == IF Kind = "safety" THEN step < 2 ELSE TRUE
====
