---- MODULE M17_B3_AotExits ----
EXTENDS Naturals, TLC

CONSTANT Mode

VARIABLE step

Init == step = 0

Next ==
    IF Mode = "assert" /\ step = 1
    THEN Assert(FALSE, "m17_b3_assert_boom") /\ step' = 2
    ELSE IF step < 3 THEN step' = step + 1 ELSE step' = 0

SafeInv == IF Mode = "safety" THEN step < 2 ELSE TRUE
====
