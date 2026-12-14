---- MODULE Pair11_DiffTraceTool ----
EXTENDS Naturals

VARIABLE step, active, anchor

Init ==
    /\ step = 0
    /\ active = TRUE
    /\ anchor = "stable"

Next ==
    /\ step < 3
    /\ step' = step + 1
    /\ active' = ~active
    /\ anchor' = anchor

SafeInv == step < 2

====
