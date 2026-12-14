---- MODULE f04_shadowed_defs ----
EXTENDS Naturals

VARIABLES x, seen4

Helper == 100

M == INSTANCE f04_helper_param WITH base <- 1, val <- x

Init == x = 0 /\ seen4 = FALSE

\* TLA+ SANY warns if LET reuses M while M is in scope; use N for the local
\* INSTANCE (base <- 2) while module-level M stays bound to base <- 1.
Next ==
  LET N == INSTANCE f04_helper_param WITH base <- 2, val <- x
  IN N!Add(1) /\ seen4' = (seen4 \/ (x = 0 /\ x' = 4))

Inv == M!InBound /\ M!Helper = 1 /\ Helper = 100 /\ (x = 4 => seen4)
====
