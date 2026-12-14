---- MODULE W04_RingCounter ----
EXTENDS Naturals

CONSTANT Bound

VARIABLE pos

SubInit == pos = 0

SubAdvance == pos' = (pos + 1) % Bound

SubSafe == pos < Bound

====
