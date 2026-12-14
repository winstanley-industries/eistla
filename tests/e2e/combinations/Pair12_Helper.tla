---- MODULE Pair12_Helper ----
EXTENDS Naturals

CONSTANT Scale
VARIABLE idx

HelperInit == idx = 0
HelperNext ==
    IF idx < Scale THEN idx' = idx + 1 ELSE idx' = 0
HelperInv == idx \in 0..Scale

====
