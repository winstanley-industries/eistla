---- MODULE F6_Iter12_RecMixStrSeq ----
EXTENDS Naturals, Sequences
RECURSIVE RepMix(_)
RepMix(n) == IF n = 0 THEN <<1>> ELSE "a" \o RepMix(n - 1)
VARIABLE x
Init == x = RepMix(1)
Next == x' = x
====
