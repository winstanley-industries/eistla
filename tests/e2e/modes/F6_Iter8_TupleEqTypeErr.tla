---- MODULE F6_Iter8_TupleEqTypeErr ----
VARIABLE x, y
Init == x = 1 /\ y = 1
Next == x' = "a" /\ y' = 1 /\ (<<x', y'>> = <<x, y>> \/ TRUE)
====
