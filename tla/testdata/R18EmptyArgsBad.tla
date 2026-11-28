---- MODULE R18EmptyArgsBad ----
VARIABLE x
Op0() == 1
Init == x = Op0()
Next == x' = x
====
