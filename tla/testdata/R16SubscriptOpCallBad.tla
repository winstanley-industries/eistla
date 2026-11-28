---- MODULE R16SubscriptOpCallBad ----
VARIABLE x
Op(k) == x
Init == x = 0
Next == x' = 0
Prop == [][Next]_Op(1)
====
