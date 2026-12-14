---- MODULE F6_Large20NestedTuple ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == <<10, 2>> \in ({<<j, 2>> : j \in 0..19} \cup {<<10, "a">>})
====
