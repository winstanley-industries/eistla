---- MODULE F6_Large20DomTuple ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == <<99, 2>> \in DOMAIN ([p \in ({<<j, 2>> : j \in 0..19} \cup {<<10, "a">>}) |-> 1])
====
