---- MODULE F6_Large20SetOfSets ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {99} \in ({{j} : j \in 0..19} \cup {{"a"}})
====
