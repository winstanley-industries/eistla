---- MODULE F15_MaxSetOverflow ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Next == x' \in { i * 2 : i \in 1..25 }
====
