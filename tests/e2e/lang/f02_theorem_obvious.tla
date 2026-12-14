---- MODULE f02_theorem_obvious ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = (x + 1) % 3

Inv == x \in 0..2

THEOREM Init => Inv
PROOF OBVIOUS

THEOREM x = 0 => x \in Nat
OBVIOUS
====
