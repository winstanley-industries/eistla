---- MODULE M13BadOdotConcatConflict ----
EXTENDS Integers, Sequences
VARIABLE x
a (.) b == <<a, b>>
Init == x = (1 (.) <<2>> \o <<3>>)
Next == x' = x
====
