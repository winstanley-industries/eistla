---- MODULE M13BadMulConcatConflict ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = (1 * <<2>> \o <<3>>)
Next == x' = x
====
