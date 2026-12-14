---- MODULE F16_Exit255NextEval ----
EXTENDS Integers, Sequences
VARIABLE x

Init == x = 0
Next == x' = Head(<<>>)
====
