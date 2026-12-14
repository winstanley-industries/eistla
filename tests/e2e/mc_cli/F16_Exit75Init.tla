---- MODULE F16_Exit75Init ----
EXTENDS Integers, Sequences
VARIABLE x

Init == x = Head(<<>>)
Next == x' = x
====
