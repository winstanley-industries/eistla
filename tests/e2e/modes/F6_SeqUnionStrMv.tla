---- MODULE F6_SeqUnionStrMv ----
EXTENDS Integers, Sequences
CONSTANT mv
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == ~(mv \in (Seq({1}) \cup {"a"}))
====
