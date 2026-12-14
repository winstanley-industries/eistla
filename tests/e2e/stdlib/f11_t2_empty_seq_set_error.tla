---- MODULE f11_t2_empty_seq_set_error ----
EXTENDS SequencesExt

VARIABLE x

Init == x = Last(<<>>)

Next == UNCHANGED x

Inv == TRUE
====
