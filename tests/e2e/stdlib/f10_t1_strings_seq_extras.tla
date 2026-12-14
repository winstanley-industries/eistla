---- MODULE f10_t1_strings_seq_extras ----
EXTENDS Strings, SequencesExt, Sequences, Naturals

VARIABLE s

Init == s = "hello"

Next == UNCHANGED s

Inv ==
    /\ s \in STRING
    /\ Len(s) = 5
    /\ "ab" \o "cd" = "abcd"
    /\ SubSeq("abcd", 2, 3) = "bc"
    /\ Cons(1, <<2, 3>>) = <<1, 2, 3>>
    /\ SelectInSeq(<<4, 7, 9>>, LAMBDA e : e > 5) = 2
====
