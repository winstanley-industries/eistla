---- MODULE f01_text_after_footer ----
EXTENDS Naturals

VARIABLE c

Init == c = 0

Next == c' = 1 - c

Inv == c \in 0..1
====

Trailing prose after the closing module delimiter is ignored.
Even a decoy module block below must not be parsed or checked:

---- MODULE Ignored ----
Bad == 1 / 0
====
