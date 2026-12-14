---- MODULE Pair04_ExtendsCfg ----
EXTENDS Naturals

VARIABLE val

B == INSTANCE Pair04_Base

a \oplus b == a + b
CustomOplus(a, b) == (a + b) % 4
CustomBaseStep(v) == (v + 1) % 4

Init == val = 0
Next == val' = (B!BaseStep(val) \oplus 0)
Inv == val \in 0..3

====
