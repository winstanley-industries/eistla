---- MODULE F6_InstSubProof ----
EXTENDS Integers
CONSTANT C

S == INSTANCE F6_InstInnerSub

THEOREM [](C = 0)
<1>1. USE S!Op(C) = 1
<1>2. QED

Foo == C
====
