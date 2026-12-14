---- MODULE f02_use_hide_only ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

LEMMA L == 1 = 1
BY ONLY 1 = 1

THEOREM Init => Inv
<1> USE DEF Init, Inv
<1>1. x = 0
  OBVIOUS
<1> HIDE DEF Init
<1> QED
  BY ONLY <1>1 DEF Inv
====
