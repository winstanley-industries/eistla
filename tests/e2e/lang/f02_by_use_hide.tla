---- MODULE f02_by_use_hide ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM Init => Inv
<1> USE DEF Init
<1>1. x = 0
  OBVIOUS
<1> HIDE DEF Init
<1> QED
  BY <1>1 DEF Inv

COROLLARY TRUE
PROOF BY TRUE

LEMMA TRUE
USE TRUE
====
