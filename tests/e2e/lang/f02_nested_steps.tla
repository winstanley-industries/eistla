---- MODULE f02_nested_steps ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM T ==
  ASSUME x = 0
  PROVE x \in Nat
<1>a. x = 0
  OBVIOUS
<1>b. 0 \in Nat
  <2>1. 0 \in 0..1
    OBVIOUS
  <2> QED
    BY <2>1
<1> QED
  BY <1>a, <1>b
====
