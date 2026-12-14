---- MODULE f02_take_define_witness ----
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = 1 - x

Inv == x \in 0..1

THEOREM T == \A k \in {1, 2} : \E m \in Nat : m = k
<1>1. TAKE k \in {1, 2}
<1>2. DEFINE d == k
<1>3. WITNESS d \in Nat
<1>4. SUFFICES d = k
  OBVIOUS
<1>5. CASE k = 1
  OBVIOUS
<1> QED
  BY <1>1, <1>3, <1>4, <1>5
====
