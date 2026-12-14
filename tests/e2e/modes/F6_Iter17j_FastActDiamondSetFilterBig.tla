---- MODULE F6_Iter17j_FastActDiamondSetFilterBig ----
EXTENDS Integers
VARIABLES x, f
Init == x = 1 /\ f = {k \in 1..5000000 : k = 1}
Next == \E a \in {1, 2} :
  LET a0 == a
      a1 == a0 + a0
      a2 == a1 + a1
      a3 == a2 + a2
      a4 == a3 + a3
      a5 == a4 + a4
      a6 == a5 + a5
      a7 == a6 + a6
      a8 == a7 + a7
      a9 == a8 + a8
      a10 == a9 + a9
      a11 == a10 + a10
      a12 == a11 + a11
      a13 == a12 + a12
      a14 == a13 + a13
      a15 == a14 + a14
      a16 == a15 + a15
      a17 == a16 + a16
      a18 == a17 + a17
      a19 == a18 + a18
      a20 == a19 + a19
      a21 == a20 + a20
      a22 == a21 + a21
      a23 == a22 + a22
      a24 == a23 + a23
  IN (x' = a /\
      f' = {k \in 1..5000000 :
        LET y0 == 1
            y1 == y0 + y0
            y2 == y1 + y1
            y3 == y2 + y2
            y4 == y3 + y3
            y5 == y4 + y4
            y6 == y5 + y5
            y7 == y6 + y6
            y8 == y7 + y7
            y9 == y8 + y8
            y10 == y9 + y9
            y11 == y10 + y10
            y12 == y11 + y11
            y13 == y12 + y12
            y14 == y13 + y13
            y15 == y14 + y14
            y16 == y15 + y15
            y17 == y16 + y16
            y18 == y17 + y17
            y19 == y18 + y18
            y20 == y19 + y19
            y21 == y20 + y20
            y22 == y21 + y21
            y23 == y22 + y22
            y24 == y23 + y23
        IN (k = 1 /\ y24 > 0 /\ a24 >= 0) \/ (k = 2 /\ x' = 1)})
====
