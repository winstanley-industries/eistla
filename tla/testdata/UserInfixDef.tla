-------------------------- MODULE UserInfixDef --------------------------
EXTENDS Naturals

VARIABLE x

RECURSIVE _ ++ _
a ++ b == IF b = 0 THEN a ELSE (a + 1) ++ (b - 1)

a \subset b == a < b
a \supset b == a > b
a \supseteq b == a >= b
a \bigcirc b == a * 10 + b
a / b == a * 10 + b
a |- b == a * 10 + b
a |= b == a + b
a -| b == a + b
a =| b == a + b
a ::= b == a + b
a := b == a + b
a ... b == a + b
a !! b == a + b
a ?? b == a + b
a ## b == a + b
a $$ b == a + b
a <: b == a + b
a | b == a * 10 + b
a & b == a * 10 + b
a $ b == a + b

OkOps ==
    /\ (2 ++ 3) = 5
    /\ (1 \subset 2)
    /\ (3 \supset 2)
    /\ (3 \supseteq 3)
    /\ ((1 \bigcirc 2) \bigcirc 3) = 123
    /\ (1 \bigcirc 2 \bigcirc 3) = 123
    /\ (1 + 2 / 3) = 24
    /\ (1 + 2 |- 3) = 33
    /\ (1 |= 2) = 3
    /\ (1 -| 2) = 3
    /\ (1 =| 2) = 3
    /\ (1 ::= 2) = 3
    /\ (1 := 2) = 3
    /\ (1 ... 2) = 3
    /\ (1 !! 2) = 3
    /\ (1 ?? 2) = 3
    /\ (1 ## 2) = 3
    /\ (1 $$ 2) = 3
    /\ (1 <: 2) = 3
    /\ (1 | 2 | 3) = 123
    /\ (1 & 2 & 3) = 123
    /\ (1 $ 2) = 3
    /\ (LET a -- b == a - b IN (5 -- 2)) = 3

Init == x = 0 /\ OkOps
Next == OkOps /\ x' = x
=============================================================================
