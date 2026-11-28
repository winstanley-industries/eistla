----------------------------- MODULE InstWithOps -----------------------------
EXTENDS Naturals

VARIABLE x

MyAdd(a, b) == 10 * a + b

S == INSTANCE InstWithOpsSub WITH F <- +, + <- MyAdd
Outer(k) == INSTANCE InstWithOpsMid WITH c <- k
OuterPlus(k) == INSTANCE InstWithOpsMid WITH c <- k + 1

Init == x = 0
Next == x' = 1 - x

Inv ==
    /\ x \in {0, 1}
    /\ S!ApplyF(2 + x, 3) = 5 + x
    /\ S!ApplyPlus(2, 3 + x) = 23 + x
    /\ Outer(10 + x)!Eval(3) = 13 + x
    /\ OuterPlus(10 + x)!Eval(3) = 14 + x
============================================================================
