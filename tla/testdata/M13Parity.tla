---- MODULE M13Parity ----
EXTENDS Integers
VARIABLE x

a ^+ == a + 1
a ^* == a * 2
a ^# == a + 5

a (+) b == a * b + 1
a (-) b == a - b
a (.) b == a * b
a (/) b == a + b
a (\X) b == a - b

MyNeg(z) == z + 100
MyMinus(a, b) == a + b + 10
MyPlus(a) == a + 50

Faded == CHOOSE c : c \notin {"r", "b"}
UnbAll == \A u : u = u

M == INSTANCE M13ParitySub

TupleFn[<<a, b>> \in {<<1, 2>>, <<3, 4>>}] == a * 10 + b
EmptyBinderOk == (\E <<>> \in {} : TRUE) = FALSE /\ (\A <<>> \in {} : TRUE) = TRUE

ASSUME EmptyBinderOk /\ M!ConstTen = 10

Init == x = 0
Next == x' = (x + 1) % 3

Inv ==
    /\ x \in {0, 1, 2}
    /\ (5^+ = 6 /\ 5^* = 10 /\ 5^# = 10)
    /\ (5^+^* = 12)
    /\ (-5 = -5 /\ -.(5) = -5)
    /\ ((2 (+) 3) = 7 /\ (5 (-) 2) = 3 /\ (3 (.) 4) = 12 /\ (3 (/) 4) = 7 /\ (5 (\X) 2) = 3)
    /\ (1 (-) 2 (+) 3) = -2
    /\ (\b101 + \o10 + \h10 + (-\h05)) = 24
    /\ M!^+(1) = 11
    /\ M!-.(7) = -7
    /\ TupleFn[<<3, 4>>] = 34
    /\ {<<a, b>> \in {<<1, 2>>, <<2, 2>>} : a = b} = {<<2, 2>>}
    /\ {a + b : <<a, b>> \in {<<1, 2>>}} = {3}
    /\ [<<a, b>> \in {<<1, 2>>} |-> a * b][1, 2] = 2
    /\ (CHOOSE <<a, b>> \in {<<2, 5>>} : a < b) = <<2, 5>>
    /\ (\A <<a, b>> \in {<<1, 2>>} : a < b)
    /\ (\E <<a>> \in {<<9>>} : a = 9)
    /\ Faded # "r"

InvOverride ==
    /\ (-5 = 105)
    /\ ((5 - 2) = 17)
    /\ (5^+ = 55)
    /\ Faded # "r"
====
