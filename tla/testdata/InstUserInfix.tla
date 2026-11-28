--------------------------- MODULE InstUserInfix ----------------------------
EXTENDS Naturals
VARIABLE x

MyPlus(a, b) == a + b
MySub(a, b) == a - b

S == INSTANCE InstUserInfixSub WITH \oplus <- MyPlus, -- <- MySub

Init == x = S!Comb(3, 4)
Next == x' = x
Inv == x = 6
============================================================================
