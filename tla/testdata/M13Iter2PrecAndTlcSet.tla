---- MODULE M13Iter2PrecAndTlcSet ----
EXTENDS Naturals, Sequences, TLC
VARIABLE x

a (+) b == <<1, a, b>>
a (-) b == <<2, a, b>>
a ++ b == <<1, a, b>>
a -- b == <<2, a, b>>
F(a, b) == a

ASSUME (1 (+) 2 (-) 3) = (1 (+) (2 (-) 3))
ASSUME (1 ++ 2 -- 3) = (1 ++ (2 -- 3))
ASSUME (1 (+) <<2>> \o <<3>>) = (1 (+) (<<2>> \o <<3>>))
ASSUME (1 (-) 2 (+) 3) = ((1 (-) 2) (+) 3)

Init == x = 0 /\ TLCSet(1, 42)
Next == x' = x
Inv == TLCGet(1) = 42
====
