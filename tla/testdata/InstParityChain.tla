---- MODULE InstParityChain ----
EXTENDS Integers
VARIABLE x

r3k == 99
LeafC == INSTANCE InstParityLeaf WITH m <- r3k, a <- 0

R3Pair(z) == <<1, z>>
R3Apply(F(_), v) == F(v)
HOC(F(_)) == INSTANCE InstParityHO WITH G <- F
HONamed == INSTANCE InstParityHO WITH G <- R3Pair

OuterChain(oy) == INSTANCE InstParityMid WITH b <- oy * 2

Init == x = 0
Next == x' = 1 - x

Inv ==
    /\ x \in {0, 1}
    /\ LeafC!ShadowVal = <<99, 99>>
    /\ OuterChain(5)!LeafCParam(5)!ShadowVal = <<99, 5>>
    /\ HOC(R3Pair)!HOVal = <<1, 41>>
    /\ HOC(R3Pair)!CallG(41) = <<1, 41>>
    /\ HOC(R3Pair)!ApplyLocal(41) = <<1, 41>>
    /\ R3Apply(HONamed!CallG, 41) = <<1, 41>>
    /\ OuterChain(5)!L(1)!ChainVal = 21
    /\ OuterChain(10)!K(99)!ChainVal = 129
    /\ OuterChain(5)!UseMid = 21

OuterCase2(k) == INSTANCE InstParityMid WITH b <- k + 1

R5Inv ==
    /\ x \in {0, 1}
    /\ OuterCase2(5)!ReadLocalK = 100
    /\ OuterCase2(5)!LeafK!ChainVal = 110
    /\ OuterCase2(5)!UseMid = 17
    /\ OuterCase2(5)!LeafCase3!ShadowVal = <<6, 100>>
    /\ OuterCase2(5)!LeafPassK(7)!ShadowVal = <<8, 100>>
=============================================================================
