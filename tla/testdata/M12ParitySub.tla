---- MODULE M12ParitySub ----
EXTENDS Naturals
CONSTANT K
ASSUME SubAsm == K \in Nat
AXIOM SubAx == K = K
THEOREM SubThm == 1 = 1
  PROOF OBVIOUS
Val(z) == K + z
====
