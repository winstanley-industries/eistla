---- MODULE InstParityMid ----
EXTENDS Integers
CONSTANT b
LeafCParam(r3k) == INSTANCE InstParityLeaf WITH r3k <- 99, m <- r3k, a <- 0
L(lx) == INSTANCE InstParityLeaf WITH a <- b + lx, r3k <- 0, m <- 0
K(oy) == INSTANCE InstParityLeaf WITH a <- b + oy, r3k <- 0, m <- 0
UseMid == L(1)!ChainUseVal
k == 100
ReadLocalK == k
LeafK == INSTANCE InstParityLeaf WITH a <- k, r3k <- 0, m <- 0
LeafCase3 == INSTANCE InstParityLeaf WITH r3k <- b, m <- k, a <- 0
LeafPassK(r3k) == INSTANCE InstParityLeaf WITH r3k <- r3k + 1, m <- k, a <- 0
=============================================================================
