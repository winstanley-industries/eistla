---- MODULE M41AotParity ----
EXTENDS Naturals, Sequences, FiniteSets, TLC
CONSTANT DomC, Atoms
VARIABLE x, y, a

Fact[n \in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
FSub[s \in SUBSET Nat] == Cardinality(s)
FEven[n \in {k \in Nat : k % 2 = 0}] == n + 1
FLargeFilter[n \in {k \in 1..2000000 : k < 5}] == n * 2
FDiff[n \in Nat \ {0}] == n + 3
FFuncSet[f \in [{1} -> {2}]] == f[1]
FIndirDom[n \in DomC] == n + 1
FDomLazy[k \in DOMAIN FDiff] == FDiff[k] + 1

ASSUME Fact[4] = 24
ASSUME FSub[{1, 2}] = 2
ASSUME FEven[4] = 5
ASSUME FLargeFilter[3] = 6
ASSUME FDiff[5] = 8
ASSUME FFuncSet[[i \in {1} |-> 2]] = 2
ASSUME FIndirDom[7] = 8
ASSUME FDomLazy[5] = 9

vars == <<x, y, a>>

Init ==
    /\ x = 0
    /\ y = 0
    /\ a \in Atoms

IncX == x < 2 /\ x' = x + 1 /\ y' = y /\ a' = a
KeepY == x = 2 /\ y < 1 /\ y' = y + 1 /\ UNCHANGED <<x, a>>
LoopZero == x = 2 /\ y = 1 /\ x' = 0 /\ y' = 0 /\ a' = a

Next ==
    \/ IncX
    \/ KeepY
    \/ LoopZero

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

InvOk ==
    /\ ENABLED Next
    /\ x \in 0..2
    /\ y \in 0..1
    /\ IF x = 1 THEN Fact[x] = 1 ELSE Fact[x] <= 2
    /\ FEven[2 * x] = 2 * x + 1
    /\ FDiff[x + 1] = x + 4

InvCont == x < 2

MyView == <<x, y>>
MyConstraint == x <= 2 /\ y <= 1
MyPost == TLCGet("distinct") >= 3
Perms == Permutations(Atoms)

LivePass == []<>(x = 2)
LiveFail == <>[](x = 0)
====
