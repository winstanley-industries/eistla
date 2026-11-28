--------------------------- MODULE FastParityR14 ---------------------------
EXTENDS Naturals, Integers, FiniteSets, Sequences, TLC

VARIABLE x

a \oplus b == a + b * 10

Init == x = 0
Next == x' = 1 - x

ConstFalse == FALSE
SpecConstInit == FALSE /\ [][x' = x]_x
SpecFalseNext == (x = 0) /\ [][FALSE]_x
SpecInline == (x = 0) /\ [][x' = (x + 1) % 3]_x

RandC == RandomElement(1..1000000)

InvPrefixAndRand ==
    /\ (x = x)
    /\ +(1, 2) = 3
    /\ \o(<<1>>, <<2>>) = <<1, 2>>
    /\ \cup({1}, {2}) = {1, 2}
    /\ =(1, 1)
    /\ \in(1, {1})
    /\ :>(1, 2)[1] = 2
    /\ @@(:>(1, 2), :>(2, 3))[2] = 3
    /\ ..(1, 3) = {1, 2, 3}
    /\ \oplus(1, 2) = 21
    /\ RandC = RandC
    /\ Cardinality(SUBSET (1..25)) = 33554432
    /\ (SUBSET (1..25)) = (SUBSET (1..25))
    /\ (SUBSET (1..25)) /= (SUBSET (1..26))
    /\ (SUBSET (1..25)) /= (SUBSET {1})
    /\ (SUBSET (1..25)) \subseteq (SUBSET (1..26))
    /\ ~((SUBSET (1..26)) \subseteq (SUBSET (1..25)))
    /\ {1, 2} \in SUBSET (1..25)
    /\ {SUBSET (1..25)} = {SUBSET (1..25)}
    /\ {SUBSET (1..25)} /= {SUBSET (1..26)}

InvSpecInline == x \in {0, 1, 2}

InvValidLazy ==
    /\ (x = x)
    /\ ~(<<>> \in [{1} -> {1}])
    /\ ~(<<>> \in [a : {1}])
    /\ (<<>> \in Seq({1}))
    /\ ~(<<>> \in ({1} \X {2}))
    /\ ~([k \in {2} |-> 1] \in ({1} \X {2}))
    /\ ~([k \in {"b"} |-> 1] \in [a : {1}])

InvBadFuncSet == (x = x) /\ (42 \in [Nat -> {1}])
InvBadRecSet == (x = x) /\ (<<1>> \in [a : {1}])
InvBadSeq == (x = x) /\ ([a |-> 1] \in Seq({1}))
InvBadCross == (x = x) /\ ([a |-> 1] \in ({1} \X {2}))
============================================================================
