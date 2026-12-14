---- MODULE M221SequencesExtBitwise ----
EXTENDS Integers, Sequences, SequencesExt, Bitwise

VARIABLE step

Init == step = 0
Next == step < 2 /\ step' = step + 1

Inv ==
    /\ Cons(1, <<2, 3>>) = <<1, 2, 3>>
    /\ Snoc(3, <<1, 2>>) = <<1, 2, 3>>
    /\ Front(<<1, 2, 3>>) = <<1, 2>>
    /\ Last(<<1, 2, 3>>) = 3
    /\ Contains(<<1, 2, 3>>, 2)
    /\ ~Contains(<<1, 2>>, 5)
    /\ SelectInSubSeq(<<1>>, 3, 2, LAMBDA x : TRUE) = 0
    /\ SelectLastInSeq(<<1, 2, 1>>, LAMBDA x : x = 1) = 3
    /\ SelectLastInSubSeq(<<1, 2, 1>>, 1, 2, LAMBDA x : x = 1) = 1
    /\ RemoveFirst(<<1, 2, 1>>, 1) = <<2, 1>>
    /\ RemoveFirstMatch(<<1, 2, 3>>, LAMBDA x : x > 1) = <<1, 3>>
    /\ IsPrefix(<<1, 2>>, <<1, 2, 3>>)
    /\ IsStrictPrefix(<<1, 2>>, <<1, 2, 3>>)
    /\ IsSuffix(<<2, 3>>, <<1, 2, 3>>)
    /\ IsStrictSuffix(<<2, 3>>, <<1, 2, 3>>)
    /\ LongestCommonPrefix({<<1, 2, 3>>, <<1, 2, 4>>}) = <<1, 2>>
    /\ FlattenSeq(<< <<1>>, <<2, 3>> >>) = <<1, 2, 3>>
    /\ FoldLeft(LAMBDA a, b : a * 10 + b, 0, <<1, 2, 3>>) = 123
    /\ FoldRight(LAMBDA x, a : a * 10 + x, <<1, 2>>, 0) = 21
    /\ ReplaceFirstSubSeq(<<9>>, <<1>>, <<1, 2, 1>>) = <<9, 2, 1>>
    /\ ReplaceAllSubSeqs(<<9>>, <<1>>, <<1, 2, 1>>) = <<9, 2, 9>>
    /\ <<1, 2>> \in SubSeqs(<<1, 2, 3>>)
    /\ <<2, 3>> \in Suffixes(<<1, 2, 3>>)
    /\ FoldLeftDomain(LAMBDA a, i : a + i, 0, <<10, 20, 30>>) = 6
    /\ FoldRightDomain(LAMBDA i, a : a * 10 + i, <<10, 20>>, 0) = 21
    /\ SetToSeqs({}) = {<<>>}
    /\ SetToSeqs({5}) = {<<5>>}
    /\ SetToSeqs({"a", "b"}) = {<<"a", "b">>, <<"b", "a">>}
    /\ SetToAllKPermutations({}) = {<<>>}
    /\ SetToAllKPermutations({"a", "b"}) = {<<>>, <<"a">>, <<"b">>, <<"a", "b">>, <<"b", "a">>}
    /\ Interleave(<<>>, <<>>) = <<>>
    /\ Interleave(<<1, 3>>, <<2, 4>>) = <<<<1>>, <<2>>, <<3>>, <<4>>>>
    /\ step \in 0..2
====
