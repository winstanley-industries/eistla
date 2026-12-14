---- MODULE F6_PassByDefBase ----
CONSTANT C
Foo == C
THEOREM T == [](C = 0) BY DEF Foo
====
