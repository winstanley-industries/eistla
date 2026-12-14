---- MODULE F6_CrossDiffCardErr ----
EXTENDS Integers, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == Cardinality(({1} \X {2}) \ {"a"}) = 1
====
