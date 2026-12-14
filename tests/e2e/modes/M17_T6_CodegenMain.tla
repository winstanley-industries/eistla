---- MODULE M17_T6_CodegenMain ----
EXTENDS Naturals, M17_T6_CodegenHelper

VARIABLE count

Init == count = 0
Next == count' = NextWrap(count)
Inv == count \in 0..2
====
