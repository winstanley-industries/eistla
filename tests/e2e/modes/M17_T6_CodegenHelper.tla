---- MODULE M17_T6_CodegenHelper ----
EXTENDS Naturals

BoundVal == 3
NextWrap(v) == (v + 1) % BoundVal
====
