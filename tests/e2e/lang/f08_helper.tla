---- MODULE f08_helper ----
EXTENDS Naturals

H(a) == a + 1

LOCAL LocalOp(a) == a + 2

ExportedFromHelper(a) == LocalOp(a)
====
