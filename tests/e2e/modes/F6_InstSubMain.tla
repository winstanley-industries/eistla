---- MODULE F6_InstSubMain ----
VARIABLE y

I == INSTANCE F6_InstSubProof WITH C <- y
Inv == I!Foo = 0
====
