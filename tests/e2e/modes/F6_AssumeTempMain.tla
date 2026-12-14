---- MODULE F6_AssumeTempMain ----
VARIABLE y

I == INSTANCE F6_AssumeTempSub WITH C <- y
Inv == I!Foo
====
