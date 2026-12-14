---- MODULE F6_LetRecTempParam ----
VARIABLE x

Prop == LET RECURSIVE R(_)
            R(a) == IF a THEN R(FALSE) ELSE TRUE
        IN R([](x = 0))
====
