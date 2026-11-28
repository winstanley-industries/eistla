------------------------ MODULE HoLetLambdaArgBad ---------------------------
VARIABLE x
App(F(_), a) == F(a)
Init == x = 0
Next == App(LET c == 1 IN LAMBDA p : p' = c, x')
=============================================================================
