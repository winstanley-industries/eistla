---- MODULE Pair03_OpsActionLazy ----
EXTENDS Naturals

VARIABLE x, y

a (+) b == (a + b) % \h10
a^+ == a + 1

Init == x = 0 /\ y = \b101

StepA ==
    /\ x < 2
    /\ x' = (x (+) 1)^+ - 1
    /\ y' = LET acc == {a + b : <<a, b>> \in {<<1, 2>>, <<2, 3>>}}
            IN  IF y \in acc THEN 3 ELSE \b101

Reset ==
    /\ x = 2
    /\ x' = 0
    /\ y' = y

Next == StepA \/ Reset

LazyGuard ==
    /\ (IF FALSE THEN (CHOOSE z : TRUE) = 0 ELSE TRUE)
    /\ (IF FALSE THEN (\E z : z = z) ELSE TRUE)

Inv ==
    /\ LazyGuard
    /\ x \in 0..2
    /\ y \in {3, 5}

Spec == Init /\ [][Next]_<<x, y>> /\ WF_<<x, y>>(Next)

Liveness == (x = 0) ~> (x = 2)

====
