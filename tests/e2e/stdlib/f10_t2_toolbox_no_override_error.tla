---- MODULE f10_t2_toolbox_no_override_error ----
EXTENDS Toolbox

VARIABLE x

Init == x = _TEPosition

Next == UNCHANGED x

Inv == TRUE
====
