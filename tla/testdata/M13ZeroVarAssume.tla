---- MODULE M13ZeroVarAssume ----
EXTENDS Naturals
Faded == CHOOSE c : c \notin {1, 2}
ASSUME 2 + 2 = 4 /\ Faded # 1
ConstInv == 1 < 2
====
