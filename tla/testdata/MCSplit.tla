------------------------------ MODULE MCSplit ------------------------------
(* Throwaway spec used only to self-test //tla:defs.bzl.               *)
(* Limits comes from //tla/testdata/lib, Counter from this package.    *)
EXTENDS Naturals, Limits

VARIABLE n

C == INSTANCE Counter WITH Max <- Limit

Spec == C!Spec

TypeOK == InRange(n)
=============================================================================
