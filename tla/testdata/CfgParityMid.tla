---------------------------- MODULE CfgParityMid ----------------------------
EXTENDS Integers, CfgParityBase
S == INSTANCE CfgParitySub
MidOp == 5
MidUseA == S!InternalA
MidUseB == S!InternalB
MidBaseUse == BaseA + 100
=============================================================================
