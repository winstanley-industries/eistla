----------------------- MODULE LevelExceptAtPrimeBad ------------------------
EXTENDS Naturals
VARIABLE x
Init == x = <<0>>
Next == x' = [x' EXCEPT ![1] = (@)']
============================================================================
