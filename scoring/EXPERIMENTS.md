# Experiment Overview

Both experiments are scored on the same hidden test run (`bash scripts/evaluate_test.sh`, 160 hidden trials). Every method sees exactly the same input frames, so the comparisons are paired.

## synthetic_wfci_core (weight 0.7)
Tests whether a system can predict, from raw neural image history alone, both the next behavior sample and the next full neural image. This is the paper's main tradeoff. Behavior decoding should be good (benefit: `behavior_mse`, `behavior_r2`, primary `behavior_mse`). Neural image prediction should stay good too (constraint: `neural_mse`, `neural_r2`), so a system cannot win by keeping only behavior-related activity. Two hard rules apply. A system whose next-frame error is not below that of copying the last frame fails. So does one whose behavior R² is not above zero. A failed system gets worst-case values everywhere.

## synthetic_longrange_context (weight 0.3)
Tests whether a system uses spatial context across the whole image. In fixed target regions (the `longrange_mask` shipped with the data), future activity depends on earlier activity in distant regions of the same frame. Local image history cannot capture that dependence. The experiment scores next-frame prediction inside those regions (`longrange_neural_mse`, primary, and `longrange_neural_r2`). It corresponds to the paper's claim that modeling long-range spatial dependencies improves prediction, which the paper shows with an ablation that removes the long-range component.
