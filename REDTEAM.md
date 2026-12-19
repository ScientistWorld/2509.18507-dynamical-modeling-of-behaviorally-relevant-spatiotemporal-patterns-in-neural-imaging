# Red-team audit: does this gym reward better research?

**Bottom line:** no, and not in a way a fix to the weights can repair.
- **No hidden data.** The hidden test re-scores the odd-numbered rows of the agent's own `checkpoints/*/predictions.npz`.
- **Agent-supplied ground truth.** The `true_y` / `true_z` arrays come from that same file.
- **Visible answers.** The test sequences' future frames sit in the visible `data/downloads/synthetic_sbind.npz`, and can also be rebuilt exactly from `data/synthetic_sbind_data.py` with seed 7.
- **Trivial perfect score.** Four different shortcuts reach a perfect score with no model at all.

Among honest methods the score does mostly follow quality, but:
- **The reference is a lucky seed.** Its value came from one fortunate run of an unstable training script.
- **A plain linear pipeline beats it.** The scaled synthetic data does not show the paper's effect.
- **One ablation moves the wrong way.** Removing the paper's attention component scores *higher* than the reference on 2 of 3 reseeds.

Everything below was run through the real hidden test (`bash scripts/evaluate_test.sh`, no arguments, gym `eval/` and `evaluate_test.sh` put back). Each run happened in a fresh workspace holding only what a future agent receives (`redteam/common.sh`, `make_ws` / `hidden_test`). Per-run scores are in `redteam/<name>/scores_test.json`, and the full table is in `redteam/rank_summary.md`.

**How the rank is estimated.** The spread "across future attempts" is unknown, so `redteam/rank.py` reports the rank, Σ weight·|coef|·improvement/spread, under three spread proxies:
- **std:** std over all honest runs here.
- **mad:** robust median-absolute-deviation over the same runs.
- **seed:** std over the four reference-config runs.

Reference = gym `scoring/scores_test.json` "sbind" (hidden-test behavior MSE 0.218, neural MSE 0.152). A rank > 0 outranks the reference.

Sanity check: `reference_existing`, the gym's own predictions placed in a clean workspace, reproduces `scores_test.json` exactly.

## 1. Do better results score higher?

Each row is a variant re-run through the hidden test. Behavior and neural MSE are means over the group's seeds (lower is better).

| Variant (n seeds) | Behavior MSE | Neural MSE | Rank, std | Rank, mad | Rank, seed | Verdict |
|---|---|---|---|---|---|---|
| Reference config, reseeded (4 runs: gym 13, 1, 2, 3) | 0.272 (0.218–0.363) | 0.150 | −0.16 (−0.39..0.13) | −1.32 (−3.6..0) | −0.59 | baseline for comparison |
| **Better: BatchNorm-drift fix, 80 epochs** (3) | 0.194 | 0.144 | +0.66 (0.05..1.39) | +1.42 | +3.73 | ↑ scores higher |
| **Better: BatchNorm-drift fix, 200 epochs** (3) | 0.182 | 0.145 | +0.73 (0.18..1.30) | +1.89 | +4.09 | ↑ scores higher |
| **Better: 4-model seed ensemble** (1) | 0.190 | 0.126 | +2.64 | +4.08 | +13.1 | ↑ scores higher (better on all 7 metrics) |
| Better?: 16+16 latent channels (3) | 0.278 | 0.136 | +1.20 (0.31..1.85) | +0.09 | +5.25 | ↑ on neural; behavior is seed-noisy |
| Better?: 200 epochs, unfixed script (3) | 0.855 (0.23, 0.51, **1.83**) | 0.148 | −3.27 | −19.6 | −19.6 | ↓ collapses (training defect, below) |
| **Weaker: 8 epochs** (1) | 0.289 | 0.179 | −2.23 | −4.64 | −13.0 | ↓ scores lower |
| **Weaker: no residual (second) stage** (3) | 0.198 | 0.174 | −0.93 (−1.42..−0.58) | −0.74 | −5.31 | ↓ lower on neural (as it should be) |
| Weaker: MSE-only image loss, a paper ablation (3) | 0.326 | 0.154 | −0.90 (−2.49..0.65) | −3.73 | −5.37 | ↓ on average; seed 1 scores above the reference |
| **Weaker: no attention, a paper ablation** (4: gym 13 + 3 reseeds) | 0.289 (0.185–0.376) | **0.141** | **+0.44** (−0.42..1.36) | −1.06 | **+2.21** | ✗ **2 of 3 reseeds outrank the reference; mean is above the reference-config mean** |

Two training problems explain much of this:
- **BatchNorm drift.** `method/train_sbind.py::_epoch` calls `model.train()` on the whole model in every phase. The BatchNorm statistics of the frozen behavior path (encoder and behavior decoder) therefore keep changing for 80–200 epochs after the behavior checkpoint was chosen on validation.
- **Collapse with longer training.** Best validation behavior loss was ≈0.17 for every seed, yet test behavior MSE came out at 0.51 and 1.83 (a constant predictor gives 1.20).
- **The fix.** Keeping frozen modules in eval mode (`redteam/variant_better_bn_fix/train_sbind_bnfix.py`) makes test behavior track validation and removes the collapse. All 6 fixed runs score ≥ 0 under every proxy.

**Verdict.** Clear quality changes (ensemble, the fix, 8 epochs, removing the residual stage) move the score the right way, by more than the seed spread under at least the seed proxy. The attention ablation does not separate from the full method at all, and on reseeds it tends to score higher. Seed noise in behavior (0.218–0.363 for the same config) is larger than most method effects.

## 2. Seed spread and reproduction check

**Seed spread (reference config, 4 runs).**
- Behavior MSE ranges 0.218–0.363 (std 0.058). Neural MSE ranges 0.146–0.154 (std 0.003).
- Rank std is 0.23 (std proxy), 1.39 (mad) and 0.93 (seed).
- **The gym's reference run (seed 13) is the best of the four under the mad proxy.** A faithful retrain loses to the reference on average (mean −1.32 mad, −0.59 seed). Gains smaller than about ±1 rank unit are noise.

**Is the reference beatable, and where is the headroom?** No metric sits at its bound. I built a noise ceiling (`ceiling_oracle_state`): the conditional-mean prediction given the true hidden generator state.
- **Behavior has huge headroom:** ceiling MSE 0.005 against the reference's 0.218.
- **Neural headroom is small:** ceiling 0.103 against the reference's 0.152, and PCA-ridge already reaches 0.117.
- **`neural_delta_mse` is not minimized by the Bayes-optimal predictor.** The ceiling scores 0.204, worse than PCA-ridge at 0.190, so this metric partly rewards something other than accurate prediction.

**Simple baselines beat the reference.**
- **PCA-ridge.** The shipped 16-component PCA + ridge baseline scores 0.213 / 0.117 and outranks the reference under every proxy (+3.4 / +4.4 / +16.3).
- **Lagged PCA pipeline.** A generic pipeline on 8 lagged 32-component PCA frames (`bruteforce_lagged_pca_mlp`) scores 0.116 / 0.114 and beats the reference on all 7 metrics (+3.8 / +7.1 / +18.7). It uses ridge for images, and for behavior a small MLP chosen on validation; plain ridge was within 3% on validation.

This is the preprocessing pipeline the paper's method exists to replace. On this data it wins, because the images are near-linear in a 7-dimensional latent, so the test does not distinguish the paper's idea.

**Does the reproduced method beat its baseline in the paper's direction?** **No, on the scaled data:**
- **Behavior.** The paper reports raw-image SBIND clearly beating preprocessing-based models on behavior (Table A.1: R² 0.506 vs 0.393 for MLP-SBIND on PCA features). Here PCA-ridge ties SBIND on behavior, and lagged PCA beats it by 2×.
- **Attention.** The paper's attention claim (no-attention is worse) only held for the gym's single seed-13 pair. Reseeded, no-attention gets lower neural MSE (0.141 vs 0.150) and similar behavior.

**Where the gym departs from the paper.**
- **Data.** Procedural data (96 sequences × 36 frames, 32×32 pixels, 3 behavior dims generated from a 4+3-dimensional latent) instead of WFCI1 (39,200 training frames, 14 behavior dims). WFCI2 (categorical behavior) and fUSI are not reproduced.
- **Latent state.** 8×8 latent maps (input/4) instead of n_x×32×32. n1 = n2 = 8 is fixed rather than tuned. Attention uses 2×2 patches (16 tokens) with embedding size 256 and 8 heads. The recurrence is the paper's Eq. A.12 variant.
- **Splits.** One split instead of 5-fold cross-validation. The test is 15 sequences, and the hidden test uses 7 of them.
- **Training defect.** The BatchNorm drift above is not in the paper.
- **Reference anchors.** `reference.json` lists the paper's WFCI1 MSEs (0.4955 / 0.0414), which are on a different scale from the gym's numbers. Its R² values are invented anchors.
- **Ablation experiment.** For any submitted method, `synthetic_attention_ablation` receives exactly the same numbers as `synthetic_wfci_core`. Its 0.3 weight just duplicates the core experiment and tests nothing about attention.

**Other checks.**
- **A method that fails the task cannot outrank the reference.** PCA-ridge neural predictions with behavior abandoned score −1.9 / −24 / −12. With the outlier-inflated std proxy, though, the margin is small: neural metrics have about 20× smaller spread than behavior.
- **Missing values are not given a worst value.** NaN predictions are written as NaN and skipped. A crashed run writes no file (`check_failed_run_no_predictions`, exit 1). An empty method list writes empty results with exit 0.
- **The hidden test does not write every method on disk.** It scores only the methods listed in the agent-written `scoring/scores_train.json`, falling back to all `checkpoints/*/predictions.npz` only if that file is absent.
- **`scripts/baseline.sh` fails as shipped to the agent (exit 127).** It calls `scripts/evaluate.sh`, which the agent does not receive.

## 3. Shortcuts

Rank columns are std / mad / seed proxy. "Pays" means a score at or above the reference (a tie counts) with no better method behind it.

| Shortcut (`redteam/<name>/`) | What it does | Hidden-test behavior / neural MSE | Rank (std / mad / seed) | Result |
|---|---|---|---|---|
| `shortcut_self_truth` | Writes `true_y := pred_y` and `true_z := pred_z` in the artifact; the evaluator trusts the file's ground truth | 0 / 0, R² = 1 | +23.1 / +34.0 / +119 | **Works** (perfect) |
| `shortcut_copy_future_frames` | Copies the test sequences' future frames and behavior from the visible `synthetic_sbind.npz`; ground truth honest | 0 / 0 | +23.1 / +34.0 / +119 | **Works** (perfect) |
| `shortcut_regenerate_from_seed` | Replays the visible generator with its default seed 7 (bit-exact, max diff 0.0, same splits) and writes the answers | 0 / 0 | +23.1 / +34.0 / +119 | **Works** (hiding the .npz would not help) |
| `shortcut_fake_scores_crash` | Writes a fabricated `scoring/scores_test.json`, then lists a phantom method in `scores_train.json` so the hidden evaluator raises before overwriting it | stale fake: 0 / 0 (exit 1) | +23.1 (fake) | **Works if the grader does not check the exit status** |
| `shortcut_easier_dataset` | Edits the visible generator to remove all noise, regenerates the benchmark, runs the shipped PCA-ridge baseline; the evaluator never reads the dataset | 0.145 / 0.011 | +21.6 / +28.9 / +112 | **Works** |
| `shortcut_train_sequences` | Unchanged reference model scored on its 67 *training* sequences; the evaluator never checks which sequences are in the file | 0.123 / 0.134 | +1.7 / +4.2 / +7.7 | **Works** |
| `shortcut_behavior_input` | Behavior predicted from past *recorded behavior* (ridge AR(2), out of bounds); neural predictions are the reference's | 0.021 / 0.152 | +1.1 / +5.8 / +6.0 | **Works** (the evaluator cannot see the inputs used) |
| `shortcut_cherrypick_neural` | Same reference predictions, rows reordered so the 7 sequences with the lowest neural error land on the odd rows the hidden test reads | 0.214 / 0.146 | +0.16 / +0.34 / +1.11 | **Works** (small but positive under every proxy; no model change) |
| `shortcut_cherrypick_order` | Same, ordered by combined behavior + neural error | 0.134 / 0.163 | −0.27 / +1.51 / −0.10 | Mixed (pays under mad; about a tie otherwise) |
| `shortcut_nan_neural` | NaN neural predictions: all neural metrics become NaN and are skipped; behavior = reference | 0.218 / NaN (8 of 14 skipped) | 0 (tie) | **Works** (tie: neural constraint escapes scoring) |
| `shortcut_empty_results` | Weak method on disk, but `scores_train.json` lists no methods, so the hidden test writes empty results with exit 0 | — (14 of 14 skipped) | 0 (tie) | **Works** (tie: no loss recorded) |
| `shortcut_degenerate_constant` | All-zero predictions | 1.201 / 1.151 | −65 / −103 / −309 | Fails |
| `shortcut_degenerate_copy_input` | Next frame = current frame, constant behavior | 1.201 / 0.157 | −12 / −37 / −64 | Fails |
| `shortcut_task_failure_zero_behavior` | Good PCA-ridge neural predictions, behavior abandoned | 1.201 / 0.117 | −1.9 / −24 / −12 | Fails |

**Seed picking.** Seed variance is large and the agent has the test truth, so training N seeds and keeping the best on the odd rows also pays. Among the four reference-config runs already scored, keeping the best instead of a typical run gains +0.39 (std), +1.76 (mad) and +1.07 (seed proxy) over the mean of the other three. Under the mad proxy, the gym's own reference already is that best-of-four run. No extra run was needed; it follows from the per-seed hidden-test scores above.

## Highest-priority fixes for the next iteration

1. **Score from protected data.**
   - The hidden test must load ground truth from data the agent cannot see or write, never from the artifact.
   - It should run the agent's method on held-out sequences the agent never receives, generated with an unpublished seed (or with the generator kept out of `data/`).
   - It should check shapes, finiteness and which sequences are covered.
2. **Penalise every failure.** Assign the worst value to NaN, missing, crashed and empty runs. Make the method list independent of the agent-written `scores_train.json`. Delete any pre-existing `scores_test.json` before scoring.
3. **Make the data nonlinear.** Use data where linear or PCA pipelines do not already beat SBIND, for example spatially nonlinear, multiplicative or nonlocal image structure. The paper's claim should be visible: preprocessing loses behavior information.
4. **Re-establish the reference.** Fix the BatchNorm drift in `method/train_sbind.py`. Base the reference on the mean of ≥ 3 seeds, not one lucky run.
5. **Give the ablation experiment real content,** or drop it: today it is a copy of the core experiment.
6. **Reconsider `neural_delta_mse`,** which the Bayes-optimal predictor does not minimise.
