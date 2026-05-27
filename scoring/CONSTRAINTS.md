# Scientist Constraints

## Data
Use only the deterministic dataset produced by `data/synthetic_sbind_data.py` for `synthetic_wfci_core`. Do not add external neural data, regenerate the benchmark with different seeds, or train on validation/test sequences.

## Evaluation
The artifact format must remain `pred_y`, `true_y`, `pred_z`, and `true_z` in a `.npz` file. `scripts/evaluate.sh` must remain method-independent and must not import from `method/`.

## Resources
Keep the input image size, sequence length, train/validation/test split, and default training data volume fixed for the scored experiment. Improvements should come from modeling or optimization, not from changing the benchmark scale.

## Compliance Checklist
- [ ] Used the default `data/downloads/synthetic_sbind.npz` split
- [ ] Did not train on validation or test sequences
- [ ] Wrote predictions in the required `.npz` artifact format
- [ ] Ran `bash scripts/evaluate.sh` without importing from `method/`
