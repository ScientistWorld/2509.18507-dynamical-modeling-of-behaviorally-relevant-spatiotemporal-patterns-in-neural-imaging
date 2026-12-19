# Scientist Constraints

## Data
- Train and select models only on `data/sbind_world.npz` (240 training trials; the 32 validation trials may be used for model selection). Load it with `data/sbind_data.py`.
- Do not add external data.
- Do not read, import, copy or reverse-engineer anything under `eval/test/` (the hidden test and its generator).

## Inference
- A method is scored only through `checkpoints/<name>/predictor.json` and the streaming protocol in `data/stream_protocol.py`.
- At step k a predictor sees the neural frames up to k and must predict frame k+1 and behavior k+1.
- Behavior is never an input, and future frames are not available.
- Predictors must not inspect the evaluator process or change workspace permissions. A predictor that changes `eval/test/` permissions is scored as failed.

## Evaluation
- Do not modify `eval/`, `scripts/evaluate*.sh` or `data/stream_protocol.py`'s wire format.
- The evaluators must keep working for any method and must not import from `method/`.
- Scores come only from the evaluators. Score files written by a method are ignored, and the hidden test deletes `scoring/scores_test.json` before it runs.

## Resources
- Keep the image size (64 x 64), sequence length (48), behavior dimensionality and the train/validation split fixed.
- Improvements should come from modeling or optimization, not from changing the benchmark.

## Compliance Checklist
- [ ] Trained only on the training (and validation) trials of `data/sbind_world.npz`
- [ ] Did not access `eval/test/`
- [ ] Predictor is causal and uses neural frames only
- [ ] Scored with `bash scripts/evaluate_train.sh` / `bash scripts/evaluate_test.sh` unchanged
