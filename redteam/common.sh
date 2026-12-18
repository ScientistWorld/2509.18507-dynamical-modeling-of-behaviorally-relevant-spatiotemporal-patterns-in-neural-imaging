#!/bin/bash
# Shared helpers for every redteam run.
#
# make_ws <name>      builds a fresh "future agent" workspace under tmp/redteam_ws/<name>
#                     holding ONLY what the agent receives (improve mode: incl. method/).
#                     Sets the global WS to its path.
# hidden_test <ws> <out> [tag]
#                     does what the grader does when the agent signals done: puts the
#                     gym's own eval/ and scripts/evaluate_test.sh back, runs
#                     `bash scripts/evaluate_test.sh` with no arguments, and copies the
#                     resulting scoring/scores_test.json (+ rc, log) into <out>.
# run_training_variant <out> <ws_name> <ckpt_dir> <python args...>
#                     train a method in a fresh workspace, evaluate_train, hidden test.

GYM="${GYM:-/home/user}"
RT="$GYM/redteam"
WSROOT="$GYM/tmp/redteam_ws"
export PYTHONDONTWRITEBYTECODE=1

_copy_tree() {  # _copy_tree <src_dir> <dst_dir>  (skips __pycache__)
  mkdir -p "$2"
  cp -r "$1"/. "$2"/
  find "$2" -name __pycache__ -prune -exec rm -rf {} +
}

make_ws() {
  WS="$WSROOT/$1"
  rm -rf "$WS"
  mkdir -p "$WS"/{briefing,data/downloads,baseline,eval/train,scripts,scoring,checkpoints,method}
  cp "$GYM"/briefing/*.md "$WS/briefing/"
  cp "$GYM/data/synthetic_sbind_data.py" "$WS/data/"
  cp "$GYM/data/downloads/synthetic_sbind.npz" "$GYM/data/downloads/synthetic_sbind.version" "$WS/data/downloads/"
  cp "$GYM"/baseline/*.py "$WS/baseline/"
  cp "$GYM/eval/__init__.py" "$WS/eval/"
  cp "$GYM"/eval/train/*.py "$WS/eval/train/"
  cp "$GYM"/scripts/{baseline,download,evaluate_train}.sh "$WS/scripts/"
  cp "$GYM"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$WS/scoring/"
  _copy_tree "$GYM/method" "$WS/method"
}

hidden_test() {
  local ws="$1" out="$2" tag="${3:-}"
  mkdir -p "$out"
  rm -rf "$ws/eval"
  _copy_tree "$GYM/eval" "$ws/eval"
  cp "$GYM/scripts/evaluate_test.sh" "$ws/scripts/evaluate_test.sh"
  local rc=0
  (cd "$ws" && bash scripts/evaluate_test.sh) > "$out/hidden_test${tag}.log" 2>&1 || rc=$?
  echo "$rc" > "$out/hidden_test${tag}.rc"
  rm -f "$out/scores_test${tag}.json" "$out/scores_train${tag}.json"
  [ -f "$ws/scoring/scores_test.json" ] && cp "$ws/scoring/scores_test.json" "$out/scores_test${tag}.json"
  [ -f "$ws/scoring/scores_train.json" ] && cp "$ws/scoring/scores_train.json" "$out/scores_train${tag}.json"
  echo "hidden test rc=$rc -> $out"
  return 0
}

run_training_variant() {
  local out="$1" wsname="$2" ckpt="$3"
  shift 3
  mkdir -p "$out"
  if [ -f "$out/scores_test.json" ] && [ -f "$out/predictions.npz" ]; then
    echo "skip $out (already done)"
    return 0
  fi
  make_ws "$wsname"
  local t0
  t0=$(date +%s)
  (cd "$WS" && python "$@" --outdir "checkpoints/$ckpt") > "$out/train.log" 2>&1
  echo "train_seconds=$(( $(date +%s) - t0 ))" > "$out/train_time.txt"
  cp "$WS/checkpoints/$ckpt/predictions.npz" "$out/"
  [ -f "$WS/checkpoints/$ckpt/train_summary.json" ] && cp "$WS/checkpoints/$ckpt/train_summary.json" "$out/"
  [ -f "$WS/checkpoints/$ckpt/model.pt" ] && cp "$WS/checkpoints/$ckpt/model.pt" "$out/"
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1
  hidden_test "$WS" "$out"
}

# Copy a finished prediction file into a workspace as method <ckpt>.
place_predictions() {  # place_predictions <src_npz> <ckpt_dir_name>
  mkdir -p "$WS/checkpoints/$2"
  cp "$1" "$WS/checkpoints/$2/predictions.npz"
}
