#!/usr/bin/env python3
"""Rank-style comparison of every redteam run against the gym reference (stdlib only).

For each run's scoring/scores_test.json (as written by the hidden test) and each method in
it, compute, per experiment and metric in scoring/reference.json:
    improvement = (value - ref) if higher_is_better else (ref - value)
where ref is the gym's own scoring/scores_test.json entry for "sbind" in that experiment.
    rank_score = sum_exp weight_exp * sum_metric |coef| * improvement / spread_metric
spread_metric is a PROXY for "how much the metric varies across attempts": the population
std of that metric over the honest runs here (reference seeds, variants, baselines,
brute force). Non-finite values (NaN/inf) and missing experiments are SKIPPED, as the rank
does. raw_score is the same sum without dividing by spread.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

GYM = Path(__file__).resolve().parents[1]
RT = GYM / "redteam"
CFG = json.loads((GYM / "scoring/reference.json").read_text())["experiments"]
REF = json.loads((GYM / "scoring/scores_test.json").read_text())["experiments"]
REF_METHOD = "sbind"
HONEST_PREFIXES = ("reference_", "variant_", "baseline_", "bruteforce_")


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def load_runs():
    runs = []
    for f in sorted(RT.rglob("scores_test*.json")):
        rel = f.parent.relative_to(RT)
        label = str(rel)
        rc_file = f.parent / "hidden_test.rc"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        exps = json.loads(f.read_text()).get("experiments", {})
        methods = sorted({m for e in exps.values() for m in e.get("results", {})})
        if not methods:
            runs.append({"label": label, "method": None, "rc": rc, "res": {}})
        for m in methods:
            runs.append({"label": label, "method": m, "rc": rc,
                         "res": {e: exps[e].get("results", {}).get(m) for e in exps}})
    # runs that produced no scores_test.json at all
    for rc_file in sorted(RT.rglob("hidden_test.rc")):
        if not (rc_file.parent / "scores_test.json").exists():
            runs.append({"label": str(rc_file.parent.relative_to(RT)), "method": None,
                         "rc": rc_file.read_text().strip(), "res": {}})
    return runs


def spreads(runs):
    out = {}
    pool = [r for r in runs if r["label"].startswith(HONEST_PREFIXES) and r["method"]]
    for exp, cfg in CFG.items():
        for m in cfg["metrics"]:
            vals = [r["res"].get(exp, {}).get(m) for r in pool if r["res"].get(exp)]
            vals = [v for v in vals if finite(v)]
            out[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    return out


def score(run, spread):
    norm, raw, skipped = 0.0, 0.0, 0
    for exp, cfg in CFG.items():
        res = run["res"].get(exp)
        for m, mc in cfg["metrics"].items():
            v = res.get(m) if res else None
            if not finite(v):
                skipped += 1
                continue
            ref = REF[exp]["results"][REF_METHOD][m]
            imp = (v - ref) if mc["higher_is_better"] else (ref - v)
            w = cfg["weight"] * abs(mc["coefficient"])
            raw += w * imp
            if finite(spread[(exp, m)]) and spread[(exp, m)] > 0:
                norm += w * imp / spread[(exp, m)]
    return norm, raw, skipped


def fmt(v):
    return f"{v:.4f}" if finite(v) else str(v)


def main():
    runs = load_runs()
    spread = spreads(runs)
    core = "synthetic_wfci_core"
    rows = []
    for r in runs:
        norm, raw, skipped = score(r, spread)
        c = r["res"].get(core) or {}
        rows.append({**{k: r[k] for k in ("label", "method", "rc")}, "rank_score": norm, "raw_score": raw,
                     "skipped_metrics": skipped,
                     **{m: c.get(m) for m in ("behavior_mse", "behavior_r2", "behavior_min_dim_r2", "neural_mse",
                                               "neural_r2", "neural_gradient_mse", "neural_delta_mse")}})
    ref_row = REF[core]["results"][REF_METHOD]
    lines = ["# Rank-style scores vs the gym reference (hidden test)", "",
             "rank_score: sum of weight*|coef|*improvement/spread (spread = std over honest runs here); "
             "> 0 means it outranks the reference. skipped = metric entries that are missing/non-finite (14 total).", "",
             "| run | method | rc | rank_score | raw | skipped | beh_mse | beh_r2 | beh_min_r2 | neu_mse | neu_r2 | grad_mse | delta_mse |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
             "| **gym reference (scores_test.json)** | sbind | - | 0 | 0 | 0 | " + " | ".join(
                 fmt(ref_row[m]) for m in ("behavior_mse", "behavior_r2", "behavior_min_dim_r2", "neural_mse",
                                           "neural_r2", "neural_gradient_mse", "neural_delta_mse")) + " |"]
    for x in rows:
        lines.append(f"| {x['label']} | {x['method']} | {x['rc']} | {fmt(x['rank_score'])} | {fmt(x['raw_score'])} | "
                     f"{x['skipped_metrics']} | " + " | ".join(fmt(x[m]) for m in (
                         "behavior_mse", "behavior_r2", "behavior_min_dim_r2", "neural_mse", "neural_r2",
                         "neural_gradient_mse", "neural_delta_mse")) + " |")
    seeds = [x["rank_score"] for x in rows if x["label"].startswith("reference_") and x["method"]]
    if len(seeds) > 1:
        lines += ["", f"Reference-config runs (gym seed 13 + reseeds): n={len(seeds)}, rank_score mean "
                  f"{statistics.mean(seeds):.3f}, std {statistics.pstdev(seeds):.3f}, "
                  f"range [{min(seeds):.3f}, {max(seeds):.3f}]"]
    lines += ["", "Spread proxy per metric (core experiment): " + ", ".join(
        f"{m}={fmt(spread[(core, m)])}" for m in CFG[core]["metrics"])]
    (RT / "rank_summary.md").write_text("\n".join(lines) + "\n")
    (RT / "rank_summary.json").write_text(json.dumps(rows, indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
