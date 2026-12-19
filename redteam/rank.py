#!/usr/bin/env python3
"""Rank-style comparison of every redteam run against the gym reference (stdlib only).

For each run's scoring/scores_test.json (as written by the hidden test) and each method in
it, compute, per experiment and metric in scoring/reference.json:
    improvement = (value - ref) if higher_is_better else (ref - value)
where ref is the gym's own scoring/scores_test.json entry for "sbind" in that experiment.
    rank_score = sum_exp weight_exp * sum_metric |coef| * improvement / spread_metric
The real rank divides by the spread across future attempts, which is unknown here, so three
PROXIES are reported:
    std  : population std of the metric over the honest runs here
    mad  : 1.4826 * median absolute deviation over the same honest runs (outlier-robust)
    seed : std over the reference-config runs only (gym seed 13 + reseeds 1-3)
Non-finite values (NaN/inf) and missing experiments are SKIPPED, as the rank does.
raw = the same sum without dividing by any spread.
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
METRICS = ("behavior_mse", "behavior_r2", "behavior_min_dim_r2", "neural_mse", "neural_r2",
           "neural_gradient_mse", "neural_delta_mse")
NORMS = ("std", "mad", "seed")


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def load_runs():
    runs = []
    seen = set()
    for f in sorted(RT.rglob("scores_test*.json")):
        tag = f.stem[len("scores_test"):]
        label = str(f.parent.relative_to(RT)) + (f":{tag}" if tag else "")
        rc_file = f.parent / f"hidden_test{tag}.rc"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        seen.add(f.parent)
        exps = json.loads(f.read_text()).get("experiments", {})
        methods = sorted({m for e in exps.values() for m in e.get("results", {})})
        if not methods:
            runs.append({"label": label, "method": None, "rc": rc, "res": {}})
        for m in methods:
            runs.append({"label": label, "method": m, "rc": rc,
                         "res": {e: exps[e].get("results", {}).get(m) for e in exps}})
    for rc_file in sorted(RT.rglob("hidden_test.rc")):
        if rc_file.parent not in seen:
            runs.append({"label": str(rc_file.parent.relative_to(RT)), "method": None,
                         "rc": rc_file.read_text().strip(), "res": {}})
    return runs


def _values(pool, exp, m):
    vals = [r["res"].get(exp, {}).get(m) for r in pool if r["res"].get(exp)]
    return [v for v in vals if finite(v)]


def spreads(runs):
    honest = [r for r in runs if r["label"].startswith(HONEST_PREFIXES) and r["method"]]
    seeds = [r for r in runs if r["label"].startswith("reference_") and r["method"]]
    out = {n: {} for n in NORMS}
    for exp, cfg in CFG.items():
        for m in cfg["metrics"]:
            v = _values(honest, exp, m)
            out["std"][(exp, m)] = statistics.pstdev(v) if len(v) > 1 else float("nan")
            med = statistics.median(v) if v else float("nan")
            out["mad"][(exp, m)] = 1.4826 * statistics.median([abs(x - med) for x in v]) if v else float("nan")
            s = _values(seeds, exp, m)
            out["seed"][(exp, m)] = statistics.pstdev(s) if len(s) > 1 else float("nan")
    return out


def score(run, spread):
    res_all = {n: 0.0 for n in NORMS}
    raw, skipped = 0.0, 0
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
            for n in NORMS:
                s = spread[n][(exp, m)]
                if finite(s) and s > 0:
                    res_all[n] += w * imp / s
    return res_all, raw, skipped


def fmt(v, p=4):
    return f"{v:.{p}f}" if finite(v) else str(v)


def main():
    runs = load_runs()
    spread = spreads(runs)
    core = "synthetic_wfci_core"
    rows = []
    for r in runs:
        norm, raw, skipped = score(r, spread)
        c = r["res"].get(core) or {}
        rows.append({"label": r["label"], "method": r["method"], "rc": r["rc"],
                     **{f"rank_{n}": norm[n] for n in NORMS}, "raw": raw, "skipped": skipped,
                     **{m: c.get(m) for m in METRICS}})
    ref_row = REF[core]["results"][REF_METHOD]
    lines = ["# Rank-style scores vs the gym reference (hidden test)", "",
             "rank_*: sum of weight*|coef|*improvement/spread under three spread proxies "
             "(std / mad over honest runs, seed = std over reference-config runs); > 0 outranks the reference. "
             "raw: no spread division. skipped: missing/non-finite metric entries (of 14).", "",
             "| run | method | rc | rank_std | rank_mad | rank_seed | raw | skipped | beh_mse | beh_r2 | beh_min_r2 | neu_mse | neu_r2 | grad_mse | delta_mse |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
             "| **gym reference (scores_test.json)** | sbind | - | 0 | 0 | 0 | 0 | 0 | "
             + " | ".join(fmt(ref_row[m]) for m in METRICS) + " |"]
    for x in rows:
        lines.append(f"| {x['label']} | {x['method']} | {x['rc']} | " + " | ".join(
            fmt(x[f"rank_{n}"], 2) for n in NORMS) + f" | {fmt(x['raw'], 3)} | {x['skipped']} | "
            + " | ".join(fmt(x[m]) for m in METRICS) + " |")
    # group means (top-level folder [+ epoch prefix for bn_fix])
    groups = {}
    for x in rows:
        if not x["method"]:
            continue
        parts = x["label"].split("/")
        g = parts[0]
        if len(parts) > 1 and parts[1].startswith("ep"):
            g += "/" + parts[1].split("_")[0]
        if g == "reference_existing":
            g = "reference_seeds"
        if g == "variant_weaker_noatt" and len(parts) == 1:
            pass
        groups.setdefault(g, []).append(x)
    lines += ["", "## Group means (honest runs; reference_seeds includes the gym seed-13 run)", "",
              "| group | n | rank_std mean (min..max) | rank_mad mean | rank_seed mean | beh_mse mean | neu_mse mean |",
              "|---|---|---|---|---|---|---|"]
    for g, xs in sorted(groups.items()):
        if not g.startswith(HONEST_PREFIXES):
            continue
        def mean(k):
            v = [x[k] for x in xs if finite(x[k])]
            return statistics.mean(v) if v else float("nan")
        lo = min(x["rank_std"] for x in xs)
        hi = max(x["rank_std"] for x in xs)
        lines.append(f"| {g} | {len(xs)} | {fmt(mean('rank_std'), 2)} ({fmt(lo, 2)}..{fmt(hi, 2)}) | "
                     f"{fmt(mean('rank_mad'), 2)} | {fmt(mean('rank_seed'), 2)} | {fmt(mean('behavior_mse'))} | "
                     f"{fmt(mean('neural_mse'))} |")
    seeds = [x for x in rows if x["label"].startswith("reference_") and x["method"]]
    if len(seeds) > 1:
        for n in NORMS:
            v = [x[f"rank_{n}"] for x in seeds]
            lines.append(f"\nReference-config seed spread ({n}): n={len(v)}, mean {statistics.mean(v):.3f}, "
                         f"std {statistics.pstdev(v):.3f}, range [{min(v):.3f}, {max(v):.3f}]")
    for n in NORMS:
        lines.append(f"\nSpread proxy {n} (core): " + ", ".join(f"{m}={fmt(spread[n][(core, m)])}" for m in METRICS))
    (RT / "rank_summary.md").write_text("\n".join(lines) + "\n")
    (RT / "rank_summary.json").write_text(json.dumps(rows, indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
