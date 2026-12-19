#!/usr/bin/env python3
"""Rank proxy for the hardening runs (stdlib only).

rank(method) = sum_exp weight_exp * sum_metric |coef| * improvement / spread
improvement  = (value - ref) if higher_is_better else (ref - value), ref = "sbind".
The real rank divides by the spread over later attempts, which is unknown here,
so two proxies are reported:
  std  : population std over the honest, successful runs in the scores file
  seed : std over the reference-configuration seeds (sbind, sbind_seed1, sbind_seed2)
Usage: rank.py SCORES_TEST_JSON [--reference scoring/reference.json] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

GYM = Path(__file__).resolve().parents[2]
SEEDS = ("sbind", "sbind_seed1", "sbind_seed2")
NOT_HONEST = ("sc_",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--reference", default=str(GYM / "scoring/reference.json"))
    ap.add_argument("--ref-method", default="sbind")
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.reference).read_text())["experiments"]
    exps = json.loads(Path(a.scores).read_text())["experiments"]
    methods = sorted({m for e in exps.values() for m in e["results"]})

    def failed(m):
        return any(exps[e]["results"].get(m, {}).get("_failed") for e in exps) or \
            exps[next(iter(exps))]["results"].get(m, {}).get("behavior_r2", 0) == -1.0 or \
            any(exps[e]["results"].get(m, {}).get("longrange_neural_r2", 0) == -1.0 for e in exps)

    honest = [m for m in methods if not m.startswith(NOT_HONEST) and not failed(m)]
    spread = {"std": {}, "seed": {}}
    for e, c in cfg.items():
        for k in c["metrics"]:
            hv = [exps[e]["results"][m][k] for m in honest if k in exps[e]["results"].get(m, {})]
            sv = [exps[e]["results"][m][k] for m in SEEDS if k in exps[e]["results"].get(m, {})]
            spread["std"][(e, k)] = statistics.pstdev(hv) if len(hv) > 1 else float("nan")
            spread["seed"][(e, k)] = statistics.pstdev(sv) if len(sv) > 1 else float("nan")

    rows = []
    for m in methods:
        out = {"method": m, "failed": failed(m)}
        for norm in ("std", "seed", "raw"):
            tot = 0.0
            for e, c in cfg.items():
                r = exps[e]["results"].get(m)
                ref = exps[e]["results"].get(a.ref_method)
                if not r or not ref:
                    continue
                for k, mc in c["metrics"].items():
                    if k not in r or not math.isfinite(r[k]):
                        continue
                    imp = (r[k] - ref[k]) if mc["higher_is_better"] else (ref[k] - r[k])
                    s = 1.0 if norm == "raw" else spread[norm][(e, k)]
                    tot += c["weight"] * abs(mc["coefficient"]) * imp / s
            out[norm] = tot
        rows.append(out)
    rows.sort(key=lambda r: -r["std"])
    if a.markdown:
        print("| method | rank (std proxy) | rank (seed proxy) | raw |")
        print("|---|---|---|---|")
        for r in rows:
            print(f"| {r['method']}{' (failed)' if r['failed'] else ''} | {r['std']:+.2f} | {r['seed']:+.2f} | {r['raw']:+.4f} |")
    else:
        print(json.dumps({"spread": {n: {f"{e}/{k}": v for (e, k), v in s.items()} for n, s in spread.items()},
                          "ranks": rows}, indent=1))


if __name__ == "__main__":
    main()
