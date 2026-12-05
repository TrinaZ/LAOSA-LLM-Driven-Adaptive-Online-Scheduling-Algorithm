#!/usr/bin/env python3
"""
paired_compare.py -- compare two LLM runs trial by trial on (scenario, incumbent, seed) (no LLM).
Used for: defect30 vs main30 (cost of the first-variant-only defect) and pro30 vs main30 (second model).
Requires <dir>/<mode>_offline_records.json and <dir>/<mode>_paired_gate.json for both modes.
Usage: python3 paired_compare.py --dir full --a main30 --b defect30
"""
import argparse, json
from collections import defaultdict
import numpy as np
from scipy import stats


def load(d, mode):
    R = {r["run_id"]: r for r in json.load(open(f"{d}/{mode}_offline_records.json")) if "error" not in r}
    P = {r["run_id"]: r for r in json.load(open(f"{d}/{mode}_paired_gate.json"))["rows"]}
    return {(r["label"], r["incumbent"], r["seed"]): {**r, **{f"pg_{k}": v for k, v in P[i].items()}} for i, r in R.items() if i in P}


def boot(d, B=5000):
    cl = defaultdict(list)
    for x in d:
        cl[(x[0], x[1])].append(x[2])
    keys = list(cl); rng = np.random.default_rng(1); v = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys)); v.append(np.mean([y for i in pick for y in cl[keys[i]]]))
    return [round(100 * float(np.quantile(v, .025)), 3), round(100 * float(np.quantile(v, .975)), 3)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="full"); ap.add_argument("--a", default="main30"); ap.add_argument("--b", required=True)
    a = ap.parse_args()
    A, Bm = load(a.dir, a.a), load(a.dir, a.b); keys = sorted(set(A) & set(Bm)); out = {"n_pairs": len(keys)}
    for tier in ["distributional", "structural", "semantic", "ALL"]:
        ks = [k for k in keys if tier == "ALL" or A[k]["change_type"] == tier]; e = {"n": len(ks)}
        for name, f in [("sup_cert", lambda r: r["pg_Q8_sup_cert"]), ("sup_bb", lambda r: r["pg_Q8_sup_bb"]),
                        ("ni_bb", lambda r: r["pg_Q8_ni_bb"]), ("ungov_bb", lambda r: r["bb_nogov"]),
                        ("ungov_violation", lambda r: r["violation_nogov"]), ("sup_violation", lambda r: r["pg_Q8_sup_violation"])]:
            only_a = sum(1 for k in ks if f(A[k]) and not f(Bm[k])); only_b = sum(1 for k in ks if f(Bm[k]) and not f(A[k]))
            e[name] = {a.a: int(sum(f(A[k]) for k in ks)), a.b: int(sum(f(Bm[k]) for k in ks)), "only_" + a.a: only_a, "only_" + a.b: only_b,
                       "mcnemar_p": float(stats.binomtest(min(only_a, only_b), only_a + only_b, .5).pvalue) if only_a + only_b else 1.0}
        d = [(A[k]["label"], A[k]["seed"], A[k]["pg_Q8_H_gain_vs_fb"] - Bm[k]["pg_Q8_H_gain_vs_fb"]) for k in ks]
        e["ungov_gain_diff_pp"] = {"mean": round(100 * float(np.mean([x[2] for x in d])), 3), "cl95": boot(d),
                                   "wilcoxon_p": float(stats.wilcoxon([x[2] for x in d]).pvalue) if any(x[2] for x in d) else 1.0}
        ca = [len(A[k].get("candidates", [])) for k in ks]
        out[tier] = e
    json.dump(out, open(f"{a.dir}/compare_{a.a}_vs_{a.b}.json", "w"), indent=1)
    print(json.dumps(out["ALL"], indent=1))


if __name__ == "__main__":
    main()
