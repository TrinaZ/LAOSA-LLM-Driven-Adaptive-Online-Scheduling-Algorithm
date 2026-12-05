#!/usr/bin/env python3
"""
confirm_analysis.py -- the pre-registered analysis P1-P7 of PREREGISTRATION_confirm30.md (no LLM).
Inputs (in --dir): confirm30_offline_records.json, confirm30_paired_gate.json, confirm30_h1_paired.json;
--trials confirm30_trials.jsonl (online gate decisions); --nonllm <dir>/nonllm_baseline_rows.json.
Writes <dir>/confirm30_preregistered.json and prints a verdict per endpoint.
"""
import argparse, json
from collections import defaultdict
import numpy as np
from scipy import stats


def cp_hi(k, n):
    return 1.0 if k == n else float(stats.beta.ppf(.975, k + 1, n - k))


def cluster_boot(rows, f, B=5000, seed=1):
    cl = defaultdict(list)
    for r in rows:
        cl[(r["label"], r["seed"])].append(r)
    keys = list(cl); rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys)); v.append(f([x for i in pick for x in cl[keys[i]]]))
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="full"); ap.add_argument("--trials", default="confirm30_trials.jsonl")
    ap.add_argument("--nonllm", default="full_confirm/nonllm_baseline_rows.json")
    a = ap.parse_args()
    R = {r["run_id"]: r for r in json.load(open(f"{a.dir}/confirm30_offline_records.json")) if "error" not in r}
    PG = {r["run_id"]: r for r in json.load(open(f"{a.dir}/confirm30_paired_gate.json"))["rows"]}
    T = {json.loads(l)["run_id"]: json.loads(l) for l in open(a.trials) if l.strip()}
    rows = []
    for k, r in R.items():
        t = T[k]; p = PG.get(k, {})
        online = t.get("deployment_source") == "llm_adapted"
        dep = r["H_cand"] if online else r["H_fallback"]
        rows.append(dict(run_id=k, label=r["label"], seed=r["seed"], tier=r["change_type"], online=online,
                         offline=bool(p.get("Q8_sup_cert", False)), viol=dep > 1.02 * r["H_fallback"],
                         ungov_viol=r["violation_nogov"], bb=dep < r["H_best_static"], gain=1 - dep / r["H_fallback"],
                         gate_test=t.get("gate_test")))
    n = len(rows); out = {"n": n, "gate_tests_seen": sorted({str(r["gate_test"]) for r in rows})}
    k1 = sum(r["viol"] for r in rows)
    out["P1"] = {"violations": k1, "cp95_upper_pct": round(100 * cp_hi(k1, n), 2), "confirmed": k1 <= 3}
    sem = lambda rr: np.mean([r["ungov_viol"] for r in rr if r["tier"] == "semantic"]) - np.mean([r["ungov_viol"] for r in rr if r["tier"] != "semantic"])
    ci = cluster_boot(rows, sem)
    out["P2"] = {"diff_pp": round(100 * float(sem(rows)), 2), "ci95_pp": [round(100 * x, 2) for x in ci], "confirmed": ci[0] > 0}
    g = lambda rr: np.mean([r["gain"] for r in rr]); ci = cluster_boot(rows, g)
    out["P3"] = {"mean_gain_pct": round(100 * float(g(rows)), 3), "ci95_pct": [round(100 * x, 3) for x in ci], "confirmed": ci[0] > 0}
    b = lambda rr: np.mean([r["bb"] for r in rr]); ci = cluster_boot(rows, b)
    out["P4"] = {"beats_best": int(sum(r["bb"] for r in rows)), "pct": round(100 * float(b(rows)), 1),
                 "ci95_pct": [round(100 * x, 1) for x in ci], "overlaps_main_28.3_36.7": ci[0] * 100 <= 36.7 and ci[1] * 100 >= 28.3}
    try:
        NL = {r["run_id"]: r for r in json.load(open(a.nonllm))}
        pr = [(r, NL[r["run_id"]]) for r in rows if r["run_id"] in NL and "linear_es_sup_bb" in NL[r["run_id"]]]
        llm_only = sum(1 for r, q in pr if r["bb"] and not q["linear_es_sup_bb"]); es_only = sum(1 for r, q in pr if q["linear_es_sup_bb"] and not r["bb"])
        p = float(stats.binomtest(min(llm_only, es_only), llm_only + es_only, .5).pvalue) if llm_only + es_only else 1.0
        out["P5"] = {"pairs": len(pr), "llm_bb": int(sum(r["bb"] for r, _ in pr)), "es_bb": int(sum(q["linear_es_sup_bb"] for _, q in pr)),
                     "only_llm": llm_only, "only_es": es_only, "mcnemar_p": p, "confirmed": p < 0.05 and llm_only > es_only}
    except FileNotFoundError:
        out["P5"] = "nonllm_baseline_rows.json not found"
    H = json.load(open(f"{a.dir}/confirm30_h1_paired.json"))["summary"]["sup"]
    med = [H[t]["KM_median"] for t in ("distributional", "structural", "semantic")]
    kw = H["kruskal_wallis_scenario_mean_N"]["p"]
    out["P6"] = {"KM_medians": med, "kw_scenario_mean_N_p": kw, "supported": kw < 0.05 and med[0] <= med[1] <= med[2]}
    agree = sum(r["online"] == r["offline"] for r in rows)
    out["P7"] = {"agreement": agree, "of": n, "pct": round(100 * agree / n, 2), "confirmed": agree / n >= 0.99,
                 "disagreements": [r["run_id"] for r in rows if r["online"] != r["offline"]][:50]}
    json.dump(out, open(f"{a.dir}/confirm30_preregistered.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
