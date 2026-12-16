#!/usr/bin/env python3
"""
adaptive_budget.py -- Memory-safe, multi-core replay of fixed vs. adaptive
LLM call budgets derived from the budget-curve convergence dynamics.
"""
import argparse, json, os, types
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scenarios30 as S
from laosa import _paired_gate

def eval_on_set(code: str, insts, obj: str):
    m = types.ModuleType("ev")
    exec("import math\n" + code, m.__dict__)
    fn = m.priority
    return np.array([S.objective_value(obj, ins["tasks"], S.simulate(ins["tasks"], ins["caps"], fn))
                     for ins in insts], dtype=float)

def _eval_cluster(args):
    sid, seed, cluster_trials, policies = args
    obj = S.scenario_params(sid)["objective"]
    tier = S.tier_of(sid)
    c_insts = S.generate_instance_set(sid, 2000, 1000 + (500 + seed) * 10000)
    h_insts = S.generate_instance_set(sid, 2000, 1000 + (900 + seed) * 10000)

    lib_codes = S.BASELINES30
    lib_cert = {k: eval_on_set(v, c_insts, obj) for k, v in lib_codes.items()}
    lib_hold = {k: eval_on_set(v, h_insts, obj) for k, v in lib_codes.items()}
    best_lib_hold = min(v.mean() for v in lib_hold.values())

    out = {p_name: [] for p_name in policies}
    for r in cluster_trials:
        fb_name = r["best_fixed_baseline"]
        s_fb_cert = lib_cert[fb_name]
        s_fb_hold = lib_hold[fb_name]
        fb_mean = float(s_fb_hold.mean())

        for p_name, bmap in policies.items():
            q_cap = bmap[tier]
            cands = [c for c in r.get("candidates", [])
                     if c.get("call", 0) <= q_cap and c.get("search_score") is not None]
            used_calls = min(q_cap, r.get("llm_calls_logged", q_cap))
            passed = False
            inc_code = None
            if cands:
                inc_code = min(cands, key=lambda x: x["search_score"])["code"]
                s_new_cert = eval_on_set(inc_code, c_insts, obj)
                passed, _, _ = _paired_gate(s_new_cert, s_fb_cert, False, 0.05)

            if passed and inc_code is not None:
                s_dep_hold = eval_on_set(inc_code, h_insts, obj)
            else:
                s_dep_hold = s_fb_hold

            dep_mean = float(s_dep_hold.mean())
            viol = int(dep_mean > 1.02 * fb_mean)
            bb = int(passed and dep_mean < best_lib_hold - 1e-9)
            gain = (1.0 - dep_mean / fb_mean) * 100.0
            out[p_name].append((used_calls, int(passed), bb, viol, gain))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="results_r1/main30_trials.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()

    clusters = {}
    with open(args.trials, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                clusters.setdefault((r["label"], r["seed"]), []).append(r)

    policies = {
        "Uniform_Low (Q=6)":     {"distributional": 6, "structural": 6, "semantic": 6},
        "Adaptive (5/7/8)":      {"distributional": 7, "structural": 8, "semantic": 5},
        "Uniform_Full (Q=8)":    {"distributional": 8, "structural": 8, "semantic": 8},
    }
    tasks = [(sid, seed, trs, policies) for (sid, seed), trs in sorted(clusters.items())]
    agg = {p: [] for p in policies}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_eval_cluster, tasks):
            for p, rows in res.items():
                agg[p].extend(rows)

    print("\n=== Adaptive vs. Fixed Call Budget Replay (960 trials) ===")
    for p, rows in agg.items():
        arr = np.array(rows, dtype=float)
        n = len(arr)
        print(f"{p:22s} | AvgCalls: {arr[:,0].mean():.2f} | Cert: {int(arr[:,1].sum())}/{n} "
              f"| BB: {int(arr[:,2].sum())}/{n} ({arr[:,2].mean()*100:.1f}%) "
              f"| Viol: {int(arr[:,3].sum())} | Gain: {arr[:,4].mean():.3f}%")
