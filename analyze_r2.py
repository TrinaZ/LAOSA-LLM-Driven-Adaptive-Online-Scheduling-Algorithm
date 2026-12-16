#!/usr/bin/env python3
"""
analyze_r2.py -- Summarize R2 experiments (pro30, taillard200, fab30_state, main30_state)
with exact Clopper-Pearson upper bounds and cluster-bootstrap 95% CIs ready for LaTeX.
"""
import json, math, os
import numpy as np

def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if k == 0:
        return (1.0 - (alpha) ** (1.0 / n)) * 100.0
    return 0.0

def cluster_boot_ci(clusters: dict, n_boot: int = 5000, seed: int = 42):
    rng = np.random.RandomState(seed)
    keys = list(clusters.keys())
    m = len(keys)
    means = []
    for _ in range(n_boot):
        idx = rng.randint(0, m, size=m)
        vals = [v for i in idx for v in clusters[keys[i]]]
        means.append(np.mean(vals))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def summarize_laosa_jsonl(path: str, title: str):
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found yet.")
        return
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip() and "error" not in json.loads(l)]
    n = len(rows)
    if not n:
        return

    cert = sum(1 for r in rows if r.get("gate_passed"))
    bb_gov = sum(1 for r in rows if r.get("beats_best_baseline"))
    viol_gov = sum(1 for r in rows if r.get("deployed_makespan", 0) > 1.02 * r.get("best_fixed_makespan", 1e9))
    viol_ungov = sum(1 for r in rows if r.get("adapted_makespan", 0) > 1.02 * r.get("best_fixed_makespan", 1e9))
    bb_ungov = sum(1 for r in rows if r.get("adapted_makespan", 0) < r.get("best_fixed_makespan", 0) - 1e-9)

    gains_gov, gains_ungov = [], []
    cl_gain, cl_bb = {}, {}
    for r in rows:
        fb = r["best_fixed_makespan"]
        dep = r["deployed_makespan"]
        raw = r["adapted_makespan"]
        g_gov = (1.0 - dep / fb) * 100.0
        g_raw = (1.0 - raw / fb) * 100.0
        gains_gov.append(g_gov)
        gains_ungov.append(g_raw)
        cid = (r["label"], r["seed"])
        cl_gain.setdefault(cid, []).append(g_gov)
        cl_bb.setdefault(cid, []).append(100.0 if r.get("beats_best_baseline") else 0.0)

    g_lo, g_hi = cluster_boot_ci(cl_gain)
    b_lo, b_hi = cluster_boot_ci(cl_bb)
    ub95 = clopper_pearson_upper(viol_gov, n)

    print(f"\n=== {title} (n={n} valid trials) ===")
    print(f"  Ungoverned | Viol: {viol_ungov}/{n} ({viol_ungov/n*100:.1f}%) | BB: {bb_ungov}/{n} ({bb_ungov/n*100:.1f}%) | Gain: {np.mean(gains_ungov):.2f}%")
    print(f"  Governed   | Cert: {cert}/{n} ({cert/n*100:.1f}%) | Viol: {viol_gov}/{n} (95% UB: {ub95:.2f}%)")
    print(f"             | BB  : {bb_gov}/{n} ({bb_gov/n*100:.1f}% [{b_lo:.1f}, {b_hi:.1f}])")
    print(f"             | Gain: {np.mean(gains_gov):.2f}% [{g_lo:.2f}, {g_hi:.2f}]")

if __name__ == "__main__":
    summarize_laosa_jsonl("results_r2/pro30_trials.jsonl", "Second Model (deepseek-v4-pro, 240 trials)")
    summarize_laosa_jsonl("results_r2/fab30_trials.jsonl", "State-Aware Wafer Fab (fab30, 720 trials)")
    summarize_laosa_jsonl("results_r2/main30_trials.jsonl", "State-Aware WGS Pipeline (main30, 960 trials)")
    if os.path.exists("results_r2/taillard200_trials.jsonl"):
        from run_taillard_r2 import summarize
        summarize("results_r2/taillard200_trials.jsonl")
