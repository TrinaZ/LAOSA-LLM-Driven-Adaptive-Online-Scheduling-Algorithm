#!/usr/bin/env python3
"""
r1_offline_eval.py -- offline (no-LLM) evaluation of the trials produced by run_r1_llm.py.

equal_budget (Experiment 1, Hypothesis 1)
  For every logged candidate: certification = laosa.py gate (Empirical-Bernstein margin, tau=0.02,
  validation seed 500+s, n=2000) against the fallback A* (best static rule on the search instances).
  Search effort N_Q = index of the first LLM call that produced a certified candidate
  (0 = certified already in the LLM-free initial EoH population; censored at the budget if none).
  Patience p in {3,5,8,12}: the EoH stopping rule is replayed on the logged search scores, and N_Q is
  censored at the replayed stopping call -> no extra LLM calls are needed.
  Statistics: Kaplan-Meier medians and a log-rank test across tiers (lifelines), cluster = (scene, seed).

wft (Experiment 3, Referee 2)
  Deployed rule (gate as in laosa.py) and all static rules on held-out instances (seed 900+s, n=2000),
  weighted completion time; Beats-Best strict and 1% threshold; same metrics as heldout_regate.py.

Usage: python3 r1_offline_eval.py --pkg <LAOSA dir> --mode equal_budget --trials results_r1/equal_budget_trials.jsonl
       python3 r1_offline_eval.py --pkg <LAOSA dir> --mode wft --trials results_r1/wft_trials.jsonl
"""
import argparse, hashlib, json, math, os, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

TAU, DELTA = 0.02, 0.05
G = {}


def _init(pkg, mode):
    sys.path.insert(0, pkg)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from problems.genomic_scheduling.prob import GenomicScheduling, BASELINES
    G["GS"], G["BL"] = GenomicScheduling, BASELINES
    if mode in ("main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30"):
        try:
            from problems.genomic_scheduling import scenarios30 as S
        except ImportError:
            import scenarios30 as S
        orig = G["GS"]
        G["GS"] = lambda scene, *a, **k: (S.Scenario30Scheduling(scene, *a, **k) if str(scene).startswith("S30_")
                                         else orig(scene, *a, **k))
        G["BL"] = S.BASELINES30
    if mode in ("wft", "spectrum"):
        import run_r1_llm
        run_r1_llm.add_wft_aliases() if mode == "wft" else run_r1_llm.add_objective_aliases()


def _code(c):
    return c if c.strip().startswith("import") else "import math\n" + c


def gate(a, b):
    var_n = max(np.var(a, ddof=1), np.var(b, ddof=1))
    rng = max(a.max() - a.min(), b.max() - b.min())
    lt = math.log(3 / DELTA); n = len(a)
    eps = math.sqrt(2 * var_n * lt / n) + 3 * rng * lt / n
    return bool((a.mean() + eps) <= (1 + TAU) * (b.mean() - eps))


def replay_stop(cands, Q, p):
    """Replay generate_eoh's stopping rule from logged candidates; returns the last call executed."""
    by = defaultdict(list)
    for c in cands:
        if c["search_score"] is not None:
            by[c["call"]].append(c["search_score"])
    best = min(by.get(0, [math.inf]))
    no_imp = 0
    for k in range(1, Q + 1):
        new = by.get(k, [])
        if new and min(new) < best - 1e-6:
            best, no_imp = min(new), 0
        else:
            no_imp += 1
        if no_imp >= p:
            return k
    return Q


def work(args):
    mode, (scene, seed), trials, n = args
    GS, BL = G["GS"], G["BL"]
    search = GS(scene, n_instances=10, n_tasks=20, seed=seed)
    val = GS(scene, n_instances=n, n_tasks=20, seed=500 + seed)
    ho = GS(scene, n_instances=n, n_tasks=20, seed=900 + seed)
    cache = {}

    def sc(P, name, code):
        k = (name, hashlib.md5(code.encode()).hexdigest())
        if k not in cache:
            cache[k] = P.evaluate_with_scores(_code(code))
        return cache[k]

    base_search = {b: sc(search, "s", c)[0] for b, c in BL.items()}
    a_star = min(base_search, key=base_search.get)
    out = []
    for t in trials:
        o = {k: t.get(k) for k in ("run_id", "label", "scene_after", "seed", "incumbent", "change_type", "llm_calls", "llm_calls_logged")}
        o["fallback"] = a_star
        if "error" in t:
            o["error"] = "trial_error"; out.append(o); continue
        fb_val = sc(val, "v", BL[a_star])[1]
        if mode in ("equal_budget", "no_diag", "main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30"):
            Q = t["budget"]["MAX_LLM_CALLS"]
            # search effort: first call k at which the INCUMBENT (best search score among candidates of calls
            # 0..k) passes certification -- the system only ever certifies its incumbent.
            first, inc_code, inc_score = None, None, math.inf
            by_call = defaultdict(list)
            for c in t["candidates"]:
                if c["search_score"] is not None:
                    by_call[c["call"]].append(c)
            o["incumbent_changes"] = 0
            for k in range(0, Q + 1):
                for c in by_call.get(k, []):
                    if c["search_score"] < inc_score:
                        inc_score, inc_code = c["search_score"], c["code"]
                        if k > 0:
                            o["incumbent_changes"] += 1
                if inc_code is None:
                    continue
                m, s_ = sc(val, "v", inc_code)
                if m is not None and gate(s_, fb_val):
                    first = k; break
            o["N_Q"] = first if first is not None else Q
            o["certified_at_call0_no_llm"] = first == 0
            o["event"] = first is not None
            o["Q"] = Q
            for p in (3, 5, 8, 12):
                stop = replay_stop(t["candidates"], Q, min(p, Q))
                o[f"stop_p{p}"] = stop
                o[f"event_p{p}"] = first is not None and first <= stop
                o[f"N_p{p}"] = first if o[f"event_p{p}"] else stop
                # rule the system would deploy had it stopped with patience p (best search score so far)
                pool = [c for c in t["candidates"] if c["call"] <= stop and c["search_score"] is not None]
                if pool:
                    ch = min(pool, key=lambda c: c["search_score"])["code"]
                    mv, sv = sc(val, "v", ch)
                    gp = mv is not None and gate(sv, fb_val)
                    Hp = sc(ho, "h", ch)[0]
                    Hfb = sc(ho, "h", BL[a_star])[0]
                    Hbest = min(sc(ho, "h", c)[0] for c in BL.values())
                    depp = Hp if gp else Hfb
                    o[f"p{p}_gate"], o[f"p{p}_violation"] = gp, depp > (1 + TAU) * Hfb
                    o[f"p{p}_violation_nogov"] = Hp > (1 + TAU) * Hfb
                    o[f"p{p}_bb"], o[f"p{p}_bb_nogov"] = depp < Hbest, Hp < Hbest
                    o[f"p{p}_calls_used"] = stop
        # deployed rule and held-out metrics (both modes)
        cand = t["adapted_code"]
        m_c, s_c = sc(val, "v", cand)
        g = m_c is not None and gate(s_c, fb_val)
        H = {b: sc(ho, "h", c)[0] for b, c in BL.items()}
        Hc = sc(ho, "h", cand)[0]
        dep = Hc if g else H[a_star]
        best_h = min(H.values())
        o.update(gate=g, H_cand=Hc, H_fallback=H[a_star], H_best_static=best_h, H_incumbent=H[t["incumbent"]],
                 H_deployed=dep, violation=dep > (1 + TAU) * H[a_star], violation_nogov=Hc > (1 + TAU) * H[a_star],
                 bb_strict=dep < best_h, bb_1pct=dep < 0.99 * best_h, bb_nogov=Hc < best_h,
                 impr_vs_incumbent=(H[t["incumbent"]] - dep) / H[t["incumbent"]])
        out.append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--mode", choices=["main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30", "equal_budget", "no_diag", "wft", "spectrum"], required=True)
    ap.add_argument("--trials", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outdir", default="results_r1")
    a = ap.parse_args()
    trials = [json.loads(l) for l in open(a.trials) if l.strip()]
    sys.path.insert(0, a.pkg)
    from laosa import LAOSAExperiment
    try:
        from problems.genomic_scheduling import scenarios30 as S30
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import scenarios30 as S30
    for t in trials:
        sa = t["scene_after"]
        t["change_type"] = S30.tier_of(sa[4:]) if str(sa).startswith("S30_") else LAOSAExperiment._infer_change_type(sa)
    groups = defaultdict(list)
    for t in trials:
        groups[(t["scene_after"], t["seed"])].append(t)
    with Pool(a.workers, initializer=_init, initargs=(a.pkg, a.mode)) as p:
        rows = [x for part in p.imap_unordered(work, [(a.mode, k, v, a.n) for k, v in sorted(groups.items())]) for x in part]
    ok = [r for r in rows if "error" not in r]
    S = {"mode": a.mode, "n_trials": len(rows), "n_errors": len(rows) - len(ok), "by_tier": {}}
    key = "change_type" if a.mode in ("equal_budget", "no_diag", "main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30") else "label"
    for grp in sorted({r[key] for r in ok}) + ["ALL"]:
        t = ok if grp == "ALL" else [r for r in ok if r[key] == grp]
        d = {"n": len(t), "violations": int(sum(r["violation"] for r in t)),
             "violations_nogov": int(sum(r["violation_nogov"] for r in t)),
             "bb_strict": int(sum(r["bb_strict"] for r in t)), "bb_1pct": int(sum(r["bb_1pct"] for r in t)),
             "bb_nogov": int(sum(r["bb_nogov"] for r in t)), "gate_pass": int(sum(r["gate"] for r in t)),
             "mean_impr_vs_incumbent": float(np.mean([r["impr_vs_incumbent"] for r in t]))}
        if a.mode in ("equal_budget", "no_diag", "main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30"):
            d["certified_within_Q"] = int(sum(r["event"] for r in t))
            d["certified_at_call0_(no_LLM_needed)"] = int(sum(r["event"] and r["N_Q"] == 0 for r in t))
            d["N_Q_median_events"] = float(np.median([r["N_Q"] for r in t if r["event"]])) if any(r["event"] for r in t) else None
            for p in (3, 5, 8, 12):
                d[f"certified_patience{p}"] = int(sum(r[f"event_p{p}"] for r in t))
                if all(f"p{p}_bb" in r for r in t):
                    d[f"patience{p}"] = {"violations": int(sum(r[f"p{p}_violation"] for r in t)),
                                         "violations_nogov": int(sum(r[f"p{p}_violation_nogov"] for r in t)),
                                         "beats_best": int(sum(r[f"p{p}_bb"] for r in t)),
                                         "beats_best_nogov": int(sum(r[f"p{p}_bb_nogov"] for r in t)),
                                         "gate_pass": int(sum(r[f"p{p}_gate"] for r in t)),
                                         "mean_calls_used": float(np.mean([r[f"p{p}_calls_used"] for r in t]))}
        S["by_tier"][grp] = d
    if a.mode in ("equal_budget", "no_diag", "main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30"):
        try:
            from lifelines import KaplanMeierFitter
            from lifelines.statistics import multivariate_logrank_test
            km = {}
            for tier in ("distributional", "structural", "semantic"):
                t = [r for r in ok if r["change_type"] == tier]
                if not t:
                    continue
                f = KaplanMeierFitter().fit([r["N_Q"] for r in t], [r["event"] for r in t])
                km[tier] = {"median": float(f.median_survival_time_)}
            if len(km) < 2:
                raise ImportError("fewer than two tiers present")
            lr = multivariate_logrank_test([r["N_Q"] for r in ok], [r["change_type"] for r in ok], [r["event"] for r in ok])
            S["kaplan_meier"] = km; S["logrank_p"] = float(lr.p_value)
            S["logrank_note"] = "log-rank treats trials as independent; see cluster note"
        except ImportError:
            S["kaplan_meier"] = S.get("kaplan_meier", "unavailable (lifelines missing or <2 tiers)")
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(rows, open(f"{a.outdir}/{a.mode}_offline_records.json", "w"), indent=1, default=float)
    json.dump(S, open(f"{a.outdir}/{a.mode}_offline_summary.json", "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
