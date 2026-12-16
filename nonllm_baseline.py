#!/usr/bin/env python3
"""
nonllm_baseline.py -- non-LLM rule-search baselines with the SAME evaluation budget as the LLM search, run
through the identical pipeline (no LLM).

For every main30 trial (scenario, incumbent, seed) the baseline evaluates exactly as many candidate rules on the
trial's 10 generation instances as the LLM trial did, keeps the best by generation fitness, and then applies the
paper's paired certification (superiority / non-inferiority) on the 2,000 certification instances and the held-out
evaluation on 2,000 held-out instances, against the same fallback.

  B1 'template'  random search over the EoH template family (laosa._EOH_TEMPLATES, random parameters) -- the same
                 family from which the LLM search draws its initial population.
  B2 'linear_es' (1+1)-evolution strategy over linear priority rules  w . phi(task)  using all task attributes the
                 LLM is told about (scaled), sigma = 0.3 with the 1/5 success rule; start = best of 5 random w.

Usage: python3 nonllm_baseline.py --pkg <LAOSA dir> [--workers 4] [--smoke]
Writes <outdir>/nonllm_baseline_rows.json and _summary.json.
"""
import argparse, hashlib, json, math, os, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1_offline_eval as E
from paired_gate import ucb

FEATS = [("task.estimated_runtime", 10.0), ("task.deadline", 100.0), ("task.release_time", 100.0),
         ("task.downstream_work", 50.0), ("task.weight", 1.0), ("task.resource_need", 16.0),
         ("getattr(task,'mem_need',0)", 32.0), ("getattr(task,'gpu_need',0)", 1.0), ("getattr(task,'n_successors',0)", 1.0),
         ("getattr(task,'stage',0)", 1.0), ("{'A':3.0,'B':1.0,'C':0.5}.get(getattr(task,'zone','B'),1.0)", 1.0)]


def lin_code(w):
    terms = " + ".join(f"({w[i]:.4f})*({f})/{s}" for i, (f, s) in enumerate(FEATS))
    return f"def priority(task):\n    return {terms}\n"


def template_code(rng):
    import laosa
    return laosa._sample_eoh_seeds(rng, 1)[0]


def work(args):
    (scene, seed), items, n = args
    GS, BL = E.G["GS"], E.G["BL"]
    gen = GS(scene, n_instances=10, n_tasks=20, seed=seed)
    val = GS(scene, n_instances=n, n_tasks=20, seed=500 + seed)
    ho = GS(scene, n_instances=n, n_tasks=20, seed=900 + seed)
    cache = {}

    def sc(P, nm, code):
        k = (nm, hashlib.md5(code.encode()).hexdigest())
        if k not in cache:
            cache[k] = P.evaluate_with_scores(E._code(code))
        return cache[k]

    def fit(code):
        m = sc(gen, "g", code)[0]
        return math.inf if m is None or not np.isfinite(m) else m

    out = []
    for t, rec in items:
        budget = len(t["candidates"])
        fb = rec["fallback"]; fbv = sc(val, "v", BL[fb])[1]; fbh = sc(ho, "h", BL[fb])[1]
        Hbest = min(sc(ho, "h", c)[0] for c in BL.values())
        seed_int = int(hashlib.md5(t["run_id"].encode()).hexdigest()[:8], 16)
        res = {"run_id": t["run_id"], "label": t["label"], "seed": t["seed"], "change_type": rec["change_type"], "budget": budget}
        # B1 template random search
        rng = np.random.default_rng(seed_int)
        cands = [template_code(rng) for _ in range(budget)]
        b1 = min(cands, key=fit)
        # B2 (1+1)-ES on linear rules
        rng = np.random.default_rng(seed_int + 1)
        W = [rng.normal(0, 1, len(FEATS)) for _ in range(5)]
        F = [fit(lin_code(w)) for w in W]
        w, f = W[int(np.argmin(F))], min(F); sigma = 0.3; used = 5; succ = []
        while used < budget:
            w2 = w + sigma * rng.normal(0, 1, len(FEATS)); f2 = fit(lin_code(w2)); used += 1
            ok = f2 < f; succ.append(ok)
            if ok:
                w, f = w2, f2
            if len(succ) >= 5:
                sigma *= 1.5 if np.mean(succ[-5:]) > 0.2 else 0.82
        b2 = lin_code(w)
        for tag, code in (("template", b1), ("linear_es", b2)):
            cv = sc(val, "v", code)[1]; ch = sc(ho, "h", code)
            if cv is None or ch[1] is None:
                res[f"{tag}_error"] = True; continue
            u = ucb(cv / np.maximum(fbv, 1e-9))
            res[f"{tag}_gen_fit_vs_fb"] = float(fit(code) / sc(gen, "g", BL[fb])[0])
            res[f"{tag}_ucb"] = u
            res[f"{tag}_H_gain_vs_fb"] = float(1 - ch[1].mean() / fbh.mean())
            res[f"{tag}_bb_nogov"] = bool(ch[1].mean() < Hbest)
            res[f"{tag}_violation_nogov"] = bool(ch[1].mean() > 1.02 * fbh.mean())
            for nm, thr in (("sup", 1.0), ("ni", 1.02)):
                g = u <= thr; dep = ch[1].mean() if g else fbh.mean()
                res[f"{tag}_{nm}_cert"] = bool(g)
                res[f"{tag}_{nm}_bb"] = bool(dep < Hbest)
                res[f"{tag}_{nm}_violation"] = bool(dep > 1.02 * fbh.mean())
                res[f"{tag}_{nm}_gain_vs_fb"] = float(1 - dep / fbh.mean())
        out.append(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True); ap.add_argument("--trials", default="/home/claude/r1data/main30_trials.jsonl")
    ap.add_argument("--records", default="/home/claude/r1data/eval/full/main30_offline_records.json")
    ap.add_argument("--outdir", default="/home/claude/r1data/eval/full"); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    trials = {json.loads(l)["run_id"]: json.loads(l) for l in open(a.trials) if l.strip()}
    recs = [r for r in json.load(open(a.records)) if "error" not in r]
    groups = defaultdict(list)
    for r in recs:
        t = trials[r["run_id"]]; groups[(t["scene_after"], t["seed"])].append((t, r))
    keys = sorted(groups)
    if a.smoke:
        keys = keys[:2]; a.n = 200
    with Pool(a.workers, initializer=E._init, initargs=(a.pkg, "main30")) as p:
        rows = [x for part in p.imap_unordered(work, [(k, groups[k], a.n) for k in keys]) for x in part]
    tag = "_smoke" if a.smoke else ""
    json.dump(rows, open(f"{a.outdir}/nonllm_baseline_rows{tag}.json", "w"))
    S = {}
    for tier in ["distributional", "structural", "semantic", "ALL"]:
        rr = rows if tier == "ALL" else [r for r in rows if r["change_type"] == tier]
        d = {"n": len(rr)}
        for g in ("template", "linear_es"):
            ok = [r for r in rr if f"{g}_ucb" in r]
            d[g] = {"n_ok": len(ok),
                    "ungov_bb": int(sum(r[f"{g}_bb_nogov"] for r in ok)), "ungov_violation": int(sum(r[f"{g}_violation_nogov"] for r in ok)),
                    "ungov_gain_pct": round(100 * float(np.mean([r[f"{g}_H_gain_vs_fb"] for r in ok])), 3),
                    **{f"{nm}_{k}": int(sum(r[f"{g}_{nm}_{k}"] for r in ok)) for nm in ("sup", "ni") for k in ("cert", "bb", "violation")},
                    "sup_gain_pct": round(100 * float(np.mean([r[f"{g}_sup_gain_vs_fb"] for r in ok])), 3)}
        S[tier] = d
    json.dump(S, open(f"{a.outdir}/nonllm_baseline_summary{tag}.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
