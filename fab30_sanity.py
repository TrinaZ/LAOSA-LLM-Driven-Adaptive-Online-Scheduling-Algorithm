#!/usr/bin/env python3
"""fab30_sanity.py -- checks of fab30.py (no LLM): feasibility of every schedule, determinism, and a per-scenario
table (best library rule, rule spread, change of the incumbents' cost vs the baseline scene, instance size)."""
import json, sys, time
import numpy as np
sys.path.insert(0, "."); import fab30 as F
N = 100
fns = {k: F._fn(c) for k, c in F.BASELINES_FAB.items()}
# feasibility + determinism
bad = 0
for sid in ["FB"] + F.FAB_IDS:
    p = F.scenario_params(sid)
    for i in range(20):
        tasks, env = F.generate_instance(p, 5000 + i)
        for k, f in fns.items():
            sc = F.simulate(tasks, env, f)
            assert len(sc) == len(tasks), (sid, k, "unscheduled tasks")
            pr = F.check_schedule(tasks, env, sc)
            bad += len(pr)
            if pr: print("INFEASIBLE", sid, k, pr[:3])
    t2, e2 = F.generate_instance(p, 5000)
    assert F.simulate(t2, e2, fns["SPT"]) == F.simulate(*F.generate_instance(p, 5000), fns["SPT"])
print("feasibility problems:", bad)
base = {}
rows = []
t0 = time.time()
for sid in ["FB"] + F.FAB_IDS:
    p = F.scenario_params(sid)
    insts = [F.generate_instance(p, 1000 + i) for i in range(N)]
    obj = p["objective"]
    v = {k: float(np.mean([F.objective_value(obj, t, F.simulate(t, e, f)) for t, e in insts])) for k, f in fns.items()}
    cyc = {k: float(np.mean([F.objective_value("cycle", t, F.simulate(t, e, f)) for t, e in insts])) for k, f in fns.items()}
    if sid == "FB":
        base = cyc
    best = min(v, key=v.get)
    rows.append(dict(sid=sid, tier=F.tier_of(sid) if sid != "FB" else "-", objective=obj, best=best,
                     spread_pct=round(100 * (max(v.values()) / min(v.values()) - 1), 1),
                     cycle_change_pct={k: round(100 * (cyc[k] / base[k] - 1), 1) for k in F.INCUMBENTS_FAB},
                     n_tasks=round(float(np.mean([len(t) for t, _ in insts])), 1),
                     values={k: round(x, 2) for k, x in v.items()}))
    print(sid, obj, "best", best, "spread", rows[-1]["spread_pct"], "cycle chg", rows[-1]["cycle_change_pct"], "tasks", rows[-1]["n_tasks"], flush=True)
print("seconds", round(time.time() - t0, 1))
json.dump(rows, open("results_r1/fab30_sanity.json", "w"), indent=1)
