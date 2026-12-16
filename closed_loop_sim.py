#!/usr/bin/env python3
"""
closed_loop_sim.py -- End-to-end dynamic stream simulation (T=2000 windows)
validating Theorem 1 (adaptation regret decomposition) and Proposition 1
(cost-risk oversight allocation + post-deployment rollback).
"""
import argparse, json, math, types
import numpy as np
import scenarios30 as S

def compile_fn(code: str):
    m = types.ModuleType("cand")
    exec("import math\n" + code, m.__dict__)
    return m.priority

def eval_window(sid: str, seed: int, fn):
    p = S.scenario_params(sid)
    tasks, caps = S.generate_instance(p, seed)
    sc = S.simulate(tasks, caps, fn)
    return S.objective_value(p["objective"], tasks, sc)

def load_trial_pool(trials_path: str):
    """Load real n=2000 certified & ungoverned outcomes per scenario from main30."""
    by_scen = {}
    with open(trials_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r.get("label")
            if sid:
                by_scen.setdefault(sid, []).append({
                    "ungov_code": r["adapted_code"],
                    "cert_passed": bool(r["gate_passed"]),
                    "fb_name": r["best_fixed_baseline"],
                })
    return by_scen

def simulate_stream(by_scen, stream_seed: int, policy_mode: str,
                    T: int = 2000, misdiag_rate: float = 0.20):
    rng = np.random.RandomState(stream_seed)
    phases = [
        (0, "B30"),
        (300, rng.choice(["D1", "D2", "D4", "D5"])),
        (650, rng.choice(["S1", "S3", "S4", "S5"])),
        (1000, rng.choice(["Sem1", "Sem2", "Sem4", "Sem5"])),
        (1350, rng.choice(["D6", "D8", "S7", "S10"])),
        (1700, rng.choice(["Sem1", "Sem4", "Sem7", "Sem9"])),
    ]
    phase_starts = {t: sid for t, sid in phases}
    lib_fns = {k: compile_fn(v) for k, v in S.BASELINES30.items()}

    # Proposition 1 cost-risk parameters (in normalized window cost units)
    REVIEW_COST = {0: 0.0, 1: 4.0, 2: 12.0}
    APPROVAL_DELAY = {0: 0, 1: 3, 2: 6}
    HUMAN_CATCH_PROB = {0: 0.0, 1: 0.80, 2: 0.95}
    IRREVERSIBLE_PENALTY = 8.0  # per-window irreversible SLA/objective mismatch penalty

    active_sid = "B30"
    active_fn = lib_fns["MWKR"]
    fallback_fn = lib_fns["MWKR"]
    misrouted_active = False

    countdown = None
    pending_deploy = None
    deployed_tracker = []
    fb_tracker = []
    rollback_active = False

    cum_exec_cost = 0.0
    cum_fb_cost = 0.0
    total_review_cost = 0.0
    total_irrev_loss = 0.0
    n_harmful_win = 0
    n_rollbacks = 0

    for t in range(T):
        if t in phase_starts:
            active_sid = phase_starts[t]
            pending_deploy = None
            deployed_tracker = []
            fb_tracker = []
            rollback_active = False
            misrouted_active = False
            if active_sid != "B30":
                # CUSUM detection + search + certification latency (~6 windows)
                countdown = 6

        if countdown is not None:
            countdown -= 1
            if countdown == 0:
                countdown = None
                rec = by_scen[active_sid][rng.randint(len(by_scen[active_sid]))]
                fallback_fn = lib_fns[rec["fb_name"]]
                true_tier = S.tier_of(active_sid)
                is_misdiag = (rng.random() < misdiag_rate)
                diag_tier = (rng.choice(["distributional", "structural"])
                             if (is_misdiag and true_tier == "semantic") else true_tier)

                # If semantic shift was misdiagnosed as non-semantic, LLM optimized old makespan objective
                if is_misdiag and true_tier == "semantic":
                    wrong_rec = by_scen["D1"][rng.randint(len(by_scen["D1"]))]
                    cand_fn = compile_fn(wrong_rec["ungov_code"])
                    cert_ok = wrong_rec["cert_passed"]
                else:
                    cand_fn = compile_fn(rec["ungov_code"])
                    cert_ok = rec["cert_passed"]

                if policy_mode == "ungoverned":
                    active_fn = cand_fn
                    misrouted_active = (is_misdiag and true_tier == "semantic")
                elif not cert_ok:
                    active_fn = fallback_fn
                else:
                    if policy_mode == "cert_only":
                        level = 0
                    elif policy_mode == "always_human":
                        level = 1
                    else:  # laosa_full (Prop. 1 triage)
                        level = {"distributional": 0, "structural": 1, "semantic": 2}[diag_tier]

                    total_review_cost += REVIEW_COST[level]
                    delay = APPROVAL_DELAY[level]
                    is_harmful_plant = (is_misdiag and true_tier == "semantic")
                    caught = is_harmful_plant and (rng.random() < HUMAN_CATCH_PROB[level])

                    active_fn = fallback_fn
                    if not caught:
                        if delay == 0:
                            active_fn = cand_fn
                            misrouted_active = is_harmful_plant
                        else:
                            pending_deploy = (t + delay, cand_fn, is_harmful_plant)

        if pending_deploy is not None and t >= pending_deploy[0]:
            _, active_fn, misrouted_active = pending_deploy
            pending_deploy = None
            deployed_tracker = []
            fb_tracker = []

        inst_seed = 50000 + stream_seed * 10000 + t
        c_act = eval_window(active_sid, inst_seed, active_fn)
        c_fb = eval_window(active_sid, inst_seed, fallback_fn)

        irrev_t = IRREVERSIBLE_PENALTY if misrouted_active else 0.0
        cum_exec_cost += c_act
        cum_fb_cost += c_fb
        total_irrev_loss += irrev_t
        if (c_act + irrev_t) > 1.02 * c_fb:
            n_harmful_win += 1

        # Post-deployment rollback (W=100) for laosa_full
        if policy_mode == "laosa_full" and active_fn is not fallback_fn and not rollback_active:
            deployed_tracker.append(c_act + irrev_t)
            fb_tracker.append(c_fb)
            if len(deployed_tracker) == 100:
                if np.mean(deployed_tracker) > 1.02 * np.mean(fb_tracker):
                    active_fn = fallback_fn
                    misrouted_active = False
                    rollback_active = True
                    n_rollbacks += 1

    sched_regret = cum_exec_cost - cum_fb_cost
    total_loss = sched_regret + total_irrev_loss + total_review_cost
    return {
        "sched_regret": sched_regret,
        "irrev_loss": total_irrev_loss,
        "review_cost": total_review_cost,
        "total_loss": total_loss,
        "harmful_win": n_harmful_win,
        "rollbacks": n_rollbacks,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="results_r1/main30_trials.jsonl")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--T", type=int, default=2000)
    args = ap.parse_args()

    by_scen = load_trial_pool(args.trials)
    print(f"\n=== End-to-End Closed-Loop Simulation (n={args.seeds} streams, T={args.T}) ===")
    for mode in ["ungoverned", "cert_only", "always_human", "laosa_full"]:
        rows = [simulate_stream(by_scen, s, mode, T=args.T) for s in range(args.seeds)]
        print(f"Policy: {mode}")
        for k in ["sched_regret", "irrev_loss", "review_cost", "total_loss", "harmful_win", "rollbacks"]:
            vals = [r[k] for r in rows]
            print(f"  {k:14s}: {np.mean(vals):8.2f} +/- {np.std(vals)/math.sqrt(len(vals)):5.2f}")
