#!/usr/bin/env python3
"""
run_r1_llm.py -- LLM experiments for the ITOR R1 revision, run LOCALLY by the authors.
Put this file in the LAOSA repo root (next to laosa.py). The API key is read ONLY from the
environment (DEEPSEEK_API_KEY etc., via llm_adapter.detect_provider); this script never reads,
prints or stores a key.

Modes
  main30        (MAIN MATRIX, re-run) the paper's 30 scenarios D1-D10/S1-S10/Sem1-Sem10, now implemented in
                scenarios30.py, x seeds 0-7 x incumbents SPT/LPT/EDF/WSJF = 960 trials. Static library =
                scenarios30.BASELINES30 (5 original rules + FIFO + MWKR). All tiers use the EoH route with a
                common budget Q (default 8) and PATIENCE=Q; the LAOSA-as-designed result (patience 3) and the
                equal-budget search-effort analysis (Hypothesis 1) are both derived offline from the same logs.
  wft30         Referee 2: the Tier-1 workloads D1-D10 with the objective replaced by mean weighted flow
                time ('D1@wflow' ...; instances identical to D1...), seeds 0-7 x 4 incumbents = 320 trials, same
                budget as main30; paired with the main30 Tier-1 trials.
  no_diag30     S2 (diagnosis) ablation on the 30 scenarios: identical to main30 but the LLM gets no scenario
                description; seeds 0-1 only (240 trials), paired with the same main30 trials.
  equal_budget  (Experiment 1) all 5 WGS scenes x seeds 0-7 x incumbents SPT/LPT/EDF/WSJF = 160 trials.
                Every tier uses the SAME search route (EoH) and the SAME budget: MAX_LLM_CALLS=Q,
                PATIENCE=Q (search runs to budget), so patience 3/5/8 can be derived afterwards by
                truncating the logged trajectory (no extra LLM calls).
                The LLM is given the simulator's own scene description (SCENES[s]["description"]).
  no_diag       (Experiment 4, S2 ablation) identical to equal_budget except that the LLM receives no
                diagnosis (NO_DIAG_DESC instead of the scene description); paired with equal_budget trials.
  spectrum      (Experiment 5) same Tier-1 scenes/seeds/incumbents, objectives weighted tardiness ('tard')
                and fairness-adjusted throughput ('fair'), main-matrix search settings = 128 trials.
                Energy is NOT run: in this simulator every per-task energy term is schedule-independent.
  wft           (Experiment 3) the two Tier-1 scenes of the main matrix (S1_runtime_shift,
                S3_task_mix_shift), seeds 0-7, incumbents SPT/LPT/EDF/WSJF, objective = total weighted
                completion time. Two weight variants on otherwise IDENTICAL instances:
                  'w1'   weights as in the main matrix (all 1.0 -> equals total completion time)
                  'wU'   weights ~ U(0.5,3) as in S5 (same RNG position, so runtimes/resources/
                         deadlines are identical to 'w1').
                Main-matrix search settings (MAX_LLM_CALLS=20, PATIENCE=3, EoH route) = 128 trials.

Every candidate rule evaluated during search is logged with the index of the LLM call that produced it
(0 = initial EoH population), so certification and held-out evaluation are done afterwards offline
(no LLM) by r1_offline_eval.py.

Run (recommended):
  export PYTHONHASHSEED=0                  # laosa.generate_eoh seeds its initial population with hash()
  export LAOSA_USAGE_LOG=results_r1/usage_<mode>.jsonl   # token logging (after patch_llm_usage_log.py)
  python3 run_r1_llm.py --mode main30 --smoke            # 1 trial, Q=2
  python3 run_r1_llm.py --mode main30 --Q 8              # 960 trials (resumable)
  python3 run_r1_llm.py --mode equal_budget --smoke      # 1 trial, Q=2  (~2 LLM calls)
  python3 run_r1_llm.py --mode equal_budget              # 160 trials, Q=12 (resumable)
  python3 run_r1_llm.py --mode wft --smoke
  python3 run_r1_llm.py --mode wft                       # 128 trials (resumable)
Output: results_r1/<mode>_trials.jsonl  (one JSON object per trial, appended; reruns skip finished run_ids)
"""
import argparse, json, os, random, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laosa
from problems.genomic_scheduling import prob as prob_mod
from problems.genomic_scheduling import instances as inst_mod

INCUMBENTS = ["SPT", "LPT", "EDF", "WSJF"]
SEEDS = list(range(8))
EQ_SCENES = ["S1_runtime_shift", "S3_task_mix_shift", "S2_resource_drop", "S4_novel_task", "S5_objective_change"]
WFT_SCENES = ["S1_runtime_shift", "S3_task_mix_shift"]
NO_DIAG_DESC = "A scene change was detected. No diagnosis is available."
WFT_DESC = (" OBJECTIVE: minimise total weighted completion time, sum_j weight_j * C_j "
            "(not makespan). task.weight is the job weight.")


OBJ_DESC = {
    "tard": " OBJECTIVE: minimise total weighted tardiness, sum_j weight_j * max(0, C_j - task.deadline) (not makespan).",
    "fair": (" OBJECTIVE: maximise fairness-adjusted throughput, n/makespan - 0.3*Gini(waiting times); "
             "the simulator minimises cost = 1 - (n/makespan - 0.3*Gini)."),
}


def _gini(x):
    m = float(np.mean(x))
    if m <= 1e-9 or len(x) < 2:
        return 0.0
    return float(np.sum(np.abs(x[:, None] - x[None, :])) / (2 * len(x) ** 2 * m))


def _simulate_with_ct(tasks, total_resources, priority_func):
    """Verbatim copy of run_objective_spectrum1._simulate_with_ct (same list-scheduling logic as
    GenomicScheduling._simulate), returning per-task completion times."""
    try:
        sorted_tasks = sorted(tasks, key=lambda t: -priority_func(t))
    except Exception:
        sorted_tasks = list(tasks)
    remaining = [(t, t.runtime) for t in sorted_tasks]
    current_time, ct, max_iter, itr = 0.0, {}, len(tasks) * 20, 0
    while remaining and itr < max_iter:
        itr += 1
        running, waiting, used = [], [], 0.0
        for task, rem in remaining:
            if used + task.resource_need <= total_resources:
                running.append((task, rem)); used += task.resource_need
            else:
                waiting.append((task, rem))
        if not running:
            t, rt = waiting.pop(0); running = [(t, rt)]
        step = min(rem for _, rem in running)
        current_time += step
        new_rem = []
        for task, rem in running:
            if rem - step < 0.01:
                ct[task.id] = current_time
            else:
                new_rem.append((task, rem - step))
        remaining = new_rem + waiting
    for task, _ in remaining:
        current_time += 1.0
        ct[task.id] = current_time
    return ct, (max(ct.values()) if ct else 0.0)


def add_objective_aliases():
    """Experiment 5: Tier-1 scenes scored by weighted tardiness / fairness through the SAME
    GenomicScheduling._simulate path the main matrix uses (dispatch on the scene alias).
    Completion times come from the unmodified _simulate list scheduler (re-run with a recorder)."""
    GS = prob_mod.GenomicScheduling
    if getattr(GS, "_r1_obj_patched", False):
        return {k: v for k, v in GS._r1_aliases.items()}
    orig = GS._simulate
    aliases, obj_of = {}, {}
    for sc in WFT_SCENES:
        for obj in OBJ_DESC:
            name = f"{sc}__{obj}"
            cfg = dict(inst_mod.SCENES[sc]); cfg["description"] = cfg["description"] + OBJ_DESC[obj]
            inst_mod.SCENES[name] = cfg
            aliases[(sc, obj)] = name; obj_of[name] = obj

    def _simulate(self, tasks, total_resources, priority_func, weighted=False):
        obj = obj_of.get(getattr(self, "scene", None))
        if obj is None:
            return orig(self, tasks, total_resources, priority_func, weighted)
        ct, _mk = _simulate_with_ct(tasks, total_resources, priority_func)
        C = np.array([ct[t.id] for t in tasks])
        if obj == "tard":
            return float(sum(t.weight * max(0.0, ct[t.id] - t.deadline) for t in tasks))
        mk = float(C.max())
        wait = np.array([max(0.0, ct[t.id] - t.runtime) for t in tasks])
        return 1.0 - (len(tasks) / max(mk, 1e-9) - 0.3 * _gini(wait))

    GS._simulate = _simulate
    GS._r1_obj_patched, GS._r1_aliases = True, aliases
    return aliases


def add_wft_aliases():
    """Scene aliases that reuse the Tier-1 configs but are scored by weighted completion time."""
    out = {}
    for sc in WFT_SCENES:
        for var, wr in (("w1", None), ("wU", (0.5, 3.0))):
            name = f"{sc}__wct_{var}"   # keeps 'runtime'/'mix' in the name -> _infer_change_type = distributional
            cfg = dict(inst_mod.SCENES[sc])
            if wr is not None:
                cfg["weight_range"] = wr
            cfg["description"] = cfg["description"] + WFT_DESC
            inst_mod.SCENES[name] = cfg
            prob_mod.WEIGHTED_COMPLETION_SCENES.add(name)
            out[(sc, var)] = name
    return out


class Logger:
    """Wraps the adapter to log every LLM call and every evaluated candidate."""
    def __init__(self, adapter):
        self.ad, self.call_idx, self.cands = adapter, 0, []
        self._orig_call, self._orig_eval = adapter._call_llm_once, adapter._evaluate_code
        adapter._call_llm_once = self._call
        adapter._evaluate_code = self._eval

    def _call(self, prompt):
        self.call_idx += 1
        return self._orig_call(prompt)

    def _eval(self, code, prob):
        s = self._orig_eval(code, prob)
        self.cands.append({"call": self.call_idx, "code": code, "search_score": s})
        return s


def enable_s30():
    """Route 'S30_*' scenes to scenarios30.Scenario30Scheduling and use the 30-scenario static library.
    Original scenes keep using GenomicScheduling (unchanged)."""
    try:
        from problems.genomic_scheduling import scenarios30 as S
    except ImportError:
        import scenarios30 as S
    orig = laosa.GenomicScheduling

    def factory(scene="baseline", *a, **k):
        return S.Scenario30Scheduling(scene, *a, **k) if str(scene).startswith("S30_") else orig(scene, *a, **k)

    probe = "def priority(task):\n    return task.downstream_work - task.release_time + task.mem_need\n"
    if not laosa.LLMAlgorithmAdapter(False).compile(probe):
        sys.exit("safe_exec.py rejects rules that use the 30-scenario task attributes. "
                 "Run: python3 patch_safe_exec_fields.py --file safe_exec.py --apply")
    laosa.GenomicScheduling = factory
    laosa.BASELINES = S.BASELINES30
    orig_infer = laosa.LAOSAExperiment._infer_change_type
    laosa.LAOSAExperiment._infer_change_type = staticmethod(
        lambda sa: S.tier_of(sa[len("S30_"):]) if str(sa).startswith("S30_") else orig_infer(sa))
    return S


def enable_fab():
    """Route 'F30_*' scenes to fab30.Fab30Scheduling and use the fab static library (fab30.BASELINES_FAB)."""
    try:
        from problems.genomic_scheduling import fab30 as F
    except ImportError:
        import fab30 as F
    orig = laosa.GenomicScheduling

    def factory(scene="baseline", *a, **k):
        return F.Fab30Scheduling(scene, *a, **k) if str(scene).startswith("F30_") else orig(scene, *a, **k)

    probe = "def priority(task):\n    return task.lot_size + task.qtime_limit + task.downstream_work\n"
    if not laosa.LLMAlgorithmAdapter(False).compile(probe):
        sys.exit("safe_exec.py rejects rules that use the fab task attributes. Run: python3 patch_safe_exec_fields_fab.py --file safe_exec.py --apply")
    laosa.GenomicScheduling = factory
    laosa.BASELINES = F.BASELINES_FAB
    orig_infer = laosa.LAOSAExperiment._infer_change_type
    laosa.LAOSAExperiment._infer_change_type = staticmethod(
        lambda sa: F.tier_of(sa[len("F30_"):]) if str(sa).startswith("F30_") else orig_infer(sa))
    return F


def force_eoh_route(adapter):
    """Route semantic changes through the same EoH search as the other tiers."""
    adapter._semantic_single_call = lambda cur, perf, diag, prob_after: adapter.generate_eoh(cur, perf, diag, prob_after)


def trial(scene_after, desc, incumbent, seed, mode, scene_before="baseline"):
    random.seed(seed); np.random.seed(seed)
    exp = laosa.LAOSAExperiment(baseline_algo=incumbent, use_real_api=True)
    lg = Logger(exp.adapter)
    if mode in ("equal_budget", "no_diag", "main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30", "fab30"):
        force_eoh_route(exp.adapter)
    t0 = time.time()
    res = exp.run(scene_before=scene_before, scene_after=scene_after, change_description=desc, seed=seed)
    res["wall_s"] = round(time.time() - t0, 2)
    res["llm_calls_logged"] = lg.call_idx
    res["candidates"] = lg.cands
    res["budget"] = {"MAX_LLM_CALLS": laosa.MAX_LLM_CALLS, "PATIENCE": laosa.PATIENCE,
                     "N_CANDIDATES": laosa.N_CANDIDATES}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main30", "no_diag30", "wft30", "confirm30", "defect30", "pro30", "fab30", "equal_budget", "no_diag", "wft", "spectrum"], required=True)
    ap.add_argument("--Q", type=int, default=None, help="common LLM-call budget (main30/no_diag30 default 8, equal_budget default 12)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--outdir", default="results_r1")
    a = ap.parse_args()

    import llm_adapter
    if not hasattr(llm_adapter, "_maybe_extract"):
        sys.exit("llm_adapter.py returns only the first of the N_CANDIDATES variants per call. "
                 "Run: python3 patch_llm_raw_output.py --file llm_adapter.py --apply")
    os.environ["LAOSA_RAW_LLM"] = "1"          # evaluate all variants of every reply (see patch_llm_raw_output.py)
    if a.mode == "defect30":                   # reproduce the original defect: only the first variant per call
        os.environ["LAOSA_RAW_LLM"] = "0"
    if a.mode in ("confirm30", "defect30", "pro30", "fab30") and "_paired_gate" not in vars(laosa):
        sys.exit("laosa.py still has the unpaired gate. Run: python3 patch_paired_gate.py <LAOSA dir>")
    if a.mode == "pro30" and not os.environ.get("LAOSA_DEEPSEEK_MODEL"):
        sys.exit("pro30 needs LAOSA_DEEPSEEK_MODEL (e.g. deepseek-v4-pro) and patch_llm_model_env.py applied")
    from llm_adapter import detect_provider
    provider, _key = detect_provider()
    del _key
    if provider == "simulated":
        sys.exit("No API key in the environment (e.g. DEEPSEEK_API_KEY). Refusing to run: simulated "
                 "responses would be logged as LLM results.")
    print(f"provider = {provider}")

    before = "baseline"
    if a.mode == "wft30":
        S = enable_s30()
        laosa.MAX_LLM_CALLS = laosa.PATIENCE = (2 if a.smoke else (a.Q or 8))
        before = "S30_B30"
        ids = [f"D{i}@wflow" for i in range(1, 11)]
        grid = [(S.scene_name(sid), S.description(sid), inc, s, sid) for sid in ids for s in SEEDS for inc in INCUMBENTS]
    elif a.mode == "fab30":
        F = enable_fab()
        laosa.MAX_LLM_CALLS = laosa.PATIENCE = (2 if a.smoke else (a.Q or 8))
        before = "F30_FB"
        grid = [(F.scene_name(sid), F.description(sid), inc, s, sid) for sid in F.FAB_IDS for s in SEEDS for inc in F.INCUMBENTS_FAB]
    elif a.mode in ("main30", "no_diag30", "confirm30", "defect30", "pro30"):
        S = enable_s30()
        laosa.MAX_LLM_CALLS = laosa.PATIENCE = (2 if a.smoke else (a.Q or 8))
        seeds = {"main30": SEEDS, "confirm30": list(range(8, 16))}.get(a.mode, SEEDS[:2])
        before = "S30_B30"
        grid = [(S.scene_name(sid), NO_DIAG_DESC if a.mode == "no_diag30" else S.description(sid), inc, s, sid)
                for sid in S.ALL_IDS for s in seeds for inc in INCUMBENTS]
    elif a.mode in ("equal_budget", "no_diag"):
        laosa.MAX_LLM_CALLS = laosa.PATIENCE = (2 if a.smoke else (a.Q or 12))
        desc_of = (lambda sc: inst_mod.SCENES[sc]["description"]) if a.mode == "equal_budget" else (lambda sc: NO_DIAG_DESC)
        grid = [(sc, desc_of(sc), inc, s, sc) for sc in EQ_SCENES for s in SEEDS for inc in INCUMBENTS]
    elif a.mode == "spectrum":
        aliases = add_objective_aliases()
        grid = [(aliases[(sc, obj)], inst_mod.SCENES[aliases[(sc, obj)]]["description"], inc, s, f"{sc}|{obj}")
                for obj in OBJ_DESC for sc in WFT_SCENES for s in SEEDS for inc in INCUMBENTS]
    else:
        aliases = add_wft_aliases()
        grid = [(aliases[(sc, var)], inst_mod.SCENES[aliases[(sc, var)]]["description"], inc, s, f"{sc}|{var}")
                for var in ("w1", "wU") for sc in WFT_SCENES for s in SEEDS for inc in INCUMBENTS]
    if a.smoke:
        grid = grid[:1]

    os.makedirs(a.outdir, exist_ok=True)
    path = f"{a.outdir}/{a.mode}_trials{'_smoke' if a.smoke else ''}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["run_id"] for l in open(path) if l.strip()}
    os.environ.setdefault("LAOSA_RUN_TAG", a.mode)
    for i, (scene, desc, inc, seed, label) in enumerate(grid, 1):
        rid = f"{label}|{inc}|seed{seed}"
        if rid in done:
            continue
        print(f"[{i}/{len(grid)}] {rid}", flush=True)
        try:
            r = trial(scene, desc, inc, seed, a.mode, scene_before=before)
        except Exception:
            r = {"error": traceback.format_exc()[-2000:]}
        r["raw_llm"] = os.environ.get("LAOSA_RAW_LLM") == "1"
        r["llm_model"] = llm_adapter.PROVIDER_CONFIG.get(provider, {}).get("model")
        r["gate_impl"] = "paired" if "_paired_gate" in vars(laosa) else "unpaired"
        r.update(run_id=rid, mode=a.mode, label=label, scene_after=scene, incumbent=inc, seed=seed,
                 provider=provider, change_description=desc)
        with open(path, "a") as f:
            f.write(json.dumps(r, default=str) + "\n")
    print("done ->", path)


if __name__ == "__main__":
    main()
