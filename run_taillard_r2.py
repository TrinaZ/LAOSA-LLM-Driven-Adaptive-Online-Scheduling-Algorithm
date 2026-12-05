#!/usr/bin/env python3
"""
run_taillard_r2.py -- Standard Taillard JSSP benchmark (ta01-ta80, 8 size families,
200 trials) under the unified R2 protocol:
  - Full 5-variant parsing (LAOSA_RAW_LLM=1) + AST safety check
  - Cross-instance search (train split) -> independent paired empirical-Bernstein
    certification (cert split) -> held-out evaluation (test split)
  - Reports Static Baselines, Ungoverned LLM, and Governed LAOSA vs. BKS.
"""
import argparse, glob, json, math, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safe_exec
from taillard_jssp import parse_instance_file, JobShopInstance, BASELINE_RULES, evaluate_all_baselines
from llm_adapter import call_llm, detect_provider
from laosa import _paired_gate

FAMILIES = [
    ("15x15",  [f"ta{i:02d}" for i in range(1, 11)]),
    ("20x15",  [f"ta{i:02d}" for i in range(11, 21)]),
    ("20x20",  [f"ta{i:02d}" for i in range(21, 31)]),
    ("30x15",  [f"ta{i:02d}" for i in range(31, 41)]),
    ("30x20",  [f"ta{i:02d}" for i in range(41, 51)]),
    ("50x15",  [f"ta{i:02d}" for i in range(51, 61)]),
    ("50x20",  [f"ta{i:02d}" for i in range(61, 71)]),
    ("100x20", [f"ta{i:02d}" for i in range(71, 81)]),
]

def find_instance_file(user_path: str) -> str:
    if os.path.exists(user_path):
        return user_path
    hits = glob.glob("**/instance_data.txt", recursive=True)
    if hits:
        return hits[0]
    sys.exit("Cannot find instance_data.txt. Pass --instance_file <path>.")

def check_jssp_code(code: str) -> bool:
    try:
        safe_exec.ast_safety_check(code)
    except Exception:
        return False
    try:
        ns = {}
        exec("import math\n" + code, ns)
        fn = ns.get("priority")
        if fn is None:
            return False
        dummy = {"job_id": 0, "op_index": 0, "machine": 0, "duration": 10,
                 "job_ready_time": 0.0, "n_remaining_ops": 5, "remaining_work": 50}
        val = float(fn(dummy))
        return math.isfinite(val)
    except Exception:
        return False

def parse_variants(raw_text: str, max_n: int = 5):
    blocks = re.findall(r"```python\s*(def priority[\s\S]*?)```", raw_text)
    seen, out = set(), []
    for b in blocks:
        c = b.strip()
        key = c.replace(" ", "").replace("\n", "")
        if c.startswith("def priority") and key not in seen:
            seen.add(key)
            out.append(c)
    return out[:max_n]

def eval_suite(code: str, suite: list) -> np.ndarray:
    """Return array of makespans across instances in suite."""
    ns = {}
    exec("import math\n" + code, ns)
    fn = ns["priority"]
    return np.array([inst.simulate(fn) for _, inst, _ in suite], dtype=float)

def run_trial(fam_name: str, inst_objs: list, inc_name: str, seed: int,
              max_calls: int = 6, n_cands: int = 5):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(inst_objs))
    # Split 10 family instances: 4 train, 6 held-out; use 25 extra benchmark instances for n=25 certification
    train_s = [inst_objs[i] for i in idx[:4]]
    hold_s  = [inst_objs[i] for i in idx[4:]]
    cert_s  = EXTRA_CERT_POOL[:25]

    # Static baselines on train, cert, held-out
    base_train = {k: eval_suite(v, train_s) for k, v in BASELINE_RULES.items()}
    base_cert  = {k: eval_suite(v, cert_s)  for k, v in BASELINE_RULES.items()}
    base_hold  = {k: eval_suite(v, hold_s)  for k, v in BASELINE_RULES.items()}

    fb_name = min(base_train, key=lambda k: base_train[k].mean())
    inc_code = BASELINE_RULES[inc_name]
    inc_train_ms = float(base_train[inc_name].mean())

    # Evolutionary search on train_s
    pop = [(float(base_train[k].mean()), BASELINE_RULES[k]) for k in BASELINE_RULES]
    pop.sort(key=lambda x: x[0])
    pop = pop[:n_cands]

    t0 = time.time()
    calls_used = 0
    for c_idx in range(1, max_calls + 1):
        pop_txt = "\n".join(
            f"### Individual {i+1} (mean_makespan={ms:.1f})\n{code.strip()}"
            for i, (ms, code) in enumerate(pop)
        )
        prompt = (
            f"You are an expert in job-shop scheduling hyper-heuristics.\n"
            f"Target problem family: Taillard {fam_name} classical JSSP (minimise makespan).\n"
            f"Starting incumbent rule: {inc_name} (mean makespan={inc_train_ms:.1f}).\n\n"
            f"## POPULATION (lower makespan = better)\n{pop_txt}\n\n"
            f"## TASK\nGenerate EXACTLY {n_cands} structurally distinct mutated priority functions.\n"
            f"Signature:\ndef priority(op):\n"
            f"    # op keys: 'job_id', 'op_index', 'machine', 'duration', "
            f"'job_ready_time', 'n_remaining_ops', 'remaining_work'\n"
            f"    # Higher return value = scheduled earlier in Giffler-Thompson conflict set\n"
            f"Rules: No imports (math is pre-imported). Return each in ```python ... ```."
        )
        raw = call_llm(prompt, max_tokens=2048)
        calls_used += 1
        if not raw:
            continue
        for cand in parse_variants(raw, n_cands):
            if not check_jssp_code(cand):
                continue
            try:
                ms = float(eval_suite(cand, train_s).mean())
                if math.isfinite(ms):
                    pop.append((ms, cand))
            except Exception:
                continue
        pop.sort(key=lambda x: x[0])
        pop = pop[:n_cands]

    best_cand_code = pop[0][1]

    # Paired superiority certification on cert_s (tau=0, delta=0.05)
    s_new_cert = eval_suite(best_cand_code, cert_s)
    s_fb_cert  = base_cert[fb_name]
    passed, ucb, _ = _paired_gate(s_new_cert, s_fb_cert, False, 0.05)

    # Held-out evaluation on hold_s
    s_new_hold = eval_suite(best_cand_code, hold_s)
    s_fb_hold  = base_hold[fb_name]
    s_inc_hold = base_hold[inc_name]
    best_lib_hold_ms = min(v.mean() for v in base_hold.values())
    bks_hold = np.array([bks for _, _, bks in hold_s], dtype=float)

    dep_hold = s_new_hold if passed else s_fb_hold

    def bks_gap(arr):
        return float(np.mean((arr - bks_hold) / bks_hold * 100.0))

    return {
        "family": fam_name,
        "incumbent": inc_name,
        "fallback": fb_name,
        "seed": seed,
        "calls": calls_used,
        "wall_s": round(time.time() - t0, 2),
        "certified": bool(passed),
        "ucb": round(ucb, 5) if ucb is not None else None,
        "inc_bks_gap_pct": round(bks_gap(s_inc_hold), 2),
        "fb_bks_gap_pct": round(bks_gap(s_fb_hold), 2),
        "ungov_bks_gap_pct": round(bks_gap(s_new_hold), 2),
        "gov_bks_gap_pct": round(bks_gap(dep_hold), 2),
        "ungov_viol": bool(s_new_hold.mean() > 1.02 * s_fb_hold.mean()),
        "gov_viol": bool(dep_hold.mean() > 1.02 * s_fb_hold.mean()),
        "ungov_beats_best": bool(s_new_hold.mean() < best_lib_hold_ms - 1e-9),
        "gov_beats_best": bool(passed and dep_hold.mean() < best_lib_hold_ms - 1e-9),
        "best_code": best_cand_code,
    }

def summarize(path: str):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    n = len(rows)
    if not n:
        return
    print(f"\n=== Taillard JSSP Summary ({n} trials across 8 families) ===")
    print(f"Degraded Incumbent BKS gap : {np.mean([r['inc_bks_gap_pct'] for r in rows]):.2f}%")
    print(f"Best Static Fallback gap   : {np.mean([r['fb_bks_gap_pct'] for r in rows]):.2f}%")
    print(f"Ungoverned LLM BKS gap     : {np.mean([r['ungov_bks_gap_pct'] for r in rows]):.2f}% "
          f"| Viol: {sum(r['ungov_viol'] for r in rows)}/{n} "
          f"| BB: {sum(r['ungov_beats_best'] for r in rows)}/{n}")
    print(f"Governed LAOSA BKS gap     : {np.mean([r['gov_bks_gap_pct'] for r in rows]):.2f}% "
          f"| Viol: {sum(r['gov_viol'] for r in rows)}/{n} "
          f"| Cert: {sum(r['certified'] for r in rows)}/{n} "
          f"| BB: {sum(r['gov_beats_best'] for r in rows)}/{n}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance_file", default="instance_data.txt")
    ap.add_argument("--outdir", default="results_r2")
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.environ["LAOSA_RAW_LLM"] = "1"
    os.environ["LAOSA_GATE"] = "paired_sup"
    prov, _ = detect_provider()
    if prov == "simulated":
        sys.exit("No real LLM API key found in environment.")
    print(f"Provider: {prov}")

    inst_file = find_instance_file(args.instance_file)
    all_inst = parse_instance_file(inst_file)
    extra_names = [k for k in sorted(all_inst) if not k.startswith("ta") and all_inst[k]["n_jobs"] <= 30][:25]
    EXTRA_CERT_POOL = [(nm, JobShopInstance(all_inst[nm]["jobs"], all_inst[nm]["n_machines"]), all_inst[nm]["bks"]) for nm in extra_names]
    extra_names = [k for k in sorted(all_inst) if not k.startswith("ta") and all_inst[k]["n_jobs"] <= 30][:25]
    EXTRA_CERT_POOL = [(nm, JobShopInstance(all_inst[nm]["jobs"], all_inst[nm]["n_machines"]), all_inst[nm]["bks"]) for nm in extra_names]
    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "taillard200_trials.jsonl")
    done = {json.loads(l)["run_id"] for l in open(out_path, encoding="utf-8") if l.strip()} if os.path.exists(out_path) else set()

    incumbents = list(BASELINE_RULES.keys())
    seeds = [0] if args.smoke else list(range(5))
    fams = FAMILIES[:1] if args.smoke else FAMILIES

    grid = [(fam, names, inc, s) for fam, names in fams for s in seeds for inc in incumbents]
    if args.smoke:
        grid = grid[:1]

    for idx_g, (fam, names, inc, s) in enumerate(grid, 1):
        rid = f"{fam}|{inc}|seed{s}"
        if rid in done:
            continue
        inst_objs = [(nm, JobShopInstance(all_inst[nm]["jobs"], all_inst[nm]["n_machines"]), all_inst[nm]["bks"])
                     for nm in names if nm in all_inst]
        print(f"[{idx_g}/{len(grid)}] {rid}", flush=True)
        res = run_trial(fam, inst_objs, inc, s, max_calls=args.calls)
        res["run_id"] = rid
        res["provider"] = prov
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

    summarize(out_path)