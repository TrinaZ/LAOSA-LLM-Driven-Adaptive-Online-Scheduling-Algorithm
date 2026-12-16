#!/usr/bin/env python3
"""
Cross-Benchmark Alignment Experiment:
1) Real 1000 Genomes Chr22 Traces (Batch 1 -> Batch 2 drift, 356 -> 368 tasks, 4D resources, 660s SLA)
2) MD2POS Benchmark v1.1 (genomic & video, N=200 and N=500, 20 instances x 3 realizations = 60 runs)
Outputs results to results_r2/md2pos_alignment.json and prints summary.
"""
import os, sys, json, time, math, ast
import numpy as np

sys.path.insert(0, "/mnt/e/ForPhD/Code/创新点4/LAOSA_260826")
from llm_adapter import call_llm

GM_REPO = "/mnt/e/ForPhD/Code/创新点2/GM-HRL-repo"
OUT_PATH = "/mnt/e/ForPhD/Code/创新点4/LAOSA_260826/results_r2/md2pos_alignment.json"
BT3 = chr(96) * 3

def compute_downstream(tasks):
    n = len(tasks)
    rem = [t["proc"] for t in tasks]
    for _ in range(12):
        changed = False
        for i in range(n - 1, -1, -1):
            if tasks[i]["succs"]:
                val = tasks[i]["proc"] + max(rem[s] for s in tasks[i]["succs"])
                if abs(val - rem[i]) > 1e-6:
                    rem[i] = val
                    changed = True
        if not changed:
            break
    for i in range(n):
        tasks[i]["rem_work"] = rem[i]

def load_real_trace(path):
    d = json.load(open(path, encoding="utf-8"))
    cap = d.get("capacity", {"cpu": 1.0, "ram": 1.0, "gpu": 1.0, "disk": 1.0})
    cap_vec = np.array([float(cap.get(k, 1.0)) for k in ["cpu", "ram", "gpu", "disk"]], dtype=float)
    raw_tasks = d["tasks"]
    id_map = {t["id"]: i for i, t in enumerate(raw_tasks)}
    tasks = []
    for i, t in enumerate(raw_tasks):
        dur_dict = t.get("durations", {})
        proc = float(np.mean(list(dur_dict.values()))) if isinstance(dur_dict, dict) and dur_dict else float(t.get("proc_time_s", 100.0))
        dem = t.get("demand", {})
        res = np.array([float(dem.get(k, 0.0)) for k in ["cpu", "ram", "gpu", "disk"]], dtype=float)
        tasks.append({
            "idx": i,
            "name": list(dur_dict.keys())[0] if isinstance(dur_dict, dict) and dur_dict else "stage",
            "release": float(t.get("release", 0.0)),
            "proc": max(proc, 1e-3),
            "res": res,
            "weight": float(t.get("weight", 1.0)),
            "due": float(t.get("release", 0.0)) + 660.0,
            "preds": [],
            "succs": [],
        })
    for e in d.get("edges", []):
        u = e[0] if isinstance(e, (list, tuple)) else e.get("src", e.get("from", e.get("u")))
        v = e[1] if isinstance(e, (list, tuple)) else e.get("dst", e.get("to", e.get("v")))
        if u in id_map and v in id_map:
            ui, vi = id_map[u], id_map[v]
            tasks[vi]["preds"].append(ui)
            tasks[ui]["succs"].append(vi)
    compute_downstream(tasks)
    return tasks, cap_vec

def load_md2pos_instance(path):
    d = json.load(open(path, encoding="utf-8"))
    cap_vec = np.array([4.0, 4.0, 4.0, 4.0], dtype=float)
    raw_tasks = d["tasks"]
    id_map = {t["id"]: i for i, t in enumerate(raw_tasks)}
    tasks = []
    for i, t in enumerate(raw_tasks):
        res = np.array([float(t.get(k, 0.0)) for k in ["cpu", "ram", "gpu", "disk"]], dtype=float)
        proc = float(t.get("proc_time_s", 100.0))
        tasks.append({
            "idx": i,
            "name": t.get("sw_name", f"stage_{t.get('sw_type', 0)}"),
            "release": float(t.get("arrival_time_s", 0.0)),
            "proc": max(proc, 1e-3),
            "res": res,
            "weight": float(t.get("priority", 1.0)),
            "due": float(t.get("arrival_time_s", 0.0)) + 4.0 * proc,
            "preds": [],
            "succs": [],
        })
    for e in d.get("edges", []):
        u = e[0] if isinstance(e, (list, tuple)) else e.get("src", e.get("from", e.get("u")))
        v = e[1] if isinstance(e, (list, tuple)) else e.get("dst", e.get("to", e.get("v")))
        if u in id_map and v in id_map:
            ui, vi = id_map[u], id_map[v]
            tasks[vi]["preds"].append(ui)
            tasks[ui]["succs"].append(vi)
    compute_downstream(tasks)
    return tasks, cap_vec

def simulate_4d(tasks, cap_vec, rule_fn, noise_mult=None, sla_thresh=660.0):
    n = len(tasks)
    procs = [tasks[i]["proc"] * (noise_mult[i] if noise_mult is not None else 1.0) for i in range(n)]
    rem_preds = [len(tasks[i]["preds"]) for i in range(n)]
    started = [False] * n
    start_t = [0.0] * n
    end_t = [0.0] * n
    running = []
    used = np.zeros(4, dtype=float)
    now = 0.0
    completed = 0

    while completed < n:
        while running and running[0][0] <= now + 1e-9:
            et, idx = running.pop(0)
            completed += 1
            used = np.maximum(0.0, used - tasks[idx]["res"])
            for s in tasks[idx]["succs"]:
                rem_preds[s] -= 1

        avail = np.maximum(0.0, cap_vec - used)
        util = used / np.maximum(cap_vec, 1e-6)
        elig = [
            i for i in range(n)
            if not started[i] and rem_preds[i] == 0 and tasks[i]["release"] <= now + 1e-9
            and np.all(tasks[i]["res"] <= avail + 1e-9)
        ]
        if elig:
            state = {
                "now": now,
                "queue_len": len(elig),
                "util_cpu": float(util[0]),
                "util_ram": float(util[1]),
                "util_gpu": float(util[2]),
                "util_disk": float(util[3]),
                "bottleneck_load": float(np.max(util)),
            }
            best_i = None
            best_sc = -1e18
            for i in elig:
                t = tasks[i]
                task_obj = {
                    "proc_time": t["proc"],
                    "rem_work": t["rem_work"],
                    "due_date": t["due"],
                    "weight": t["weight"],
                    "res_sum": float(np.sum(t["res"] / np.maximum(cap_vec, 1e-6))),
                    "release_time": t["release"],
                    "slack": t["due"] - now - t["rem_work"],
                }
                try:
                    sc = float(rule_fn(task_obj, state))
                    if math.isnan(sc) or math.isinf(sc):
                        sc = 0.0
                except Exception:
                    sc = 0.0
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            started[best_i] = True
            start_t[best_i] = now
            et = now + procs[best_i]
            end_t[best_i] = et
            used += tasks[best_i]["res"]
            running.append((et, best_i))
            running.sort(key=lambda x: x[0])
        else:
            next_times = []
            if running:
                next_times.append(running[0][0])
            unrel = [tasks[i]["release"] for i in range(n) if not started[i] and tasks[i]["release"] > now + 1e-9]
            if unrel:
                next_times.append(min(unrel))
            if not next_times:
                break
            now = min(next_times)

    makespan = max(end_t) if end_t else 0.0
    waits = [start_t[i] - tasks[i]["release"] for i in range(n)]
    sla_viol = sum(1 for w in waits if w > sla_thresh) / max(n, 1)
    return {"makespan": makespan, "mean_wait": float(np.mean(waits)), "sla_viol": sla_viol}

BASELINES = {
    "FIFO": lambda t, s: -t["release_time"],
    "SPT": lambda t, s: -t["proc_time"],
    "MWKR": lambda t, s: t["rem_work"],
    "HEFT_est": lambda t, s: t["rem_work"] / max(t["res_sum"], 0.05),
    "WSJF": lambda t, s: t["weight"] / max(t["proc_time"], 1.0),
}

def compile_candidate(code_str):
    if BT3 in code_str:
        parts = code_str.split(BT3)
        for p in parts:
            if "def priority" in p:
                code_str = p.replace("python\n", "").strip()
                break
    tree = ast.parse(code_str)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports disallowed")
    ns = {"math": math}
    exec(compile(tree, "<llm>", "exec"), ns)
    fn = ns["priority"]
    return lambda t, s: fn(t, s)

def synthesize_state_rule(domain_desc, eval_fn, n_calls=4):
    best_code = "def priority(task, state):\n    return task['rem_work'] / max(task['res_sum'], 0.05) - 0.01 * task['slack']"
    best_fn = compile_candidate(best_code)
    best_score = eval_fn(best_fn)
    for _ in range(n_calls):
        prompt = (
            f"You are designing a Python dispatching priority function `def priority(task, state):` for {domain_desc}.\n"
            f"Available task keys: 'proc_time', 'rem_work', 'due_date', 'weight', 'res_sum', 'release_time', 'slack'.\n"
            f"Available state keys: 'now', 'queue_len', 'util_cpu', 'util_ram', 'util_gpu', 'util_disk', 'bottleneck_load'.\n"
            f"Current best function (objective={best_score:.2f}, lower is better):\n{BT3}python\n{best_code}\n{BT3}\n"
            f"Propose ONE improved `def priority(task, state):` function using only arithmetic and `math` (no imports). Return only Python code."
        )
        try:
            resp = call_llm(prompt, temperature=0.7, max_tokens=1024)
            text = resp[0] if isinstance(resp, tuple) else resp
            cand_fn = compile_candidate(text)
            sc = eval_fn(cand_fn)
            if sc < best_score:
                best_score = sc
                best_code = text
                best_fn = cand_fn
        except Exception:
            continue
    return best_fn, best_code

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    report = {}

    b1_tasks, b1_cap = load_real_trace(f"{GM_REPO}/GM-HRL/realruns/real_fifo/realised_instance.json")
    b2_tasks, b2_cap = load_real_trace(f"{GM_REPO}/GM-HRL/realruns2/real_fifo/realised_instance.json")

    b1_base = {k: simulate_4d(b1_tasks, b1_cap, fn, sla_thresh=660.0) for k, fn in BASELINES.items()}
    b2_base = {k: simulate_4d(b2_tasks, b2_cap, fn, sla_thresh=660.0) for k, fn in BASELINES.items()}
    fb_name = min(b1_base, key=lambda k: b1_base[k]["makespan"])
    fb_fn = BASELINES[fb_name]

    rng = np.random.default_rng(42)
    cal_noises = [rng.lognormal(-0.045, 0.3, len(b1_tasks)) for _ in range(8)]
    llm_fn, _ = synthesize_state_rule(
        "1000 Genomes WGS pipeline under 4D resource contention (CPU/RAM/GPU/Disk) and dual-caller branching drift",
        lambda fn: float(np.mean([simulate_4d(b1_tasks, b1_cap, fn, nz, 660.0)["makespan"] for nz in cal_noises])),
        n_calls=4,
    )
    val_noises = [rng.lognormal(-0.045, 0.3, len(b1_tasks)) for _ in range(60)]
    ratios = np.array([
        simulate_4d(b1_tasks, b1_cap, llm_fn, nz, 660.0)["makespan"] /
        simulate_4d(b1_tasks, b1_cap, fb_fn, nz, 660.0)["makespan"]
        for nz in val_noises
    ])
    ucb = float(np.mean(ratios) + math.sqrt(2 * np.var(ratios, ddof=1) * math.log(60) / 60) + 3 * 1.5 * math.log(60) / 60)
    passed = bool(ucb <= 1.0)
    b2_ungov = simulate_4d(b2_tasks, b2_cap, llm_fn, sla_thresh=660.0)
    b2_gov = b2_ungov if passed else b2_base[fb_name]

    report["real_1000g_chr22"] = {
        "batch1_baselines": b1_base,
        "batch2_baselines": b2_base,
        "fallback_selected": fb_name,
        "ucb": ucb,
        "gate_passed": passed,
        "batch2_ungov": b2_ungov,
        "batch2_gov": b2_gov,
    }
    print("=== 1. Real 1000 Genomes Chr22 (Batch 1 -> Batch 2, 368 tasks) ===")
    print(json.dumps(report["real_1000g_chr22"], indent=2))

    report["md2pos_v11"] = {}
    for dom in ["genomic", "video"]:
        for N in [200, 500]:
            inst_paths = [f"{GM_REPO}/data/md2pos_benchmark/{dom}/N{N}/instance_seed{s:04d}.json" for s in range(20)]
            insts = [load_md2pos_instance(p) for p in inst_paths]

            def eval_cal(fn):
                vals = []
                for idx in range(4):
                    t_list, cap = insts[idx]
                    r_local = np.random.default_rng(1000 + idx)
                    nz = r_local.lognormal(-0.045, 0.3, len(t_list))
                    vals.append(simulate_4d(t_list, cap, fn, nz)["makespan"])
                return float(np.mean(vals))

            fb_d = min(BASELINES, key=lambda k: eval_cal(BASELINES[k]))
            t0 = time.time()
            cand_fn, _ = synthesize_state_rule(f"MD2POS {dom} pipeline (N={N}, 4D resources)", eval_cal, n_calls=3)
            c_ratios = []
            for idx in range(4, 12):
                t_list, cap = insts[idx]
                for sd in [1000, 1001, 1002]:
                    r_local = np.random.default_rng(sd * 100 + idx)
                    nz = r_local.lognormal(-0.045, 0.3, len(t_list))
                    c_ratios.append(
                        simulate_4d(t_list, cap, cand_fn, nz)["makespan"] /
                        simulate_4d(t_list, cap, BASELINES[fb_d], nz)["makespan"]
                    )
            c_ratios = np.array(c_ratios)
            ucb_d = float(np.mean(c_ratios) + math.sqrt(2 * np.var(c_ratios, ddof=1) * math.log(60) / len(c_ratios)) + 3 * 1.5 * math.log(60) / len(c_ratios))
            cert_d = bool(ucb_d <= 1.0)
            wall_s = time.time() - t0

            fb_ms, ungov_ms, gov_ms = [], [], []
            for idx in range(20):
                t_list, cap = insts[idx]
                for sd in [1000, 1001, 1002]:
                    r_local = np.random.default_rng(sd * 100 + idx)
                    nz = r_local.lognormal(-0.045, 0.3, len(t_list))
                    m_fb = simulate_4d(t_list, cap, BASELINES[fb_d], nz)["makespan"]
                    m_ug = simulate_4d(t_list, cap, cand_fn, nz)["makespan"]
                    m_gv = m_ug if cert_d else m_fb
                    fb_ms.append(m_fb)
                    ungov_ms.append(m_ug)
                    gov_ms.append(m_gv)
            viol = sum(1 for g, f in zip(gov_ms, fb_ms) if g > 1.02 * f)
            gain = float(np.mean([(1.0 - g / f) * 100.0 for g, f in zip(gov_ms, fb_ms)]))
            report["md2pos_v11"][f"{dom}_N{N}"] = {
                "fallback": fb_d,
                "fb_mean_makespan": float(np.mean(fb_ms)),
                "ungov_mean_makespan": float(np.mean(ungov_ms)),
                "gov_mean_makespan": float(np.mean(gov_ms)),
                "ucb": ucb_d,
                "certified": cert_d,
                "violations": f"{viol}/60",
                "mean_gain_pct": gain,
                "wall_s": wall_s,
            }
            print(f"=== 2. MD2POS {dom} N={N} (60 paired runs) ===")
            print(json.dumps(report["md2pos_v11"][f"{dom}_N{N}"], indent=2))

    json.dump(report, open(OUT_PATH, "w", encoding="utf-8"), indent=2)
    print("Saved alignment results to:", OUT_PATH)

if __name__ == "__main__":
    main()
