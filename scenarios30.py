"""
scenarios30.py -- the 30 WGS change scenarios of the paper (D1-D10, S1-S10, Sem1-Sem10), implemented
as actual simulator mechanisms.  Place in problems/genomic_scheduling/ (or anywhere on sys.path).

Why: in the original code the 30 scenario descriptions were only prompt text; the simulator
implemented 5 scenes (S1-S5 in instances.py). This module implements every description literally.
prob.py / instances.py are NOT modified, so all earlier results stay reproducible.

World (baseline 'B30'):
  * samples arrive by a Poisson process: N ~ Poisson(lambda * H / 100), lambda = 5, H = 100, arrival
    times = sorted Uniform(0, H) (N >= 1).                                          -> D4: lambda 5 -> 10
  * each sample is a pipeline of L = 5 stage tasks (chain): alignment -> processing x (L-2) -> variant_calling
                                                                                    -> S3: L 5 -> 8
  * cross-sample dependencies: a stage-k task of sample i also depends on the stage-(k-1) task of every
    EARLIER-arrived sample j with probability p = 0.3 (joint processing)            -> S2: p 0.3 -> 0.6
  * stage runtimes ~ LogNormal(ln 10, 0.5) (true) ; estimated_runtime = runtime * U(0.6, 1.4)
                                                                                    -> D1: LN(ln15, 0.8); D5: sigma 0.5 -> 1.0
  * resources: D = 2 dimensions, CPU (capacity C_cpu) and memory (C_mem)            -> S1: C -> 0.7C (all dims)
                                                                                    -> S5: + GPU dimension (D = 3)
                                                                                    -> D2: CPU & memory needs x1.5
  * S4 parallel-to-serial: the processing stages (the stage type with the most parallelism, L-2 per sample) need an
    exclusive lock (capacity 1), so they run one at a time across all samples. (variant_calling was not used: with
    32/64 GB memory needs and a 56 GB pool those tasks are already serial in B30, which made the lock a no-op.)
  * sample weights ~ Uniform(0.5, 1.5)                                              -> D3: categorical {1,5,10} (p=.7,.2,.1)
  * every sample has a zone in {A, B, C} (used only by the Sem4 objective)
  * deadline of a stage task = sample release + U(1.5, 4) x cumulative true work of the sample up to that stage
  * objective = makespan (all D and S scenarios)
Semantic scenarios keep the B30 workload and change ONLY the objective (all per-task means, lower = better):
  Sem1 makespan -> mean weighted flow time        mean_j w_j (C_j - r_j)
  Sem2 total completion -> max lateness           max_j (C_j - d_j) + max_j d_j   (instance-constant shift, keeps it > 0)
  Sem3 add variance penalty                       makespan + 1.0 * std_j(C_j - r_j)
  Sem4 zone priority (geographic weights)         mean_j z_j (C_j - r_j),  z = {A: 3, B: 1, C: 0.5}
  Sem5 cost + latency                             mean flow time + 0.05 * mean time-of-use CPU cost
                                                  (price 3 in [20,60) of every 100-unit cycle, else 1; cost_j = cpu_j * integral of price over [S_j, C_j])
  Sem6..Sem10 = sums of the component objectives named in the description.
Combinations D6..D10, S6..S10 apply the listed component changes together.

Scheduling (generalises GenomicScheduling._simulate, identical when releases=0, no precedence, one resource):
  tasks are ordered ONCE by -priority(task) (stable); at every event the dispatcher keeps running tasks,
  then scans the remaining tasks in that order and starts every task that is released, whose predecessors
  are complete, and that fits in every resource dimension. Time advances to the next completion or release.
New task attributes available to priority(task): release_time, stage, n_stages, n_predecessors,
n_successors, downstream_work (estimated critical-path work from this task to the sink), mem_need, gpu_need,
needs_lock, zone, sample_id -- in addition to the old fields (runtime, estimated_runtime, resource_need,
weight, deadline, task_type).
"""
from __future__ import annotations

import math
import sys
import types
import warnings
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

# ------------------------------------------------------------------ world parameters
H = 100.0
BASE = dict(
    arrival_rate=5.0,          # samples per 100 time units
    depth=5,                   # pipeline depth L
    dep_density=0.3,           # cross-sample dependency probability p
    rt_mu=math.log(10.0), rt_sigma=0.5,
    # capacities calibrated (pre-stated rule): B30 CPU utilisation under the best static rule in [0.6, 0.8],
    # grid {48/128, 32/96, 24/64, 20/56, 16/48}; 20/56 gives 0.70 (closest to 0.7). A task never needs more
    # than capacity (needs are capped), so a 32-core variant-calling task occupies the whole CPU pool.
    cpu_cap=20.0, mem_cap=56.0, gpu_cap=None, cap_factor=1.0,
    need_factor=1.0,
    serial_lock=False,
    weights="uniform",         # uniform(0.5,1.5) | categorical(1,5,10)
    work_scale=1.0,            # runtime multiplier (S3 keeps sample work constant: 5/8)
    objective="makespan",
)
CPU_CHOICES = {"alignment": [8, 16], "processing": [4, 8], "variant_calling": [8, 16, 32]}
MEM_CHOICES = {"alignment": [16, 32], "processing": [8, 16], "variant_calling": [32, 64]}
ZONE_W = {"A": 3.0, "B": 1.0, "C": 0.5}

DIST = {
    "D1": dict(rt_mu=math.log(15.0), rt_sigma=0.8),
    "D2": dict(need_factor=1.5),
    "D3": dict(weights="categorical"),
    "D4": dict(arrival_rate=10.0),
    "D5": dict(rt_sigma=1.0),
}
STRUCT = {
    "S1": dict(cap_factor=0.7),
    "S2": dict(dep_density=0.6),
    "S3": dict(depth=8, work_scale=5.0 / 8.0),
    "S4": dict(serial_lock=True),
    "S5": dict(gpu_cap=4.0),
}
SEM = {
    "Sem1": ["wflow"], "Sem2": ["lmax"], "Sem3": ["makespan", "flowstd"], "Sem4": ["zoneflow"], "Sem5": ["flow", "tou"],
}
COMBOS = {
    "D6": ["D1", "D2"], "D7": ["D1", "D3"], "D8": ["D2", "D4"], "D9": ["D3", "D5"], "D10": ["D1", "D2", "D3"],
    "S6": ["S1", "S2"], "S7": ["S1", "S3"], "S8": ["S2", "S4"], "S9": ["S3", "S5"], "S10": ["S1", "S2", "S3"],
    "Sem6": ["Sem1", "Sem2"], "Sem7": ["Sem1", "Sem3"], "Sem8": ["Sem2", "Sem4"], "Sem9": ["Sem3", "Sem5"],
    "Sem10": ["Sem1", "Sem2", "Sem3"],
}
DESCRIPTIONS = {  # the paper's scenario descriptions (run_wgs_extend_seeds.CORE_SCENES), now implemented
    "D1": "Processing time shift: LN(log10,0.5)->LN(log15,0.8)",
    "D2": "Resource requirement increase", "D3": "Task weight introduction: uniform->categorical(1,5,10)",
    "D4": "Arrival rate change: Poisson(5)->Poisson(10)", "D5": "Processing time variance increase",
    "D6": "Combination: D1+D2", "D7": "Combination: D1+D3", "D8": "Combination: D2+D4", "D9": "Combination: D3+D5",
    "D10": "Combination: D1+D2+D3",
    "S1": "Capacity reduction: C->0.7C (machine failure)", "S2": "Dependency density increase: p=0.3->0.6",
    "S3": "Pipeline depth increase: L=5->L=8", "S4": "Parallel-to-serial transition",
    "S5": "Resource dimension addition: D=2->D=3", "S6": "Combination: S1+S2", "S7": "Combination: S1+S3",
    "S8": "Combination: S2+S4", "S9": "Combination: S3+S5", "S10": "Combination: S1+S2+S3",
    "Sem1": "Makespan->weighted flow time", "Sem2": "Total completion time->max lateness",
    "Sem3": "Fairness: add variance penalty", "Sem4": "Zone priority: add geographic weights",
    "Sem5": "Multi-objective: cost+latency", "Sem6": "Combination: Sem1+Sem2", "Sem7": "Combination: Sem1+Sem3",
    "Sem8": "Combination: Sem2+Sem4", "Sem9": "Combination: Sem3+Sem5", "Sem10": "Combination: Sem1+Sem2+Sem3",
}
OBJ_TEXT = {
    "makespan": "makespan (max completion time)",
    "wflow": "mean weighted flow time, mean_j weight_j*(C_j - release_j)",
    "lmax": "maximum lateness, max_j (C_j - deadline_j)",
    "flowstd": "standard deviation of flow times (variance/fairness penalty)",
    "zoneflow": "mean zone-weighted flow time with zone weights A=3, B=1, C=0.5 (task.zone)",
    "flow": "mean flow time",
    "tou": "0.05 x mean time-of-use CPU cost (price 3 during [20,60) of every 100-unit cycle, else 1)",
}
# [r2-state-patch]
_STATE30_TEXT = (" Available runtime state fields (second argument `state` in def priority(task, state)): "
                 "state.now (current time), state.time_mod_100 (now % 100, for time-of-use pricing [20,60)), "
                 "state.cpu_util, state.mem_util, state.gpu_util (current utilisation in [0,1]), "
                 "state.n_waiting, state.n_eligible, state.n_running (queue counts).")
FIELDS_TEXT = ("Available task fields: estimated_runtime, resource_need (CPU cores), mem_need, gpu_need, needs_lock, "
               "weight, deadline, release_time, task_type ('alignment'|'processing'|'variant_calling'), stage, n_stages, "
               "n_predecessors, n_successors, downstream_work (estimated work from this task to the end of its pipeline "
               "including dependants), zone ('A'|'B'|'C'), sample_id. Tasks are dispatched in descending priority "
               "among released tasks whose predecessors are finished and that fit all resource capacities.")


def tier_of(sid: str) -> str:
    return "semantic" if sid.startswith("Sem") else ("structural" if sid.startswith("S") else "distributional")


def components(sid: str) -> List[str]:
    return COMBOS.get(sid, [sid])


def _split(sid: str):
    """'D1@wflow' -> ('D1', 'wflow'): same workload as D1, objective overridden (Referee-2 experiment)."""
    return tuple(sid.split("@", 1)) if "@" in sid else (sid, None)


def scenario_params(sid: str) -> dict:
    """World parameters for a scenario id ('B30' = baseline; 'X@obj' overrides the objective)."""
    sid, override = _split(sid)
    p = dict(BASE)
    if override:
        p = scenario_params(sid)
        p["objective"] = override
        return p
    if sid == "B30":
        return p
    objs = []
    for c in components(sid):
        if c in DIST:
            p.update(DIST[c])
        elif c in STRUCT:
            p.update(STRUCT[c])
        elif c in SEM:
            objs += [o for o in SEM[c] if o not in objs]
        else:
            raise KeyError(sid)
    if objs:
        p["objective"] = "+".join(objs)
    return p


def scene_name(sid: str) -> str:
    return f"S30_{sid}"


def description(sid: str) -> str:
    p = scenario_params(sid)
    obj = " + ".join(OBJ_TEXT[o] for o in p["objective"].split("+"))
    return f"{DESCRIPTIONS[_split(sid)[0]]}. Current objective to minimise: {obj}. {FIELDS_TEXT}"


# ------------------------------------------------------------------ tasks and generator
@dataclass
class Task30:
    id: int
    task_type: str
    runtime: float
    estimated_runtime: float
    resource_need: float
    weight: float
    deadline: float
    release_time: float = 0.0
    mem_need: float = 0.0
    gpu_need: float = 0.0
    needs_lock: int = 0
    stage: int = 0
    n_stages: int = 1
    sample_id: int = 0
    zone: str = "A"
    predecessors: List[int] = field(default_factory=list)
    n_predecessors: int = 0
    n_successors: int = 0
    downstream_work: float = 0.0
    speed: float = 1.0
    base_runtime: float = 0.0


def generate_instance(p: dict, seed: int):
    rng = np.random.RandomState(seed)
    n_samples = max(1, rng.poisson(p["arrival_rate"] * H / 100.0))
    arrivals = np.sort(rng.uniform(0.0, H, n_samples))
    arrivals -= arrivals[0]                      # first sample arrives at t=0
    L = int(p["depth"])
    types_ = ["alignment"] + ["processing"] * max(0, L - 2) + (["variant_calling"] if L >= 2 else [])
    tasks, by = [], {}
    for i in range(n_samples):
        w = rng.uniform(0.5, 1.5) if p["weights"] == "uniform" else float(rng.choice([1, 5, 10], p=[.7, .2, .1]))
        zone = rng.choice(["A", "B", "C"])
        cum = 0.0
        for k in range(L):
            tt = types_[k]
            rt = max(0.5, rng.lognormal(p["rt_mu"], p["rt_sigma"]) * p["work_scale"])
            est = rt * rng.uniform(0.6, 1.4)
            cpu = float(rng.choice(CPU_CHOICES[tt])) * p["need_factor"]
            mem = float(rng.choice(MEM_CHOICES[tt])) * p["need_factor"]
            gpu = float(rng.choice([1, 2])) if (p["gpu_cap"] and tt == "variant_calling" and rng.random() < 0.6) else 0.0
            cum += rt
            dl = arrivals[i] + rng.uniform(1.5, 4.0) * cum
            t = Task30(id=len(tasks), task_type=tt, runtime=rt, estimated_runtime=est, resource_need=cpu,
                       weight=float(w), deadline=float(dl), release_time=float(arrivals[i]), mem_need=mem,
                       gpu_need=gpu, needs_lock=int(p["serial_lock"] and tt == "processing"),
                       stage=k, n_stages=L, sample_id=i, zone=str(zone), base_runtime=rt)
            by[(i, k)] = t
            tasks.append(t)
    for i in range(n_samples):
        for k in range(1, L):
            t = by[(i, k)]
            t.predecessors.append(by[(i, k - 1)].id)
            for j in range(i):                      # only earlier-arrived samples
                if rng.random() < p["dep_density"]:
                    t.predecessors.append(by[(j, k - 1)].id)
    succ = {t.id: [] for t in tasks}
    for t in tasks:
        t.n_predecessors = len(t.predecessors)
        for q in t.predecessors:
            succ[q].append(t.id)
    for t in tasks:
        t.n_successors = len(succ[t.id])
    memo = {}
    for t in reversed(tasks):                    # successors always have larger ids
        memo[t.id] = t.estimated_runtime + max((memo[s] for s in succ[t.id]), default=0.0)
        t.downstream_work = memo[t.id]
    cf = p["cap_factor"]
    caps = {"cpu": p["cpu_cap"] * cf, "mem": p["mem_cap"] * cf}
    if p["gpu_cap"]:
        caps["gpu"] = p["gpu_cap"] * cf
    if p["serial_lock"]:
        caps["lock"] = 1.0
    for t in tasks:                              # a single task never exceeds capacity
        t.resource_need = min(t.resource_need, caps["cpu"])
        t.mem_need = min(t.mem_need, caps["mem"])
        if "gpu" in caps:
            t.gpu_need = min(t.gpu_need, caps["gpu"])
    return tasks, caps


def generate_instance_set(sid: str, n_instances: int, base_seed: int):
    # the objective override does not change the workload: 'D1@wflow' instances == 'D1' instances
    p = scenario_params(sid)
    return [dict(zip(("tasks", "caps"), generate_instance(p, base_seed + i))) for i in range(n_instances)]


# ------------------------------------------------------------------ simulator
def _need(t, dim):
    return {"cpu": t.resource_need, "mem": getattr(t, "mem_need", 0.0), "gpu": getattr(t, "gpu_need", 0.0),
            "lock": float(getattr(t, "needs_lock", 0))}[dim]


def simulate(tasks, caps: Dict[str, float], priority_func):
    """Returns ({task.id: (start, completion)}). Supports static priority(task) and state-aware priority(task, state)."""
    import inspect as _insp
    from types import SimpleNamespace as _NS
    try:
        use_state = len(_insp.signature(priority_func).parameters) >= 2
    except Exception:
        use_state = False
    if not use_state:
        try:
            order = sorted(tasks, key=lambda t: -priority_func(t))
        except Exception:
            order = list(tasks)
    else:
        order = list(tasks)
    dims = list(caps)
    remaining = [(t, t.runtime) for t in order]
    started, done, start_t, comp = set(), set(), {}, {}
    rel = sorted({getattr(t, "release_time", 0.0) for t in tasks if getattr(t, "release_time", 0.0) > 0})
    current_time, itr, max_iter = 0.0, 0, len(tasks) * 20

    def eligible(t):
        return (getattr(t, "release_time", 0.0) <= current_time + 1e-12
                and all(q in done for q in getattr(t, "predecessors", ())))

    while remaining and itr < max_iter:
        itr += 1
        running, waiting = [], []
        used = dict.fromkeys(dims, 0.0)
        for task, rem in remaining:
            if task.id in started:
                running.append((task, rem))
                for d in dims:
                    used[d] += _need(task, d)
            else:
                waiting.append((task, rem))
        if use_state and waiting:
            elig_cnt = sum(1 for t, _ in waiting if eligible(t))
            st = _NS(
                now=current_time,
                time_mod_100=current_time % 100.0,
                cpu_util=used["cpu"] / max(caps["cpu"], 1e-9),
                mem_util=used["mem"] / max(caps["mem"], 1e-9),
                gpu_util=(used.get("gpu", 0.0) / caps["gpu"]) if caps.get("gpu") else 0.0,
                n_waiting=len(waiting),
                n_eligible=elig_cnt,
                n_running=len(running),
            )
            try:
                waiting.sort(key=lambda item: -float(priority_func(item[0], st)))
            except Exception:
                pass
        still_waiting = []
        for task, rem in waiting:
            if eligible(task) and all(used[d] + _need(task, d) <= caps[d] for d in dims):
                running.append((task, rem)); started.add(task.id); start_t[task.id] = current_time
                for d in dims:
                    used[d] += _need(task, d)
            else:
                still_waiting.append((task, rem))
        waiting = still_waiting
        if not running:
            el = [i for i, (t, _) in enumerate(waiting) if eligible(t)]
            if el:                                   # same as old code: force the first eligible task
                t, rt = waiting.pop(el[0]); running = [(t, rt)]; started.add(t.id); start_t[t.id] = current_time
            else:                                    # nothing released yet: jump to the next release
                nxt = [r for r in rel if r > current_time + 1e-12]
                if not nxt:
                    break
                current_time = nxt[0]
                remaining = waiting
                continue
        step = min(rt for _, rt in running)
        nxt = [r for r in rel if r > current_time + 1e-12]
        if nxt and any(t.id not in started for t, _ in waiting):
            step = min(step, nxt[0] - current_time)
        current_time += step
        new_remaining = []
        for task, rem in running:
            if rem - step < 0.01:
                comp[task.id] = current_time; done.add(task.id)
            else:
                new_remaining.append((task, rem - step))
        remaining = new_remaining + waiting
    for task, _ in remaining:                        # same quirk as the old simulator
        current_time += 1.0
        comp[task.id] = current_time
        start_t.setdefault(task.id, current_time - 1.0)
    return {k: (start_t.get(k, comp[k]), comp[k]) for k in comp}


def _tou_cost(cpu, s, c):
    """CPU x integral of price over [s, c]; price 3 in [20,60) mod 100, else 1."""
    def F(x):
        cyc, r = divmod(x, 100.0)
        return cyc * (100 + 2 * 40) + r + 2 * max(0.0, min(r, 60.0) - 20.0)
    return cpu * (F(c) - F(s))


def objective_value(obj: str, tasks, sc) -> float:
    C = np.array([sc[t.id][1] for t in tasks])
    S = np.array([sc[t.id][0] for t in tasks])
    r = np.array([t.release_time for t in tasks])
    w = np.array([t.weight for t in tasks])
    d = np.array([t.deadline for t in tasks])
    F = C - r
    total = 0.0
    for o in obj.split("+"):
        if o == "makespan":
            total += C.max()
        elif o == "wflow":
            total += float(np.mean(w * F))
        elif o == "lmax":
            total += float(np.max(C - d) + d.max())
        elif o == "flowstd":
            total += float(np.std(F))
        elif o == "zoneflow":
            total += float(np.mean(np.array([ZONE_W[t.zone] for t in tasks]) * F))
        elif o == "flow":
            total += float(np.mean(F))
        elif o == "tou":
            total += 0.05 * float(np.mean([_tou_cost(t.resource_need, S[i], C[i]) for i, t in enumerate(tasks)]))
        elif o == "total_completion":
            total += float(np.mean(C))
        else:
            raise KeyError(o)
    return float(total)


# ------------------------------------------------------------------ GenomicScheduling-compatible problem class
class Scenario30Scheduling:
    """Drop-in for GenomicScheduling (same constructor/evaluate/evaluate_with_scores/baseline_makespan contract).
    `scene` is 'S30_<id>' (e.g. 'S30_D4') or 'S30_B30'. n_tasks is ignored (instances are sample-based)."""

    def __init__(self, scene="S30_B30", n_instances=10, n_tasks=20, scene_context="", seed=None):
        self.scene, self.sid = scene, scene[len("S30_"):]
        self.params = scenario_params(self.sid)
        self.objective = self.params["objective"]
        base_seed = 1000 if seed is None else 1000 + seed * 10000   # same seeding rule as GenomicScheduling
        self.instances = generate_instance_set(self.sid, n_instances, base_seed)
        self.n_tasks = n_tasks
        self.baseline_makespan = self._eval_baseline()

    def _score(self, inst, pf):
        return objective_value(self.objective, inst["tasks"], simulate(inst["tasks"], inst["caps"], pf))

    def _eval_baseline(self):
        return float(np.mean([self._score(inst, lambda t: np.random.random()) for inst in self.instances]))

    def _compile(self, code_string):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            module = types.ModuleType("heuristic_module_s30")
            exec(code_string, module.__dict__)
            sys.modules[module.__name__] = module
            return getattr(module, "priority", None)

    def evaluate(self, code_string):
        try:
            pf = self._compile(code_string)
            if pf is None:
                return None
            avg = float(np.mean([self._score(inst, pf) for inst in self.instances]))
            return (self.baseline_makespan - avg) / self.baseline_makespan
        except Exception:
            return None

    def evaluate_with_scores(self, code_string):
        try:
            pf = self._compile(code_string)
            if pf is None:
                return None, None
            s = np.array([self._score(inst, pf) for inst in self.instances], dtype=float)
            return float(s.mean()), s
        except Exception:
            return None, None


ALL_IDS = [f"D{i}" for i in range(1, 11)] + [f"S{i}" for i in range(1, 11)] + [f"Sem{i}" for i in range(1, 11)]


# ------------------------------------------------------------------ static rule library for the 30-scenario world
# The five original rules plus two standard rules that only make sense once releases and precedence exist
# (FIFO by release time; MWKR = most estimated work remaining downstream). Including them keeps the
# certified fallback library honest: without them the fallback would be artificially weak.
BASELINES30 = {
    "SPT": "\ndef priority(task):\n    return -task.estimated_runtime\n",
    "LPT": "\ndef priority(task):\n    return task.estimated_runtime\n",
    "EDF": "\ndef priority(task):\n    return -task.deadline\n",
    "WSJF": "\ndef priority(task):\n    return task.weight / max(task.estimated_runtime, 0.01)\n",
    "ResourceEfficient": "\ndef priority(task):\n    return -task.resource_need\n",
    "FIFO": "\ndef priority(task):\n    return -task.release_time\n",
    "MWKR": "\ndef priority(task):\n    return task.downstream_work\n",
}
