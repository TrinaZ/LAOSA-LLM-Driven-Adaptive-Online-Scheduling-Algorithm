"""
fab30.py -- a re-entrant semiconductor wafer-fab simulator with the 30 fab change scenarios of the paper
(FD1-FD10 distributional, FS1-FS10 structural, FSem1-FSem10 semantic) implemented as simulator mechanisms.
Interface mirrors scenarios30.py (scenario_params, generate_instance, simulate, objective_value, Fab30Scheduling,
BASELINES_FAB, FAB_IDS, tier_of, scene_name, description), so the LAOSA driver and all offline analyses run unchanged.

Why a new module: the simulator behind the original fab results is lost; the reconstruction in the package
(semiconductor_scheduler_reconstructed.py) schedules a static batch without lot routes and maps half of the semantic
scenes to proxy objectives. This module implements every scenario description literally, and was calibrated by a
rule stated before any LLM run (see CALIBRATION below).

World (baseline 'FB', time unit = hours, horizon H = 24 h of releases):
  * lots arrive by a Poisson process: N ~ Poisson(lam * H / 24) (>= 1), release times sorted U(0, H)
  * product mix: A (logic) 0.4, B (memory) 0.3, C (analog) 0.2, E (engineering/R&D) 0.1; each product has a fixed
    re-entrant route of 12 steps (E: 15 steps) over 8 machine groups, with 3 lithography visits
  * lot size 25 wafers; step time = (setup_g + per_wafer_g * size) * LN(0, sigma), sigma = 0.25 (diffusion: fixed
    batch time); rules see estimated_runtime = true time * U(0.8, 1.2)
  * priority classes: normal (weight 1) 0.75, hot (weight 3) 0.20, super-hot (weight 10) 0.05
  * due dates: lot due date = release + FF * raw route work, FF ~ U(2, 4) (hot / super-hot: U(1.3, 2)); each step has
    the operation due date release + FF * cumulative raw work up to and including the step
  * q-time: the step after every 'clean' step has qtime_limit = 2 h (it should start within 2 h of the clean step's end)
  * machine groups and capacities (machines): clean 3, diffusion 3, litho 2, etch 4, implant 2, cvd 3, cmp 2, metrology 2
Dispatching: tasks (lot steps) are ranked once by priority (stable); whenever a machine of group g is free, the
highest-ranked released task of group g whose predecessor step is complete is started (non-preemptive, one machine
per step). This is the list-scheduling rule of scenarios30.simulate specialised to unit requirements on one group,
implemented event-driven (O(n log n)). Maintenance windows remove a group's capacity for new starts.
Base objective (distributional and structural scenarios): mean lot cycle time.
"""
from __future__ import annotations

import heapq, math, sys, types, warnings
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

H = 24.0
GROUPS = ["clean", "diffusion", "litho", "etch", "implant", "cvd", "cmp", "metrology"]
CAPS = {"clean": 3, "diffusion": 3, "litho": 2, "etch": 4, "implant": 2, "cvd": 3, "cmp": 2, "metrology": 2}
TIME = {"clean": (0.10, 0.02), "diffusion": (1.50, 0.0), "litho": (0.25, 0.05), "etch": (0.20, 0.04),
        "implant": (0.20, 0.03), "cvd": (0.30, 0.04), "cmp": (0.20, 0.03), "metrology": (0.10, 0.01)}
POWER = {"clean": 1.0, "diffusion": 2.0, "litho": 3.0, "etch": 1.5, "implant": 1.5, "cvd": 1.5, "cmp": 1.0, "metrology": 0.5}
ROUTES = {
    "A": ["clean", "diffusion", "litho", "etch", "implant", "clean", "cvd", "litho", "etch", "cmp", "litho", "metrology"],
    "B": ["clean", "cvd", "litho", "etch", "clean", "diffusion", "litho", "implant", "cmp", "litho", "etch", "metrology"],
    "C": ["clean", "diffusion", "litho", "implant", "etch", "clean", "cvd", "litho", "etch", "metrology", "litho", "cmp"],
}
ROUTES["E"] = [g for s in ROUTES["A"] for g in ([s, "metrology"] if s == "litho" else [s])]          # 15 steps
NEW_PRODUCT = ROUTES["A"][:6] + ["clean", "cvd", "litho", "etch", "metrology"] + ROUTES["A"][6:]     # 17 steps

# Due dates, q-time and SLA (stated before any LLM run; a first version with due-date factors U(2,4)/U(1.3,2), a 2 h
# q-time after clean steps and a 48 h SLA made the corresponding objectives identically ~0 in this time scale, where a
# route takes ~14 h): due-date factor U(1.05,1.6) for normal and U(1.0,1.25) for hot/super-hot lots; q-time on every
# lithography step (time from the end of the lot's previous step), limit = 80th percentile of that wait under FIFO in
# the baseline scene (calibrate_qtime()); hot-lot SLA = 1.25 x the lot's raw processing time.
DUE_NORMAL, DUE_HOT, SLA_FACTOR = (1.05, 1.6), (1.0, 1.25), 1.25
QTIME = 1.579  # set by calibrate_qtime() (80th percentile, FIFO, baseline)

BASE = dict(lam=13.0, mix={"A": 0.4, "B": 0.3, "C": 0.2, "E": 0.1}, lot_size=25, sigma=0.25,
            classes=(0.75, 0.20, 0.05), caps=dict(CAPS), arrival_window=1.0, extra_metrology=False,
            new_product_share=0.0, extra_litho_loop=False, maintenance=None, objective="cycle")
# CALIBRATION (rule stated before any LLM run, as for the WGS world): choose lam (lots per 24 h) from
# {4, ..., 16} so that baseline lithography utilisation under the best static rule is closest to 0.70
# within [0.60, 0.80]. calibrate() below reproduces the choice; the result is fixed in BASE['lam']. (A first grid
# {4, ..., 10} topped out at 0.61 and was extended before any LLM run; utilisation counts the drain after the last release.)

DIST = {
    "FD1": dict(lam_mult=0.3), "FD2": dict(lam_mult=3.0), "FD3": dict(lot_size=12, lam_mult=2.0, mix={"A": 0.2, "B": 0.2, "C": 0.2, "E": 0.4}),
    "FD4": dict(lam_mult=2.0, classes=(0.60, 0.20, 0.20)), "FD5": dict(classes=(0.50, 0.20, 0.30)),
    "FD6": dict(lot_size=12, lam_mult=2.0), "FD7": dict(classes=(0.30, 0.45, 0.25)), "FD8": dict(sigma=0.55),
    "FD9": dict(mix={"A": 0.27, "B": 0.2, "C": 0.13, "E": 0.4}), "FD10": dict(arrival_window=0.4),
}
STRUCT = {
    "FS1": dict(extra_metrology=True), "FS2": dict(cap_set={"litho": 3}),
    "FS3": dict(cap_set={g: max(1, int(round(c * 0.7))) for g, c in CAPS.items()}),
    "FS4": dict(cap_set={"litho": 1, "etch": 2}), "FS5": dict(new_product_share=0.25, cap_set={g: max(1, int(round(c * 0.7))) for g, c in CAPS.items()}),
    "FS6": dict(cap_set={"etch": 2}), "FS7": dict(cap_set={"litho": 1}), "FS8": dict(maintenance=("clean", 6.0, 10.0)),
    "FS9": dict(new_product_share=0.25), "FS10": dict(extra_litho_loop=True),
}
SEM = {"FSem1": "maxgroupwait", "FSem2": "cycle+carbon", "FSem3": "cycle+qtime+cost", "FSem4": "hottard+wafercompl",
       "FSem5": "makespan", "FSem6": "hottard+tie", "FSem7": "hotsla+tie", "FSem8": "cycle+hottard",
       "FSem9": "wafercompl", "FSem10": "qtime+tie"}
CATALOG = {  # original fab scene names (fab_matrix_8seeds.json) -> implementation
    "FD1": ("SD_arrival_drop", "Arrival rate x0.3: orders shrink, line half empty"),
    "FD2": ("SD_arrival_surge", "Arrival rate x3: customer demand surge"),
    "FD3": ("SD_combo_small_mix", "Combination: small lots + product-mix change"),
    "FD4": ("SD_combo_surge_hot", "Combination: arrival rate x2 + super-hot lots 20%"),
    "FD5": ("SD_hot_lot_surge", "Super-hot lot share 5% -> 30%"),
    "FD6": ("SD_lot_size_change", "Lot size 25 -> 12 wafers (small lots, more of them)"),
    "FD7": ("SD_priority_drift", "Priority mix drifts from normal towards hot/super-hot"),
    "FD8": ("SD_process_time_var", "Process-time variability increases (equipment ageing)"),
    "FD9": ("SD_recipe_mix_shift", "Product mix: engineering (R&D) lots 10% -> 40%"),
    "FD10": ("SD_shift_change", "Shift change: releases bunched in the first 40% of the day (night-shift rhythm)"),
    "FS1": ("SS_bottleneck_shift", "New inspection step after every lithography and etch step: metrology becomes the bottleneck"),
    "FS2": ("SS_capacity_expand", "Capacity expansion: one more lithography tool (2 -> 3)"),
    "FS3": ("SS_capacity_reduce", "Line reduction: about 30% fewer machines in every group"),
    "FS4": ("SS_combo_litho_etch", "Combination: lithography (2 -> 1) and etch (4 -> 2) failures"),
    "FS5": ("SS_combo_new_reduce", "Combination: new product introduction + line reduction"),
    "FS6": ("SS_etch_failure", "Etch group failure: 4 -> 2 tools"),
    "FS7": ("SS_litho_failure", "Lithography failure: 2 -> 1 tool (50% capacity loss)"),
    "FS8": ("SS_maintenance_win", "Planned maintenance: all clean tools down for 4 hours (hours 6-10)"),
    "FS9": ("SS_new_product", "New product (25% of lots) with 5 extra steps, changing the re-entrant route"),
    "FS10": ("SS_reentrant_add", "New process adds one more lithography-etch loop to every route"),
    "FSem1": ("SSem_balance", "New objective: balance machine groups (minimise the worst group's mean queueing time)"),
    "FSem2": ("SSem_carbon", "New objective: cycle time + carbon (energy x time-varying grid carbon intensity)"),
    "FSem3": ("SSem_combo_all", "Combination: cycle time + yield (q-time violations) + energy cost"),
    "FSem4": ("SSem_combo_hot_tput", "Combination: hot-lot tardiness + wafer throughput"),
    "FSem5": ("SSem_cost_min", "Objective switch: maximise utilisation (minimise makespan)"),
    "FSem6": ("SSem_cycle_to_hot", "Objective switch: cycle time -> hot-lot on-time delivery"),
    "FSem7": ("SSem_hot_sla", "SLA: every hot lot must finish within its cycle-time SLA (the original 48 h, scaled to 1.25 x raw processing time)"),
    "FSem8": ("SSem_multi_obj", "Multi-objective: cycle time + hot-lot tardiness"),
    "FSem9": ("SSem_throughput", "Objective switch: cycle time -> maximise wafer output"),
    "FSem10": ("SSem_yield_focus", "New objective: yield first (avoid q-time violations), slower is acceptable"),
}
OBJ_TEXT = {
    "cycle": "mean lot cycle time (completion of last step - lot release)",
    "makespan": "makespan (completion of the last lot), i.e. maximise utilisation",
    "wafercompl": "wafer-weighted mean lot completion time (maximises cumulative wafer output)",
    "hottard": "mean tardiness of hot and super-hot lots (weight >= 3) per lot",
    "hotsla": "5 x hours by which hot/super-hot lots exceed their cycle-time SLA (1.25 x the lot's raw processing time), per lot",
    "qtime": "10 x number of q-time violations per lot (a step with qtime_limit > 0 starting later than qtime_limit after the lot's previous step ended)",
    "carbon": "0.05 x energy-weighted carbon (machine power x grid intensity: 3 between hours 8 and 20 of each day, else 1), per lot",
    "cost": "0.05 x energy cost (machine power x price: 2 between hours 8 and 20 of each day, else 1), per lot",
    "maxgroupwait": "the largest mean queueing time over the machine groups",
    "tie": "0.1 x mean lot cycle time",
}
FIELDS_TEXT = ("Each task is one process step of one wafer lot. Available task fields: estimated_runtime (hours), "
               "task_type (machine group: 'clean'|'diffusion'|'litho'|'etch'|'implant'|'cvd'|'cmp'|'metrology'), "
               "weight (1 normal, 3 hot, 10 super-hot), deadline (operation due date), release_time (lot release), "
               "stage (step index in the lot's route), n_stages (route length), sample_id (lot id), zone (product: "
               "'A'|'B'|'C'|'D'|'E'), downstream_work (estimated remaining work of the lot from this step), "
               "n_predecessors, n_successors, lot_size (wafers), qtime_limit (hours; > 0 for lithography steps, which should "
               "start within that time after the lot's previous step ended). Each step needs one machine of its group. Tasks are "
               "dispatched in descending priority among released steps whose previous step is finished.")


def tier_of(sid: str) -> str:
    return "semantic" if sid.startswith("FSem") else ("structural" if sid.startswith("FS") else "distributional")


def scenario_params(sid: str) -> dict:
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    if sid == "FB":
        return p
    if sid in DIST:
        d = DIST[sid]
        p["lam"] = p["lam"] * d.get("lam_mult", 1.0)
        for k in ("lot_size", "mix", "classes", "sigma", "arrival_window"):
            if k in d:
                p[k] = d[k]
    elif sid in STRUCT:
        d = STRUCT[sid]
        p["caps"].update(d.get("cap_set", {}))
        for k in ("extra_metrology", "new_product_share", "extra_litho_loop", "maintenance"):
            if k in d:
                p[k] = d[k]
    elif sid in SEM:
        p["objective"] = SEM[sid]
    else:
        raise KeyError(sid)
    return p


def scene_name(sid: str) -> str:
    return f"F30_{sid}"


def description(sid: str) -> str:
    import os as _os
    p = scenario_params(sid)
    obj = " + ".join(OBJ_TEXT[o] for o in p["objective"].split("+"))
    st_txt = (" Available runtime state fields (second argument `state` in def priority(task, state)): "
              "state.now (hours), state.hour_of_day (now % 24, for peak grid carbon/price in [8,20)), "
              "state.qtime_wait (hours already waited since previous step ended, >0 for litho steps), "
              "state.group_queue_len (waiting lots at this machine group), "
              "state.litho_queue_len (waiting lots at lithography bottleneck), "
              "state.lot_slack (task.lot_due - now - task.downstream_work)."
              if _os.environ.get("LAOSA_STATE_AWARE") == "1" else "")
    return f"{CATALOG[sid][1]}. Current objective to minimise: {obj}. {FIELDS_TEXT}{st_txt}"


@dataclass
class FabTask:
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
    lot_size: float = 25.0
    qtime_limit: float = 0.0
    lot_due: float = 0.0
    lot_raw: float = 0.0


def _route(product, p):
    r = list(NEW_PRODUCT if product == "D" else ROUTES[product])
    if p["extra_metrology"]:
        r = [g for s in r for g in ([s, "metrology"] if s in ("litho", "etch") else [s])]
    if p["extra_litho_loop"]:
        r = r[:-1] + ["litho", "etch"] + r[-1:]
    return r


def generate_instance(p: dict, seed: int):
    rng = np.random.RandomState(seed)
    n = max(1, rng.poisson(p["lam"] * H / 24.0))
    rel = np.sort(rng.uniform(0.0, H * p["arrival_window"], n)); rel -= rel[0]
    prods, probs = zip(*sorted(p["mix"].items()))
    tasks = []
    for lot in range(n):
        prod = "D" if rng.random() < p["new_product_share"] else str(rng.choice(prods, p=np.array(probs) / sum(probs)))
        cls = rng.choice([1.0, 3.0, 10.0], p=p["classes"])
        route = _route(prod, p)
        size = float(p["lot_size"])
        times = []
        for g in route:
            s, w = TIME[g]
            base = s + w * size if g != "diffusion" else s
            times.append(float(base * rng.lognormal(0.0, p["sigma"])))
        ff = rng.uniform(*DUE_HOT) if cls >= 3 else rng.uniform(*DUE_NORMAL)
        raw = sum(times); cum = 0.0; ids = []
        for k, (g, rt) in enumerate(zip(route, times)):
            cum += rt
            t = FabTask(id=len(tasks), task_type=g, runtime=rt, estimated_runtime=rt * rng.uniform(0.8, 1.2),
                        resource_need=1.0, weight=float(cls), deadline=float(rel[lot] + ff * cum),
                        release_time=float(rel[lot]), stage=k, n_stages=len(route), sample_id=lot, zone=prod,
                        lot_size=size, qtime_limit=QTIME if (k > 0 and g == "litho") else 0.0,
                        lot_due=float(rel[lot] + ff * raw), lot_raw=float(raw))
            if ids:
                t.predecessors = [ids[-1]]; t.n_predecessors = 1
            ids.append(t.id); tasks.append(t)
        rem = 0.0
        for tid in reversed(ids):
            rem += tasks[tid].estimated_runtime
            tasks[tid].downstream_work = rem
            tasks[tid].n_successors = 0 if tid == ids[-1] else 1
    caps = dict(p["caps"])
    return tasks, {"caps": caps, "maintenance": p["maintenance"]}


def generate_instance_set(sid: str, n_instances: int, base_seed: int):
    p = scenario_params(sid)
    return [dict(zip(("tasks", "env"), generate_instance(p, base_seed + i))) for i in range(n_instances)]


def simulate(tasks, env, priority_func):
    """Event-driven list scheduling; supports static priority(task) and state-aware priority(task, state)."""
    import inspect as _insp
    from types import SimpleNamespace as _NS
    try:
        use_state = len(_insp.signature(priority_func).parameters) >= 2
    except Exception:
        use_state = False
    if not use_state:
        try:
            pr = [float(priority_func(t)) for t in tasks]
            if not all(math.isfinite(x) for x in pr):
                raise ValueError
        except Exception:
            pr = [0.0] * len(tasks)
    else:
        pr = [0.0] * len(tasks)
    order = sorted(range(len(tasks)), key=lambda i: -pr[i])           # stable: ties keep id order
    rank = {tasks[i].id: r for r, i in enumerate(order)}
    caps, mnt = env["caps"], env["maintenance"]
    free = dict(caps)
    ready = {g: [] for g in caps}
    succ = {t.predecessors[0]: t for t in tasks if t.predecessors}
    by = {t.id: t for t in tasks}
    ev = []                                                        # (time, kind, payload); kind 0 = completion, 1 = release, 2 = maintenance end
    for t in tasks:
        if not t.predecessors:
            heapq.heappush(ev, (t.release_time, 1, t.id))
    if mnt:
        heapq.heappush(ev, (mnt[2], 2, -1))
    out, now = {}, 0.0
    readyt = {}

    def down(g, tt):
        return bool(mnt) and g == mnt[0] and mnt[1] - 1e-12 <= tt < mnt[2] - 1e-12

    while ev:
        now = ev[0][0]
        while ev and ev[0][0] <= now + 1e-12:
            _, kind, tid = heapq.heappop(ev)
            if kind == 0:
                t = by[tid]; free[t.task_type] += 1
                nx = succ.get(tid)
                if nx is not None:
                    readyt[nx.id] = now; heapq.heappush(ready[nx.task_type], (rank[nx.id], nx.id))
            elif kind == 1:
                t = by[tid]; readyt[tid] = now; heapq.heappush(ready[t.task_type], (rank[tid], tid))
        if mnt and mnt[1] > now + 1e-12 and not any(e[2] == -2 for e in ev):
            heapq.heappush(ev, (mnt[1], 2, -2))
        for g in caps:
            if down(g, now):
                continue
            while free[g] > 0 and ready[g]:
                if use_state and len(ready[g]) > 1:
                    l_q = len(ready["litho"])
                    g_q = len(ready[g])
                    scored = []
                    for _, q_tid in ready[g]:
                        qt = by[q_tid]
                        st = _NS(
                            now=now,
                            hour_of_day=now % 24.0,
                            qtime_wait=(now - readyt[q_tid]) if qt.qtime_limit > 0 else 0.0,
                            group_queue_len=g_q,
                            litho_queue_len=l_q,
                            lot_slack=qt.lot_due - now - qt.downstream_work,
                        )
                        try:
                            val = float(priority_func(qt, st))
                            if not math.isfinite(val):
                                val = 0.0
                        except Exception:
                            val = 0.0
                        scored.append((-val, q_tid))
                    scored.sort()
                    ready[g] = scored
                _, tid = heapq.heappop(ready[g]); t = by[tid]
                free[g] -= 1
                out[tid] = (readyt[tid], now, now + t.runtime)
                heapq.heappush(ev, (now + t.runtime, 0, tid))
    return out


def _price_integral(power, s, c, lo, hi, high, low=1.0):
    def F(x):
        day, r = divmod(x, 24.0)
        return day * (low * 24 + (high - low) * (hi - lo)) + low * r + (high - low) * max(0.0, min(r, hi) - lo)
    return power * (F(c) - F(s))


def objective_value(obj: str, tasks, sc) -> float:
    lots = {}
    for t in tasks:
        lots.setdefault(t.sample_id, []).append(t)
    nl = len(lots)
    C = {l: max(sc[t.id][2] for t in ts) for l, ts in lots.items()}
    R = {l: ts[0].release_time for l, ts in lots.items()}
    W = {l: ts[0].weight for l, ts in lots.items()}
    D = {l: ts[0].lot_due for l, ts in lots.items()}
    S = {l: ts[0].lot_size for l, ts in lots.items()}
    cycle = float(np.mean([C[l] - R[l] for l in lots]))
    total = 0.0
    for o in obj.split("+"):
        if o == "cycle":
            total += cycle
        elif o == "makespan":
            total += max(C.values())
        elif o == "wafercompl":
            total += sum(S[l] * C[l] for l in lots) / sum(S.values())
        elif o == "hottard":
            total += sum(max(0.0, C[l] - D[l]) for l in lots if W[l] >= 3) / nl
        elif o == "hotsla":
            total += 5.0 * sum(max(0.0, C[l] - R[l] - SLA_FACTOR * lots[l][0].lot_raw) for l in lots if W[l] >= 3) / nl
        elif o == "qtime":
            v = 0
            for t in tasks:
                if t.qtime_limit > 0:
                    prev = t.predecessors[0]
                    v += sc[t.id][1] - sc[prev][2] > t.qtime_limit + 1e-9
            total += 10.0 * v / nl
        elif o == "carbon":
            total += 0.05 * sum(_price_integral(POWER[t.task_type], sc[t.id][1], sc[t.id][2], 8, 20, 3.0) for t in tasks) / nl
        elif o == "cost":
            total += 0.05 * sum(_price_integral(POWER[t.task_type], sc[t.id][1], sc[t.id][2], 8, 20, 2.0) for t in tasks) / nl
        elif o == "maxgroupwait":
            wq = {}
            for t in tasks:
                wq.setdefault(t.task_type, []).append(sc[t.id][1] - sc[t.id][0])
            total += max(float(np.mean(v)) for v in wq.values())
        elif o == "tie":
            total += 0.1 * cycle
        else:
            raise KeyError(o)
    return float(total)


def utilisation(tasks, sc, env, group="litho"):
    busy = sum(t.runtime for t in tasks if t.task_type == group)
    span = max(v[2] for v in sc.values()) - min(t.release_time for t in tasks)
    return busy / (env["caps"][group] * span)


class Fab30Scheduling:
    """Drop-in for GenomicScheduling. `scene` is 'F30_<id>' or 'F30_FB'. n_tasks is ignored."""

    def __init__(self, scene="F30_FB", n_instances=10, n_tasks=20, scene_context="", seed=None):
        self.scene, self.sid = scene, scene[len("F30_"):]
        self.params = scenario_params(self.sid)
        self.objective = self.params["objective"]
        base_seed = 1000 if seed is None else 1000 + seed * 10000
        self.instances = generate_instance_set(self.sid, n_instances, base_seed)
        self.n_tasks = n_tasks
        # reference cost = random priorities, exactly as Scenario30Scheduling / GenomicScheduling (laosa.py treats a
        # fitness of exactly 0 as failure, so a constant-priority reference, which equals FIFO here, cannot be used)
        self.baseline_makespan = float(np.mean([self._score(i, lambda t: np.random.random()) for i in self.instances]))

    def _score(self, inst, pf):
        return objective_value(self.objective, inst["tasks"], simulate(inst["tasks"], inst["env"], pf))

    def _compile(self, code_string):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            module = types.ModuleType("heuristic_module_f30")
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


FAB_IDS = [f"FD{i}" for i in range(1, 11)] + [f"FS{i}" for i in range(1, 11)] + [f"FSem{i}" for i in range(1, 11)]
BASELINES_FAB = {
    "FIFO": "\ndef priority(task):\n    return -task.release_time\n",
    "SPT": "\ndef priority(task):\n    return -task.estimated_runtime\n",
    "EDD": "\ndef priority(task):\n    return -task.deadline\n",
    "CR": "\ndef priority(task):\n    return -(task.deadline - task.release_time) / max(task.downstream_work, 0.01)\n",
    "LWKR": "\ndef priority(task):\n    return -task.downstream_work\n",
    "MWKR": "\ndef priority(task):\n    return task.downstream_work\n",
    "WSJF": "\ndef priority(task):\n    return task.weight / max(task.estimated_runtime, 0.01)\n",
    "PRIORITY": "\ndef priority(task):\n    return task.weight * 1000.0 - task.release_time\n",
}
INCUMBENTS_FAB = ["FIFO", "SPT", "CR"]


def _fn(code):
    m = types.ModuleType("b"); exec("import math\n" + code, m.__dict__); return m.priority


def check_schedule(tasks, env, sc):
    """Feasibility: release, precedence, capacity per group at every start, maintenance; returns list of problems."""
    probs = []
    by = {t.id: t for t in tasks}
    for t in tasks:
        r, s, c = sc[t.id]
        if s < t.release_time - 1e-9:
            probs.append(("release", t.id))
        for q in t.predecessors:
            if s < sc[q][2] - 1e-9:
                probs.append(("precedence", t.id))
        m = env["maintenance"]
        if m and t.task_type == m[0] and m[1] - 1e-9 <= s < m[2] - 1e-9:
            probs.append(("maintenance", t.id))
    for g, cap in env["caps"].items():
        iv = sorted((sc[t.id][1], sc[t.id][2]) for t in tasks if t.task_type == g)
        pts = sorted([(s, 1) for s, _ in iv] + [(c, -1) for _, c in iv], key=lambda x: (x[0], x[1]))
        k = 0
        for _, d in pts:
            k += d
            if k > cap:
                probs.append(("capacity", g)); break
    return probs


def calibrate_qtime(n=200):
    """80th percentile, under FIFO in the baseline scene, of the wait between a lot's previous step and its litho step."""
    p = scenario_params("FB"); f = _fn(BASELINES_FAB["FIFO"]); w = []
    for i in range(n):
        tasks, env = generate_instance(p, 1000 + i); sc = simulate(tasks, env, f)
        w += [sc[t.id][1] - sc[t.predecessors[0]][2] for t in tasks if t.task_type == "litho" and t.predecessors]
    return round(float(np.percentile(w, 80)), 3)


def calibrate(grid=tuple(range(4, 17)), n=200):
    out = {}
    for lam in grid:
        p = scenario_params("FB"); p["lam"] = float(lam)
        insts = [generate_instance(p, 1000 + i) for i in range(n)]
        best, bu = None, None
        for k, c in BASELINES_FAB.items():
            f = _fn(c); scs = [simulate(t, e, f) for t, e in insts]
            v = np.mean([objective_value("cycle", t, s) for (t, e), s in zip(insts, scs)])
            if best is None or v < best:
                best, bu = v, float(np.mean([utilisation(t, s, e) for (t, e), s in zip(insts, scs)]))
        out[lam] = round(bu, 3)
    ok = {k: v for k, v in out.items() if 0.6 <= v <= 0.8}
    return out, (min(ok, key=lambda k: abs(ok[k] - 0.7)) if ok else None)


if __name__ == "__main__":
    print(calibrate(), calibrate_qtime())
