# LAOSA: Governed Hyper-Heuristic Framework for Adaptive Dispatching Rule Redesign

Official code, simulation environments, per-call LLM logs, pre-registration records, and deterministic reproduction scripts for the manuscript:

> **When to Automate and When to Intervene: A Governed Hyper-Heuristic Framework for Adaptive Dispatching Rule Redesign with Certification-Conditional Fallback Guarantees**  
> Tian Zheng and Jiayin Wang (*International Transactions in Operational Research*, Revision R1)

---

## Repository Structure

- `laosa.py` — Core LAOSA governance engine: two-sided CUSUM monitor ($S_1$), structured disruption diagnostic formatter ($S_2$), LLM-guided evolutionary rule synthesis ($S_3$), two-layer AST/CPU execution sandbox, paired empirical-Bernstein certification gate ($S_4$), cost–risk oversight triage, and rolling-window ($W=100$) rollback.
- `run_wgs_r2.py` — Primary whole-genome-sequencing (WGS) pipeline simulator (`30` scenarios $\times$ `8` seeds $\times$ `4` incumbents = `960` trials; Table 5).
- `run_fab_r2.py` — Re-entrant semiconductor wafer-fab simulator (`fab30`: `8` tool groups, `3` lithography passes, `30` scenarios = `720` trials).
- `run_state_r2.py` — Runtime state-aware dispatching interface `priority(task, state)` across WGS (`960` trials) and Wafer Fab (`720` trials) (Table 13).
- `closed_loop_sim.py` — Continuous non-stationary stream evaluation (`30` streams $\times T=2{,}000$ windows under $20\%$ $S_2$ diagnosis noise; Table 14, Fig. 6(a)).
- `run_taillard_r2.py` — Classical Taillard job-shop benchmarks (`ta01`–`ta80`, `200` trials; Supplement S8.1).
- `run_md2pos_alignment.py` — Out-of-sample governance alignment on real 1000 Genomes Project (Chr22) traces and $\mathrm{MD}^2\mathrm{POS}$ Benchmark v1.1 (`241` runs; Supplement S12).
- `analyze_r2.py` & `run_r3_depth_exact.py` — Deterministic analysis scripts reproducing all tables, confidence intervals, CP-SAT optimality bounds, small-sample sensitivity ($n \in \{30, 50\}$), and adaptive budget replays $(5, 7, 8)$ directly from `results_r2/`.
- `preregistration/` — Time-stamped pre-registration records for confirmatory replications (`confirm30`, `pro30`, `fab30`).
- `results_r2/` — Archived raw per-call LLM trajectories (`*.jsonl`) and summary outputs (`*.json`).

---

## Quick Start & Offline Reproduction

### 1. Environment Setup
```bash
pip install -r requirements.txt


2. Reproduce All Manuscript Tables & Statistics (No API Key Required)

All tables and statistical tests in the manuscript and Online Supplement can be reproduced deterministically from the archived logs in results_r2/:

python analyze_r2.py
python run_r3_depth_exact.py


3. Run New Adaptation Episodes (Requires DeepSeek API Key)

export DEEPSEEK_API_KEY="your_api_key_here"
python run_wgs_r2.py --budget 8 --n_cert 2000 --tau 0.0
python run_state_r2.py --domain fab --budget 8 --n_cert 2000
python closed_loop_sim.py --streams 30 --horizon 2000 --noise 0.20


Key Empirical Highlights

Zero Held-Out Safety Violations: Paired empirical-Bernstein certification eliminates all unreviewed regressions (0/960 in static WGS, 0/960 in state-aware WGS, 0/720 in wafer fab, 0/960 in pre-registered replication, 0/200 in Taillard JSSP, and 0/241 in external 1000G/MD2POS traces).

Constructive Budget Allocation (5, 7, 8): Cuts LLM calls by 16.6% (6.67 vs. 8.00) while retaining 99.0% of full-budget Beats-Best outcomes.

Closed-Loop Economic Impact: Cuts irreversible mismatch losses by 74.0% and doubles net economic gain (1,931.1 vs. 966.0) relative to uniform human review under 20% diagnosis noise.
