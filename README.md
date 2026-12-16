# LAOSA: Governed Hyper-Heuristic Framework for Adaptive Dispatching Rule Redesign

Official code, simulators, per-call LLM logs, pre-registration records, and reproduction scripts for:

> **When to Automate and When to Intervene: A Governed Hyper-Heuristic Framework for Adaptive Dispatching Rule Redesign with Certification-Conditional Fallback Guarantees**  
> Tian Zheng and Jiayin Wang (*International Transactions in Operational Research*, Revision R3)

## Repository Structure

- `laosa.py` — Core LAOSA governance engine (two-sided CUSUM monitor, structured diagnostics, LLM evolutionary synthesis, two-layer AST/CPU sandbox `safe_exec.py`, paired empirical-Bernstein certification, cost-risk oversight triage, and rolling-window rollback).
- `scenarios30.py` & `fab30.py` — Discrete-event simulators and 30-scenario disruption suites for the WGS pipeline and re-entrant wafer fab.
- `run_wgs_r2.py`, `run_fab_r2.py`, `run_state_r2.py` — Drivers for static `priority(task)` and runtime state-aware `priority(task, state)` evaluations across WGS (960 trials) and Wafer Fab (720 trials).
- `closed_loop_sim.py` — Continuous non-stationary stream simulation (30 streams x T=2,000 windows under 20% diagnosis noise).
- `run_taillard_r2.py` & `taillard_jssp.py` — Classical Taillard JSSP benchmarks (`ta01`-`ta80`, 200 trials).
- `run_md2pos_alignment.py` — Out-of-sample alignment on real 1000 Genomes Chr22 traces and MD2POS v1.1 (241 runs).
- `analyze_r2.py` & `run_r3_depth_exact.py` — Deterministic scripts reproducing all tables, confidence intervals, CP-SAT optimality bounds, small-sample sensitivity (`n in {30, 50}`), and adaptive budget replays `(5, 7, 8)` directly from `results_r2/`.
- `preregistration/` — SHA-256 hashed pre-registration records (`confirm30`, `fab30`, `H7`).
- `results_r2/` — Archived per-call LLM logs (`*.jsonl`) and summary outputs (`*.json`).
- `figures/` — High-resolution publication figures (`Fig. 1-6` and `Fig. S1-S5`).

## Quick Start & Offline Reproduction

```bash
pip install -r requirements.txt
python analyze_r2.py
python run_r3_depth_exact.py
To run new adaptation episodes (requires DeepSeek API key):

Bash
export DEEPSEEK_API_KEY="your_api_key_here"
python run_wgs_r2.py --budget 8 --n_cert 2000 --tau 0.0
python run_state_r2.py --domain fab --budget 8 --n_cert 2000
python closed_loop_sim.py --streams 30 --horizon 2000 --noise 0.20
