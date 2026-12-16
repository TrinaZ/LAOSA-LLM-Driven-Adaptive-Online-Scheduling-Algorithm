#!/usr/bin/env python3
"""
Visual, diagram-centric architecture figure for LAOSA (Revision R2).
Replaces text-heavy boxes with visual schematics: mini-DAG, CUSUM waveform,
evolutionary tree, statistical certification gate, tiered routing switches, and KPI badges.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

FIG_DIR = "/mnt/e/ForPhD/Code/创新点4/LAOSA_260826/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
})

fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
ax.set_xlim(0, 122)
ax.set_ylim(0, 54)
ax.axis("off")

def rbox(x, y, w, h, fc="#ffffff", ec="#334155", lw=1.2, rad=0.8, zorder=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p

def badge(x, y, w, h, text, fc="#1e293b", tc="white", fs=8.5, zorder=5):
    rbox(x, y, w, h, fc=fc, ec=fc, lw=0.8, rad=0.6, zorder=zorder)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold", zorder=zorder+1)

def arr(x1, y1, x2, y2, col="#334155", lw=1.4, rad=0.0, ls="-", zorder=6, lbl="", lx=0, ly=0, lcol=None):
    a = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=5,head_width=3", color=col, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(a)
    if lbl:
        ax.text(lx, ly, lbl, fontsize=7.4, fontweight="bold", color=lcol or col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=zorder+1)

# ================= ZONE 1: PRODUCTION & DISRUPTIONS (x: 1..28) =================
rbox(1.0, 1.5, 26.5, 51.0, fc="#f8fafc", ec="#94a3b8", lw=1.2, rad=1.0, zorder=1)
badge(2.2, 48.2, 24.1, 3.2, "1. Shop-Floor & Disruptions", fc="#334155", fs=8.8)

# Mini DAG schematic (WGS & Fab)
rbox(2.2, 28.0, 24.1, 18.8, fc="#ffffff", ec="#cbd5e1", lw=1.0, zorder=2)
ax.text(14.25, 45.3, "Multi-Resource Workflow / Fab", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a", zorder=4)
# Draw 2 parallel sample chains with cross-dependency
nodes_top = [(5.0, 41.2), (10.5, 41.2), (16.0, 41.2), (21.5, 41.2)]
nodes_bot = [(5.0, 36.2), (10.5, 36.2), (16.0, 36.2), (21.5, 36.2)]
for i in range(3):
    arr(nodes_top[i][0]+1.3, nodes_top[i][1], nodes_top[i+1][0]-1.3, nodes_top[i+1][1], col="#64748b", lw=1.0)
    arr(nodes_bot[i][0]+1.3, nodes_bot[i][1], nodes_bot[i+1][0]-1.3, nodes_bot[i+1][1], col="#64748b", lw=1.0)
# Cross-cohort dependency dashed arrow
arr(10.5, 40.0, 16.0, 37.4, col="#0284c7", lw=1.0, ls="--")
for (nx, ny) in nodes_top:
    ax.add_patch(Circle((nx, ny), 1.15, fc="#bae6fd", ec="#0284c7", lw=1.1, zorder=5))
for (nx, ny) in nodes_bot:
    ax.add_patch(Circle((nx, ny), 1.15, fc="#fde68a", ec="#d97706", lw=1.1, zorder=5))
ax.text(14.25, 33.4, "WGS (30 scenes)  |  Wafer Fab (30 scenes)", ha="center", va="center", fontsize=7.0, color="#475569", zorder=4)
# Mini resource bars (CPU / RAM / GPU)
for idx, (rname, fill, rcol) in enumerate([("CPU", 0.75, "#0284c7"), ("RAM", 0.62, "#0d9488"), ("GPU", 0.45, "#7c3aed")]):
    by = 31.1 - idx * 1.25
    ax.text(3.2, by+0.35, rname, fontsize=6.4, fontweight="bold", color="#334155", va="center")
    rbox(6.8, by, 18.0, 0.7, fc="#e2e8f0", ec="none", rad=0.2, zorder=3)
    rbox(6.8, by, 18.0*fill, 0.7, fc=rcol, ec="none", rad=0.2, zorder=4)

# 3 Disruption Tier Cards (Visual Ladder)
rbox(2.2, 3.0, 24.1, 23.5, fc="#fffbeb", ec="#f59e0b", lw=1.0, zorder=2)
ax.text(14.25, 25.0, "Non-Stationary Regime Shifts", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400e", zorder=4)
tiers = [
    ("Distributional (D1–D10)", "Load, runtime, weights", "#fef3c7", "#d97706", 18.8),
    ("Structural (S1–S10)", "Capacity, DAG, GPUs", "#ffedd5", "#ea580c", 12.2),
    ("Semantic (Sem1–Sem10)", "Objective f redefined", "#fee2e2", "#dc2626", 5.6),
]
for ttitle, tsub, tfc, tec, ty in tiers:
    rbox(3.3, ty, 21.9, 4.8, fc=tfc, ec=tec, lw=1.0, rad=0.5, zorder=3)
    ax.text(4.3, ty+3.2, ttitle, fontsize=7.4, fontweight="bold", color="#1e293b", zorder=4)
    ax.text(4.3, ty+1.3, tsub, fontsize=6.8, color="#475569", zorder=4)

# ================= ZONE 2: LAOSA CLOSED LOOP (x: 30..94) =================
rbox(30.0, 1.5, 64.0, 51.0, fc="#f0f9ff", ec="#0284c7", lw=1.4, rad=1.0, zorder=1)
badge(31.5, 48.2, 61.0, 3.2, "2. LAOSA Closed-Loop Adaptive & Statistical Governance Engine", fc="#0369a1", fs=8.8)

# --- S1: Monitor (with real mini CUSUM plot!) ---
rbox(31.5, 34.5, 22.0, 12.3, fc="#ffffff", ec="#0284c7", lw=1.1, zorder=2)
ax.text(42.5, 45.4, "S1: CUSUM Monitor", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1", zorder=4)
# Draw mini CUSUM chart inside S1
cx = np.linspace(33.2, 51.8, 36)
cy = np.array([36.2]*14 + list(np.linspace(36.3, 43.2, 22)) + np.random.default_rng(7).normal(0, 0.25, 36))
cy = np.clip(cy, 35.8, 43.8)
ax.plot(cx, cy, color="#0284c7", lw=1.5, zorder=4)
ax.plot([33.2, 51.8], [41.5, 41.5], color="#dc2626", ls="--", lw=1.0, zorder=4)
ax.text(35.8, 42.3, "Threshold h=8", fontsize=6.4, color="#dc2626", fontweight="bold", zorder=5)
# Alarm star/dot
ax.add_patch(Circle((48.2, 41.5), 0.75, fc="#dc2626", ec="white", lw=0.8, zorder=6))
ax.text(49.5, 39.3, "Alarm", fontsize=6.8, color="#dc2626", fontweight="bold", zorder=6)

# --- S2: Diagnose & Prompt ---
rbox(55.5, 34.5, 16.5, 12.3, fc="#ffffff", ec="#0284c7", lw=1.1, zorder=2)
ax.text(63.75, 45.4, "S2: Diagnose", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1", zorder=4)
for idx, (lbl, bg, fg) in enumerate([("dist", "#fef3c7", "#b45309"), ("struct", "#ffedd5", "#c24c0c"), ("sem", "#fee2e2", "#b91c1c")]):
    rbox(56.8 + idx*4.9, 41.2, 4.3, 2.3, fc=bg, ec=fg, lw=0.8, rad=0.4, zorder=4)
    ax.text(58.95 + idx*4.9, 42.35, lbl, ha="center", va="center", fontsize=6.6, fontweight="bold", color=fg, zorder=5)
rbox(56.8, 35.7, 13.9, 4.2, fc="#f1f5f9", ec="#94a3b8", lw=0.8, rad=0.4, zorder=4)
ax.text(63.75, 38.4, "Structured Prompt", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#334155", zorder=5)
ax.text(63.75, 36.7, "Δ + Obj f + Schema", ha="center", va="center", fontsize=6.4, color="#475569", zorder=5)

# --- S3: LLM Evolutionary Synthesis (Visual Evolution Flow) ---
rbox(74.0, 34.5, 18.5, 12.3, fc="#ffffff", ec="#2563eb", lw=1.1, zorder=2)
ax.text(83.25, 45.4, "S3: LLM Synthesis", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8", zorder=4)
# Visual evolutionary loop: Pop -> 5 Variants -> AST Sandbox -> Incumbent A
rbox(75.2, 40.5, 6.8, 3.2, fc="#dbeafe", ec="#2563eb", lw=0.8, rad=0.4, zorder=4)
ax.text(78.6, 42.1, "LLM ×5\nVariants", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e3a8a", zorder=5)
rbox(84.4, 40.5, 6.9, 3.2, fc="#e0e7ff", ec="#4f46e5", lw=0.8, rad=0.4, zorder=4)
ax.text(87.85, 42.1, "AST\nSandbox", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#312e81", zorder=5)
arr(82.3, 42.1, 84.1, 42.1, col="#2563eb", lw=1.1)
rbox(75.2, 35.6, 16.1, 3.3, fc="#eff6ff", ec="#1d4ed8", lw=0.9, rad=0.4, zorder=4)
ax.text(83.25, 37.25, "Budget Q=8 / (5,7,8) → Incumbent A", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e40af", zorder=5)
arr(87.85, 40.2, 87.85, 39.2, col="#2563eb", lw=1.1)

# --- S4: STATISTICAL CERTIFICATION & GOVERNANCE GATE (Centerpiece!) ---
rbox(31.5, 3.0, 61.0, 28.8, fc="#ffffff", ec="#1d4ed8", lw=1.3, rad=0.8, zorder=2)
ax.text(62.0, 30.3, "S4: Paired Statistical Certification & Cost–Risk Governance", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e3a8a", zorder=4)

# Certification Diamond / Gate Box (Right-Center)
gate_poly = Polygon([(76.0, 27.8), (88.5, 23.3), (76.0, 18.8), (63.5, 23.3)],
                    closed=True, facecolor="#dbeafe", edgecolor="#1d4ed8", linewidth=1.4, zorder=4)
ax.add_patch(gate_poly)
ax.text(76.0, 24.0, "Paired EB Gate (n=2,000)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1e3a8a", zorder=5)
ax.text(76.0, 22.1, "UCB_n(A) ≤ 1 + τ ?", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0f172a", zorder=5)

# Branch 1: FAIL -> Certified Fallback A* (Left of Gate)
rbox(33.2, 19.8, 22.5, 6.8, fc="#fef2f2", ec="#dc2626", lw=1.2, rad=0.6, zorder=4)
ax.text(44.45, 24.5, "Certified Fallback A*", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991b1b", zorder=5)
ax.text(44.45, 22.0, "Best static library rule\nGuaranteed ≤ ρ* · OPT", ha="center", va="center", fontsize=6.7, color="#7f1d1d", zorder=5)
arr(63.2, 23.3, 56.1, 23.3, col="#dc2626", lw=1.5, lbl="No (>1+τ)", lx=59.7, ly=24.8)

# Branch 2: PASS -> Tier-Contingent Oversight Router (Below Gate)
rbox(57.5, 9.2, 33.5, 6.8, fc="#f0fdf4", ec="#16a34a", lw=1.1, rad=0.6, zorder=4)
ax.text(74.25, 14.5, "Cost–Risk Oversight Triage (Prop. 1)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#166534", zorder=5)
t_boxes = [
    ("dist: Auto", "#dcfce7", "#15803d", 58.6),
    ("struct: Expert", "#fef9c3", "#a16207", 69.3),
    ("sem: Org Sign", "#fee2e2", "#b91c1c", 80.2),
]
for ttxt, tbg, tfg, tx in t_boxes:
    rbox(tx, 10.1, 9.8, 2.8, fc=tbg, ec=tfg, lw=0.8, rad=0.35, zorder=5)
    ax.text(tx+4.9, 11.5, ttxt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=tfg, zorder=6)
arr(76.0, 18.6, 76.0, 16.3, col="#16a34a", lw=1.5, lbl="Yes (Certified)", lx=81.3, ly=17.5)

# Bottom Strip: Post-Deployment Rolling-Window Rollback
rbox(33.2, 4.0, 57.8, 3.6, fc="#f8fafc", ec="#64748b", lw=0.9, ls="--", rad=0.4, zorder=4)
ax.text(62.1, 5.8, "Post-Deployment Monitor & Rollback (W = 100 windows)  →  Reverts to A* on drift  [Optional: Exp3.1 selector]",
        ha="center", va="center", fontsize=6.8, fontweight="bold", color="#334155", zorder=5)
arr(44.45, 7.9, 44.45, 19.4, col="#64748b", lw=1.1, ls="--")

# Connecting Arrows across Zone 1 & Zone 2
arr(27.8, 40.5, 31.2, 40.5, col="#0369a1", lw=1.5, lbl="M_t", lx=29.5, ly=42.0)
arr(53.8, 40.5, 55.2, 40.5, col="#0369a1", lw=1.4)
arr(72.3, 40.5, 73.7, 40.5, col="#2563eb", lw=1.4)
arr(83.25, 34.2, 83.25, 26.2, col="#1d4ed8", lw=1.5, lbl="Candidate A", lx=88.0, ly=32.7)

# ================= ZONE 3: GUARANTEES & OUTCOMES (x: 96..121) =================
rbox(96.0, 1.5, 25.0, 51.0, fc="#f0fdf4", ec="#16a34a", lw=1.3, rad=1.0, zorder=1)
badge(97.2, 48.2, 22.6, 3.2, "3. Guarantees & Impact", fc="#15803d", fs=8.8)

kpis = [
    ("Theorem 2 Guarantee", "E[f(I,A)/OPT] ≤ (1+τ)ρ*", "w.p. ≥ 1−δ (conditional)", "#ffffff", "#16a34a", "#14532d", 34.5),
    ("0 / 3,080 Violations", "100% Downside Safety", "WGS, Fab, Pro & Taillard", "#ffffff", "#16a34a", "#15803d", 18.8),
    ("−74.0% Irrev. Loss", "2.0× Net Econ. Gain", "Budget (5,7,8): −16.6% calls", "#ffffff", "#16a34a", "#0369a1", 3.0),
]
for ktitle, kbig, ksub, kfc, kec, kcol, ky in kpis:
    rbox(97.2, ky, 22.6, 12.3, fc=kfc, ec=kec, lw=1.1, rad=0.7, zorder=2)
    ax.text(108.5, ky+9.9, ktitle, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#334155", zorder=4)
    ax.text(108.5, ky+6.0, kbig, ha="center", va="center", fontsize=8.8, fontweight="bold", color=kcol, zorder=4)
    ax.text(108.5, ky+2.3, ksub, ha="center", va="center", fontsize=6.8, color="#475569", zorder=4)

# Deployment arrows to Zone 3 & Feedback to Zone 1
arr(91.3, 12.5, 95.7, 12.5, col="#15803d", lw=1.6, lbl="Deploy", lx=93.5, ly=14.0)
arr(31.2, 12.5, 27.8, 12.5, col="#15803d", lw=1.5, ls="--", lbl="A or A*", lx=29.5, ly=14.0)

plt.tight_layout(pad=0.25)
fig.savefig(f"{FIG_DIR}/figure1.pdf")
fig.savefig(f"{FIG_DIR}/figure1.png")
plt.close(fig)
print("Successfully generated visual diagram figures/figure1.pdf")
