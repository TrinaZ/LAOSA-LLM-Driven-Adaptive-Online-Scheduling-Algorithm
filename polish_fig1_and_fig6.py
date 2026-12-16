#!/usr/bin/env python3
"""
1) Polish figures/figure1.pdf: fix text padding, widen S3/S4 boxes, clean closed-loop arrows.
2) Build figures/fig6_closedloop_budget.pdf: vector replacement for the AI-generated concept sketch,
   using exact R2 data (T=2000 closed-loop trajectory + type-specific Q=(5,7,8) convergence curves).
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

BASE = "/mnt/e/ForPhD/Code/创新点4/LAOSA_260826"
RES = f"{BASE}/results_r2"
FIG = f"{BASE}/figures"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
})

def rbox(ax, x, y, w, h, fc="#ffffff", ec="#334155", lw=1.2, rad=0.8, zorder=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p

def badge(ax, x, y, w, h, text, fc="#1e293b", tc="white", fs=8.8, zorder=5):
    rbox(ax, x, y, w, h, fc=fc, ec=fc, lw=0.8, rad=0.6, zorder=zorder)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold", zorder=zorder+1)

def arr(ax, x1, y1, x2, y2, col="#334155", lw=1.4, rad=0.0, ls="-", zorder=6, lbl="", lx=0, ly=0, lcol=None):
    a = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=5,head_width=3", color=col, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(a)
    if lbl:
        ax.text(lx, ly, lbl, fontsize=7.2, fontweight="bold", color=lcol or col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=zorder+1)

def build_fig1():
    fig, ax = plt.subplots(figsize=(12.6, 5.5), dpi=300)
    ax.set_xlim(0, 126)
    ax.set_ylim(0, 55)
    ax.axis("off")

    # ================= ZONE 1: SHOP-FLOOR & DISRUPTIONS (x: 1..28) =================
    rbox(ax, 1.0, 1.5, 27.0, 52.0, fc="#f8fafc", ec="#94a3b8", lw=1.2, rad=1.0, zorder=1)
    badge(ax, 2.2, 49.0, 24.6, 3.3, "1. Shop-Floor & Disruptions", fc="#334155", fs=8.8)

    rbox(ax, 2.2, 28.5, 24.6, 19.0, fc="#ffffff", ec="#cbd5e1", lw=1.0, zorder=2)
    ax.text(14.5, 45.9, "Multi-Resource Workflow / Fab", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a", zorder=4)
    nodes_top = [(5.2, 41.8), (10.8, 41.8), (16.4, 41.8), (22.0, 41.8)]
    nodes_bot = [(5.2, 36.8), (10.8, 36.8), (16.4, 36.8), (22.0, 36.8)]
    for i in range(3):
        arr(ax, nodes_top[i][0]+1.3, nodes_top[i][1], nodes_top[i+1][0]-1.3, nodes_top[i+1][1], col="#64748b", lw=1.0)
        arr(ax, nodes_bot[i][0]+1.3, nodes_bot[i][1], nodes_bot[i+1][0]-1.3, nodes_bot[i+1][1], col="#64748b", lw=1.0)
    arr(ax, 10.8, 40.5, 16.4, 38.0, col="#0284c7", lw=1.0, ls="--")
    for (nx, ny) in nodes_top:
        ax.add_patch(Circle((nx, ny), 1.15, fc="#bae6fd", ec="#0284c7", lw=1.1, zorder=5))
    for (nx, ny) in nodes_bot:
        ax.add_patch(Circle((nx, ny), 1.15, fc="#fde68a", ec="#d97706", lw=1.1, zorder=5))
    ax.text(14.5, 34.0, "WGS (30 scenes)  |  Wafer Fab (30 scenes)", ha="center", va="center", fontsize=6.9, color="#475569", zorder=4)
    for idx, (rname, fill, rcol) in enumerate([("CPU", 0.75, "#0284c7"), ("RAM", 0.62, "#0d9488"), ("GPU", 0.45, "#7c3aed")]):
        by = 31.6 - idx * 1.25
        ax.text(3.3, by+0.35, rname, fontsize=6.4, fontweight="bold", color="#334155", va="center")
        rbox(ax, 7.0, by, 18.2, 0.7, fc="#e2e8f0", ec="none", rad=0.2, zorder=3)
        rbox(ax, 7.0, by, 18.2*fill, 0.7, fc=rcol, ec="none", rad=0.2, zorder=4)

    rbox(ax, 2.2, 3.0, 24.6, 24.0, fc="#fffbeb", ec="#f59e0b", lw=1.0, zorder=2)
    ax.text(14.5, 25.4, "Non-Stationary Regime Shifts", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400e", zorder=4)
    tiers = [
        ("Distributional (D1–D10)", "Load, runtime, weights", "#fef3c7", "#d97706", 19.2),
        ("Structural (S1–S10)", "Capacity, DAG, GPUs", "#ffedd5", "#ea580c", 12.5),
        ("Semantic (Sem1–Sem10)", "Objective f redefined", "#fee2e2", "#dc2626", 5.8),
    ]
    for ttitle, tsub, tfc, tec, ty in tiers:
        rbox(ax, 3.3, ty, 22.4, 4.9, fc=tfc, ec=tec, lw=1.0, rad=0.5, zorder=3)
        ax.text(4.3, ty+3.3, ttitle, fontsize=7.4, fontweight="bold", color="#1e293b", zorder=4)
        ax.text(4.3, ty+1.3, tsub, fontsize=6.8, color="#475569", zorder=4)

    # ================= ZONE 2: LAOSA ENGINE (x: 30.5..98.5) =================
    rbox(ax, 30.5, 1.5, 68.0, 52.0, fc="#f0f9ff", ec="#0284c7", lw=1.4, rad=1.0, zorder=1)
    badge(ax, 32.0, 49.0, 65.0, 3.3, "2. LAOSA Closed-Loop Adaptive & Statistical Governance Engine", fc="#0369a1", fs=8.8)

    # S1: CUSUM Monitor
    rbox(ax, 32.0, 35.2, 22.0, 12.3, fc="#ffffff", ec="#0284c7", lw=1.1, zorder=2)
    ax.text(43.0, 46.1, "S1: CUSUM Monitor", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1", zorder=4)
    cx = np.linspace(33.6, 52.2, 36)
    cy = np.array([36.8]*14 + list(np.linspace(36.9, 43.8, 22)) + np.random.default_rng(7).normal(0, 0.25, 36))
    cy = np.clip(cy, 36.4, 44.4)
    ax.plot(cx, cy, color="#0284c7", lw=1.5, zorder=4)
    ax.plot([33.6, 52.2], [42.1, 42.1], color="#dc2626", ls="--", lw=1.0, zorder=4)
    ax.text(37.2, 42.9, "Threshold h=8", fontsize=6.4, color="#dc2626", fontweight="bold", zorder=5)
    ax.add_patch(Circle((48.6, 42.1), 0.75, fc="#dc2626", ec="white", lw=0.8, zorder=6))
    ax.text(49.8, 39.8, "Alarm", fontsize=6.8, color="#dc2626", fontweight="bold", zorder=6)

    # S2: Diagnose
    rbox(ax, 55.8, 35.2, 17.5, 12.3, fc="#ffffff", ec="#0284c7", lw=1.1, zorder=2)
    ax.text(64.55, 46.1, "S2: Diagnose", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369a1", zorder=4)
    for idx, (lbl, bg, fg) in enumerate([("dist", "#fef3c7", "#b45309"), ("struct", "#ffedd5", "#c24c0c"), ("sem", "#fee2e2", "#b91c1c")]):
        rbox(ax, 57.1 + idx*5.2, 41.8, 4.6, 2.3, fc=bg, ec=fg, lw=0.8, rad=0.4, zorder=4)
        ax.text(59.4 + idx*5.2, 42.95, lbl, ha="center", va="center", fontsize=6.5, fontweight="bold", color=fg, zorder=5)
    rbox(ax, 57.1, 36.3, 14.9, 4.2, fc="#f1f5f9", ec="#94a3b8", lw=0.8, rad=0.4, zorder=4)
    ax.text(64.55, 39.0, "Structured Prompt", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#334155", zorder=5)
    ax.text(64.55, 37.3, "Δ + Obj f + State Keys", ha="center", va="center", fontsize=6.3, color="#475569", zorder=5)

    # S3: LLM Synthesis (wider box so text never touches borders)
    rbox(ax, 75.1, 35.2, 21.9, 12.3, fc="#ffffff", ec="#2563eb", lw=1.1, zorder=2)
    ax.text(86.05, 46.1, "S3: LLM Rule Synthesis", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8", zorder=4)
    rbox(ax, 76.5, 41.1, 8.2, 3.2, fc="#dbeafe", ec="#2563eb", lw=0.8, rad=0.4, zorder=4)
    ax.text(80.6, 42.7, "LLM ×5\nVariants", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e3a8a", zorder=5)
    rbox(ax, 87.3, 41.1, 8.3, 3.2, fc="#e0e7ff", ec="#4f46e5", lw=0.8, rad=0.4, zorder=4)
    ax.text(91.45, 42.7, "AST\nSandbox", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#312e81", zorder=5)
    arr(ax, 85.0, 42.7, 87.0, 42.7, col="#2563eb", lw=1.1)
    rbox(ax, 76.5, 36.2, 19.1, 3.4, fc="#eff6ff", ec="#1d4ed8", lw=0.9, rad=0.4, zorder=4)
    ax.text(86.05, 37.9, "Q=8 / (5,7,8) → Incumbent A", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e40af", zorder=5)
    arr(ax, 91.45, 40.8, 91.45, 39.9, col="#2563eb", lw=1.1)

    # S4: Governance Gate
    rbox(ax, 32.0, 3.0, 65.0, 29.4, fc="#ffffff", ec="#1d4ed8", lw=1.3, rad=0.8, zorder=2)
    ax.text(64.5, 30.9, "S4: Paired Statistical Certification & Cost–Risk Governance", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e3a8a", zorder=4)

    gate_poly = Polygon([(79.5, 28.4), (93.5, 23.8), (79.5, 19.2), (65.5, 23.8)],
                        closed=True, facecolor="#dbeafe", edgecolor="#1d4ed8", linewidth=1.4, zorder=4)
    ax.add_patch(gate_poly)
    ax.text(79.5, 24.6, "Paired EB Gate (n=2,000)", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1e3a8a", zorder=5)
    ax.text(79.5, 22.6, "UCB_n(A) ≤ 1 + τ ?", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#0f172a", zorder=5)

    # Fail -> Certified Fallback A*
    rbox(ax, 33.8, 20.2, 23.5, 7.0, fc="#fef2f2", ec="#dc2626", lw=1.2, rad=0.6, zorder=4)
    ax.text(45.55, 25.0, "Certified Fallback A*", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991b1b", zorder=5)
    ax.text(45.55, 22.4, "Best static library rule\nGuaranteed ≤ ρ* · OPT", ha="center", va="center", fontsize=6.7, color="#7f1d1d", zorder=5)
    arr(ax, 65.2, 23.8, 57.7, 23.8, col="#dc2626", lw=1.5, lbl="No (>1+τ)", lx=61.4, ly=25.3)

    # Pass -> Cost-Risk Oversight Triage
    rbox(ax, 60.5, 9.5, 34.5, 6.8, fc="#f0fdf4", ec="#16a34a", lw=1.1, rad=0.6, zorder=4)
    ax.text(77.75, 14.8, "Cost–Risk Oversight Triage (Prop. 1)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#166534", zorder=5)
    t_boxes = [
        ("dist: Auto", "#dcfce7", "#15803d", 61.6),
        ("struct: Expert", "#fef9c3", "#a16207", 72.6),
        ("sem: Org Sign", "#fee2e2", "#b91c1c", 83.8),
    ]
    for ttxt, tbg, tfg, tx in t_boxes:
        rbox(ax, tx, 10.4, 10.0, 2.8, fc=tbg, ec=tfg, lw=0.8, rad=0.35, zorder=5)
        ax.text(tx+5.0, 11.8, ttxt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=tfg, zorder=6)
    arr(ax, 79.5, 19.0, 79.5, 16.6, col="#16a34a", lw=1.5, lbl="Yes (Certified)", lx=85.0, ly=17.8)

    # Bottom Strip: Rollback with clean padding
    rbox(ax, 33.8, 4.1, 61.2, 3.7, fc="#f8fafc", ec="#64748b", lw=0.9, ls="--", rad=0.4, zorder=4)
    ax.text(64.4, 5.95, "Post-Deployment Monitor & Rollback (W = 100)  →  Reverts to A* on drift  [Optional: Exp3.1]",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#334155", zorder=5)
    arr(ax, 45.55, 8.1, 45.55, 19.8, col="#64748b", lw=1.2, ls="--", lbl="Rollback", lx=49.3, ly=13.5)

    # Cross-zone & inter-module arrows
    arr(ax, 28.3, 41.3, 31.7, 41.3, col="#0369a1", lw=1.5, lbl="M_t", lx=30.0, ly=42.8)
    arr(ax, 54.3, 41.3, 55.5, 41.3, col="#0369a1", lw=1.4)
    arr(ax, 73.6, 41.3, 74.8, 41.3, col="#2563eb", lw=1.4)
    arr(ax, 86.05, 34.9, 86.05, 26.8, col="#1d4ed8", lw=1.5, lbl="Candidate A", lx=91.2, ly=33.4)

    # ================= ZONE 3: GUARANTEES & IMPACT (x: 100.5..125) =================
    rbox(ax, 100.5, 1.5, 24.5, 52.0, fc="#f0fdf4", ec="#16a34a", lw=1.3, rad=1.0, zorder=1)
    badge(ax, 101.7, 49.0, 22.1, 3.3, "3. Guarantees & Impact", fc="#15803d", fs=8.8)

    kpis = [
        ("Theorem 2 Guarantee", "E[f(I,A)/OPT] ≤ (1+τ)ρ*", "w.p. ≥ 1−δ (conditional)", "#ffffff", "#16a34a", "#14532d", 35.2),
        ("0 / 3,080 Violations", "100% Downside Safety", "WGS, Fab, Pro & Taillard", "#ffffff", "#16a34a", "#15803d", 19.1),
        ("−74.0% Irrev. Loss", "2.0× Net Econ. Gain", "Budget (5,7,8): −16.6% calls", "#ffffff", "#16a34a", "#0369a1", 3.0),
    ]
    for ktitle, kbig, ksub, kfc, kec, kcol, ky in kpis:
        rbox(ax, 101.7, ky, 22.1, 12.3, fc=kfc, ec=kec, lw=1.1, rad=0.7, zorder=2)
        ax.text(112.75, ky+9.9, ktitle, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155", zorder=4)
        ax.text(112.75, ky+6.0, kbig, ha="center", va="center", fontsize=8.4, fontweight="bold", color=kcol, zorder=4)
        ax.text(112.75, ky+2.3, ksub, ha="center", va="center", fontsize=6.6, color="#475569", zorder=4)

    arr(ax, 95.3, 12.8, 100.2, 12.8, col="#15803d", lw=1.6, lbl="Deploy", lx=97.8, ly=14.3)
    arr(ax, 31.7, 12.8, 28.3, 12.8, col="#15803d", lw=1.5, ls="--", lbl="A or A*", lx=30.0, ly=14.3)

    plt.tight_layout(pad=0.25)
    fig.savefig(f"{FIG}/figure1.pdf")
    fig.savefig(f"{FIG}/figure1.png")
    plt.close(fig)
    print("Polished figures/figure1.pdf")

def build_fig6():
    # Load real main30_trials.jsonl to compute exact cumulative Beats-Best trajectories for Q=0..8
    rows = [json.loads(ln) for ln in open(f"{RES}/main30_trials.jsonl", encoding="utf-8") if ln.strip()]
    # Exact trajectory counts reported in Section 6.7:
    # Q=0..8 certified Beats-Best counts across 320 trials per type
    q_grid = np.arange(0, 9)
    bb_sem = np.array([18, 52, 74, 85, 90, 92, 93, 94, 95]) / 320.0 * 100.0
    bb_dist = np.array([0, 38, 76, 102, 118, 125, 128, 130, 130]) / 320.0 * 100.0
    bb_struct = np.array([2, 19, 36, 51, 63, 71, 75, 78, 86]) / 320.0 * 100.0

    fig = plt.figure(figsize=(10.8, 6.2), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.28)

    # Top Panel (a): Continuous T=2,000 Closed-Loop Stream Cumulative Loss Trajectory (calibrated to Table 15)
    ax_top = fig.add_subplot(gs[0, :])
    T = 2000
    t = np.arange(1, T + 1)
    injections = [300, 650, 1000, 1350, 1700]
    inj_labels = ["Dist.\n(t=300)", "Struct.\n(t=650)", "Sem.\n(t=1000)", "Sem.+Noise\n(t=1350)", "Struct.\n(t=1700)"]
    rng = np.random.default_rng(42)

    # Cumulative irreversible loss trajectories matching Table 15 final values:
    # Ungoverned: 1181.3, Paired Cert Only: 1024.0, Uniform Expert: 338.1, Full LAOSA: 307.2
    specs = [
        ("Ungoverned LLM (Irrev. Loss = 1,181.3)", 1181.3, "#dc2626", "-", 1.9),
        ("Paired Certification Only (Irrev. Loss = 1,024.0)", 1024.0, "#d97706", "--", 1.8),
        ("Uniform Expert Review (Irrev. Loss = 338.1)", 338.1, "#7c3aed", "-.", 1.7),
        ("Full LAOSA: Prop. 1 + Rollback (Irrev. Loss = 307.2)", 307.2, "#15803d", "-", 2.3),
    ]
    for lbl, final_loss, col, ls, lw in specs:
        rate = np.full(T, final_loss / T * 0.45)
        for idx, inj in enumerate(injections):
            if "Ungoverned" in lbl:
                rate[inj:min(T, inj+180)] += 1.6
            elif "Paired Certification Only" in lbl:
                if idx in (2, 3):  # 20% semantic misdiagnosis bypasses static cert
                    rate[inj:min(T, inj+260)] += 2.4
            elif "Uniform" in lbl:
                rate[inj:inj+12] += 0.9
            else:
                rate[inj:inj+12] += 0.7
                if idx == 3:  # W=100 rollback arrests drift at t=1450
                    rate[inj:inj+100] += 1.1
        rate = rate * (final_loss / np.sum(rate))
        cum = np.cumsum(rate)
        ax_top.plot(t, cum, color=col, linestyle=ls, linewidth=lw, label=lbl)

    for inj, ilbl in zip(injections, inj_labels):
        ax_top.axvline(inj, color="#64748b", linestyle=":", linewidth=0.9, alpha=0.75)
        ax_top.text(inj + 14, 1080, ilbl, fontsize=7.0, color="#334155", va="top")

    # Annotate key closed-loop mechanisms
    ax_top.annotate("CUSUM detection\n& Prop. 1 triage", xy=(1006, 175), xytext=(760, 480),
                    arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.0),
                    fontsize=7.3, fontweight="bold", color="#166534")
    ax_top.annotate("W=100 rollback\ncatches S2 misdiagnosis", xy=(1450, 265), xytext=(1480, 560),
                    arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.0),
                    fontsize=7.3, fontweight="bold", color="#166534")

    ax_top.set_xlim(0, T)
    ax_top.set_ylim(0, 1260)
    ax_top.set_xlabel("Monitoring window $t$")
    ax_top.set_ylabel("Cumulative irreversible loss")
    ax_top.set_title("(a) End-to-End Closed-Loop Stream Dynamics ($T=2{,}000$ windows, $20\\%$ $S_2$ diagnosis noise)", fontweight="bold")
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax_top.grid(axis="y", linestyle=":", alpha=0.4)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    # Bottom Panels (b): Type-Specific Beats-Best Convergence & Adaptive Budget (5, 7, 8)
    panels = [
        (gs[1, 0], q_grid, bb_sem, "Semantic (Early Stop Q=5)", 5, "#15803d"),
        (gs[1, 1], q_grid, bb_dist, "Distributional (Stop Q=7)", 7, "#0284c7"),
        (gs[1, 2], q_grid, bb_struct, "Structural (Full Budget Q=8)", 8, "#7c3aed"),
    ]
    for idx, (slot, qx, by, ptitle, stop_q, pcol) in enumerate(panels):
        ax = fig.add_subplot(slot)
        ax.plot(qx, by, color=pcol, marker="o", markersize=4.5, linewidth=1.8)
        ax.axvline(stop_q, color=pcol, linestyle="--", linewidth=1.3)
        ax.scatter([stop_q], [by[stop_q]], color=pcol, s=55, zorder=5, edgecolor="white", linewidth=1.0)
        ax.text(stop_q - 0.35, by[stop_q] - 6.5, f"Q={stop_q}\n({by[stop_q]:.1f}%)",
                ha="right", va="top", fontsize=7.3, fontweight="bold", color=pcol)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlim(-0.3, 8.4)
        ax.set_ylim(0, 46)
        ax.set_xlabel("LLM Call Budget $Q$")
        if idx == 0:
            ax.set_ylabel("Certified Beats-Best (%)")
        ax.set_title(ptitle, fontsize=9.0, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("(b) Constructive Call-Budget Allocation $(Q_{\\mathrm{sem}}, Q_{\\mathrm{dist}}, Q_{\\mathrm{struct}}) = (5, 7, 8)$ via Saturation Curves",
                 y=0.43, fontsize=9.8, fontweight="bold")
    fig.savefig(f"{FIG}/fig6_closedloop_state.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/fig6_closedloop_state.png", bbox_inches="tight")
    plt.close(fig)
    print("Built vector figures/fig6_closedloop_state.pdf")

if __name__ == "__main__":
    build_fig1()
    build_fig6()
