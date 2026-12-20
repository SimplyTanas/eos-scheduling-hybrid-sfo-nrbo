"""Generate the 5 mandatory STEP 0 publication-quality figures from raw experiment logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGO_STYLE: Dict[str, Dict[str, object]] = {
    "sfo_nrbo": {"label": "SFO-NRBO (AB-F)", "color": "#0284c7", "lw": 2.4, "ls": "-"},
    "sfo": {"label": "SFO", "color": "#7c3aed", "lw": 1.8, "ls": "--"},
    "nrbo": {"label": "NRBO", "color": "#059669", "lw": 1.8, "ls": "-."},
    "ga": {"label": "GA", "color": "#d97706", "lw": 1.7, "ls": ":"},
    "sfo_rand_ctrl": {"label": "SFO-RandCtrl (AB-R)", "color": "#dc2626", "lw": 1.6, "ls": "--"},
    "sfo_nrbo_notao": {"label": "SFO-NRBO (no TAO)", "color": "#0ea5e9", "lw": 1.3, "ls": ":"},
    "sfo_nrbo_nonrsr": {"label": "SFO-NRBO (no NRSR)", "color": "#14b8a6", "lw": 1.3, "ls": "-."},
    "greedy": {"label": "Greedy (Priority)", "color": "#64748b", "lw": 1.4, "ls": ":"},
}

MAIN_ORDER = ["sfo_nrbo", "sfo", "nrbo", "ga", "sfo_rand_ctrl", "greedy"]


def _style_for(algo: str) -> Dict[str, object]:
    return ALGO_STYLE.get(algo, {"label": algo, "color": "#475569", "lw": 1.5, "ls": "-"})


def _load_curves(path: Path) -> List[Dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _pick_representative_instances(df_ok: pd.DataFrame) -> List[str]:
    picks: List[str] = []
    for scale in ["small", "medium", "large"]:
        sub = sorted(df_ok[df_ok["scale"] == scale]["instance"].unique())
        if sub:
            picks.append(sub[0])
    if not picks:
        picks = sorted(df_ok["instance"].unique())[:3]
    return picks


def generate_step0_figures(results_dir: str | Path) -> List[Path]:
    """Generate fig1..fig5 inside ``<results_dir>/figures``."""
    rdir = Path(results_dir)
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )

    df = pd.read_csv(rdir / "runs_raw.csv")
    df_ok = df[df["status"] == "ok"].copy()
    curves = _load_curves(rdir / "convergence_curves.jsonl")
    reps = _pick_representative_instances(df_ok)
    saved: List[Path] = []

    # ---------- FIG 1: Median Convergence vs FE (with IQR bands) ----------
    fig, axes = plt.subplots(1, len(reps), figsize=(5.0 * len(reps), 3.9), sharey=False)
    if len(reps) == 1:
        axes = [axes]
    for ax, inst in zip(axes, reps):
        sub_c = [c for c in curves if c["instance"] == inst]
        algos = [a for a in MAIN_ORDER if any(c["algorithm"] == a for c in sub_c)]
        for algo in algos:
            ac = [c for c in sub_c if c["algorithm"] == algo]
            fe_grid = np.array(ac[0]["fe_grid"], dtype=np.float64)
            mat = np.array([c["profit_at_fe"] for c in ac], dtype=np.float64)
            q25, q50, q75 = np.quantile(mat, [0.25, 0.50, 0.75], axis=0)
            st = _style_for(algo)
            if algo == "greedy":
                ax.axhline(float(q50[-1]), color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            else:
                ax.plot(fe_grid, q50, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
                ax.fill_between(fe_grid, q25, q75, color=st["color"], alpha=0.12)
        sc_lbl = str(df_ok[df_ok["instance"] == inst]["scale"].iloc[0]).upper()
        ax.set_title(f"{inst} ({sc_lbl})")
        ax.set_xlabel("Function Evaluations (FE)")
        ax.set_ylabel("Total Profit (Median ± IQR)")
    axes[0].legend(fontsize=7.8, loc="lower right", frameon=True)
    fig.suptitle("Fig 1. Convergence by Function Evaluations (Equal FE Budget)", fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = fig_dir / "fig1_convergence_fe.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ---------- FIG 2: Median Convergence vs Wall-Clock Time (s) ----------
    fig, axes = plt.subplots(1, len(reps), figsize=(5.0 * len(reps), 3.9), sharey=False)
    if len(reps) == 1:
        axes = [axes]
    for ax, inst in zip(axes, reps):
        sub_c = [c for c in curves if c["instance"] == inst]
        algos = [a for a in MAIN_ORDER if a != "greedy" and any(c["algorithm"] == a for c in sub_c)]
        if not algos:
            continue
        t_max = max(float(np.median([c["runtime_s"] for c in sub_c if c["algorithm"] == a])) for a in algos)
        t_grid = np.linspace(0.0, max(1e-3, t_max), 50)
        for algo in algos:
            ac = [c for c in sub_c if c["algorithm"] == algo]
            rows = []
            for c in ac:
                pts = c["time_curve"]
                xs = np.array([p[0] for p in pts], dtype=np.float64)
                ys = np.array([p[1] for p in pts], dtype=np.float64)
                idxs = np.clip(np.searchsorted(xs, t_grid, side="right") - 1, 0, len(ys) - 1)
                rows.append(ys[idxs])
            mat = np.vstack(rows)
            q25, q50, q75 = np.quantile(mat, [0.25, 0.50, 0.75], axis=0)
            st = _style_for(algo)
            ax.plot(t_grid, q50, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ax.fill_between(t_grid, q25, q75, color=st["color"], alpha=0.11)
        sc_lbl = str(df_ok[df_ok["instance"] == inst]["scale"].iloc[0]).upper()
        ax.set_title(f"{inst} ({sc_lbl})")
        ax.set_xlabel("Wall-Clock Time (s)")
        ax.set_ylabel("Total Profit (Median ± IQR)")
    axes[0].legend(fontsize=7.8, loc="lower right", frameon=True)
    fig.suptitle("Fig 2. Convergence by Wall-Clock Time (Overhead Fairness Check)", fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = fig_dir / "fig2_convergence_time.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ---------- FIG 3: Distribution Boxplots per Instance ----------
    inst_list = sorted(df_ok["instance"].unique())
    stoch_algos = [a for a in ["sfo_nrbo", "sfo", "nrbo", "ga", "sfo_rand_ctrl", "sfo_nrbo_notao", "sfo_nrbo_nonrsr"] if a in df_ok["algorithm"].unique()]
    n_inst = len(inst_list)
    ncols = min(3, n_inst)
    nrows = int(np.ceil(n_inst / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, inst in zip(axes_flat, inst_list):
        sub = df_ok[df_ok["instance"] == inst]
        data = [sub[sub["algorithm"] == a]["task_profit"].to_numpy() for a in stoch_algos]
        labels = [str(_style_for(a)["label"]).replace(" (AB-F)", "").replace(" (AB-R)", "") for a in stoch_algos]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=labels, widths=0.58)
        for patch, a in zip(bp["boxes"], stoch_algos):
            patch.set_facecolor(_style_for(a)["color"])
            patch.set_alpha(0.55)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.8)
        if "greedy" in sub["algorithm"].values:
            gp = float(sub[sub["algorithm"] == "greedy"]["task_profit"].iloc[0])
            ax.axhline(gp, color="#64748b", ls=":", lw=1.3, label="Greedy")
        ax.set_title(inst)
        ax.set_ylabel("Total Profit")
        ax.tick_params(axis="x", rotation=28, labelsize=7.5)
    for ax in axes_flat[len(inst_list):]:
        ax.set_visible(False)
    fig.suptitle("Fig 3. Total Profit Distribution Across Seeds per Instance", fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = fig_dir / "fig3_distributions_box.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # ---------- FIG 4: Operator Attribution ----------
    op_csv = rdir / "operator_summary.csv"
    if op_csv.exists():
        odf = pd.read_csv(op_csv)
        odf = odf[odf["algorithm"].isin(["sfo_nrbo", "sfo_rand_ctrl", "sfo", "nrbo"])].copy()
        odf = odf[(odf["operator"] != "init") & (odf["total_evaluations"] > 0)].copy()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
        odf["tag"] = odf["algorithm"] + " / " + odf["operator"]
        odf = odf.sort_values("gain_per_eval", ascending=True)
        colors = [
            "#0284c7" if "nrbo_" in op else ("#dc2626" if "rand_ctrl" in op else "#7c3aed")
            for op in odf["operator"]
        ]
        ax1.barh(odf["tag"], odf["gain_per_eval"], color=colors, alpha=0.85)
        ax1.set_title("Accepted Gain per Evaluation")
        ax1.set_xlabel("Total Accepted Gain / Eval")
        ax2.barh(odf["tag"], odf["total_global_best_improvements"], color=colors, alpha=0.85)
        ax2.set_title("Global-Best Improvements Count")
        ax2.set_xlabel("Count Across All Runs")
        fig.suptitle("Fig 4. Operator Contribution Decomposition (STEP 0 H3)", fontweight="bold", y=1.02)
        fig.tight_layout()
        p4 = fig_dir / "fig4_operator_attribution.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

    # ---------- FIG 5: Scale Effect & Quality-Runtime Pareto ----------
    sum_df = pd.read_csv(rdir / "summary_by_instance.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    scale_order = ["small", "medium", "large"]
    # Relative median profit ratio vs greedy per instance, averaged by scale
    greedy_map = sum_df[sum_df["algorithm"] == "greedy"].set_index("instance")["median_profit"].to_dict()
    sum_df = sum_df.copy()
    sum_df["gain_vs_greedy_pct"] = [
        100.0 * (mp - greedy_map.get(inst, mp)) / max(1e-9, greedy_map.get(inst, 1.0))
        for inst, mp in zip(sum_df["instance"], sum_df["median_profit"])
    ]
    for algo in [a for a in MAIN_ORDER if a != "greedy" and a in sum_df["algorithm"].unique()]:
        sub = sum_df[sum_df["algorithm"] == algo]
        xs, ys = [], []
        for idx, sc in enumerate(scale_order):
            s_vals = sub[sub["scale"] == sc]["gain_vs_greedy_pct"]
            if not s_vals.empty:
                xs.append(idx)
                ys.append(float(s_vals.median()))
        st = _style_for(algo)
        ax1.plot(xs, ys, marker="o", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
    ax1.set_xticks(range(len(scale_order)))
    ax1.set_xticklabels([s.upper() for s in scale_order])
    ax1.set_ylabel("Median Gain vs Greedy (%)")
    ax1.set_title("Profit Gain Across Problem Scales")
    ax1.legend(fontsize=7.8, frameon=True)

    # Quality-time scatter (normalized median profit ratio vs mean runtime)
    for algo in [a for a in MAIN_ORDER if a != "greedy" and a in sum_df["algorithm"].unique()]:
        sub = sum_df[sum_df["algorithm"] == algo]
        st = _style_for(algo)
        ax2.scatter(
            sub["median_runtime_s"].median(),
            sub["gain_vs_greedy_pct"].median(),
            s=110,
            color=st["color"],
            label=st["label"],
            edgecolors="#0f172a",
            linewidths=0.7,
        )
        ax2.annotate(
            str(st["label"]).split(" ")[0],
            (sub["median_runtime_s"].median(), sub["gain_vs_greedy_pct"].median()),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax2.set_xlabel("Median Runtime per Run (s)")
    ax2.set_ylabel("Median Gain vs Greedy (%)")
    ax2.set_title("Quality–Runtime Trade-Off (Top-Left Ideal)")
    fig.suptitle("Fig 5. Scalability & Quality–Runtime Trade-Off", fontweight="bold", y=1.02)
    fig.tight_layout()
    p5 = fig_dir / "fig5_scale_and_pareto.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    return saved
