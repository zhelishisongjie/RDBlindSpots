"""Supplementary Figure 2: One-hop hierarchy MRR gains and RareBench sub-cohort diagnostic performance."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
SUMMARY_DIR = REPO_ROOT / "data" / "summary_metrics"
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREFIX = OUT_DIR / "supp_fig2_hierarchy_mrr_and_rarebench"

MODEL_ORDER = [
    ("Qwen4-max", "Qwen4-max", "#1F6F78"),
    ("KIMI-k3.1-pro", "KIMI-k3.1-pro", "#3B7A57"),
    ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash", "#C28538"),
    ("Llama 4 Maverick", "Llama 4 Maverick", "#A64B4B"),
]
COHORT_ORDER = [("FGDD", "FGDD"), ("SHEPHERD_MyGene2", "MyGene2"), ("PhenopacketStore", "PhenopacketStore"), ("RareBench", "RareBench")]
RB_SUBS = [("RAMEDIS", "RAMEDIS\n(N=624)"), ("LIRICAL", "LIRICAL\n(N=370)"), ("HMS", "HMS\n(N=88)"), ("MME", "MME\n(N=40)")]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "axes.titlesize": 11.0,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
    }
)


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.33, linewidth=0.7, color="#888888")
        ax.set_axisbelow(True)


def main():
    xlsx_path = SUMMARY_DIR / "downstream_diagnosis_analysis.xlsx"
    overall_df = pd.read_excel(xlsx_path, sheet_name="overall_performance")
    rb_df = pd.read_excel(xlsx_path, sheet_name="rarebench_subsets")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.8, 5.4), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Exact vs 1-hop Hierarchy MRR
    y_pos = np.arange(len(COHORT_ORDER))
    row_offsets = np.linspace(-0.27, 0.27, len(MODEL_ORDER))
    for ro, (m_key, m_lbl, color) in zip(row_offsets, MODEL_ORDER):
        sub = overall_df[overall_df["model"] == m_key].set_index("cohort")
        ex_mrr = [float(sub.loc[c, "exact_mrr"]) for c, _ in COHORT_ORDER]
        h1_mrr = [float(sub.loc[c, "hier1_mrr"]) for c, _ in COHORT_ORDER]
        for idx, (yi, e_v, h_v) in enumerate(zip(y_pos + ro, ex_mrr, h1_mrr)):
            ax_a.plot([e_v, h_v], [yi, yi], color=color, linewidth=1.8, alpha=0.85)
            ax_a.scatter([e_v], [yi], color=color, s=38, zorder=4, edgecolor="white", linewidth=0.5, label=m_lbl if idx == 0 else None)
            ax_a.scatter([h_v], [yi], facecolors="white", edgecolors=color, s=40, linewidth=1.4, zorder=4)
    ax_a.scatter([], [], color="#444444", s=36, label="Exact MONDO MRR")
    ax_a.scatter([], [], facecolors="white", edgecolors="#444444", s=38, linewidth=1.4, label="1-hop Hierarchy MRR")
    ax_a.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in COHORT_ORDER])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.22, 0.98)
    ax_a.set_xlabel("Mean Reciprocal Rank (MRR)")
    ax_a.set_title("a   Exact Versus One-Hop Hierarchy MRR", loc="left", fontweight="bold", pad=10)
    ax_a.legend(frameon=False, loc="lower right", fontsize=7.6)
    style_ax(ax_a, "x")

    # Panel (b): RareBench 4-subcohort breakdown
    x = np.arange(len(RB_SUBS))
    w = 0.19
    offs = np.linspace(-1.5 * w, 1.5 * w, len(MODEL_ORDER))
    for off, (m_key, m_lbl, color) in zip(offs, MODEL_ORDER):
        sub = rb_df[rb_df["model"] == m_key].set_index("subset")
        t1 = [float(sub.loc[s, "exact_top1"]) for s, _ in RB_SUBS]
        t10 = [float(sub.loc[s, "exact_top10"]) for s, _ in RB_SUBS]
        ax_b.bar(x + off, t10, width=w * 0.90, color=color, alpha=0.26, edgecolor=color, linewidth=0.8)
        ax_b.bar(x + off, t1, width=w * 0.90, color=color, alpha=0.95, edgecolor="white", linewidth=0.5, label=m_lbl)
        for xi, v1, v10 in zip(x + off, t1, t10):
            ax_b.text(xi, v10 + 1.4, f"{v10:.0f}", ha="center", va="bottom", fontsize=7.0, color="#444444")
            ax_b.text(xi, max(v1 / 2.0, 3.0), f"{v1:.0f}", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in RB_SUBS])
    ax_b.set_ylim(0, 102)
    ax_b.set_ylabel("Exact MONDO Top-1 (solid) & Top-10 (shaded) (%)")
    ax_b.set_title("b   RareBench Phenotype-Only Sub-Cohort Performance", loc="left", fontweight="bold", pad=10)
    ax_b.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.8)
    style_ax(ax_b, "y")

    for ext, kw in [(".png", {"dpi": 300}), (".pdf", {})]:
        fig.savefig(OUT_PREFIX.with_suffix(ext), bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved Supp. Fig. 2 -> {OUT_PREFIX}.png")


if __name__ == "__main__":
    main()
